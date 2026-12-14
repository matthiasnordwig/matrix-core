//! Local ONNX cross-encoder reranker (RETRIEVAL_QUALITY_PLAN.md AP3).
//!
//! The pure rank-merge (`rank_merge`) is always compiled + unit-tested (no
//! model, no I/O). The actual `OrtReranker` (ort/tokenizers/ndarray) is behind
//! the `onnx` feature.
//!
//! Model: `jinaai/jina-reranker-v2-base-multilingual`
//! (XLMRobertaForSequenceClassification, `num_labels=1`). A tokenized
//! (query, document) **pair** goes in, a single classification logit comes out
//! = the relevance score (higher = more relevant).
//!
//! Execution provider: same per-model choice as `onnx.rs` (default CPU, also on
//! iOS; non-apple always CPU). CPU is the fastest (~18 ms/pair); `Ane` and
//! `Coreml` are slower or fail — measurements in `imp` below.
//! Smoke run: `core/examples/rerank_smoke.rs`.

/// The reranker's graph in `model_dir`: `model.onnx` beside `tokenizer.json`, or in the subfolder `onnx/` (the
/// layout of Hugging Face repositories; the app lists such folders as models, `model_folder/onnx.rs`).
pub fn model_file(model_dir: &std::path::Path) -> std::path::PathBuf {
    let top = model_dir.join("model.onnx");
    let sub = model_dir.join("onnx").join("model.onnx");
    if !top.is_file() && sub.is_file() { sub } else { top }
}

/// Pure rank-merge (RETRIEVAL_QUALITY_PLAN.md AP3): given the reranker scores
/// for `n` candidates, return the indices of the `top_k` highest-scoring
/// candidates, score-descending. Stable on ties (lower original index first); NaN
/// scores rank last.
/// No model / no I/O — unit-tested in `tests.rs`.
pub fn rank_merge(scores: &[f32], top_k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    // A NaN score (broken model output) ranks last, as -inf: compared "equal" to
    // everything it would break the total order the sort needs.
    let key = |i: usize| if scores[i].is_nan() { f32::NEG_INFINITY } else { scores[i] };
    // Sort by score desc; ties keep the earlier candidate (sort_by is stable).
    idx.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(top_k);
    idx
}

/// Most tokens of one (question, passage) pair, and the share of it the question may take. A question
/// longer than the whole window (a table row or a pasted text as the question) left no room for any
/// passage: every candidate was the same input, got the same score, and the reranker sorted nothing.
pub const MAX_SEQ_LEN: usize = 1024;
pub const MAX_QUERY_TOKENS: usize = MAX_SEQ_LEN / 2;

/// `query` cut to its first `budget` tokens, given the byte range of each of its tokens in order
/// (`offsets`, as the tokenizer reports them); unchanged when it has no more.
pub fn cut_query<'a>(query: &'a str, offsets: &[(usize, usize)], budget: usize) -> &'a str {
    if offsets.len() <= budget {
        return query;
    }
    let end = offsets[..budget].iter().map(|o| o.1).max().unwrap_or(0).min(query.len());
    let end = (0..=end).rev().find(|&e| query.is_char_boundary(e)).unwrap_or(0);
    &query[..end]
}

/// The error text of a scoring stopped on request (`score_pairs_until`, ONNX and GGUF).
pub const STOPPED: &str = "rerank stopped: nobody waits for the scores any more";

#[cfg(feature = "onnx")]
mod imp {
    //! EP selection mirrors `onnx.rs::OrtEmbedder::load` (MODEL_INFRA_PLAN.md
    //! AP3): a per-model `ExecutionProvider` choice (default CPU), apple-only.
    //!
    //! Measured (jina-reranker-v2, XLM-R backbone, M-series Mac, 20–30 candidates
    //! per query, 2026-10-22):
    //! - **CPU** ~18 ms/pair (0.36–0.55 s per query) — the default.
    //! - **`Ane`** (`CPUAndNeuralEngine`) does not reach the Neural Engine: the
    //!   graph runs as CoreML partitions on the CPU in fp32, the Einsum attention
    //!   is unsupported by CoreML and falls back to ORT — ~2 s per query.
    //! - **`Coreml`** (`All`) fails at inference in the default NeuralNetwork model
    //!   format ("Unable to compute the prediction"; the 250002x768 word-embedding
    //!   exceeds CoreML's 16384 static-dim limit, the graph splits into ~86
    //!   partitions). The MLProgram format with static shapes runs (~0.94 s per
    //!   query) but compiles for 1–2.5 minutes on first load — still slower than
    //!   CPU, so not wired up. `Ane`/`Coreml` stay selectable for other models.

    use std::path::Path;
    use std::sync::Mutex;

    use ndarray::Array2;
    // CoreML EP is apple-only (see core/Cargo.toml AP7 split); non-apple always
    // takes the CPU path, so the import + branch are apple-gated like in onnx.rs.
    #[cfg(target_vendor = "apple")]
    use ort::ep::coreml::{ComputeUnits as CoreMLComputeUnits, CoreML as CoreMLExecutionProvider};
    use ort::session::{builder::GraphOptimizationLevel, Session};
    use ort::value::Tensor;
    use tokenizers::Tokenizer;

    use crate::db::models::ExecutionProvider;
    use crate::{CoreError, Result};

    /// XLM-R offsets positions by 2 (`max_position_embeddings=1026` → effective
    /// max sequence ≈ 1024). Truncate each (query, doc) pair to fit.
    use super::{cut_query, MAX_QUERY_TOKENS, MAX_SEQ_LEN};

    /// Score at most this many pairs per session run, to bound peak memory on the
    /// 1.11 GB model. Pairs are padded to the batch's longest sequence.
    const BATCH_SIZE: usize = 16;

    pub struct OrtReranker {
        session: Mutex<Session>,
        tokenizer: Tokenizer,
        has_token_type: bool,
    }

    impl OrtReranker {
        /// Load `model.onnx` + `tokenizer.json` from `model_dir`, honoring
        /// `execution_provider` (the reranker model's configured EP; `None`/
        /// non-apple → CPU) on every apple target, including iOS — no runtime
        /// force-override; iOS's own default is set at model-creation time.
        // `execution_provider` is only read inside the apple cfg-block below;
        // non-apple targets (Linux release build) deliberately ignore it (CPU).
        #[cfg_attr(not(target_vendor = "apple"), allow(unused_variables))]
        pub fn load(model_dir: &Path, execution_provider: Option<ExecutionProvider>) -> Result<Self> {
            let model_path = super::model_file(model_dir);
            let tokenizer_path = model_dir.join("tokenizer.json");

            #[cfg_attr(not(target_vendor = "apple"), allow(unused_mut))]
            let mut builder = Session::builder()?;
            // No iOS force-override here either (MODEL_INFRA_PLAN.md AP3): the
            // model's own `execution_provider` is respected on every apple
            // target, including iOS — a user can pick CPU on iOS too. Whatever
            // seeds an iOS reranker default can set `Ane` there, same as the
            // embedder's iOS seed.
            #[cfg(target_vendor = "apple")]
            {
                let compute_units = match execution_provider {
                    Some(ExecutionProvider::Ane) => Some(CoreMLComputeUnits::CPUAndNeuralEngine),
                    Some(ExecutionProvider::Coreml) => Some(CoreMLComputeUnits::All),
                    _ => None,
                };
                if let Some(units) = compute_units {
                    builder = builder.with_execution_providers([CoreMLExecutionProvider::default()
                        .with_compute_units(units)
                        .build()])?;
                }
            }
            let session = builder
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .commit_from_file(&model_path)?;

            let has_token_type = session.inputs().iter().any(|i| i.name() == "token_type_ids");

            let tokenizer = Tokenizer::from_file(&tokenizer_path)
                .map_err(|e| CoreError::Embedding(format!("reranker tokenizer load: {e}")))?;

            Ok(Self {
                session: Mutex::new(session),
                tokenizer,
                has_token_type,
            })
        }

        /// Score each (query, doc) pair; returns one relevance logit per doc, in
        /// the same order as `docs`. Batches in small groups to bound memory;
        /// each pair is truncated to `MAX_SEQ_LEN`.
        pub fn score_pairs(&self, query: &str, docs: &[&str]) -> Result<Vec<f32>> {
            self.score_pairs_until(query, docs, &|| false)
        }

        /// [`score_pairs`](Self::score_pairs) that asks `stop` before each batch and ends with an
        /// error once it says yes (a caller that no longer waits for the scores; the batch that
        /// runs is finished, batches stay the same, so the scores do too).
        pub fn score_pairs_until(&self, query: &str, docs: &[&str], stop: &dyn Fn() -> bool) -> Result<Vec<f32>> {
            if docs.is_empty() {
                return Ok(Vec::new());
            }
            // A question of more than half the window is cut to that half, so each passage keeps room.
            let alone = self
                .tokenizer
                .encode(query, false)
                .map_err(|e| CoreError::Embedding(format!("rerank tokenize: {e}")))?;
            let query = cut_query(query, alone.get_offsets(), MAX_QUERY_TOKENS);
            let mut out: Vec<f32> = Vec::with_capacity(docs.len());
            for batch in docs.chunks(BATCH_SIZE) {
                if stop() {
                    return Err(CoreError::Embedding(super::STOPPED.into()));
                }
                out.extend(self.score_batch(query, batch)?);
            }
            Ok(out)
        }

        fn score_batch(&self, query: &str, docs: &[&str]) -> Result<Vec<f32>> {
            // Encode each (query, doc) pair; tokenizers 0.20 accepts a pair input.
            let mut encoded: Vec<(Vec<i64>, Vec<i64>)> = Vec::with_capacity(docs.len());
            let mut max_len = 1usize;
            for &doc in docs {
                let enc = self
                    .tokenizer
                    .encode((query, doc), true)
                    .map_err(|e| CoreError::Embedding(format!("rerank tokenize: {e}")))?;
                let mut ids: Vec<i64> = enc.get_ids().iter().map(|&x| x as i64).collect();
                let mut mask: Vec<i64> =
                    enc.get_attention_mask().iter().map(|&x| x as i64).collect();
                if ids.len() > MAX_SEQ_LEN {
                    ids.truncate(MAX_SEQ_LEN);
                    mask.truncate(MAX_SEQ_LEN);
                }
                max_len = max_len.max(ids.len());
                encoded.push((ids, mask));
            }

            // Right-pad every pair to the batch's longest sequence (pad id 1 =
            // XLM-R <pad>; the attention mask zeroes it out so the value is
            // irrelevant).
            let batch = encoded.len();
            let mut ids_flat: Vec<i64> = Vec::with_capacity(batch * max_len);
            let mut mask_flat: Vec<i64> = Vec::with_capacity(batch * max_len);
            for (ids, mask) in &encoded {
                for i in 0..max_len {
                    ids_flat.push(*ids.get(i).unwrap_or(&1));
                    mask_flat.push(*mask.get(i).unwrap_or(&0));
                }
            }

            let input_ids = Array2::from_shape_vec((batch, max_len), ids_flat)
                .map_err(|e| CoreError::Embedding(e.to_string()))?;
            let attention = Array2::from_shape_vec((batch, max_len), mask_flat)
                .map_err(|e| CoreError::Embedding(e.to_string()))?;

            let mut session = self
                .session
                .lock()
                .map_err(|_| CoreError::Embedding("reranker session lock poisoned".into()))?;
            let outputs = if self.has_token_type {
                let token_type = Array2::<i64>::zeros((batch, max_len));
                session.run(ort::inputs![
                    "input_ids" => Tensor::from_array(input_ids)?,
                    "attention_mask" => Tensor::from_array(attention)?,
                    "token_type_ids" => Tensor::from_array(token_type)?,
                ])?
            } else {
                session.run(ort::inputs![
                    "input_ids" => Tensor::from_array(input_ids)?,
                    "attention_mask" => Tensor::from_array(attention)?,
                ])?
            };

            // Output is [batch, num_labels=1] → one logit per pair.
            let (_shape, data) = outputs[0].try_extract_tensor::<f32>()?;
            if data.len() < batch {
                return Err(CoreError::Embedding(format!(
                    "reranker output too short: {} logits for {batch} pairs",
                    data.len()
                )));
            }
            // Take the first logit of each row (num_labels=1 → row length 1).
            let per_row = data.len() / batch;
            Ok((0..batch).map(|r| data[r * per_row]).collect())
        }
    }
}

#[cfg(feature = "onnx")]
pub use imp::OrtReranker;

#[cfg(test)]
mod tests {
    use super::rank_merge;

    /// A question longer than its share is cut at a token end, on a character boundary; a shorter one
    /// stays as it is (also with no tokens at all).
    #[test]
    fn a_question_longer_than_its_share_is_cut_at_a_token_end() {
        use super::{cut_query, MAX_QUERY_TOKENS, MAX_SEQ_LEN};
        let q = "Wie lange läuft die Frist?";
        let offsets: Vec<(usize, usize)> = q.split(' ').scan(0, |at, w| { let o = (*at, *at + w.len()); *at = o.1 + 1; Some(o) }).collect();
        assert_eq!(cut_query(q, &offsets, 9), q);
        assert_eq!(cut_query(q, &offsets, 3), "Wie lange läuft");
        assert_eq!(cut_query(q, &[], 3), q);
        assert_eq!(cut_query(q, &offsets, 0), "");
        // An offset inside a character (a tokenizer counting otherwise) never splits it.
        assert_eq!(cut_query("äöü", &[(0, 1), (1, 3), (3, 6)], 1), "");
        assert_eq!(cut_query("äöü", &[(0, 2), (2, 99)], 1), "ä");
        // The question never takes the whole window: the passage keeps at least half.
        assert!(MAX_QUERY_TOKENS * 2 <= MAX_SEQ_LEN && MAX_QUERY_TOKENS > 0);
    }

    /// A reranker folder in the Hugging Face layout keeps its graph in `onnx/`; a flat one beside the tokenizer.
    #[test]
    fn the_graph_is_found_beside_the_tokenizer_or_in_onnx() {
        let d = std::env::temp_dir().join(format!("matrix-rerank-file-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("onnx")).unwrap();
        assert_eq!(super::model_file(&d), d.join("model.onnx"), "nothing there: the flat name (the error names it)");
        std::fs::write(d.join("onnx").join("model.onnx"), b"x").unwrap();
        assert_eq!(super::model_file(&d), d.join("onnx").join("model.onnx"));
        std::fs::write(d.join("model.onnx"), b"x").unwrap();
        assert_eq!(super::model_file(&d), d.join("model.onnx"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn rank_merge_sorts_desc_and_truncates() {
        // scores: idx0=0.1, idx1=0.9, idx2=0.5, idx3=0.7
        let scores = [0.1, 0.9, 0.5, 0.7];
        assert_eq!(rank_merge(&scores, 2), vec![1, 3]);
        assert_eq!(rank_merge(&scores, 4), vec![1, 3, 2, 0]);
    }

    #[test]
    fn rank_merge_top_k_larger_than_len_returns_all() {
        let scores = [0.2, 0.4];
        assert_eq!(rank_merge(&scores, 10), vec![1, 0]);
    }

    #[test]
    fn rank_merge_stable_on_ties_keeps_earlier_index() {
        // idx1 and idx2 tie at 0.5 → the earlier index (1) comes first.
        let scores = [0.1, 0.5, 0.5, 0.3];
        assert_eq!(rank_merge(&scores, 3), vec![1, 2, 3]);
    }

    #[test]
    fn rank_merge_empty_and_zero_k() {
        assert!(rank_merge(&[], 5).is_empty());
        assert!(rank_merge(&[0.1, 0.2], 0).is_empty());
    }
}
