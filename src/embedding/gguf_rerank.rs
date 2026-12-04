//! Local GGUF/llama.cpp cross-encoder reranker (RERANKER_PERF_PLAN.md Phase 2).
//! Compiled only under the `gguf` feature (unit: `crate::llama_backend::rule_unit`).
//!
//! Counterpart to [`super::rerank::OrtReranker`] (ONNX), but running the
//! bge-reranker-v2-m3 GGUF on the llama.cpp backend with **Rank pooling**. A
//! (query, document) pair goes in, a single raw rank logit comes out (higher =
//! more relevant) — same score semantics as the ONNX reranker (`num_labels=1`),
//! so `rank::rank_merge` orders by it directly with no normalization.
//!
//! ## Model / pair format
//! bge-reranker-v2-m3 is an XLM-RoBERTa backbone (bert arch in GGUF) with a
//! classification head (`n_cls_out=1`). The reranker pair is encoded as the
//! XLM-R sequence-pair `<s> query </s> </s> document </s>`, built from the GGUF's
//! own tokenizer (its bos/eos come from GGUF metadata: `<s>`=0, `</s>`=2).
//!
//! ## Reading the rank score (`n_cls_out`, not `n_embd`)
//! Under `LLAMA_POOLING_TYPE_RANK` llama.cpp resizes the per-sequence output
//! buffer to `n_cls_out` (=1) floats (`llama-context.cpp`:
//! `embd_seq_out[seq_id].resize(n_cls_out)`). Upstream `llama-cpp-2` 0.1.146's
//! `embeddings_seq_ith` slices `n_embd` (=1024) floats over it — an over-long
//! slice (UB). The app workspace therefore patches `llama-cpp-2` (vendored
//! 0.1.146 in `app/src-tauri/patches/llama-cpp-2`, backport of upstream
//! 0.1.154's fix) so the slice is exactly `n_cls_out` long. This module only
//! reads element 0 through safe indexing — no `unsafe` here. Core-standalone
//! builds (its own tests/examples) resolve unpatched upstream, where the wrapper
//! still builds the long slice internally (formally UB in the wrapper, as before
//! the patch); only element 0 is ever read, which is in-bounds.
//!
//! Pitfall (teardown, not scoring): ggml aborts with
//! `GGML_ASSERT([rsets->data count] == 0)` when the process exits while a
//! Metal-backed model is still alive — the Metal device is freed by a C++ static
//! destructor and asserts that every buffer was released first. Callers that
//! keep the reranker in a process-lifetime cache (services' session caches, the
//! eval CLI) therefore exit with 134 *after* all results were written; a scope
//! that drops the `GgufReranker` before exit ends cleanly. Scores are unaffected.

/// Build the XLM-R reranker pair token id sequence for
/// `<s> query </s> </s> document </s>` from separately-tokenized query and
/// document token id vectors. Pure (no model), so the pair layout is unit-tested.
///
/// `query_with_specials` / `doc_with_specials` are the token ids produced by the
/// GGUF tokenizer with add_bos/add_eos ON, i.e. each is `<s> … </s>`. The result
/// is the XLM-R sequence-pair `<s> query </s> </s> document </s>`: the query is
/// kept verbatim (its leading `<s>` and trailing `</s>`), the document's leading
/// `<s>` is **replaced by** a second `</s>` (giving the `</s> </s>` segment
/// boundary XLM-R expects), and the document's own trailing `</s>` is kept.
pub fn build_pair_tokens(query_with_specials: &[i32], doc_with_specials: &[i32]) -> Vec<i32> {
    // The `</s>` id is whatever the tokenizer put at the end of the query (bge-m3:
    // 2). We reuse it as the segment-boundary separator so this stays tokenizer-
    // agnostic instead of hard-coding 2.
    let sep = query_with_specials.last().copied().unwrap_or(2);
    let mut out = Vec::with_capacity(query_with_specials.len() + doc_with_specials.len() + 1);
    out.extend_from_slice(query_with_specials); // <s> q… </s>
    out.push(sep); // second </s> (segment boundary)
    if doc_with_specials.len() > 1 {
        out.extend_from_slice(&doc_with_specials[1..]); // d… </s> (drop doc's <s>)
    } else {
        // Degenerate doc (only <s>, or empty) — append verbatim; nothing to drop.
        out.extend_from_slice(doc_with_specials);
    }
    out
}

/// The question's tokens (`<s> q… </s>`) cut to `budget`: its first `budget − 1` tokens and its closing
/// token. A question longer than the whole window left no room for any passage, so every candidate got
/// the same score (`rerank::MAX_QUERY_TOKENS`).
pub fn cap_query_tokens(query_with_specials: &[i32], budget: usize) -> Vec<i32> {
    match query_with_specials.split_last() {
        Some((&close, body)) if query_with_specials.len() > budget && budget >= 2 => {
            body[..budget - 1].iter().copied().chain([close]).collect()
        }
        _ => query_with_specials.to_vec(),
    }
}

#[cfg(feature = "gguf")]
pub use imp::GgufReranker;

#[cfg(feature = "gguf")]
mod imp {
    use std::num::NonZeroU32;

    use llama_cpp_2::context::params::{LlamaContextParams, LlamaPoolingType};
    use llama_cpp_2::llama_backend::LlamaBackend;
    use llama_cpp_2::llama_batch::LlamaBatch;
    use llama_cpp_2::model::{AddBos, LlamaModel};
    use llama_cpp_2::token::LlamaToken;

    use super::{build_pair_tokens, cap_query_tokens};
    use crate::{CoreError, Result};

    /// XLM-R effective max sequence ≈ 1024 (positions offset by 2). Truncate each
    /// pair to fit: the app feeds whole passages, so this is where a long one ends.
    use crate::embedding::rerank::{MAX_QUERY_TOKENS, MAX_SEQ_LEN};

    /// Process-global llama.cpp backend, shared with the LLM engine and the
    /// GGUF embedder via `crate::llama_backend` (a module-local singleton here
    /// caused `BackendAlreadyInitialized` when another consumer initialized
    /// first).
    fn backend() -> Result<&'static LlamaBackend> {
        crate::llama_backend::backend().map_err(CoreError::Embedding)
    }

    /// Loaded GGUF reranker. Holds the model; a fresh context is created per
    /// `score_pairs` call (like `gguf_embed.rs`), since a rank/embedding context
    /// is cheap relative to the encode and this keeps state per-scoring clean.
    pub struct GgufReranker {
        model: LlamaModel,
        n_ctx: u32,
    }

    impl GgufReranker {
        /// Load a `.gguf` reranker from `model_path`.
        pub fn load(model_path: &str) -> Result<Self> {
            if !std::path::Path::new(model_path).exists() {
                return Err(CoreError::Embedding(format!(
                    "GGUF reranker file not found: {model_path}"
                )));
            }
            let backend = backend()?;
            let params = crate::llama_backend::model_params_on(crate::llama_backend::rule_unit());
            let m = LlamaModel::load_from_file(backend, model_path, &params)
                .map_err(|e| CoreError::Embedding(format!("GGUF reranker load {model_path}: {e}")))?;
            Ok(Self { model: m, n_ctx: MAX_SEQ_LEN as u32 })
        }

        /// Score each (query, doc) pair; returns one raw rank logit per doc, in
        /// `docs` order. Higher = more relevant. Empty `docs` → empty vec.
        pub fn score_pairs(&self, query: &str, docs: &[&str]) -> Result<Vec<f32>> {
            self.score_pairs_until(query, docs, &|| false)
        }

        /// [`score_pairs`](Self::score_pairs) that asks `stop` before each pair and ends with an
        /// error once it says yes (a caller that no longer waits for the scores). Each pair is
        /// scored on its own, so the scores do not change.
        pub fn score_pairs_until(&self, query: &str, docs: &[&str], stop: &dyn Fn() -> bool) -> Result<Vec<f32>> {
            if docs.is_empty() {
                return Ok(Vec::new());
            }
            let backend = backend()?;
            // Rank pooling context: embeddings ON, pooling = Rank so llama.cpp
            // runs the cls head and stores the single rank logit per sequence.
            // n_ubatch (physical micro-batch) must cover a full pair: `encode()`
            // hard-asserts `n_ubatch >= n_tokens`. Its default is 512, so a pair
            // longer than 512 tokens (up to MAX_SEQ_LEN=1024: the app feeds whole
            // passages) would abort the process instead of scoring; sizing
            // ubatch to n_ctx keeps long pairs safe. Mirrors `gguf_embed.rs`.
            let ctx_params = LlamaContextParams::default()
                .with_n_ctx(NonZeroU32::new(self.n_ctx))
                .with_n_batch(self.n_ctx)
                .with_n_ubatch(self.n_ctx)
                .with_embeddings(true)
                .with_pooling_type(LlamaPoolingType::Rank);
            let mut ctx = self
                .model
                .new_context(backend, ctx_params)
                .map_err(|e| CoreError::Embedding(format!("GGUF rerank ctx create: {e}")))?;

            // Tokenize the query once (with the model's own bos/eos), reuse per doc.
            let query_tokens: Vec<i32> = self
                .model
                .str_to_token(query, AddBos::Always)
                .map_err(|e| CoreError::Embedding(format!("GGUF rerank tokenize query: {e}")))?
                .into_iter()
                .map(|t| t.0)
                .collect();
            // A question of more than half the window is cut to that half, so each passage keeps room.
            let query_tokens = cap_query_tokens(&query_tokens, MAX_QUERY_TOKENS);

            let mut out: Vec<f32> = Vec::with_capacity(docs.len());
            for &doc in docs {
                if stop() {
                    return Err(CoreError::Embedding(crate::embedding::rerank::STOPPED.into()));
                }
                let doc_tokens: Vec<i32> = self
                    .model
                    .str_to_token(doc, AddBos::Always)
                    .map_err(|e| CoreError::Embedding(format!("GGUF rerank tokenize doc: {e}")))?
                    .into_iter()
                    .map(|t| t.0)
                    .collect();
                let mut pair = build_pair_tokens(&query_tokens, &doc_tokens);
                if pair.len() > MAX_SEQ_LEN {
                    // Keep the head (query + start of doc); the trailing </s> is
                    // then implicitly dropped, which is acceptable for scoring.
                    pair.truncate(MAX_SEQ_LEN);
                }
                out.push(self.score_one_pair(&mut ctx, &pair)?);
            }
            Ok(out)
        }

        /// Encode one pair (single sequence, seq id 0) and read its rank score.
        fn score_one_pair(
            &self,
            ctx: &mut llama_cpp_2::context::LlamaContext,
            pair: &[i32],
        ) -> Result<f32> {
            let mut batch = LlamaBatch::new(self.n_ctx as usize, 1);
            for (i, &tok) in pair.iter().enumerate() {
                // Mark EVERY token as an output (`true`): with pooling on, llama.cpp
                // requires all input tokens to carry outputs (it otherwise logs
                // "embeddings required but some input tokens were not marked as
                // outputs -> overriding" and can crash). Mirrors `gguf_embed.rs`.
                batch
                    .add(LlamaToken(tok), i as i32, &[0], true)
                    .map_err(|e| CoreError::Embedding(format!("GGUF rerank batch add: {e}")))?;
            }
            // Non-causal encoder path (matches the GGUF embedder).
            ctx.encode(&mut batch)
                .map_err(|e| CoreError::Embedding(format!("GGUF rerank encode: {e}")))?;
            read_rank_score(ctx)
        }
    }

    /// Read the single Rank-pooling score for sequence 0 (see the module doc:
    /// with the app's patched `llama-cpp-2` the slice holds exactly `n_cls_out`
    /// floats; bge-reranker-v2-m3 has `n_cls_out = 1`, the score is element 0).
    fn read_rank_score(ctx: &llama_cpp_2::context::LlamaContext) -> Result<f32> {
        let scores = ctx
            .embeddings_seq_ith(0)
            .map_err(|e| CoreError::Embedding(format!("GGUF rerank rank embedding: {e}")))?;
        scores
            .first()
            .copied()
            .ok_or_else(|| CoreError::Embedding("GGUF rerank: empty rank output".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::build_pair_tokens;

    #[test]
    fn build_pair_drops_doc_leading_bos_keeps_boundary() {
        // query = <s>(0) q1 q2 </s>(2) ; doc = <s>(0) d1 </s>(2)
        // expect <s> q1 q2 </s> </s> d1 </s> = [0,11,12,2, 2,21,2]
        let q = [0, 11, 12, 2];
        let d = [0, 21, 2];
        assert_eq!(build_pair_tokens(&q, &d), vec![0, 11, 12, 2, 2, 21, 2]);
    }

    #[test]
    fn build_pair_preserves_double_eos_segment_boundary() {
        // The two </s> tokens (query trailing + doc trailing-after-drop) must be
        // adjacent — that "</s> </s>" is the XLM-R sentence-pair separator.
        let q = [0, 5, 2];
        let d = [0, 7, 8, 2];
        let pair = build_pair_tokens(&q, &d);
        // find the first double-2 run
        let has_double_eos = pair.windows(2).any(|w| w == [2, 2]);
        assert!(has_double_eos, "pair must contain the </s></s> boundary: {pair:?}");
        assert_eq!(pair, vec![0, 5, 2, 2, 7, 8, 2]);
    }

    #[test]
    fn build_pair_handles_degenerate_doc() {
        // Doc with a single token (only <s>) → appended verbatim (no [1..] slice);
        // the inserted separator </s> still appears after the query.
        let q = [0, 9, 2];
        let d = [0];
        assert_eq!(build_pair_tokens(&q, &d), vec![0, 9, 2, 2, 0]);
    }

    #[test]
    fn a_question_longer_than_its_share_keeps_its_start_and_its_closing_token() {
        use super::cap_query_tokens;
        let q: Vec<i32> = [0].into_iter().chain(10..20).chain([2]).collect(); // <s> 10 tokens </s>
        assert_eq!(cap_query_tokens(&q, 12), q);
        assert_eq!(cap_query_tokens(&q, 5), vec![0, 10, 11, 12, 2]);
        assert_eq!(cap_query_tokens(&[], 5), Vec::<i32>::new());
        // With a long passage behind it the pair still holds passage tokens within the window.
        let long_q: Vec<i32> = [0].into_iter().chain(std::iter::repeat_n(7, 3000)).chain([2]).collect();
        let d: Vec<i32> = [0].into_iter().chain(std::iter::repeat_n(9, 300)).chain([2]).collect();
        let budget = crate::embedding::rerank::MAX_QUERY_TOKENS;
        let pair = build_pair_tokens(&cap_query_tokens(&long_q, budget), &d);
        let window = &pair[..pair.len().min(crate::embedding::rerank::MAX_SEQ_LEN)];
        assert_eq!(window.iter().filter(|t| **t == 9).count(), 300, "the whole passage is inside the window");
    }

    #[test]
    fn build_pair_empty_doc() {
        // Empty doc → query + separator </s> only.
        let q = [0, 9, 2];
        let d: [i32; 0] = [];
        assert_eq!(build_pair_tokens(&q, &d), vec![0, 9, 2, 2]);
    }
}
