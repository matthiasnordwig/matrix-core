//! Pictures for a loaded GGUF chat model: its image projector file (`mmproj-*.gguf`) through
//! llama.cpp's multimodal library (mtmd), attached to the chat engine (`gguf.rs`) that is already
//! in memory — chat and pictures share one copy of the weights, and the chat stays usable while
//! pictures are described (each call has its own context; llama.cpp lets contexts of one model run
//! side by side). One or more pictures (a photo; the stills of a video) + one instruction in, text
//! out — the on-device twin of the remote vision request in the app's `llm_vision.rs`.
//!
//! Flow per call: picture bytes (JPEG/PNG, decoded by mtmd's own stb_image) →
//! `MtmdBitmap::from_buffer` each → user turn "one marker per picture + instruction"
//! (`vlm_prompt::user_turn_with_images`) wrapped by the model's own chat
//! template (`chat_template.rs`: llama.cpp's built-in list or the model's Jinja
//! template with thinking off) → `MtmdContext::tokenize` (text and image chunks) →
//! a context sized to prompt + answer (`vlm_prompt::context_for`, at most the engine's window, KV cache
//! type from the endpoint's `kv_quantization`) → `eval_chunks` (image encoder + decode) → greedy generation up to
//! `max_tokens` (the endpoint's Output Reserve), guarded against loops (`repetition.rs`: a verbatim
//! loop longer than the repetition penalty's window ends the answer after one copy, marked `looped`). The answer reports whether it
//! hit that limit (`generation::write_until_limit`, shared with the chat engine); the caller turns a cut-off answer into an error.
//!
//! A [`Projector`] holds its engine (the weights must outlive the projector, which points into
//! them). mtmd's encoder keeps per-context output buffers, so calls on one projector are serialized by
//! an internal lock (callers run us inside `spawn_blocking`). The projector runs where the engine
//! runs (`vlm_prompt::projector_on_gpu`): on the graphics unit when the engine is there, the projector fits the
//! measured free memory of a dedicated card, and never in the iOS Simulator (there llama.cpp's Metal
//! kernels produce garbage without an error).

use std::ffi::CString;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams};
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::mtmd::{MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputText};
use llama_cpp_2::sampling::LlamaSampler;

use super::vlm_prompt::{context_for, fits_context, user_turn_with_images, DEFAULT_MEDIA_MARKER};
use super::gguf::GgufEngine;
use crate::llama_backend::backend as get_backend;

/// Prompt + image chunks are decoded in batches of at most this many tokens.
/// Non-causal image encoders (Gemma 3) need the whole image chunk in one
/// micro-batch, so the micro-batch is as large as the batch.
const MAX_BATCH: u32 = 1024;

/// Text of one answer, whether generation stopped at `max_tokens`, and whether it stopped a loop
/// (`repetition.rs`; the text then ends after one copy of the repeated block).
#[derive(Debug, Clone)]
pub struct VisionAnswer {
    pub text: String,
    pub hit_limit: bool,
    pub looped: bool,
}

/// An image projector attached to a loaded chat engine (module docs).
pub struct Projector {
    // Declared before `engine`: fields drop in order, and mtmd points into the engine's weights.
    /// Behind a lock: evaluating needs it exclusively, and the lock serializes calls.
    mtmd: Mutex<MtmdContext>,
    engine: Arc<GgufEngine>,
}

impl Projector {
    /// Attach the projector at `mmproj_path` to `engine`.
    pub fn attach(engine: Arc<GgufEngine>, mmproj_path: &str) -> Result<Self, String> {
        if !std::path::Path::new(mmproj_path).exists() {
            return Err(format!("Image projector (mmproj) file not found: {mmproj_path}"));
        }
        let bytes = std::fs::metadata(mmproj_path).map_or(0, |m| m.len());
        let on_gpu = engine.unit() == crate::compute::Unit::Gpu;
        let simulator = cfg!(all(target_os = "ios", target_abi = "sim"));
        let use_gpu = on_gpu
            && !simulator
            && super::vlm_prompt::projector_on_gpu(true, false, crate::llama_backend::gpu_shares_ram(), crate::llama_backend::dedicated_free_bytes(), bytes, crate::llama_backend::gpu_margin());
        let params = MtmdContextParams {
            use_gpu,
            print_timings: false,
            n_threads: std::thread::available_parallelism().map_or(4, |n| n.get() as i32),
            media_marker: CString::new(DEFAULT_MEDIA_MARKER).map_err(|e| e.to_string())?,
            // The model's own picture budget (-1: llama.cpp takes the projector's default).
            image_min_tokens: -1,
            image_max_tokens: -1,
        };
        let mtmd = MtmdContext::init_from_file(mmproj_path, engine.model(), &params)
            .map_err(|e| format!("image projector load {mmproj_path}: {e} (does it belong to this model?)"))?;
        if !mtmd.support_vision() {
            return Err(format!("{mmproj_path} is not an image projector (no vision support)"));
        }
        Ok(Self { mtmd: Mutex::new(mtmd), engine })
    }

    /// The chat engine whose weights this projector uses.
    pub fn engine(&self) -> &Arc<GgufEngine> {
        &self.engine
    }

    /// Answer `prompt` about the pictures `images` (encoded JPEG/PNG bytes, in order);
    /// at most `max_tokens` of answer. `kv_quantization` as for the chat engine
    /// (`Q8_0` / `Q4_0`, else F16). The context is sized to this call
    /// (`vlm_prompt::context_for`), at most the engine's window. `stop` is checked before the pictures
    /// are read and before every answer token (as in the chat engine, `gguf.rs`): once set, the call
    /// ends with `Err("cancelled")`. Reading the pictures themselves (`eval_chunks`) is one llama.cpp
    /// call and runs to its end.
    #[allow(clippy::too_many_arguments)]
    pub fn describe_pictures(&self, images: &[&[u8]], prompt: &str, max_tokens: u32, kv_quantization: Option<&str>, cpu_threads: Option<i64>, stop: &AtomicBool) -> Result<VisionAnswer, String> {
        let stopped = || stop.load(Ordering::Relaxed);
        let mut mtmd = self.mtmd.lock().unwrap_or_else(|p| p.into_inner());
        let model = self.engine.model();
        let n_ctx_max = self.engine.n_ctx();
        let backend = get_backend()?;

        // Tokenize first (needs no llama context) to size the context.
        if images.is_empty() {
            return Err("no picture given to the local image model".to_string());
        }
        let bitmaps = images
            .iter()
            .map(|image| MtmdBitmap::from_buffer(&mtmd, image, false).map_err(|e| format!("picture could not be read by the local model: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        let user_text = user_turn_with_images(prompt, DEFAULT_MEDIA_MARKER, bitmaps.len());
        let text = super::chat_template::render(model, &[("user", &user_text)])?;
        let add_special = !super::chat_template::starts_with_bos(model, &text);
        let chunks = mtmd
            .tokenize(MtmdInputText { text, add_special, parse_special: true }, &bitmaps.iter().collect::<Vec<_>>())
            .map_err(|e| format!("image tokenize: {e}"))?;
        let prompt_tokens = chunks.total_tokens();
        if !fits_context(prompt_tokens, max_tokens, n_ctx_max) {
            return Err(format!(
                "Pictures + prompt need {prompt_tokens} tokens plus {max_tokens} answer tokens, the endpoint's context is {} — raise its Context Window.",
                n_ctx_max
            ));
        }

        let n_ctx = context_for(prompt_tokens, max_tokens, n_ctx_max);
        let batch = MAX_BATCH.min(n_ctx);
        let mut ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx))
            .with_n_batch(batch)
            .with_n_ubatch(batch);
        if let Some(q) = kv_quantization {
            let kv = match q {
                "Q8_0" => KvCacheType::Q8_0,
                "Q4_0" => KvCacheType::Q4_0,
                _ => KvCacheType::F16,
            };
            ctx_params = ctx_params.with_type_k(kv).with_type_v(kv);
        }
        if let Some(t) = cpu_threads {
            ctx_params = ctx_params.with_n_threads(t as i32).with_n_threads_batch(t as i32);
        }
        if stopped() {
            return Err("cancelled".to_string());
        }
        let mut ctx = model.new_context(backend, ctx_params).map_err(|e| format!("context create: {e}"))?;
        let mut n_past = chunks
            .eval_chunks(&mut mtmd, &mut ctx, 0, 0, batch as i32, true)
            .map_err(|e| format!("image evaluation: {e}"))?;

        // Greedy (deterministic, like temperature 0 on the remote path) with a
        // mild repetition penalty: small vision models otherwise loop (`repetition.rs`).
        use super::repetition::{loop_start, PENALTY_LAST_N, PENALTY_REPEAT};
        let mut sampler = LlamaSampler::chain_simple([LlamaSampler::penalties(model.vocab().n_tokens(), PENALTY_LAST_N, PENALTY_REPEAT, 0.0, 0.0), LlamaSampler::greedy()]);
        let mut out = Vec::<u8>::new();
        // Answer tokens and where each one's text ends in `out`, for the loop guard.
        let (mut tokens, mut ends, mut looped) = (Vec::new(), Vec::new(), false);
        let mut step = LlamaBatch::new(1, 1);
        let mut idx = -1;
        let hit_limit = super::generation::write_until_limit(max_tokens, || {
            if stopped() {
                return Err("cancelled".to_string());
            }
            let tok = sampler.sample(&ctx, idx);
            if model.vocab().is_eog(tok) {
                return Ok(false);
            }
            out.extend_from_slice(&model.vocab().token_to_piece(tok, true, None));
            tokens.push(tok);
            ends.push(out.len());
            if let Some(keep) = loop_start(&tokens) {
                out.truncate(ends[keep - 1]);
                // A character split over two tokens would end the text in a replacement mark.
                if let Err(e) = std::str::from_utf8(&out) {
                    if e.error_len().is_none() {
                        out.truncate(e.valid_up_to());
                    }
                }
                looped = true;
                return Ok(false);
            }
            step.clear();
            step.add(tok, n_past, &[0], true).map_err(|e| format!("batch: {e}"))?;
            n_past += 1;
            ctx.decode(&mut step).map_err(|e| format!("decode: {e}"))?;
            idx = 0;
            Ok(true)
        })?;
        Ok(VisionAnswer { text: String::from_utf8_lossy(&out).into_owned(), hit_limit, looped })
    }
}
