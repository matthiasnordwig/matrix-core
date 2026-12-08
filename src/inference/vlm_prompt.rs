//! Pure parts of the local vision engine (`gguf_vlm.rs`: prompt text, context size, where the
//! projector runs), kept free of llama.cpp so they build and test without the `gguf` feature.
//!
//! llama.cpp's multimodal library (mtmd) finds the picture by a marker string
//! inside the prompt text (default `<__media__>`) and swaps the image tokens in
//! there. The marker goes into the *user* turn before the instruction (the
//! order the models were trained on: picture first, then the question); the
//! chat template of the model wraps that turn afterwards.

/// The marker mtmd looks for when the caller does not set its own
/// (`mtmd_default_marker()` in llama.cpp; same value).
pub const DEFAULT_MEDIA_MARKER: &str = "<__media__>";

/// User turn text for `count` pictures: one `marker` line per picture, then
/// `prompt` (trimmed). A marker already inside the prompt would make mtmd
/// expect one more picture (bitmap count mismatch), so it is removed from the
/// instruction first.
pub fn user_turn_with_images(prompt: &str, marker: &str, count: usize) -> String {
    let instruction = if marker.is_empty() { prompt.to_string() } else { prompt.replace(marker, "") };
    let mut turn = format!("{marker}\n").repeat(count.max(1));
    turn.push_str(instruction.trim());
    turn
}

/// Context size for one call: prompt + answer rounded up to a multiple of 256,
/// never more than the endpoint's `n_ctx` (a full-size context would reserve
/// KV memory the single picture never uses — costly on the iPhone).
pub fn context_for(prompt_tokens: usize, max_tokens: u32, n_ctx: u32) -> u32 {
    let need = (prompt_tokens as u64).saturating_add(max_tokens as u64);
    let rounded = need.div_ceil(256).saturating_mul(256).max(256);
    rounded.min(n_ctx as u64) as u32
}

/// Whether a prompt of `prompt_tokens` (text + image tokens) leaves room for
/// `max_tokens` of answer in a context of `n_ctx` tokens.
pub fn fits_context(prompt_tokens: usize, max_tokens: u32, n_ctx: u32) -> bool {
    (prompt_tokens as u64).saturating_add(max_tokens as u64) <= n_ctx as u64
}

/// Whether a projector of `bytes` runs on the graphics unit: only with an engine there, never in the
/// iOS Simulator, and on a dedicated card only when the measured free memory there (`free_dedicated`)
/// holds it plus `margin` (memory shared with the system has no separate limit). Pure, tested.
pub fn projector_on_gpu(engine_on_gpu: bool, simulator: bool, shares_ram: bool, free_dedicated: u64, bytes: u64, margin: u64) -> bool {
    engine_on_gpu && !simulator && (shares_ram || free_dedicated >= bytes.saturating_add(margin))
}

#[cfg(test)]
mod tests {
    use super::projector_on_gpu;

    const GIB: u64 = 1 << 30;

    #[test]
    fn the_projector_follows_the_engine_and_the_measured_room_on_the_card() {
        // Mac, iPhone: memory shared with the system, the projector goes with the engine.
        assert!(projector_on_gpu(true, false, true, 0, GIB, GIB));
        // iOS Simulator: never on the graphics unit.
        assert!(!projector_on_gpu(true, true, true, 0, GIB, GIB));
        // Engine on the CPU: the projector too.
        assert!(!projector_on_gpu(false, false, false, 20 * GIB, GIB, GIB));
        // A 24 GB card with the 35B chat model: 7 GiB free holds 0.9 GiB + margin.
        assert!(projector_on_gpu(true, false, false, 7 * GIB, GIB - GIB / 10, GIB));
        // A full card: on the CPU, the chat model keeps its layers.
        assert!(!projector_on_gpu(true, false, false, GIB, GIB - GIB / 10, GIB));
        // The boundary is inclusive.
        assert!(projector_on_gpu(true, false, false, 2 * GIB, GIB, GIB));
    }
}
