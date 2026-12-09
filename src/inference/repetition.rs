//! Guard against answers that repeat themselves until the token limit (seen with small image models
//! such as Qwen3-VL-2B on Nvidia and AMD cards, Vulkan and CUDA: a whole paragraph over and over). The plain repetition penalty
//! ([`PENALTY_LAST_N`], [`PENALTY_REPEAT`], chained before greedy sampling in `gguf_vlm.rs`) only sees its
//! window; a block longer than that escapes it. [`loop_start`] finds such a loop in the tokens written so
//! far: the same block, at least as long as that window, [`LOOP_COPIES`] times back to back. Generation stops
//! there and the answer keeps its text through one copy of the block (`VisionAnswer::looped` says so), so a
//! loop no longer costs the whole description. Shorter repeats (three equal table rows, a repeated phrase) are
//! never cut: the penalty only dampens them, and a loop of them still ends at the limit as before. llama.cpp's
//! DRY sampler (its defaults, multiplier 0.8, looking back over the whole answer) changed not one character
//! of the descriptions on a looping card (AMD, Vulkan) and is not used. Pure, tested in `tests.rs` and
//! `tests_props.rs`.

/// Window of the plain repetition penalty (tokens looked back).
pub const PENALTY_LAST_N: i32 = 64;
/// Its strength: mild, a transcript repeats numbers and units legitimately.
pub const PENALTY_REPEAT: f32 = 1.1;
/// Shortest block whose verbatim repetition counts as a loop: whatever the penalty's window cannot see.
pub const MIN_LOOP_TOKENS: usize = PENALTY_LAST_N as usize;
/// Copies of the block back to back that make a loop (two could still be a deliberate repetition).
pub const LOOP_COPIES: usize = 3;

/// Where the loop at the end of `tokens` begins to repeat: the length of the kept answer (all but the last
/// `LOOP_COPIES - 1` copies), or `None` when the end is no loop. The shortest repeating block decides: when
/// it is shorter than [`MIN_LOOP_TOKENS`], its multiples do not count either. A long block that itself ends
/// in a short repeat is found a few tokens later than its third copy completes, and keeps that much more.
pub fn loop_start<T: PartialEq>(tokens: &[T]) -> Option<usize> {
    let n = tokens.len();
    let shortest = (1..=n / LOOP_COPIES).find(|&p| {
        let first = n - LOOP_COPIES * p;
        (1..LOOP_COPIES).all(|c| tokens[first..first + p] == tokens[first + c * p..first + (c + 1) * p])
    })?;
    (shortest >= MIN_LOOP_TOKENS).then_some(n - (LOOP_COPIES - 1) * shortest)
}
