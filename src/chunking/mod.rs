//! Deterministic prompt-based chunking: sentence segmentation → sliding-window
//! pre-chunks → (LLM, injected by the caller) → signature assembly.
//!
//! This module is pure and offline. The remote-LLM call is **not** here: the
//! caller fetches per-window boundary signatures and hands the parsed
//! [`LlmChunkResponse`]s to [`assemble`]. That keeps the engine testable and
//! the single network egress isolated in the Tauri bridge.

pub mod segments;
pub mod sentences;
pub mod signatures;
pub mod window;
pub mod structural;
pub mod pages;
pub mod pdf_lines;
pub mod kind;
pub mod mail;
pub mod markdown;
pub mod outline;
pub mod paragraphs;
pub mod repeats;
pub mod rules;
pub mod scan_text;
pub mod scan_noise;
pub mod slide_steps;
pub mod text_repair;
pub mod transcript;

pub use segments::{split_segments, Segment};
pub use sentences::{split_sentences, Sentence};
pub use signatures::{assemble, LlmChunkResponse, StartItem};
pub use window::{build_windows, Window};

/// Pre-chunking stage: split into segments (line- or sentence-fine) and build
/// token-budgeted overlapping windows whose text is the indexed render.
pub fn prepare_windows(raw: &str, window_tokens: usize, overlap_ratio: f64) -> Vec<Window> {
    let segments = split_segments(raw);
    build_windows(&segments, window_tokens, overlap_ratio)
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod markdown_tests;
#[cfg(test)]
mod mail_tests;
#[cfg(test)]
mod mail_edge_tests;
#[cfg(test)]
mod rules_tests;
#[cfg(test)]
mod outline_tests;
#[cfg(test)]
mod pages_tests;
#[cfg(test)]
mod pdf_lines_tests;
#[cfg(test)]
mod paragraphs_tests;
#[cfg(test)]
mod repeats_tests;
#[cfg(test)]
mod scan_text_tests;
#[cfg(test)]
mod scan_noise_tests;
#[cfg(test)]
mod tests_props;
#[cfg(test)]
mod tests_props_sentences;
#[cfg(test)]
mod structural_tests;
