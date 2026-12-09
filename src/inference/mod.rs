//! On-device generation through llama.cpp: `gguf` (chat; several calls at once on `gguf_places`, how
//! many pay off measured by `gguf_places_probe`), `gguf_device` (on which unit the
//! chat model runs, quick test), `gguf_vlm` (picture + instruction via mtmd) and their shared
//! prompt builder `chat_template` —
//! behind the `gguf` feature — plus the llama.cpp-free text helpers
//! (`chat_text`: template route + Harmony answer, `generation`: answer text with token counts and times, `prefix_reuse`: what of the last
//! call the chat engine keeps, `repetition`: guard against answers that loop, `vlm_prompt`).
#[cfg(feature = "gguf")]
mod chat_template;
pub mod chat_text;
pub mod generation;
pub mod prefix_reuse;
pub mod repetition;
pub mod seed;
#[cfg(feature = "gguf")]
pub mod gguf;
#[cfg(feature = "gguf")]
pub mod gguf_device;
#[cfg(feature = "gguf")]
mod gguf_places;
#[cfg(feature = "gguf")]
pub mod gguf_places_probe;
#[cfg(feature = "gguf")]
pub mod gguf_vlm;
pub mod vlm_prompt;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_props;
