//! Embedding & retrieval.
//!
//! Core owns the *retrieval merge* (group by embedding space → per-space
//! brute-force cosine → merge) and the [`QueryEmbedder`] trait. Concrete
//! embedders that actually run a model are pluggable:
//! - the local ONNX/ANE embedder lives behind the `onnx` cargo feature
//!   ([`onnx`]); it needs the ONNX Runtime iOS static libs + model files.
//! - a remote-API embedder is provided by the Tauri bridge.
//!
//! Crucially, there is **no global cross-model vector**: queries are embedded
//! separately per embedding space and only the *scores* are merged.

use crate::db::models::EmbeddingModel;
use crate::Result;

pub mod retrieval;

/// Task prefixes for asymmetric models (query vs. document side); the one
/// place `EmbeddingModel::{query,document}_prefix` are applied.
pub mod prefix;
pub mod fusion;
/// Traced RRF (rank + share per list) and the page-image preview rule.
pub mod provenance;

/// Cross-encoder reranker (AP3). `rank_merge` (pure) is always compiled;
/// `OrtReranker` is behind the `onnx` feature.
pub mod rerank;

#[cfg(feature = "onnx")]
pub mod onnx;
/// Where an ONNX session runs (graphics unit or CPU), one place for every ONNX model.
#[cfg(feature = "onnx")]
pub mod onnx_ep;
/// glibc < 2.38 shims for the prebuilt ONNX Runtime (Linux only).
#[cfg(all(target_os = "linux", feature = "onnx"))]
mod glibc_compat;

/// Image embedding (EmbeddingGemma 2 vision encoder). Preprocessing is pure
/// and always compiled (`vision_prep`); `OrtImageEmbedder` needs `onnx`.
pub mod vision_prep;
#[cfg(feature = "onnx")]
pub mod vision;
/// The image encoder prepared for DirectML (known file only); reads it with `onnx_proto`.
#[cfg(feature = "onnx")]
pub mod vision_directml;
/// Where the image encoder runs: measured on the first image, fallback to the CPU.
#[cfg(feature = "onnx")]
pub mod vision_way;
/// What the measured DirectML ways share (start, events, a run with a time limit).
#[cfg(feature = "onnx")]
pub mod graphics_way;
/// Where the search model's passages run: CPU, or from a measured length on a DirectML adapter.
#[cfg(feature = "onnx")]
pub mod passage_way;
/// The passages' measurement of CPU and DirectML adapters (`passage_way.rs`).
#[cfg(feature = "onnx")]
mod passage_walk;
/// The passages' DirectML sessions, which give way to a model loading onto the card.
pub mod card_sessions;
/// Minimal reader for ONNX model files (graph nodes, attributes, int64 initializers), pure.
pub mod onnx_proto;

/// Image search over graphics pages: the pure rule/offset/page→chunk logic is
/// always compiled (`page_select`); PDF rendering needs `pdf-render`.
pub mod page_select;
mod image_list;
#[cfg(feature = "pdf-render")]
pub mod page_render;

/// Local GGUF/llama.cpp embedder (MODEL_INFRA_PLAN.md AP4b). The pure
/// pooling/normalize helpers compile unconditionally (and are tested); the
/// `GgufEmbedder` itself is behind the `gguf` feature.
pub mod gguf_embed;

/// Local GGUF/llama.cpp cross-encoder reranker (RERANKER_PERF_PLAN.md Phase 2).
/// The pure pair-token layout (`build_pair_tokens`) compiles unconditionally
/// (and is tested); the `GgufReranker` itself is behind the `gguf` feature.
pub mod gguf_rerank;

/// Produces a query vector in a specific model's embedding space. Implemented
/// by concrete embedders (local ONNX, remote API, or a test fake).
pub trait QueryEmbedder {
    fn embed_query(&self, model: &EmbeddingModel, query: &str) -> Result<Vec<f32>>;
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_vision;
#[cfg(test)]
mod tests_page_select;
#[cfg(test)]
mod tests_images;
#[cfg(test)]
mod tests_provenance;
#[cfg(test)]
mod tests_language;
#[cfg(test)]
mod tests_props;
#[cfg(test)]
mod tests_onnx_proto;
#[cfg(all(test, feature = "onnx"))]
mod tests_vision_directml;
#[cfg(all(test, feature = "onnx"))]
mod tests_onnx;
#[cfg(all(test, feature = "onnx"))]
mod tests_passage_way;
