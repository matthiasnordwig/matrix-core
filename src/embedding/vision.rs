//! Image embedding with EmbeddingGemma 2: vision encoder + the text model's
//! `image_features` input, so images land in the SAME vector space as text
//! (a text question can be compared with an image vector directly).
//! Compiled only under the `onnx` feature.
//!
//! Pipeline (preprocessing pure in `vision_prep.rs`): decode → RGB → bicubic
//! resize to `target_size` → patches + positions, padded to the budget →
//! `vision_encoder.onnx` (`pixel_values [1, P, 768]`, `pixel_position_ids
//! [1, P, 2]` → `image_features [n, 512]`) → text model with the placeholder
//! prompt from `image_prompt(n)` and those features → `sentence_embedding`.
//! Images get no task prefix (model card: prefixes are text-only).
//!
//! The text model is the regular `OrtEmbedder` (same file as text embedding),
//! shared through an `Arc` so an image and its text queries use ONE session
//! ([`OrtImageEmbedder::with_text`] takes the app's cached text embedder
//! instead of loading the ~1 GB model a second time). Where the vision session
//! runs: [`OrtImageEmbedder::with_text`] asks `vision_directml::encoder_here` —
//! under Windows with a graphics card DirectML with the encoder file prepared for
//! it (3.5x the CPU, same vectors), everywhere else the CPU (CoreML was never
//! faster; `handbuch/core.md` "Rechenweg"). Fails a graphics run, that image and
//! every later one go to the CPU with the original file.

use std::sync::{Arc, Mutex};

use image::imageops::FilterType;
use image::DynamicImage;
use ndarray::{Array2, Array3};
use ort::session::Session;
use ort::value::Tensor;

use super::onnx::OrtEmbedder;
use super::vision_prep::{image_prompt, max_patches, pad_to, patchify, positions, target_size, MAX_SOFT_TOKENS, PATCH, POOL};
use crate::compute::Unit;
use crate::db::models::EmbeddingModel;
use crate::{CoreError, Result};

/// The encoder's session, its unit and — on the graphics unit — the original file for the CPU.
struct Vision {
    session: Session,
    unit: Unit,
    cpu_fallback: Option<String>,
}

pub struct OrtImageEmbedder {
    vision: Mutex<Vision>,
    text: Arc<OrtEmbedder>,
    max_soft_tokens: usize,
}

impl OrtImageEmbedder {
    /// `model` describes the text model (as for `OrtEmbedder::load`);
    /// `vision_model_path` is the matching `vision_encoder*.onnx`.
    pub fn load(model: &EmbeddingModel, vision_model_path: &str) -> Result<Self> {
        Self::with_text(Arc::new(OrtEmbedder::load(model)?), vision_model_path)
    }

    /// Like [`Self::load`], but on an already loaded text embedder of the same
    /// model (shared session, no second copy of the text model in memory). The
    /// encoder runs where `vision_directml::encoder_here` decides.
    pub fn with_text(text: Arc<OrtEmbedder>, vision_model_path: &str) -> Result<Self> {
        let (path, unit) = super::vision_directml::encoder_here(vision_model_path);
        Self::on(text, &path, unit, (unit == Unit::Gpu).then_some(vision_model_path))
    }

    /// Like [`Self::with_text`], the vision encoder `vision_model_path` on `unit` (`onnx_ep::session_on`).
    pub fn with_text_on(text: Arc<OrtEmbedder>, vision_model_path: &str, unit: Unit) -> Result<Self> {
        Self::on(text, vision_model_path, unit, None)
    }

    /// The encoder `path` on `unit`; a failing run goes on with `cpu_fallback` (a file) on the CPU.
    pub fn on(text: Arc<OrtEmbedder>, path: &str, unit: Unit, cpu_fallback: Option<&str>) -> Result<Self> {
        let session = super::onnx_ep::session_on(unit)?.commit_from_file(path)?;
        let vision = Vision { session, unit, cpu_fallback: cpu_fallback.map(str::to_string) };
        Ok(Self { vision: Mutex::new(vision), text, max_soft_tokens: MAX_SOFT_TOKENS })
    }

    /// Where the encoder runs now (the CPU after a failed graphics run).
    pub fn vision_unit(&self) -> Unit {
        self.vision.lock().map(|v| v.unit).unwrap_or(Unit::Cpu)
    }

    /// Image-token budget per image (default `MAX_SOFT_TOKENS`); fewer tokens
    /// = faster, coarser. Vectors made with different budgets still share the
    /// space, but rank slightly differently.
    pub fn with_max_soft_tokens(mut self, n: usize) -> Self {
        self.max_soft_tokens = n.max(1);
        self
    }

    /// The text side, for queries/documents in the same space.
    pub fn text(&self) -> &OrtEmbedder {
        &self.text
    }

    /// Embed an encoded image (JPEG/PNG bytes, e.g. a stored page image).
    pub fn embed_image_bytes(&self, bytes: &[u8]) -> Result<Vec<f32>> {
        let img = image::load_from_memory(bytes).map_err(|e| CoreError::Embedding(format!("decode image: {e}")))?;
        self.embed_image(&img)
    }

    /// Embed one image (L2-normalised, model dimension).
    pub fn embed_image(&self, img: &DynamicImage) -> Result<Vec<f32>> {
        let rgb = img.to_rgb8();
        let (h, w) = (rgb.height() as usize, rgb.width() as usize);
        let budget = max_patches(self.max_soft_tokens, POOL);
        let (th, tw) = target_size(h, w, PATCH, budget, POOL);
        let rgb = if (th, tw) == (h, w) {
            rgb
        } else {
            image::imageops::resize(&rgb, tw as u32, th as u32, FilterType::CatmullRom)
        };
        let mut patches = patchify(rgb.as_raw(), th, tw, PATCH);
        let mut pos = positions(th / PATCH, tw / PATCH);
        let soft = (pos.len() / 2) / (POOL * POOL);
        let patch_len = PATCH * PATCH * 3;
        pad_to(&mut patches, &mut pos, patch_len, budget);
        let pixel_values = Array3::from_shape_vec((1, budget, patch_len), patches)
            .map_err(|e| CoreError::Embedding(e.to_string()))?;
        let position_ids =
            Array3::from_shape_vec((1, budget, 2), pos).map_err(|e| CoreError::Embedding(e.to_string()))?;

        let run = |session: &mut Session| -> Result<Array2<f32>> {
            let outputs = session.run(ort::inputs![
                "pixel_values" => Tensor::from_array(pixel_values.clone())?,
                "pixel_position_ids" => Tensor::from_array(position_ids.clone())?,
            ])?;
            let (shape, data) = outputs["image_features"].try_extract_tensor::<f32>()?;
            let (n, d) = (shape[0] as usize, shape[1] as usize);
            Array2::from_shape_vec((n, d), data.to_vec()).map_err(|e| CoreError::Embedding(e.to_string()))
        };
        let features = {
            let mut vision = self
                .vision
                .lock()
                .map_err(|_| CoreError::Embedding("vision session lock poisoned".into()))?;
            match run(&mut vision.session) {
                Ok(f) => f,
                Err(e) => {
                    let Some(original) = vision.cpu_fallback.take() else { return Err(e) };
                    eprintln!("image encoder on the graphics unit failed ({e}); on the CPU from now on");
                    vision.session = super::onnx_ep::session_on(Unit::Cpu)?.commit_from_file(&original)?;
                    vision.unit = Unit::Cpu;
                    run(&mut vision.session)?
                }
            }
        };
        if features.nrows() != soft {
            return Err(CoreError::Embedding(format!(
                "vision encoder returned {} soft tokens, expected {soft}",
                features.nrows()
            )));
        }
        self.text.embed_with_features(&image_prompt(soft), Some(features))
    }
}
