//! Tests for `vision_directml.rs` (the image encoder prepared for DirectML) and the encoder's way in
//! `vision.rs`. The checks on the real encoder need its files and are ignored by default:
//!   MATRIX_VISION_ENCODER=<folder of embeddinggemma-2-ONNX>/vision_encoder_q4.onnx \
//!   cargo test --release --features onnx-download,pdf-render --lib vision_directml -- --ignored --nocapture
//! (the folder also holds `model.onnx` and `tokenizer.json`; the images are pages of
//! `Beipspieldokumente/KfW-Finanzbericht-2025-Auszug.pdf`). Under Windows with a graphics card they
//! compare DirectML with the CPU, elsewhere the prepared file with the original, both on the CPU.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::onnx_proto::{allowzero_off, graph, reshape_targets};
use super::vision_directml::*;
use super::vision_prep::{max_patches, APP_SOFT_TOKENS, POOL};

fn sha256(b: &[u8]) -> String {
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

fn temp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("matrix-vision-directml-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn an_unknown_file_is_never_prepared_and_says_why() {
    assert_eq!(prepared_bytes(b"not the known encoder"), None);
    let dir = temp_dir("unknown");
    let encoder = dir.join("vision_encoder_q4.onnx");
    std::fs::write(&encoder, b"some other encoder").unwrap();
    let why = prepared_file(&encoder).unwrap_err();
    assert!(why.contains("checksum") && why.contains(&sha256(b"some other encoder")), "{why}");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "nothing written beside it");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_missing_file_is_not_prepared() {
    assert!(prepared_file(Path::new("/nonexistent/vision_encoder_q4.onnx")).unwrap_err().contains("cannot be read"));
}

#[test]
fn two_processes_never_share_a_temp_file() {
    let target = Path::new("/m/directml-vision_encoder_q4.onnx");
    let tmp = temp_name(target);
    assert_ne!(tmp, target);
    assert!(tmp.to_string_lossy().contains(&format!(".{}.", std::process::id())), "{tmp:?}");
    assert_eq!(tmp.parent(), target.parent(), "same folder, so the rename stays on one volume");
}

#[test]
fn without_a_directml_adapter_the_plan_is_the_cpu_and_reads_nothing() {
    if cfg!(windows) {
        return; // the PC has adapters; covered by the real tests there
    }
    let p = plan("/nonexistent/vision_encoder_q4.onnx");
    assert_eq!(p, Plan { cpu_path: "/nonexistent/vision_encoder_q4.onnx".into(), graphics_path: None, adapters: vec![], hint: None });
}

#[test]
fn the_prepared_file_is_not_offered_as_an_encoder() {
    // The app lists `vision_encoder*.onnx` in a model folder as selectable encoders.
    assert!(!PREPARED_PREFIX.starts_with("vision_encoder"));
}

/// The real encoder (`MATRIX_VISION_ENCODER`), or `None` with a note.
fn real_encoder() -> Option<PathBuf> {
    match std::env::var("MATRIX_VISION_ENCODER") {
        Ok(p) => Some(PathBuf::from(p)),
        Err(_) => {
            eprintln!("skipped: set MATRIX_VISION_ENCODER");
            None
        }
    }
}

/// The known file: its checksum, 128 Reshape steps switched, the prepared file's checksum, and no
/// target shape of any Reshape holds a 0 for the inputs the app sends (one image, padded to the
/// app's patch budget; batches too, should they ever come).
#[test]
#[ignore]
fn real_encoder_is_prepared_and_no_target_shape_holds_a_zero() {
    let Some(path) = real_encoder() else { return };
    let source = std::fs::read(&path).unwrap();
    assert_eq!(sha256(&source), SOURCE_SHA256);
    let (switched, changed) = allowzero_off(&source).unwrap();
    assert_eq!(changed, 128);
    assert_eq!(sha256(&switched), PREPARED_SHA256);
    let prepared = prepared_bytes(&source).expect("known file");
    assert_eq!(prepared, switched);
    assert!(graph(&prepared).unwrap().nodes.iter().filter(|n| n.op_type == "Reshape").all(|n| n.int("allowzero").is_none_or(|a| a.value == 0)));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir = temp_dir("readonly");
        std::fs::copy(&path, dir.join("vision_encoder_q4.onnx")).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o555)).unwrap();
        let why = prepared_file(&dir.join("vision_encoder_q4.onnx")).unwrap_err();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(why.contains("cannot be written"), "{why}");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no temp file left behind");
        std::fs::remove_dir_all(&dir).ok();
    }
    let patches = max_patches(APP_SOFT_TOKENS, POOL) as i64;
    for batch in [1, 2, 16] {
        let shapes = HashMap::from([("pixel_values", vec![batch, patches, 768]), ("pixel_position_ids", vec![batch, patches, 2])]);
        let targets = reshape_targets(&source, &shapes).unwrap();
        assert_eq!(targets.len(), 130);
        for (node, shape) in targets {
            assert!(!shape.contains(&0), "Reshape #{node}: target {shape:?} holds a 0 (batch {batch})");
        }
    }
}

/// A run over its time limit is stopped (ONNX Runtime's terminate), one within it is not: the
/// measurement on the first image never waits on a slow graphics unit beyond what could still win.
#[test]
#[ignore]
fn a_run_over_its_limit_is_stopped() {
    use std::time::Duration;

    use ndarray::Array3;
    use ort::value::Tensor;

    use super::onnx_ep::session_on;
    use super::vision_prep::{positions, PATCH};
    use super::graphics_way::run_within;
    use crate::compute::Unit;
    let Some(path) = real_encoder() else { return };
    let mut session = session_on(Unit::Cpu).unwrap().commit_from_file(&path).unwrap();
    let patches = max_patches(APP_SOFT_TOKENS, POOL);
    let (rows, cols) = (30, patches / 30); // both multiples of the 3×3 pooling
    let mut once = |limit: Duration| {
        let pv = Array3::<f32>::zeros((1, patches, PATCH * PATCH * 3));
        let pos = Array3::from_shape_vec((1, patches, 2), positions(rows, cols)).unwrap();
        run_within(limit, |options| {
            let out = session.run_with_options(ort::inputs!["pixel_values" => Tensor::from_array(pv)?, "pixel_position_ids" => Tensor::from_array(pos)?], options)?;
            Ok(out["image_features"].try_extract_tensor::<f32>()?.1.len())
        })
        .unwrap()
    };
    assert_eq!(once(Duration::from_millis(1)), None, "stopped");
    assert!(once(Duration::from_secs(120)).is_some_and(|n| n > 0), "finished");
}

#[cfg(feature = "pdf-render")]
mod real_vectors {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::embedding::graphics_way::{Events, Start, WayEvent};
    use crate::compute::Unit;
    use crate::embedding::onnx::OrtEmbedder;
    use crate::embedding::vision::OrtImageEmbedder;
    use crate::models::{EmbeddingModel, ModelKind};

    fn model(dir: &Path) -> EmbeddingModel {
        let path = |f: &str| Some(dir.join(f).to_string_lossy().into_owned());
        EmbeddingModel {
            id: 1,
            identifier: "test".into(),
            kind: ModelKind::LocalOnnx,
            model_path: path("model.onnx"),
            tokenizer_path: path("tokenizer.json"),
            api_config: None,
            execution_provider: None,
            is_matryoshka: true,
            native_dim: 768,
            default_dim: 768,
            normalize: true,
            created_at: 0,
            tpm_limit: None,
            rpm_limit: None,
            max_concurrency: 1,
            query_prefix: None,
            document_prefix: None,
            vision_model_path: None,
        }
    }

    /// Graphics pages of the KfW report excerpt (charts, an org chart, tables), as the app renders them.
    fn pages() -> Vec<Vec<u8>> {
        let pdf = concat!(env!("CARGO_MANIFEST_DIR"), "/../Beipspieldokumente/KfW-Finanzbericht-2025-Auszug.pdf");
        let r = crate::embedding::page_render::PageRenderer::open_owned(std::fs::read(pdf).expect("KfW excerpt")).unwrap();
        [1, 2, 3, 4, 6, 9].iter().map(|&p| r.render_jpeg(p, 100, 85).expect("page").jpeg).collect()
    }

    /// The encoder (graph and weights) copied into a fresh folder, so the prepared file is written
    /// there and not into the installation.
    fn copy_of(path: &Path) -> PathBuf {
        let dir = temp_dir("copy");
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        std::fs::copy(path, dir.join(&name)).unwrap();
        std::fs::copy(path.with_file_name(format!("{name}_data")), dir.join(format!("{name}_data"))).unwrap();
        dir.join(name)
    }

    fn vectors(e: &OrtImageEmbedder, pages: &[Vec<u8>]) -> Vec<Vec<f32>> {
        pages.iter().map(|p| e.embed_image_bytes(p).unwrap()).collect()
    }

    fn assert_same(a: &[Vec<f32>], b: &[Vec<f32>], min: f32, what: &str) {
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            let cos: f32 = x.iter().zip(y).map(|(p, q)| p * q).sum();
            eprintln!("{what}, page {i}: cosine {cos:.7}");
            assert!(cos >= min, "{what}, page {i}: cosine {cos}");
        }
    }

    fn collect() -> (Events, Arc<Mutex<Vec<WayEvent>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s = seen.clone();
        (Arc::new(move |e| s.lock().unwrap().push(e)), seen)
    }

    /// Today's way (original file, CPU) against the app's way here: the plan measured on the first
    /// image (under Windows with a graphics card DirectML with the prepared file, else the CPU), and
    /// the prepared file on the CPU. Stored page vectors stay valid when they agree.
    #[test]
    #[ignore]
    fn real_encoder_gives_the_same_vectors_on_the_measured_way() {
        let Some(installed) = real_encoder() else { return };
        let text = Arc::new(OrtEmbedder::load(&model(installed.parent().unwrap())).unwrap());
        let path = copy_of(&installed);
        let original = path.to_string_lossy().into_owned();
        let pages = pages();
        let cpu = OrtImageEmbedder::with_text_on(text.clone(), &original, Unit::Cpu).unwrap().with_max_soft_tokens(APP_SOFT_TOKENS);
        let reference = vectors(&cpu, &pages);

        let prepared = prepared_file(&path).expect("prepared beside the original");
        assert!(prepared.file_name().unwrap().to_string_lossy().starts_with(PREPARED_PREFIX));
        let prepared_cpu = OrtImageEmbedder::with_text_on(text.clone(), &prepared.to_string_lossy(), Unit::Cpu).unwrap().with_max_soft_tokens(APP_SOFT_TOKENS);
        assert_same(&reference, &vectors(&prepared_cpu, &pages), 0.99999, "prepared file on the CPU");

        let plan = plan(&original);
        eprintln!("plan: {plan:?}");
        let measured = !plan.adapters.is_empty();
        let (events, seen) = collect();
        let app = OrtImageEmbedder::with_plan(text, plan, Start::Measure, Some(events)).unwrap().with_max_soft_tokens(APP_SOFT_TOKENS);
        assert_same(&reference, &vectors(&app, &pages), 0.9999, &format!("app's way ({:?})", app.vision_unit()));
        let seen = seen.lock().unwrap();
        eprintln!("events: {seen:?}");
        if measured {
            // Clean also when a slow adapter was stopped at its time limit (too slow is a result).
            assert!(matches!(seen.first(), Some(WayEvent::Chosen { clean: true, .. })), "the first image measures, cleanly");
        } else {
            assert!(seen.is_empty() && app.vision_unit() == Unit::Cpu);
        }
        std::fs::remove_dir_all(path.parent().unwrap()).ok();
    }

    /// A graphics session that fails while running (here: the original file on DirectML, which stops
    /// at its Reshape steps) gives each image to the CPU; only three failures in a row keep the CPU.
    #[cfg(windows)]
    #[test]
    #[ignore]
    fn failing_graphics_runs_go_to_the_cpu_and_only_three_keep_it() {
        let Some(path) = real_encoder() else { return };
        let original = path.to_string_lossy().into_owned();
        let text = Arc::new(OrtEmbedder::load(&model(path.parent().unwrap())).unwrap());
        let pages = pages();
        let cpu = OrtImageEmbedder::with_text_on(text.clone(), &original, Unit::Cpu).unwrap().with_max_soft_tokens(APP_SOFT_TOKENS);
        let failing = OrtImageEmbedder::with_text_on(text, &original, Unit::Gpu).unwrap().with_max_soft_tokens(APP_SOFT_TOKENS);
        let reference = vectors(&cpu, &pages[..3]);
        for (i, page) in pages[..3].iter().enumerate() {
            let v = failing.embed_image_bytes(page).unwrap();
            assert_same(&reference[i..=i], &[v], 0.99999, "on the CPU after a failure");
            let want = if i < 2 { Unit::Gpu } else { Unit::Cpu };
            assert_eq!(failing.vision_unit(), want, "after {} failures", i + 1);
        }
    }

    /// A kept adapter whose session does not load (here: no adapter 99) leaves the load on the CPU
    /// and says so.
    #[test]
    #[ignore]
    fn a_graphics_session_that_does_not_load_falls_back_to_the_cpu() {
        let Some(path) = real_encoder() else { return };
        let original = path.to_string_lossy().into_owned();
        let text = Arc::new(OrtEmbedder::load(&model(path.parent().unwrap())).unwrap());
        let pages = pages();
        let cpu = OrtImageEmbedder::with_text_on(text.clone(), &original, Unit::Cpu).unwrap().with_max_soft_tokens(APP_SOFT_TOKENS);
        let plan = Plan { cpu_path: original.clone(), graphics_path: Some(original.clone()), adapters: vec![], hint: None };
        let (events, seen) = collect();
        let e = OrtImageEmbedder::with_plan(text, plan, Start::Graphics { adapter: 99, from_tokens: 0 }, Some(events)).unwrap().with_max_soft_tokens(APP_SOFT_TOKENS);
        assert_eq!(e.vision_unit(), Unit::Cpu);
        assert!(matches!(&seen.lock().unwrap()[..], [WayEvent::GraphicsFailed { adapter: Some(99), failures: 1, cpu_from_now: false, .. }]));
        assert_same(&vectors(&cpu, &pages[..1]), &vectors(&e, &pages[..1]), 0.99999, "after the failed load");
    }
}
