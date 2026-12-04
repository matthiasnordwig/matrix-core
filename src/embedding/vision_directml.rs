//! The image encoder prepared for DirectML (Windows' graphics path for ONNX, `onnx_ep.rs`), and
//! the ways [`plan`] offers the encoder (`vision.rs` measures them on its first image).
//! DirectML stops at the `Reshape` steps of `vision_encoder_q4` (onnx-community/embeddinggemma-2-ONNX)
//! that carry `allowzero = 1`; with 0 the encoder runs there and gives the same vectors as on the
//! CPU (`handbuch/core.md` "Rechenweg"). The two values differ only where a target shape holds a 0,
//! and none of this file's does (`onnx_proto::reshape_targets`, test in `tests_vision_directml.rs`).
//!
//! Only that exact file is changed: [`prepared_bytes`] checks the downloaded graph's checksum
//! ([`SOURCE_SHA256`]) and the result's ([`PREPARED_SHA256`]); any other file stays on the CPU,
//! untouched. [`prepared_file`] writes the result once beside the original
//! (`directml-vision_encoder_q4.onnx`, sharing its `.onnx_data`; the prefix keeps it out of the
//! app's list of encoders, which lists `vision_encoder*.onnx`; the temp file is named per process,
//! so two processes never write the same one) and reuses it while its checksum fits — an
//! existing installation gets it at its next load. Why a file was not prepared (another checksum,
//! e.g. a new upstream export; a folder that cannot be written) goes back as a hint for the log.

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::onnx_proto::allowzero_off;
use crate::compute::dxgi::{self, DxgiAdapter};

/// `vision_encoder_q4.onnx` (the graph file, weights in `.onnx_data`) as downloaded.
pub const SOURCE_SHA256: &str = "7ea284226d4938f0ad921ab091f1d80a9ca699aa802984ef5cd5eec4f4761d96";
/// The same file with `allowzero = 0` on its 128 `Reshape` steps.
pub const PREPARED_SHA256: &str = "a5485e412dcbd781f10c1191e59c69f487a7dafbd91e62dd4417ff113974367b";
/// Name of the prepared file beside the original: this prefix + the original's file name.
pub const PREPARED_PREFIX: &str = "directml-";

fn sha256(b: &[u8]) -> String {
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

/// The prepared graph for the known file `source`; `None` for any other file.
pub fn prepared_bytes(source: &[u8]) -> Option<Vec<u8>> {
    if sha256(source) != SOURCE_SHA256 {
        return None;
    }
    let (out, _) = allowzero_off(source).ok()?;
    (sha256(&out) == PREPARED_SHA256).then_some(out)
}

/// The temp file `target` is written through: per process, so two processes preparing the same
/// encoder never write into each other's file (the rename makes the result whole either way).
pub fn temp_name(target: &Path) -> PathBuf {
    let mut name = target.as_os_str().to_owned();
    name.push(format!(".{}.tmp", std::process::id()));
    PathBuf::from(name)
}

/// The prepared file beside `vision_path`, written now (per-process temp file + rename) unless
/// one with the right checksum is there; else why not (for the log).
pub fn prepared_file(vision_path: &Path) -> Result<PathBuf, String> {
    let name = vision_path.file_name().ok_or("no file name")?.to_string_lossy();
    let target = vision_path.with_file_name(format!("{PREPARED_PREFIX}{name}"));
    if std::fs::read(&target).is_ok_and(|b| sha256(&b) == PREPARED_SHA256) {
        return Ok(target);
    }
    let source = std::fs::read(vision_path).map_err(|e| format!("{name} cannot be read: {e}"))?;
    let Some(prepared) = prepared_bytes(&source) else {
        return Err(format!(
            "{name} has checksum {}, not the one prepared for DirectML ({}…): a new or other export stays on the CPU",
            sha256(&source),
            &SOURCE_SHA256[..12]
        ));
    };
    let tmp = temp_name(&target);
    let written = std::fs::write(&tmp, prepared).and_then(|()| std::fs::rename(&tmp, &target));
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("the model folder cannot be written ({e}): {name} stays on the CPU"));
    }
    Ok(target)
}

/// The ways the image encoder `vision_path` may run in this process: always the original on
/// the CPU; on DirectML every candidate adapter (`compute::dxgi::candidates`) with the prepared
/// file. `hint`: why a graphics adapter is there but not offered.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub cpu_path: String,
    pub graphics_path: Option<String>,
    pub adapters: Vec<DxgiAdapter>,
    pub hint: Option<String>,
}

/// [`Plan`] for this process. The file is only read (and prepared) where an adapter could take it.
pub fn plan(vision_path: &str) -> Plan {
    let present = dxgi::adapters();
    let mut plan = Plan { cpu_path: vision_path.to_string(), graphics_path: None, adapters: Vec::new(), hint: None };
    if dxgi::candidates(cfg!(windows), true, &present).is_empty() {
        return plan;
    }
    match prepared_file(Path::new(vision_path)) {
        Ok(p) => {
            plan.graphics_path = Some(p.to_string_lossy().into_owned());
            plan.adapters = dxgi::candidates(cfg!(windows), true, &present);
        }
        Err(why) => plan.hint = Some(why),
    }
    plan
}
