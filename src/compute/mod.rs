//! Where a local model runs — graphics unit or CPU — for every model kind (chat model through
//! llama.cpp, search model and reranker through ONNX): the one rule, pure and tested here; the
//! measuring lives with the engine (`inference/gguf_device.rs`), the stored results and the
//! progress line in the app (`services/compute_choice.rs`).
//!
//! 1. **Rule, free:** [`gguf_verdict`] from the devices llama.cpp reports. No graphics unit, or a
//!    model that does not fit: CPU. Apple's Metal and a dedicated card the whole model plus its
//!    context fits on: graphics unit. Everything else (an integrated graphics unit, part of the
//!    layers only): a quick test. The ONNX reranker and PaddleOCR stay on the CPU, measured against
//!    the graphics unit with `embedding/onnx_ep.rs` (`handbuch/core.md` "Rechenweg"). The image
//!    encoder measures its ways on its first image ([`pick_graphics`] over the DirectML adapters of
//!    [`dxgi`], `embedding/vision_way.rs`); the search model its passages at several lengths
//!    ([`ladder`], [`pick_by_length`], `embedding/passage_way.rs`) — questions stay on the CPU.
//! 2. **Quick test, once:** the engine measures both ways ([`Timing`]) and [`judge`] decides. The
//!    result is kept under [`probe_key`] (device, driver, model file, build), so it runs again only
//!    when one of them changes.
//!
//! [`judge`] errs towards the CPU: a failed or deviating graphics run, or a gain below
//! [`MIN_SPEEDUP`] (noise, other load, power saving), keeps the CPU.
//!
//! A graphics card the system shows but llama.cpp cannot use (no Vulkan driver): [`driver`].

pub mod card_room;
pub mod driver;
pub mod dxgi;
#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

/// Where a model runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Unit {
    Gpu,
    Cpu,
}

/// A graphics unit as a backend reports it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Gpu {
    pub name: String,
    /// Built into the processor (shares its memory) rather than a card of its own.
    pub integrated: bool,
    pub memory_total: u64,
    /// Version of the graphics driver where the platform tells it (part of [`probe_key`]).
    pub driver: String,
}

/// What the free query decides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// No test needed; the reason goes to the log.
    Use(Unit, &'static str),
    /// Unclear: measure once ([`judge`]).
    Probe(&'static str),
}

/// How much of a model plus its context fits the free graphics memory (llama.cpp's fitting).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    All,
    Part,
    Nothing,
}

/// Chat model through llama.cpp. `metal`: Apple's graphics unit (always faster there, measured in
/// `handbuch/chat.md`). `fit`: `None` where nothing was fitted (no fitting in this build, or an
/// unreadable file the load will report).
pub fn gguf_verdict(metal: bool, gpus: &[Gpu], fit: Option<Fit>) -> Verdict {
    if metal {
        return Verdict::Use(Unit::Gpu, "Metal");
    }
    if gpus.is_empty() {
        return Verdict::Use(Unit::Cpu, "no graphics unit");
    }
    match fit {
        Some(Fit::Nothing) => Verdict::Use(Unit::Cpu, "model does not fit graphics memory"),
        Some(Fit::Part) => Verdict::Probe("only part of the model fits graphics memory"),
        _ if gpus.iter().all(|g| g.integrated) => Verdict::Probe("integrated graphics unit"),
        _ => Verdict::Use(Unit::Gpu, "dedicated graphics card, model fits"),
    }
}

/// Memory of the largest dedicated card among `gpus`; `None` without one (integrated units share
/// the main memory, so they do not count).
pub fn dedicated_memory(gpus: &[Gpu]) -> Option<u64> {
    gpus.iter().filter(|g| !g.integrated).map(|g| g.memory_total).max()
}

/// The small GGUF models (embedder, reranker, picture model), which get no quick test of their own:
/// graphics with Metal or a dedicated card (Vulkan), else the CPU (an integrated unit alone, or no
/// graphics backend at all: a PC without a Vulkan driver, a build without llama.cpp's GPU part).
pub fn small_model_unit(metal: bool, gpus: &[Gpu]) -> Unit {
    if metal || gpus.iter().any(|g| !g.integrated) {
        Unit::Gpu
    } else {
        Unit::Cpu
    }
}

/// Hosts whose Metal cannot run ggml (llama.cpp, whisper.cpp): the iOS Simulator (llama.cpp's kernels
/// compute garbage, whisper.cpp stops with SIGTRAP while loading its weights) and any virtual machine
/// (paravirtual graphics: llama.cpp crashes in Metal). Every ggml model runs on the CPU there.
pub fn cpu_only_host(ios_simulator: bool, virtual_machine: bool) -> bool {
    ios_simulator || virtual_machine
}

/// [`cpu_only_host`] for this process.
pub fn cpu_only_here() -> bool {
    cpu_only_host(cfg!(all(target_os = "ios", target_abi = "sim")), in_virtual_machine())
}

/// True inside a virtual machine (macOS: sysctl `kern.hv_vmm_present`, 1 in a guest); cached.
/// Elsewhere false (Windows/Linux guests have no Metal path to protect).
fn in_virtual_machine() -> bool {
    #[cfg(target_os = "macos")]
    {
        static VM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *VM.get_or_init(|| {
            let mut value: libc::c_int = 0;
            let mut size = std::mem::size_of::<libc::c_int>();
            let name = c"kern.hv_vmm_present";
            // SAFETY: `value`/`size` describe a valid c_int buffer; the name is NUL-terminated.
            let rc = unsafe {
                libc::sysctlbyname(name.as_ptr(), (&mut value as *mut libc::c_int).cast(), &mut size, std::ptr::null_mut(), 0)
            };
            rc == 0 && value == 1
        })
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Kind of a ggml backend device (`ggml_backend_dev_type`), as far as the choice of device cares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Gpu,
    IntegratedGpu,
    /// CPU, accelerators and anything else.
    Other,
}

/// whisper.cpp's `gpu_device` for the unit the rule chose ([`small_model_unit`]); `None` = the CPU
/// (`use_gpu` false). `devices`: every ggml device in registration order. The device is the one
/// llama.cpp puts the small models on — the first dedicated card, else (Metal, which may report
/// itself as integrated) the first integrated unit — so Whisper and the other models share one card
/// and one memory budget. whisper.cpp counts only GPU and integrated-GPU devices, in that order
/// (`whisper_backend_init_gpu`); left alone it takes number 0, on a PC with a Ryzen the integrated
/// Radeon, not the card.
pub fn whisper_gpu_device(unit: Unit, devices: &[DeviceKind]) -> Option<i32> {
    if unit == Unit::Cpu {
        return None;
    }
    let index = devices
        .iter()
        .position(|d| *d == DeviceKind::Gpu)
        .or_else(|| devices.iter().position(|d| *d == DeviceKind::IntegratedGpu))?;
    Some(devices[..index].iter().filter(|d| **d != DeviceKind::Other).count() as i32)
}

/// Smallest gain (CPU time / graphics time) for which the graphics unit is chosen.
pub const MIN_SPEEDUP: f64 = 1.3;

/// One way's time for the test's fixed work, in milliseconds. `None` for the CPU: stopped early
/// because it was already [`CLEARLY_SLOWER`] than the graphics unit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Timing {
    pub ms: f64,
}

/// CPU time from which the test stops measuring it (the graphics unit is clearly faster).
pub const CLEARLY_SLOWER: f64 = 3.0;

/// A quick test's measurements; `gpu: None` = the graphics run failed. `agree`: both ways
/// continue the same text with the same first tokens (a driver fault shows as other tokens).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Probe {
    pub gpu: Option<Timing>,
    pub cpu: Option<Timing>,
    pub agree: bool,
}

/// The test's decision and its reason (for the log).
pub fn judge(p: &Probe) -> (Unit, String) {
    let Some(gpu) = p.gpu else {
        return (Unit::Cpu, "graphics run failed".into());
    };
    if !p.agree {
        return (Unit::Cpu, "graphics results deviate from the CPU's".into());
    }
    let Some(cpu) = p.cpu else {
        return (Unit::Gpu, format!("CPU over {CLEARLY_SLOWER}x slower, stopped"));
    };
    let speedup = cpu.ms / gpu.ms.max(0.001);
    let unit = if speedup >= MIN_SPEEDUP { Unit::Gpu } else { Unit::Cpu };
    (unit, format!("graphics {:.0} ms, CPU {:.0} ms ({speedup:.2}x)", gpu.ms, cpu.ms))
}

/// Smallest cosine between a graphics unit's and the CPU's output (image encoder, search model) for
/// which the graphics unit counts as computing the same (stored vectors stay valid).
pub const MIN_COSINE: f32 = 0.9999;

/// One graphics adapter's run of a measured ONNX model (image encoder, search model) beside the
/// CPU's run of the same input: `ms` `None` = it failed
/// (load or run); `cosine` against the CPU's output, `None` = not compared (the timed run was
/// stopped at its limit, `ms` = that limit).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraphicsTry {
    pub adapter: u32,
    pub ms: Option<f64>,
    pub cosine: Option<f32>,
}

/// Time limits of one graphics adapter's runs while measuring, from the CPU's time `cpu_ms` for the
/// same input: the first run (DirectML fuses its graph there) [`CLEARLY_SLOWER`] times the CPU's;
/// the timed run stops where it could no longer win ([`MIN_SPEEDUP`]).
pub fn graphics_limits(cpu_ms: f64) -> (f64, f64) {
    (CLEARLY_SLOWER * cpu_ms, cpu_ms / MIN_SPEEDUP)
}

/// Smallest cosine for which two ways of the search model count as giving the same vectors: a
/// graphics unit against the CPU for passages ([`pick_by_length`]) and two paired devices (services
/// `peer/sameness.rs`), one bound for both, so a passage from the card is as close to the CPU's
/// vector as a paired device's must be.
pub const SAME_VECTORS: f32 = 0.99999;

/// Whether one graphics try beats the CPU (`cpu_ms`) as [`judge`] asks it — at least
/// [`MIN_SPEEDUP`], same results (cosine ≥ `min_cosine`); a try stopped at its time limit (not
/// compared) never wins — and the reason (for the log).
pub fn wins(cpu_ms: f64, t: &GraphicsTry, min_cosine: f32) -> (bool, String) {
    let agree = t.cosine.is_none_or(|c| c >= min_cosine);
    let probe = Probe { gpu: t.ms.map(|ms| Timing { ms }), cpu: Some(Timing { ms: cpu_ms }), agree };
    let (unit, why) = judge(&probe);
    let compared = t.cosine.map_or("stopped at its time limit".to_string(), |c| format!("cosine {c:.6}"));
    (unit == Unit::Gpu && t.cosine.is_some(), format!("{why}, {compared}"))
}

/// The adapter to keep for the image encoder after measuring it against the CPU (`cpu_ms`):
/// each try is judged by [`wins`] (cosine ≥ [`MIN_COSINE`]); of those that pass, the fastest; none = the CPU.
/// The reason names every try (for the log).
pub fn pick_graphics(cpu_ms: f64, tries: &[GraphicsTry]) -> (Option<u32>, String) {
    let mut best: Option<GraphicsTry> = None;
    let mut parts = Vec::new();
    for t in tries {
        let (won, why) = wins(cpu_ms, t, MIN_COSINE);
        parts.push(format!("adapter {}: {why}", t.adapter));
        if won && best.is_none_or(|b| t.ms < b.ms) {
            best = Some(*t);
        }
    }
    let reason = if parts.is_empty() { "no graphics adapter to try".to_string() } else { parts.join("; ") };
    (best.map(|b| b.adapter), reason)
}

/// Shortest input, in tokens, the search model's passages are measured at ([`ladder`]).
pub const LADDER_FROM: usize = 64;

/// The input lengths the search model's passages are measured at, longest first: the longest input
/// the model takes on this device (`cap`, `embedding/onnx.rs` `input_token_limit`), halved down to
/// [`LADDER_FROM`]. Halving is enough: near the length where both ways are equally fast neither
/// gains much, so a coarser step costs little, and the long inputs, where the time goes, are all in.
pub fn ladder(cap: usize) -> Vec<usize> {
    let mut out = vec![cap.max(1)];
    while let Some(&last) = out.last() {
        if last / 2 < LADDER_FROM {
            break;
        }
        out.push(last / 2);
    }
    out
}

/// One graphics adapter's run of the search model at one input length, beside the CPU's time for
/// the same input. `timed` false: the untimed first run (DirectML fuses its graph there, `cpu_ms`
/// unused), whose vectors count all the same.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LengthTry {
    pub tokens: usize,
    pub cpu_ms: f64,
    pub timed: bool,
    pub graphics: GraphicsTry,
}

/// The adapter for the search model's passages and the input length (tokens) from which it takes
/// them, after measuring at several lengths ([`ladder`]); `None` = every passage on the CPU.
/// Graphics unit first, the vector space safe:
/// - An adapter with other vectors in any run (cosine below [`SAME_VECTORS`]) is out, and so is
///   one that gave the CPU's vectors at no timed length (it did not compute there, e.g. every run
///   failed; the untimed first run's short input proves nothing for the lengths measured).
/// - Per adapter, from the longest timed length down, the lengths it [`wins`] at or whose run
///   failed (no timing is no result: the card is assumed), without a gap of a measured loss (too
///   slow, stopped at its limit); it starts at the shortest of them, but not below the shortest
///   timed length with the CPU's vectors (a card that failed below it, e.g. out of graphics memory,
///   keeps the lengths it computed). Shorter inputs stay on the CPU (the graphics unit's fixed cost
///   per call weighs more there). None: a measured loss at the longest length — the CPU.
/// - Of the rest, the one that saves the most time over the measured lengths it would take (a
///   failed run saves nothing); equal → the lower start. The reason names every try (for the log).
pub fn pick_by_length(tries: &[LengthTry]) -> (Option<(u32, usize)>, String) {
    let mut adapters: Vec<u32> = Vec::new();
    for t in tries {
        if !adapters.contains(&t.graphics.adapter) {
            adapters.push(t.graphics.adapter);
        }
    }
    let mut best: Option<(u32, usize, f64)> = None;
    let mut parts = Vec::new();
    for a in adapters {
        let mut runs: Vec<&LengthTry> = tries.iter().filter(|t| t.graphics.adapter == a).collect();
        runs.sort_by_key(|r| std::cmp::Reverse(r.tokens));
        let lengths: Vec<String> = runs.iter().map(|r| describe(r)).collect();
        let deviates = runs.iter().find(|r| r.graphics.cosine.is_some_and(|c| c < SAME_VECTORS));
        let same_from = runs.iter().filter(|r| r.timed && r.graphics.cosine.is_some_and(|c| c >= SAME_VECTORS)).map(|r| r.tokens).min();
        let verdict = match (deviates, same_from) {
            (Some(r), _) => format!("other vectors at {} tokens", r.tokens),
            (None, None) => "the CPU's vectors at no measured length".to_string(),
            (None, Some(same_from)) => {
                let taken: Vec<&&LengthTry> = runs
                    .iter()
                    .filter(|r| r.timed)
                    .take_while(|r| r.graphics.ms.is_none() || wins(r.cpu_ms, &r.graphics, SAME_VECTORS).0)
                    .collect();
                match taken.last() {
                    None => "not faster at the longest length".to_string(),
                    Some(last) => {
                        let from = last.tokens.max(same_from);
                        let saved: f64 = taken.iter().filter(|r| r.tokens >= from).map(|r| r.graphics.ms.map_or(0.0, |ms| r.cpu_ms - ms)).sum();
                        let better = best.is_none_or(|(_, f, s)| saved > s || (saved == s && from < f));
                        if better {
                            best = Some((a, from, saved));
                        }
                        format!("from {from} tokens, {saved:.0} ms saved over the measured lengths")
                    }
                }
            }
        };
        parts.push(format!("adapter {a}: {verdict} ({})", lengths.join("; ")));
    }
    let reason = if parts.is_empty() { "no graphics adapter to try".to_string() } else { parts.join("; ") };
    (best.map(|(a, from, _)| (a, from)), reason)
}

fn describe(r: &LengthTry) -> String {
    match (r.timed, r.graphics.ms, r.graphics.cosine) {
        (_, None, _) => format!("{} tokens: run failed", r.tokens),
        (false, _, Some(c)) => format!("{} tokens, first run: cosine {c:.6}", r.tokens),
        (false, _, None) => format!("{} tokens, first run: not compared", r.tokens),
        (true, Some(_), _) => format!("{} tokens: {}", r.tokens, wins(r.cpu_ms, &r.graphics, SAME_VECTORS).1),
    }
}

/// The measured length (of `lengths`, the [`ladder`], longest first) whose class a passage of
/// `tokens` tokens falls in: the shortest one it does not exceed (longer than all: the longest).
pub fn passage_class(lengths: &[usize], tokens: usize) -> usize {
    lengths.iter().rev().copied().find(|&l| tokens <= l).or_else(|| lengths.first().copied()).unwrap_or(tokens)
}

/// Whether a passage of `tokens` tokens goes to the graphics unit that takes passages from `from`
/// tokens on: not in a class (`passage_class`) where a run on it failed (`cpu_classes`, from
/// measuring or from running) — every passage there would fail first and then go to the CPU, and
/// `FAILURES_TO_KEEP_CPU` of them in a row would take the card away for the whole load.
pub fn passage_on_card(lengths: &[usize], tokens: usize, from: usize, cpu_classes: &[usize]) -> bool {
    tokens >= from && !cpu_classes.contains(&passage_class(lengths, tokens))
}

/// Graphics failures in a row after which a model stays on the CPU (chat model, image encoder,
/// search model).
pub const FAILURES_TO_KEEP_CPU: u32 = 3;

/// The failure count after one more failure, and whether the CPU is kept from now on; a
/// success in between starts the count again (the caller sets it to 0).
pub fn after_failure(previous: u32) -> (u32, bool) {
    let n = previous.saturating_add(1);
    (n, n >= FAILURES_TO_KEEP_CPU)
}

/// Whether the CPU run may stop: after `done` of `total` steps its projected time is already
/// [`CLEARLY_SLOWER`] than the graphics unit's whole run.
pub fn cpu_clearly_slower(cpu_ms_so_far: f64, done: usize, total: usize, gpu_ms: f64) -> bool {
    done > 0 && cpu_ms_so_far * total as f64 / done as f64 > CLEARLY_SLOWER * gpu_ms
}

/// Key of a stored test result: model kind and file (name and size), every graphics unit with
/// its driver, and the build (`version`, a new llama.cpp/ONNX Runtime can change the outcome).
pub fn probe_key(kind: &str, model_file: &str, model_bytes: u64, gpus: &[Gpu], version: &str) -> String {
    let name = model_file.rsplit(['/', '\\']).next().unwrap_or(model_file);
    let devices: Vec<String> = gpus.iter().map(|g| format!("{}@{}", g.name, g.driver)).collect();
    format!("{kind}|{name}|{model_bytes}|{}|{version}", devices.join("+"))
}

/// Version of the graphics driver for the device llama.cpp names `description` (Windows: the
/// display adapter's `DriverVersion` in the registry); empty where unknown.
pub fn driver_version(description: &str) -> String {
    #[cfg(all(windows, feature = "gguf-vulkan"))]
    {
        windows_driver::version(description).unwrap_or_default()
    }
    #[cfg(not(all(windows, feature = "gguf-vulkan")))]
    {
        let _ = description;
        String::new()
    }
}

#[cfg(all(windows, feature = "gguf-vulkan"))]
mod windows_driver {
    use windows_sys::Win32::System::Registry::{RegGetValueW, HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ};

    const DISPLAY_CLASS: &str = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(Some(0)).collect()
    }

    fn value(subkey: &str, name: &str) -> Option<String> {
        let mut buf = [0u16; 512];
        let mut len = (buf.len() * 2) as u32;
        // SAFETY: wide strings are NUL-terminated, `len` is the buffer's size in bytes.
        let rc = unsafe {
            RegGetValueW(HKEY_LOCAL_MACHINE, wide(subkey).as_ptr(), wide(name).as_ptr(), RRF_RT_REG_SZ, std::ptr::null_mut(), buf.as_mut_ptr().cast(), &mut len)
        };
        (rc == 0).then(|| String::from_utf16_lossy(&buf[..(len as usize / 2).saturating_sub(1)]))
    }

    /// The adapter whose `DriverDesc` is `description` (numbered subkeys 0000, 0001, …).
    pub fn version(description: &str) -> Option<String> {
        (0..32).find_map(|i| {
            let key = format!(r"{DISPLAY_CLASS}\{i:04}");
            (value(&key, "DriverDesc")?.trim() == description.trim()).then(|| value(&key, "DriverVersion")).flatten()
        })
    }
}
