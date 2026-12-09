//! What the measured ONNX ways on DirectML share — the image encoder (`vision_way.rs`) and the
//! search model's passages (`passage_way.rs`): how a load starts ([`Start`]), what goes back to the
//! caller to log and keep ([`WayEvent`], services `compute_choice.rs`), and a run stopped at its
//! time limit ([`run_within`]). The choice itself is pure in `compute` (`pick_graphics`,
//! `pick_by_length`); failures count with `compute::after_failure`.

use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use ort::session::RunOptions;

use crate::compute::card_room::CardNeed;
use crate::Result;

/// How a load starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Start {
    Cpu,
    /// Measure the adapters on the first input.
    Measure,
    /// The kept adapter, for inputs of at least `from_tokens` tokens (the image encoder: 0, every image).
    Graphics { adapter: u32, from_tokens: usize },
}

/// What the caller logs and keeps. `adapter`: the DXGI index (`None`: the platform's default
/// graphics unit, only for the measuring tools' fixed sessions).
#[derive(Debug, Clone, PartialEq)]
pub enum WayEvent {
    /// The measurement's choice (`adapter` `None` = the CPU; `from_tokens` as in [`Start::Graphics`])
    /// and why; `clean`: no try failed to load or run (only then is it worth keeping; a try stopped
    /// at its time limit was simply too slow); `card_need`: the chosen adapter's measured memory
    /// (the passages, `compute::card_room`; the image encoder: `None`); `cramped`: cut short by the
    /// card's room, so it says what fitted now, not what the adapter can (held for this program run,
    /// measured again once there is room); `outgrew`: a run grew past its bound, so longer lengths
    /// stay unmeasured (held for this program run, not measured again in it, not kept).
    Chosen { adapter: Option<u32>, from_tokens: usize, reason: String, clean: bool, card_need: Option<CardNeed>, cramped: bool, outgrew: bool },
    /// A graphics load or run failed; the input went to the CPU.
    GraphicsFailed { adapter: Option<u32>, error: String, failures: u32, cpu_from_now: bool },
    /// A graphics run worked after failures; the count starts again.
    GraphicsRecovered { adapter: Option<u32> },
}

pub type Events = Arc<dyn Fn(WayEvent) + Send + Sync>;

/// `run` with run options that a watcher stops after `limit`; `Ok(None)` = stopped.
pub(crate) fn run_within<T>(limit: Duration, run: impl FnOnce(&RunOptions) -> Result<T>) -> Result<Option<T>> {
    let options = Arc::new(RunOptions::new()?);
    let (done, wait) = mpsc::channel::<()>();
    let watcher = {
        let options = options.clone();
        std::thread::spawn(move || {
            if wait.recv_timeout(limit) == Err(mpsc::RecvTimeoutError::Timeout) {
                let _ = options.terminate();
            }
        })
    };
    let started = Instant::now();
    let result = run(&options);
    drop(done);
    let _ = watcher.join();
    match result {
        Ok(v) => Ok(Some(v)),
        Err(_) if started.elapsed() >= limit => Ok(None),
        Err(e) => Err(e),
    }
}
