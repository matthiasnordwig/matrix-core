//! Where the image encoder runs, for one loaded `OrtImageEmbedder` (`vision.rs`): the CPU with the
//! original file, or one DirectML adapter with the file prepared for it (`vision_directml.rs`).
//!
//! - **Measured, not assumed** ([`Start::Measure`]): the first image runs on the CPU and on every
//!   candidate adapter (each twice, the second run timed: DirectML fuses its graph on the first);
//!   `compute::pick_graphics` keeps the fastest adapter whose output agrees with the CPU's
//!   (cosine ≥ `compute::MIN_COSINE`) and is clearly faster, else the CPU. That image's vector
//!   comes from the CPU. Each graphics run has a time limit from the CPU's time for that image
//!   (`compute::graphics_limits`, stopped through ONNX Runtime's terminate, [`run_within`]), so a
//!   slow unit costs at most a few CPU-image times. The measurement runs where images are
//!   embedded — only the page-image job (services `page_image_embedding.rs`, a blocking task) —
//!   and holds only this encoder's own lock; no question waits on it. A run stopped at its limit
//!   is a result (too slow), not a failure. `clean` in [`VisionEvent::Chosen`]: no adapter failed
//!   to load or run; only a clean choice is kept by the caller (services `compute_choice.rs`), an
//!   unclean one is measured again at the next load.
//! - **A failure holds only until the next load:** a graphics run that fails gives that image to
//!   the CPU; `compute::FAILURES_TO_KEEP_CPU` in a row (a success in between starts the count
//!   again) leave this load on the CPU. A graphics session that does not load leaves this load on
//!   the CPU. Nothing of it is kept; every choice and failure goes to the caller as a
//!   [`VisionEvent`] (log).

use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use ndarray::Array2;
use ort::session::{RunOptions, Session};

use super::onnx_ep::{session_on, session_on_adapter};
use super::vision_directml::Plan;
use crate::compute::{after_failure, graphics_limits, pick_graphics, GraphicsTry, Unit};
use crate::Result;

/// How a load starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Start {
    Cpu,
    /// Measure the plan's adapters on the first image.
    Measure,
    /// The kept adapter.
    Graphics { adapter: u32 },
}

/// What the caller logs and keeps. `adapter`: the DXGI index (`None`: the platform's default
/// graphics unit, only for the measuring tools' `with_text_on`).
#[derive(Debug, Clone, PartialEq)]
pub enum VisionEvent {
    /// The measurement's choice (`None` = the CPU) and why; `clean`: no try failed to load or run
    /// (only then is it worth keeping; a try stopped at its time limit was simply too slow).
    Chosen { adapter: Option<u32>, reason: String, clean: bool },
    /// A graphics load or run failed; the image went to the CPU.
    GraphicsFailed { adapter: Option<u32>, error: String, failures: u32, cpu_from_now: bool },
    /// A graphics run worked after failures; the count starts again.
    GraphicsRecovered { adapter: Option<u32> },
}

pub type Events = Arc<dyn Fn(VisionEvent) + Send + Sync>;

/// One way's run of the encoder on the current image (with run options when it has a time limit).
pub(crate) type Encode<'a> = &'a dyn Fn(&mut Session, Option<&RunOptions>) -> Result<Array2<f32>>;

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

pub(crate) struct Ways {
    plan: Plan,
    cpu: Option<Session>,
    graphics: Option<(Option<u32>, Session)>,
    measure: bool,
    failures: u32,
    events: Option<Events>,
}

fn cosine(a: &Array2<f32>, b: &Array2<f32>) -> f32 {
    if a.dim() != b.dim() {
        return 0.0;
    }
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b.iter()) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    (ab / (aa.sqrt() * bb.sqrt()).max(f64::MIN_POSITIVE)) as f32
}

impl Ways {
    /// The ways of `plan`, started as `start`.
    pub(crate) fn new(plan: Plan, start: Start, events: Option<Events>) -> Result<Self> {
        let mut ways = Self { plan, cpu: None, graphics: None, measure: false, failures: 0, events };
        match start {
            Start::Cpu => ways.cpu = Some(session_on(Unit::Cpu)?.commit_from_file(&ways.plan.cpu_path)?),
            Start::Measure => ways.measure = ways.plan.graphics_path.is_some() && !ways.plan.adapters.is_empty(),
            Start::Graphics { adapter } => {
                match ways.load_graphics(adapter) {
                    Ok(s) => ways.graphics = Some((Some(adapter), s)),
                    Err(e) => ways.failed(Some(adapter), format!("load: {e}")),
                }
            }
        }
        Ok(ways)
    }

    /// One session on `unit` (`session_on`; the measuring tools), the CPU behind it with the same file.
    pub(crate) fn fixed(path: &str, unit: Unit) -> Result<Self> {
        let plan = Plan { cpu_path: path.to_string(), graphics_path: None, adapters: Vec::new(), hint: None };
        let session = session_on(unit)?.commit_from_file(path)?;
        let mut ways = Self { plan, cpu: None, graphics: None, measure: false, failures: 0, events: None };
        match unit {
            Unit::Cpu => ways.cpu = Some(session),
            Unit::Gpu => ways.graphics = Some((None, session)),
        }
        Ok(ways)
    }

    pub(crate) fn unit(&self) -> Unit {
        if self.graphics.is_some() { Unit::Gpu } else { Unit::Cpu }
    }

    fn emit(&self, e: VisionEvent) {
        if let Some(events) = &self.events {
            events(e);
        }
    }

    fn load_graphics(&self, adapter: u32) -> Result<Session> {
        let path = self.plan.graphics_path.as_deref().unwrap_or(&self.plan.cpu_path);
        Ok(session_on_adapter(adapter)?.commit_from_file(path)?)
    }

    fn failed(&mut self, adapter: Option<u32>, error: String) {
        let (failures, cpu_from_now) = after_failure(self.failures);
        self.failures = failures;
        if cpu_from_now {
            self.graphics = None;
        }
        self.emit(VisionEvent::GraphicsFailed { adapter, error, failures, cpu_from_now });
    }

    fn cpu(&mut self) -> Result<&mut Session> {
        if self.cpu.is_none() {
            self.cpu = Some(session_on(Unit::Cpu)?.commit_from_file(&self.plan.cpu_path)?);
        }
        Ok(self.cpu.as_mut().expect("just loaded"))
    }

    /// The encoder's output for the current image (`run` runs it on one session).
    pub(crate) fn encode(&mut self, run: Encode) -> Result<Array2<f32>> {
        if self.measure {
            self.measure = false;
            return self.measure_now(run);
        }
        if let Some((adapter, session)) = self.graphics.as_mut() {
            let adapter = *adapter;
            match run(session, None) {
                Ok(f) => {
                    if self.failures > 0 {
                        self.failures = 0;
                        self.emit(VisionEvent::GraphicsRecovered { adapter });
                    }
                    return Ok(f);
                }
                Err(e) => self.failed(adapter, e.to_string()),
            }
        }
        run(self.cpu()?, None)
    }

    fn measure_now(&mut self, run: Encode) -> Result<Array2<f32>> {
        let cpu = self.cpu()?;
        run(cpu, None)?;
        let t = Instant::now();
        let reference = run(cpu, None)?;
        let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;
        let (first_ms, timed_ms) = graphics_limits(cpu_ms);
        let limit = |ms: f64| Duration::from_secs_f64(ms / 1000.0);
        let mut tries = Vec::new();
        let mut notes = Vec::new();
        let mut clean = true;
        let mut sessions: Vec<(u32, Session)> = Vec::new();
        for a in self.plan.adapters.clone() {
            let what = format!("adapter {} ({})", a.index, a.name);
            let mut session = match self.load_graphics(a.index) {
                Ok(s) => s,
                Err(e) => {
                    tries.push(GraphicsTry { adapter: a.index, ms: None, cosine: None });
                    notes.push(format!("{what}: load failed: {e}"));
                    clean = false;
                    continue;
                }
            };
            match run_within(limit(first_ms), |o| run(&mut session, Some(o))) {
                Ok(Some(_)) => {}
                Ok(None) => {
                    // Too slow is a result, not a failure: kept like any other.
                    tries.push(GraphicsTry { adapter: a.index, ms: Some(first_ms), cosine: None });
                    notes.push(format!("{what}: first run over {first_ms:.0} ms, stopped"));
                    continue;
                }
                Err(e) => {
                    tries.push(GraphicsTry { adapter: a.index, ms: None, cosine: None });
                    notes.push(format!("{what}: run failed: {e}"));
                    clean = false;
                    continue;
                }
            }
            let t = Instant::now();
            match run_within(limit(timed_ms), |o| run(&mut session, Some(o))) {
                Ok(Some(f)) => {
                    let ms = t.elapsed().as_secs_f64() * 1000.0;
                    tries.push(GraphicsTry { adapter: a.index, ms: Some(ms), cosine: Some(cosine(&f, &reference)) });
                    sessions.push((a.index, session));
                }
                Ok(None) => tries.push(GraphicsTry { adapter: a.index, ms: Some(timed_ms), cosine: None }),
                Err(e) => {
                    tries.push(GraphicsTry { adapter: a.index, ms: None, cosine: None });
                    notes.push(format!("{what}: run failed: {e}"));
                    clean = false;
                }
            }
        }
        let (chosen, reason) = pick_graphics(cpu_ms, &tries);
        let mut reason = format!("CPU {cpu_ms:.0} ms; {reason}");
        for n in notes {
            reason.push_str("; ");
            reason.push_str(&n);
        }
        if let Some(session) = chosen.and_then(|c| sessions.into_iter().find(|(i, _)| *i == c)) {
            self.graphics = Some((Some(session.0), session.1));
            self.cpu = None;
        }
        self.emit(VisionEvent::Chosen { adapter: self.graphics.as_ref().and_then(|g| g.0), reason, clean });
        Ok(reference)
    }
}
