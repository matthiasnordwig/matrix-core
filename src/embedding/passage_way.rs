//! Where the search model computes the vectors of stored passages: the CPU, or — from a measured
//! input length on — one DirectML adapter. Questions never come here: they stay on the CPU
//! session ([`OrtEmbedder`] as loaded, `handbuch/core.md` "Rechenweg": DirectML fuses its graph
//! only for the first input shape, so a short question costs ~200 ms there against ~20 ms).
//!
//! - **Measured, not assumed** ([`Start::Measure`], only with DirectML adapters: Windows): the
//!   first passage of a load measures CPU and every adapter at the lengths of `compute::ladder`
//!   (from the device's longest input halved down), longest first, on inputs made from that
//!   passage's own tokens ([`walk`]). The adapters load first; if none does, nothing else runs.
//!   Each side then runs once, untimed, at one token less than the shortest length: DirectML
//!   fuses its graph for that one shape only, so the timed runs get what every further passage
//!   of another length gets; that first graphics run may take `compute::CLEARLY_SLOWER` CPU times
//!   of the longest input. The CPU's run at the longest input is most of the cost (EmbeddingGemma
//!   2 at 8 192 tokens: about a minute on an M4 Pro under load), once per device, driver, model
//!   and program version. An adapter is measured down until the first length it does not win at;
//!   when none is left, the CPU stops too. `compute::pick_by_length` keeps the adapter and the
//!   length from which it takes passages (cosine to the CPU ≥ `compute::SAME_VECTORS`, the bound
//!   paired devices must meet too); shorter passages stay on the CPU. Each graphics run has a time
//!   limit from the CPU's time for the same input (`compute::graphics_limits`,
//!   `graphics_way::run_within`). An adapter that fails to load or run counts as not winning in
//!   this measurement, which then is not `clean`: services `compute_choice.rs` keeps it only for the
//!   running program and counts the failed start (the CPU stays after `FAILURES_TO_KEEP_CPU`), so a
//!   card short of memory for a moment is not shut out for good, nor measured at every load. A CPU
//!   error while measuring leaves this load on the CPU, unkept. The CPU side runs in a session of its own (loaded for the measurement, dropped
//!   after it with the memory of the longest input): questions keep the shared session; passages
//!   wait on this embedder's lock.
//! - **A failure holds only until the next load**, as for the image encoder (`vision_way.rs`): a
//!   failed graphics run gives that passage to the CPU, `compute::FAILURES_TO_KEEP_CPU` in a row
//!   leave this load on the CPU; a graphics session that does not load leaves it on the CPU.
//!   Every choice and failure goes to the caller as a [`WayEvent`] (log).

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::graphics_way::{run_within, Events, Start, WayEvent};
use super::onnx::OrtEmbedder;
use crate::compute::dxgi::DxgiAdapter;
use crate::compute::{after_failure, graphics_limits, ladder, pick_by_length, wins, GraphicsTry, LengthTry, SAME_VECTORS};
use crate::db::embeddings::cosine;
use crate::db::models::EmbeddingModel;
use crate::{CoreError, Result};

struct Graphics {
    adapter: u32,
    from_tokens: usize,
    embedder: Arc<OrtEmbedder>,
}

struct State {
    measure: bool,
    graphics: Option<Graphics>,
    failures: u32,
}

/// The search model for passages: the shared CPU session plus, where measured faster, a session
/// on one DirectML adapter for passages from a length on.
pub struct PassageEmbedder {
    cpu: Arc<OrtEmbedder>,
    model: EmbeddingModel,
    adapters: Vec<DxgiAdapter>,
    state: Mutex<State>,
    events: Option<Events>,
}

/// What a measurement found: the adapter with its start length and loaded session (`None`: the
/// CPU), the reason (log), and `clean`: no adapter failed to load or run (an adapter that failed
/// counts as not winning here; whether such a result is kept is the caller's, `WayEvent::Chosen`).
pub(crate) struct Walked<G> {
    pub chosen: Option<(u32, usize, G)>,
    pub reason: String,
    pub clean: bool,
}

/// The measurement over `lengths` (longest first) for `adapters` (index, name). `cpu(n)`: the
/// CPU's time (ms) and vector for an input of `n` tokens; `load(a)`: adapter `a`'s session;
/// `graphics(g, n, limit_ms)`: its time and vector, `None` = stopped at the limit. Module doc.
pub(crate) fn walk<G>(
    lengths: &[usize],
    adapters: &[(u32, String)],
    cpu: &mut dyn FnMut(usize) -> Result<(f64, Vec<f32>)>,
    load: &mut dyn FnMut(u32) -> Result<G>,
    graphics: &mut dyn FnMut(&G, usize, f64) -> Result<Option<(f64, Vec<f32>)>>,
) -> Result<Walked<G>> {
    let (Some(&top), Some(&bottom)) = (lengths.first(), lengths.last()) else {
        return Err(CoreError::Embedding("no length to measure".into()));
    };
    let mut notes = Vec::new();
    let mut loaded: Vec<(u32, String, G)> = Vec::new();
    for (a, name) in adapters {
        match load(*a) {
            Ok(g) => loaded.push((*a, name.clone(), g)),
            Err(e) => notes.push(format!("adapter {a} ({name}): load failed: {e}")),
        }
    }
    let mut clean = notes.is_empty();
    if loaded.is_empty() {
        // Nothing to compare with: the CPU does not run.
        let none = if notes.is_empty() { "no graphics adapter to try".to_string() } else { notes.join("; ") };
        return Ok(Walked { chosen: None, reason: none, clean });
    }
    let warm = bottom.saturating_sub(1).max(1);
    cpu(warm)?;
    let (cpu_top, reference_top) = cpu(top)?;
    let (first_limit, _) = graphics_limits(cpu_top);
    let mut walking: Vec<(u32, G)> = Vec::new();
    for (a, name, g) in loaded {
        match graphics(&g, warm, first_limit) {
            Ok(Some(_)) => walking.push((a, g)),
            Ok(None) => notes.push(format!("adapter {a} ({name}): first run over {first_limit:.0} ms, stopped")),
            Err(e) => {
                notes.push(format!("adapter {a} ({name}): run failed: {e}"));
                clean = false;
            }
        }
    }
    let mut stopped: Vec<(u32, G)> = Vec::new();
    let mut tries = Vec::new();
    for (i, &n) in lengths.iter().enumerate() {
        if walking.is_empty() {
            break;
        }
        let (cpu_ms, reference) = if i == 0 { (cpu_top, reference_top.clone()) } else { cpu(n)? };
        let (_, limit) = graphics_limits(cpu_ms);
        for (a, g) in std::mem::take(&mut walking) {
            let t = match graphics(&g, n, limit) {
                Ok(Some((ms, v))) => GraphicsTry { adapter: a, ms: Some(ms), cosine: Some(same_length_cosine(&v, &reference)) },
                Ok(None) => GraphicsTry { adapter: a, ms: Some(limit), cosine: None },
                Err(e) => {
                    notes.push(format!("adapter {a}: run failed at {n} tokens: {e}"));
                    clean = false;
                    GraphicsTry { adapter: a, ms: None, cosine: None }
                }
            };
            tries.push(LengthTry { tokens: n, cpu_ms, graphics: t });
            if wins(cpu_ms, &t, SAME_VECTORS).0 {
                walking.push((a, g));
            } else {
                stopped.push((a, g));
            }
        }
    }
    let (choice, reason) = pick_by_length(&tries);
    let mut reason = format!("CPU {cpu_top:.0} ms at {top} tokens; {reason}");
    for n in notes {
        reason.push_str("; ");
        reason.push_str(&n);
    }
    let chosen = choice.and_then(|(a, from)| walking.into_iter().chain(stopped).find(|(i, _)| *i == a).map(|(_, g)| (a, from, g)));
    Ok(Walked { chosen, reason, clean })
}

fn same_length_cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() == b.len() { cosine(a, b) } else { 0.0 }
}

/// An input of `n` tokens made from `ids` (repeated or cut), every token attended.
fn input_of(ids: &[i64], n: usize) -> (Vec<i64>, Vec<i64>) {
    let source: &[i64] = if ids.is_empty() { &[0] } else { ids };
    (source.iter().copied().cycle().take(n).collect(), vec![1; n])
}

fn timed<T>(run: impl FnOnce() -> Result<T>) -> Result<(f64, T)> {
    let t = Instant::now();
    let v = run()?;
    Ok((t.elapsed().as_secs_f64() * 1000.0, v))
}

impl PassageEmbedder {
    /// `cpu`: the model's loaded CPU session (shared with questions); `adapters`: the DirectML
    /// adapters to measure or use (`compute::dxgi::candidates`; empty: always the CPU).
    pub fn new(cpu: Arc<OrtEmbedder>, model: &EmbeddingModel, adapters: Vec<DxgiAdapter>, start: Start, events: Option<Events>) -> Self {
        let state = State { measure: false, graphics: None, failures: 0 };
        let me = Self { cpu, model: model.clone(), adapters, state: Mutex::new(state), events };
        let mut state = me.lock();
        match start {
            Start::Cpu => {}
            Start::Measure => state.measure = !me.adapters.is_empty(),
            Start::Graphics { adapter, from_tokens } => match OrtEmbedder::load_on_adapter(&me.model, adapter) {
                Ok(e) => state.graphics = Some(Graphics { adapter, from_tokens, embedder: Arc::new(e) }),
                // Only this load is on the CPU now (no session to try again): said as such.
                Err(e) => me.emit(WayEvent::GraphicsFailed { adapter: Some(adapter), error: format!("load: {e}"), failures: 1, cpu_from_now: true }),
            },
        }
        drop(state);
        me
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn emit(&self, e: WayEvent) {
        if let Some(events) = &self.events {
            events(e);
        }
    }

    fn failed(&self, state: &mut State, adapter: u32, error: String) {
        let (failures, cpu_from_now) = after_failure(state.failures);
        state.failures = failures;
        if cpu_from_now {
            state.graphics = None;
        }
        self.emit(WayEvent::GraphicsFailed { adapter: Some(adapter), error, failures, cpu_from_now });
    }

    /// The adapter and start length passages go to now (`None`: the CPU).
    pub fn graphics(&self) -> Option<(u32, usize)> {
        self.lock().graphics.as_ref().map(|g| (g.adapter, g.from_tokens))
    }

    /// The vector of passage `text` (as given, task prefix included).
    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let (ids, mask) = self.cpu.tokens(text)?;
        let route = {
            let mut state = self.lock();
            if state.measure {
                state.measure = false;
                self.measure(&mut state, &ids);
            }
            state.graphics.as_ref().filter(|g| ids.len() >= g.from_tokens).map(|g| (g.adapter, g.embedder.clone()))
        };
        if let Some((adapter, graphics)) = route {
            match graphics.embed_tokens(ids.clone(), mask.clone(), None, None) {
                Ok(v) => {
                    let mut state = self.lock();
                    if state.failures > 0 {
                        state.failures = 0;
                        self.emit(WayEvent::GraphicsRecovered { adapter: Some(adapter) });
                    }
                    return Ok(v);
                }
                Err(e) => self.failed(&mut self.lock(), adapter, e.to_string()),
            }
        }
        self.cpu.embed_tokens(ids, mask, None, None)
    }

    fn measure(&self, state: &mut State, ids: &[i64]) {
        let lengths = ladder(self.cpu.token_limit());
        let adapters: Vec<(u32, String)> = self.adapters.iter().map(|a| (a.index, a.name.clone())).collect();
        // A CPU session of its own, loaded only once an adapter has loaded: questions keep the
        // shared one meanwhile, and the memory of the longest input goes with it afterwards.
        let mut own: Option<OrtEmbedder> = None;
        let walked = walk(
            &lengths,
            &adapters,
            &mut |n| {
                if own.is_none() {
                    own = Some(OrtEmbedder::load(&self.model)?);
                }
                let cpu = own.as_ref().expect("just loaded");
                let (ids, mask) = input_of(ids, n);
                timed(|| cpu.embed_tokens(ids, mask, None, None))
            },
            &mut |a| Ok(Arc::new(OrtEmbedder::load_on_adapter(&self.model, a)?)),
            &mut |g: &Arc<OrtEmbedder>, n, limit_ms| {
                let (ids, mask) = input_of(ids, n);
                let (ms, v) = timed(|| run_within(Duration::from_secs_f64(limit_ms / 1000.0), |o| g.embed_tokens(ids, mask, None, Some(o))))?;
                Ok(v.map(|v| (ms, v)))
            },
        );
        let event = match walked {
            Ok(w) => {
                let from_tokens = w.chosen.as_ref().map_or(0, |c| c.1);
                let adapter = w.chosen.as_ref().map(|c| c.0);
                state.graphics = w.chosen.map(|(adapter, from_tokens, embedder)| Graphics { adapter, from_tokens, embedder });
                WayEvent::Chosen { adapter, from_tokens, reason: w.reason, clean: w.clean }
            }
            Err(e) => WayEvent::Chosen { adapter: None, from_tokens: 0, reason: format!("measuring failed on the CPU: {e}"), clean: false },
        };
        self.emit(event);
    }
}
