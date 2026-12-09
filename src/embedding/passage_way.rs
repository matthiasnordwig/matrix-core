//! Where the search model computes the vectors of stored passages: the CPU, or — from a measured
//! input length on — one DirectML adapter. Questions never come here: they stay on the CPU
//! session ([`OrtEmbedder`] as loaded, `handbuch/core.md` "Rechenweg": DirectML fuses its graph
//! only for the first input shape, so a short question costs ~200 ms there against ~20 ms).
//!
//! - **Measured, not assumed** ([`Start::Measure`], only with DirectML adapters: Windows): the first
//!   passage of a load measures CPU and every adapter (each piece of hardware once,
//!   `compute::dxgi::candidates`) at the lengths of `compute::ladder` (from the device's longest
//!   input halved down), longest first, on inputs made from that passage's own tokens ([`walk`]). One
//!   adapter after the other, with one session for all its lengths, dropped before the next loads;
//!   the winner then gets a fresh session (DirectML frees a card's memory only with its session; L4
//!   in a VM: three listed adapters of one card, each with a session, ran out of graphics memory and
//!   kept ~10 GB from the chat model). Services drop the passages' way at the end of an embedding run
//!   (`localembed::release_passage_ways`), so the card is free between runs. The CPU starts with the
//!   first adapter that loads. Each side runs once, untimed, at one token less than the shortest
//!   length: DirectML fuses its graph for that one shape only, so the timed runs get what every
//!   further passage of another length gets; that first graphics run may take
//!   `compute::CLEARLY_SLOWER` CPU times of the longest input. The CPU's run at the longest input is
//!   most of the cost (EmbeddingGemma 2 at 8 192 tokens: about a minute on an M4 Pro under load),
//!   once per device, driver, model and program version.
//! - **Graphics unit first, the vectors the CPU's**: an adapter is measured down until the first
//!   length it measurably loses at (too slow, stopped at its time limit, other vectors); a failed run
//!   (e.g. out of graphics memory) is no result, the walk goes on. `compute::pick_by_length` keeps
//!   the adapter and the length from which it takes passages: the CPU's vectors (cosine ≥
//!   `compute::SAME_VECTORS`, the bound paired devices must meet too) at a timed length at least,
//!   other vectors nowhere; failed lengths do not stop the card, but it starts no lower than its
//!   shortest length with the CPU's vectors. A length class it failed in (`compute::passage_class`:
//!   up to that measured length) goes to the CPU right away, while measuring or running, instead of
//!   failing on the card first for every passage. Each graphics run has a time limit from the CPU's
//!   time for the same input (`compute::graphics_limits`, `graphics_way::run_within`). A CPU failure
//!   leaves its length uncompared (none answering: this load on the CPU). A measurement with
//!   a failure is not `clean`: services `compute_choice.rs` holds it for the running program and
//!   keeps it only after `FAILURES_TO_KEEP_CPU` such starts in a row. The CPU side runs in a session
//!   of its own (loaded for the measurement, dropped after it with the memory of the longest input):
//!   questions keep the shared session; passages wait on this embedder's lock.
//! - **A failure holds only until the next load**, as for the image encoder (`vision_way.rs`): a
//!   failed graphics run gives that passage to the CPU, `compute::FAILURES_TO_KEEP_CPU` in a row
//!   leave this load on the CPU; a graphics session that does not load leaves it on the CPU. Every
//!   choice and failure goes to the caller as a [`WayEvent`] (log).

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::graphics_way::{run_within, Events, Start, WayEvent};
use super::onnx::OrtEmbedder;
use crate::compute::dxgi::DxgiAdapter;
use crate::compute::{after_failure, graphics_limits, ladder, passage_class, passage_on_card, pick_by_length, wins, GraphicsTry, LengthTry, SAME_VECTORS};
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
    /// Length classes a run on the card failed in (`compute::passage_on_card`): the CPU's.
    cpu_classes: Vec<usize>,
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

/// What a measurement found: the adapter with its start length and a session loaded for it after
/// measuring (`None`: the CPU),
/// the reason (log), and `clean`: nothing failed to load or run (a failed run is no result,
/// `compute::pick_by_length`; whether such a measurement is kept is the caller's,
/// `WayEvent::Chosen`).
pub(crate) struct Walked<G> {
    pub chosen: Option<(u32, usize, G)>,
    pub reason: String,
    pub clean: bool,
    /// The lengths from the start length on at which the chosen adapter failed: their classes
    /// stay on the CPU (`compute::passage_on_card`).
    pub cpu_classes: Vec<usize>,
}

/// One run's time (ms) and vector.
type Ran = (f64, Vec<f32>);

/// The CPU's run per length, at most once (`None`: it failed, noted).
struct CpuRuns<'a> {
    run: &'a mut dyn FnMut(usize) -> Result<Ran>,
    done: Vec<(usize, Option<Ran>)>,
    failed: bool,
}

impl CpuRuns<'_> {
    fn at(&mut self, n: usize, notes: &mut Vec<String>) -> Option<Ran> {
        if let Some((_, r)) = self.done.iter().find(|(m, _)| *m == n) {
            return r.clone();
        }
        let r = (self.run)(n).map_err(|e| notes.push(format!("CPU failed at {n} tokens: {e}"))).ok();
        self.failed |= r.is_none();
        self.done.push((n, r.clone()));
        r
    }
}

/// The measurement over `lengths` (longest first) for `adapters` (index, name; each piece of
/// hardware once, `compute::dxgi::candidates`), one adapter after the other with one session for
/// all its lengths, dropped before the next adapter loads; after measuring the winner gets a session
/// anew (none: the CPU for this load), so one session lives on, without the measuring's memory.
/// `cpu(n)`: the
/// CPU's time (ms) and vector for an input of `n` tokens; `load(a)`: a session on adapter `a`;
/// `graphics(g, n, limit_ms)`: its time and vector, `None` = stopped at the limit. Module doc.
pub(crate) fn walk<G>(
    lengths: &[usize],
    adapters: &[(u32, String)],
    cpu: &mut dyn FnMut(usize) -> Result<Ran>,
    load: &mut dyn FnMut(u32) -> Result<G>,
    graphics: &mut dyn FnMut(&G, usize, f64) -> Result<Option<Ran>>,
) -> Result<Walked<G>> {
    let Some(&bottom) = lengths.last() else {
        return Err(CoreError::Embedding("no length to measure".into()));
    };
    let warm = bottom.saturating_sub(1).max(1);
    let mut notes = Vec::new();
    let mut cpu = CpuRuns { run: cpu, done: Vec::new(), failed: false };
    let mut failed = false;
    // Set with the first adapter that loads: the CPU does not run before there is one to compare.
    let mut first: Option<(usize, f64)> = None;
    let mut tries = Vec::new();
    for (a, name) in adapters {
        let g = match load(*a) {
            Ok(g) => g,
            Err(e) => {
                notes.push(format!("adapter {a} ({name}): load failed: {e}"));
                failed = true;
                continue;
            }
        };
        let (first_i, first_ms) = match first {
            Some(f) => f,
            None => {
                cpu.at(warm, &mut notes);
                // A CPU failure leaves that length uncompared; only none answering ends it.
                let Some(f) = lengths.iter().enumerate().find_map(|(i, &n)| cpu.at(n, &mut notes).map(|(ms, _)| (i, ms))) else {
                    return Err(CoreError::Embedding(notes.join("; ")));
                };
                *first.insert(f)
            }
        };
        let (first_limit, _) = graphics_limits(first_ms);
        match graphics(&g, warm, first_limit) {
            Ok(Some((ms, v))) => {
                let cosine = cpu.at(warm, &mut notes).map(|(_, r)| same_length_cosine(&v, &r));
                tries.push(LengthTry { tokens: warm, cpu_ms: 0.0, timed: false, graphics: GraphicsTry { adapter: *a, ms: Some(ms), cosine } });
            }
            Ok(None) => {
                notes.push(format!("adapter {a} ({name}): first run over {first_limit:.0} ms, stopped"));
                continue;
            }
            // A failed run is no result: the card is measured on (graphics unit first).
            Err(e) => {
                notes.push(format!("adapter {a} ({name}): run failed: {e}"));
                failed = true;
            }
        }
        for &n in &lengths[first_i..] {
            let Some((cpu_ms, reference)) = cpu.at(n, &mut notes) else { continue };
            let (_, limit) = graphics_limits(cpu_ms);
            let t = match graphics(&g, n, limit) {
                Ok(Some((ms, v))) => GraphicsTry { adapter: *a, ms: Some(ms), cosine: Some(same_length_cosine(&v, &reference)) },
                Ok(None) => GraphicsTry { adapter: *a, ms: Some(limit), cosine: None },
                Err(e) => {
                    notes.push(format!("adapter {a}: run failed at {n} tokens: {e}"));
                    failed = true;
                    GraphicsTry { adapter: *a, ms: None, cosine: None }
                }
            };
            tries.push(LengthTry { tokens: n, cpu_ms, timed: true, graphics: t });
            if t.ms.is_some() && !wins(cpu_ms, &t, SAME_VECTORS).0 {
                break;
            }
        }
        drop(g);
    }
    let (choice, reason) = pick_by_length(&tries);
    let mut reason = match first {
        Some((i, ms)) => format!("CPU {ms:.0} ms at {} tokens; {reason}", lengths[i]),
        None => reason,
    };
    // Every measuring session is gone: the winner's anew, without the memory of the lengths
    // measured (DirectML frees a card's memory only with its session).
    let chosen = choice.and_then(|(a, from)| match load(a) {
        Ok(g) => Some((a, from, g)),
        Err(e) => {
            notes.push(format!("adapter {a}: load after measuring failed, the CPU for this load: {e}"));
            failed = true;
            None
        }
    });
    let cpu_classes = chosen.as_ref().map_or_else(Vec::new, |(a, from, _)| {
        tries.iter().filter(|t| t.timed && t.graphics.adapter == *a && t.graphics.ms.is_none() && t.tokens >= *from).map(|t| t.tokens).collect()
    });
    let clean = !failed && !cpu.failed;
    for n in notes {
        reason.push_str("; ");
        reason.push_str(&n);
    }
    Ok(Walked { chosen, reason, clean, cpu_classes })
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
        let state = State { measure: false, graphics: None, failures: 0, cpu_classes: Vec::new() };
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
            let lengths = ladder(self.cpu.token_limit());
            let on_card = |g: &&Graphics| passage_on_card(&lengths, ids.len(), g.from_tokens, &state.cpu_classes);
            state.graphics.as_ref().filter(on_card).map(|g| (g.adapter, g.embedder.clone()))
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
                Err(e) => {
                    let mut state = self.lock();
                    // That length class goes to the CPU for this load: it would fail again first.
                    state.cpu_classes.push(passage_class(&ladder(self.cpu.token_limit()), ids.len()));
                    self.failed(&mut state, adapter, e.to_string());
                }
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
                state.cpu_classes = w.cpu_classes;
                WayEvent::Chosen { adapter, from_tokens, reason: w.reason, clean: w.clean }
            }
            Err(e) => WayEvent::Chosen { adapter: None, from_tokens: 0, reason: format!("measuring failed on the CPU: {e}"), clean: false },
        };
        self.emit(event);
    }
}
