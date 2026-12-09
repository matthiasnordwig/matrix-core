//! Where the search model computes the vectors of stored passages: the CPU, or — from a measured
//! input length on — one DirectML adapter. Questions never come here: they stay on the CPU
//! session ([`OrtEmbedder`] as loaded, `handbuch/core.md` "Rechenweg": DirectML fuses its graph
//! only for the first input shape, so a short question costs ~200 ms there against ~20 ms).
//!
//! - **Measured, not assumed** ([`Start::Measure`], only with DirectML adapters: Windows): the first
//!   passage of a load measures CPU and every adapter (each piece of hardware once,
//!   `compute::dxgi::candidates`) at the lengths of `compute::ladder` (from the device's longest
//!   input halved down), longest first, on inputs made from that passage's own tokens ([`walk`]). One
//!   adapter after the other (the most own memory first; a later one only at lengths no earlier one
//!   won), with one session for all its lengths, dropped before the next loads; the winner's session
//!   loads with the first passage it takes (DirectML frees a card's memory only with its session; L4
//!   in a VM: three listed adapters of one card, each with a session, ran out of graphics memory and
//!   kept ~10 GB from the chat model). Services drop the passages' way at the end of an embedding run
//!   (`localembed::release_passage_ways`) and before a model loads onto a card, so the card is free
//!   between runs.
//! - **Nothing pushed off the card** (`compute::card_room`): each adapter's memory is measured first,
//!   from the shortest length up while the next one's bound fits the free room; longer lengths are
//!   not run and stay with the CPU. Before every passage on the card the room is asked anew: the run
//!   goes on the loaded session, on a session loaded anew, or to the CPU.
//! - **Warm-up**: the CPU starts with the first adapter that loads. Each side runs once, untimed, at one token less than the shortest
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
use crate::compute::card_room::{card_step, need_for, probe_growth, room, CardNeed, CardNow, CardStep, GPU_MARGIN};
use crate::compute::dxgi::DxgiAdapter;
use crate::compute::{after_failure, graphics_limits, ladder, passage_class, passage_on_card, pick_by_length, wins, GraphicsTry, LengthTry, SAME_VECTORS};
use crate::db::embeddings::cosine;
use crate::db::models::EmbeddingModel;
use crate::{CoreError, Result};

struct Graphics {
    adapter: u32,
    from_tokens: usize,
    /// Loaded when a passage needs it and there is room (`compute::card_room`), with this process's
    /// use of the card before its load.
    session: Option<(Arc<OrtEmbedder>, u64)>,
}

struct State {
    measure: bool,
    graphics: Option<Graphics>,
    /// The chosen adapter's measured memory (`None` or `at` empty: no limits).
    need: Option<CardNeed>,
    failures: u32,
    /// Length classes a run on the card failed in (`compute::passage_on_card`): the CPU's.
    cpu_classes: Vec<usize>,
}

/// This app's models about to load onto a card, in bytes (services `model_residency`).
pub type Planned = Arc<dyn Fn() -> u64 + Send + Sync>;

/// The search model for passages: the shared CPU session plus, where measured faster, a session
/// on one DirectML adapter for passages from a length on.
pub struct PassageEmbedder {
    cpu: Arc<OrtEmbedder>,
    model: EmbeddingModel,
    adapters: Vec<DxgiAdapter>,
    state: Mutex<State>,
    events: Option<Events>,
    planned: Planned,
    /// The model's files on disk: an adapter with less memory of its own computes from main memory.
    weights: u64,
}

/// What a measurement found: the adapter with its start length (`None`: the CPU), the reason (log),
/// `clean`: nothing failed to load or run (a failed run is no result, `compute::pick_by_length`;
/// whether such a measurement is kept is the caller's, `WayEvent::Chosen`), and the chosen adapter's
/// measured memory (`card_need`; its `at` empty without memory counters).
pub(crate) struct Walked {
    pub chosen: Option<(u32, usize)>,
    pub reason: String,
    pub clean: bool,
    /// The lengths from the start length on at which the chosen adapter failed: their classes
    /// stay on the CPU (`compute::passage_on_card`).
    pub cpu_classes: Vec<usize>,
    pub card_need: Option<CardNeed>,
}

/// One run's time (ms) and vector.
type Ran = (f64, Vec<f32>);

/// A graphics run: session, tokens, time limit (ms) → its time and vector, `None` = stopped.
type GraphicsRun<'a, G> = &'a mut dyn FnMut(&G, usize, f64) -> Result<Option<Ran>>;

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
/// hardware once, `compute::dxgi::candidates`; the one with the most own memory first), one adapter
/// after the other with one session, dropped before the next loads (the winner's is loaded when a
/// passage needs it). A later adapter is not measured once an earlier one beats the CPU (an
/// integrated unit beside a card costs nothing then). Per adapter, after its first run: its memory,
/// from the shortest length up while the next fits the room (`compute::card_room`); then its time,
/// from the longest length that fitted down to the first it loses at, with the runs already made. `cpu(n)`: the CPU's time (ms) and vector for an
/// input of `n` tokens; `load(a)`: a session on adapter `a`; `graphics(g, n, limit_ms)`: its time and
/// vector, `None` = stopped at the limit; `card(a)`: adapter `a`'s memory now (`None`: no counters,
/// no limits); `load_need`: what a session takes on loading (the model's files), no load without
/// that room. Module doc.
pub(crate) fn walk<G>(
    lengths: &[usize],
    adapters: &[(u32, String)],
    cpu: &mut dyn FnMut(usize) -> Result<Ran>,
    load: &mut dyn FnMut(u32) -> Result<G>,
    graphics: GraphicsRun<'_, G>,
    card: &mut dyn FnMut(u32) -> Option<CardNow>,
    load_need: u64,
) -> Result<Walked> {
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
    let mut needs: Vec<(u32, CardNeed)> = Vec::new();
    for (a, name) in adapters {
        // An adapter that already beats the CPU wins from the longest length down (the walk stops at
        // its first loss), and one adapter takes every passage from its start length up: another
        // could change the choice only by its own run at the longest length.
        if let Some(t) = tries.iter().find(|t: &&LengthTry| t.timed && wins(t.cpu_ms, &t.graphics, SAME_VECTORS).0) {
            notes.push(format!("adapter {a} ({name}): not measured, adapter {} already beats the CPU", t.graphics.adapter));
            continue;
        }
        let before = card(*a);
        if let Some(room) = before.and_then(|c| c.room).filter(|room| *room < load_need) {
            notes.push(format!("adapter {a} ({name}): {} MB free on the card, the model needs {} MB", room >> 20, load_need >> 20));
            continue;
        }
        let before = before.map(|c| c.own);
        let g = match load(*a) {
            Ok(g) => g,
            Err(e) => {
                notes.push(format!("adapter {a} ({name}): load failed: {e}"));
                failed = true;
                continue;
            }
        };
        let grown = |card: &mut dyn FnMut(u32) -> Option<CardNow>| before.and_then(|b| card(*a).map(|c| c.own.saturating_sub(b)));
        // `room`: the next run may grow the session by `bound` bytes; false (noted) if that does
        // not fit what is free on the card now. Without counters: no limits.
        let fits = |card: &mut dyn FnMut(u32) -> Option<CardNow>, n: usize, bound: u64, notes: &mut Vec<String>| match card(*a).and_then(|c| c.room) {
            Some(room) if bound > room => {
                notes.push(format!("adapter {a}: {n} tokens may need {} MB more, {} MB free on the card", bound >> 20, room >> 20));
                false
            }
            _ => true,
        };
        let after_load = grown(card);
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
        if after_load.is_some_and(|after| !fits(card, warm, probe_growth(1, 0, warm, after), &mut notes)) {
            continue;
        }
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
        let mut mine: Vec<usize> = lengths[first_i..].to_vec();
        // Memory, shortest first (module doc): each run's result is kept for the timing below, so
        // every length runs once. A length whose bound does not fit is not run, nor any longer one.
        let mut ran: Vec<(usize, std::result::Result<Option<Ran>, String>)> = Vec::new();
        let mut need = CardNeed::default();
        if let Some(after) = after_load {
            need.after_load = after;
            let mut last = (warm, grown(card).unwrap_or(after));
            let mut too_long = None;
            for &n in mine.iter().rev() {
                if !fits(card, n, probe_growth(last.0, last.1.saturating_sub(after), n, after), &mut notes) {
                    too_long = Some(n);
                    break;
                }
                let r = graphics(&g, n, first_limit).map_err(|e| e.to_string());
                let held = grown(card).unwrap_or(last.1).max(last.1);
                last = (n, held);
                match &r {
                    Ok(Some(_)) => need.at.push((n, held)),
                    Ok(None) => too_long = Some(n),
                    // No result (graphics unit first): measured on.
                    Err(_) => {}
                }
                ran.push((n, r));
                if too_long.is_some() {
                    notes.push(format!("adapter {a}: {n} tokens over {first_limit:.0} ms, stopped"));
                    break;
                }
            }
            mine.retain(|&n| too_long.is_none_or(|l| n < l));
        }
        needs.push((*a, need));
        // Time, longest first.
        for n in mine {
            let Some((cpu_ms, reference)) = cpu.at(n, &mut notes) else { continue };
            let (_, limit) = graphics_limits(cpu_ms);
            let r = match ran.iter().position(|(m, _)| *m == n) {
                Some(i) => ran.swap_remove(i).1,
                None => graphics(&g, n, limit).map_err(|e| e.to_string()),
            };
            let t = match r {
                Ok(Some((ms, v))) if ms <= limit => GraphicsTry { adapter: *a, ms: Some(ms), cosine: Some(same_length_cosine(&v, &reference)) },
                Ok(_) => GraphicsTry { adapter: *a, ms: Some(limit), cosine: None },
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
    let (chosen, reason) = pick_by_length(&tries);
    let mut reason = match first {
        Some((i, ms)) => format!("CPU {ms:.0} ms at {} tokens; {reason}", lengths[i]),
        None => reason,
    };
    let cpu_classes = chosen.map_or_else(Vec::new, |(a, from)| {
        tries.iter().filter(|t| t.timed && t.graphics.adapter == a && t.graphics.ms.is_none() && t.tokens >= from).map(|t| t.tokens).collect()
    });
    let card_need = chosen.and_then(|(a, _)| needs.into_iter().find(|(i, _)| *i == a).map(|(_, n)| n));
    let clean = !failed && !cpu.failed;
    for n in notes {
        reason.push_str("; ");
        reason.push_str(&n);
    }
    Ok(Walked { chosen, reason, clean, cpu_classes, card_need })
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
    /// adapters to measure or use (`compute::dxgi::candidates`; empty: always the CPU); `need`: the
    /// kept adapter's measured memory (with [`Start::Graphics`]); `planned`: [`Planned`]. A card's
    /// session loads when a passage needs it, not here.
    pub fn new(cpu: Arc<OrtEmbedder>, model: &EmbeddingModel, adapters: Vec<DxgiAdapter>, start: Start, need: Option<CardNeed>, planned: Planned, events: Option<Events>) -> Self {
        let files = model.model_path.as_deref().map(|p| [p.to_string(), format!("{p}_data")]).unwrap_or_default();
        let weights = files.iter().filter_map(|f| std::fs::metadata(f).ok()).map(|m| m.len()).sum();
        let measure = start == Start::Measure && !adapters.is_empty();
        let graphics = match start {
            Start::Graphics { adapter, from_tokens } => Some(Graphics { adapter, from_tokens, session: None }),
            _ => None,
        };
        let state = State { measure, graphics, need, failures: 0, cpu_classes: Vec::new() };
        Self { cpu, model: model.clone(), adapters, state: Mutex::new(state), events, planned, weights }
    }

    /// Adapter `a`'s memory now for the passages (`None`: no counters, or no such adapter).
    fn card_now(&self, a: u32) -> Option<CardNow> {
        let adapter = self.adapters.iter().find(|x| x.index == a)?;
        let used = crate::device_memory::adapter_use(adapter.luid)?;
        let own_memory = adapter.memory >= self.weights;
        Some(CardNow { own: used.own, room: own_memory.then(|| room(adapter.memory, used.all, GPU_MARGIN, (self.planned)())) })
    }

    /// Where a passage of `tokens` tokens runs on the chosen card (`compute::card_room`), with what a
    /// fresh session needs for it (`None`: not measured, no limits); `None`: on the CPU, the session
    /// as it is (longer than any length that fitted).
    fn step(&self, g: &Graphics, need: Option<&CardNeed>, tokens: usize) -> Option<(CardStep, Option<(u64, u64)>)> {
        let loaded = g.session.as_ref().map(|(_, before)| *before);
        let Some((need, now)) = need.filter(|n| !n.at.is_empty()).zip(self.card_now(g.adapter)) else {
            return Some((if loaded.is_some() { CardStep::Run } else { CardStep::Load }, None));
        };
        let bytes = need_for(need, tokens)?;
        let step = card_step(bytes, need.after_load, loaded.map(|before| now.own.saturating_sub(before)), now.room);
        Some((step, Some((bytes, need.after_load))))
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

    /// The adapter and start length passages go to now (`None`: the CPU), its session loaded or not.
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
            let step = state.graphics.as_ref().filter(on_card).and_then(|g| self.step(g, state.need.as_ref(), ids.len()));
            match step {
                Some((CardStep::Run, _)) => state.graphics.as_ref().and_then(|g| g.session.as_ref().map(|(e, _)| (g.adapter, e.clone()))),
                Some((CardStep::Load, need)) => self.load(&mut state, need),
                Some((CardStep::Cpu, _)) => {
                    // No room even anew: the card is the other models'.
                    if let Some(g) = state.graphics.as_mut() {
                        g.session = None;
                    }
                    None
                }
                None => None,
            }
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

    /// The chosen card's session anew (the old one dropped first: DirectML frees a card's memory
    /// only with its session), if a fresh one's `need` (bytes for the run, of them after loading)
    /// fits the room now — what the dropped session held was read off this process's use, which
    /// counts this app's other models too. A failed load leaves this load on the CPU.
    fn load(&self, state: &mut State, need: Option<(u64, u64)>) -> Option<(u32, Arc<OrtEmbedder>)> {
        let adapter = state.graphics.as_mut().map(|g| {
            g.session = None;
            g.adapter
        })?;
        let now = self.card_now(adapter);
        if need.is_some_and(|(bytes, after_load)| card_step(bytes, after_load, None, now.and_then(|c| c.room)) == CardStep::Cpu) {
            return None;
        }
        match OrtEmbedder::load_on_adapter(&self.model, adapter) {
            Ok(e) => {
                let e = Arc::new(e);
                state.graphics.as_mut()?.session = Some((e.clone(), now.map_or(0, |c| c.own)));
                Some((adapter, e))
            }
            Err(e) => {
                // No session to try again with: said as such.
                state.graphics = None;
                self.emit(WayEvent::GraphicsFailed { adapter: Some(adapter), error: format!("load: {e}"), failures: state.failures + 1, cpu_from_now: true });
                None
            }
        }
    }

    fn measure(&self, state: &mut State, ids: &[i64]) {
        let lengths = ladder(self.cpu.token_limit());
        // The adapter with the most own memory first: one measured at a length spares the others.
        let mut by_memory = self.adapters.clone();
        by_memory.sort_by_key(|a| std::cmp::Reverse(a.memory));
        let adapters: Vec<(u32, String)> = by_memory.iter().map(|a| (a.index, a.name.clone())).collect();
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
            &mut |a| self.card_now(a),
            self.weights,
        );
        let event = match walked {
            Ok(w) => {
                let (adapter, from_tokens) = (w.chosen.map(|c| c.0), w.chosen.map_or(0, |c| c.1));
                state.graphics = w.chosen.map(|(adapter, from_tokens)| Graphics { adapter, from_tokens, session: None });
                state.cpu_classes = w.cpu_classes;
                state.need = w.card_need.clone();
                WayEvent::Chosen { adapter, from_tokens, reason: w.reason, clean: w.clean, card_need: w.card_need }
            }
            Err(e) => WayEvent::Chosen { adapter: None, from_tokens: 0, reason: format!("measuring failed on the CPU: {e}"), clean: false, card_need: None },
        };
        self.emit(event);
    }
}
