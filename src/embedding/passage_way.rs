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
//!   not run and stay with the CPU. Before a passage of a length class the loaded session has not run,
//!   the room is asked anew: the run goes on the loaded session, on a session loaded anew, or to the
//!   CPU; a class it ran asks at most every [`RECHECK`] and only leaves a full card. The sessions
//!   live in [`CARD`] (`card_sessions.rs`), so a model loading onto the card takes them away, also
//!   one loading meanwhile (its stand). A measurement cut short by room is held for the program run
//!   until the next length fits ([`room_for_more`], services at the start of an embedding run). Short of
//!   room, this app's idle card models give way first where that makes it (`CardModels::free_idle`, services
//!   `model_residency/cards.rs`: a chat model resting after a question, never one answering).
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

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::card_sessions::Sessions;
use super::graphics_way::{run_within, Events, Start, WayEvent};
use super::onnx::OrtEmbedder;
pub(crate) use super::passage_walk::walk;
use crate::compute::card_room::{card_step, need_for, next_fits, room, short_by, without_churn, CardNeed, CardNow, CardStep, GPU_MARGIN};
use crate::compute::dxgi::DxgiAdapter;
use crate::compute::{after_failure, ladder, passage_class, passage_on_card};
use crate::db::models::EmbeddingModel;
use crate::Result;

/// Every passages' DirectML session, measuring ones included: a model loading onto the card takes
/// them away (`make_way`, services `localembed::release_passage_ways`).
pub static CARD: Sessions<OrtEmbedder> = Sessions::new();

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

/// A measuring session in [`CARD`], dropped with this.
struct Measuring(u64);

impl Drop for Measuring {
    fn drop(&mut self) {
        CARD.remove(self.0);
    }
}

struct Graphics {
    adapter: u32,
    from_tokens: usize,
}

struct State {
    measure: bool,
    graphics: Option<Graphics>,
    /// The chosen adapter's measured memory (`None` or `at` empty on a card: nothing goes there).
    need: Option<CardNeed>,
    failures: u32,
    /// Length classes a run on the card failed in (`compute::passage_on_card`): the CPU's.
    cpu_classes: Vec<usize>,
    /// Length classes the loaded session ran: its pool holds their buffers, no room to ask.
    ran: Vec<usize>,
    /// Per length class, its session loads anew in a row (`card_room::without_churn`).
    reloads: Vec<(usize, u32)>,
    /// When the room was last asked ([`RECHECK`]).
    checked: Option<Instant>,
    /// When this app's idle models were last asked to give way ([`RECHECK`]).
    asked_idle: Option<Instant>,
}

/// How often a passage of a length class the loaded session already ran asks the room again. Such a
/// run grows the session only by buffers of a new input size within the class, whose need already
/// fitted when the class was let on; what changes meanwhile is the others' use (a chat model loading
/// takes seconds). Once a second sees that within a second and keeps the counters' cost (one query
/// over every process's use) below one query per passage, whose runs on the card take from tens of
/// milliseconds up.
const RECHECK: Duration = Duration::from_secs(1);

/// This app's models on the cards (services `model_residency`).
pub struct CardModels {
    /// Bytes of those about to load onto a card: not free for the passages, the card does not show them yet.
    pub planned: Box<dyn Fn() -> u64 + Send + Sync>,
    /// Bytes of the idle ones (no answer or other work under way) that their loads put on the card with this LUID
    /// (`DxgiAdapter::luid`).
    pub idle_on: Box<dyn Fn(u64) -> u64 + Send + Sync>,
    /// Frees idle ones so `missing` more bytes are free on the card with this LUID, only where what their loads put
    /// there covers it; whether any left.
    pub free_idle: Box<dyn Fn(u64, u64) -> bool + Send + Sync>,
}

/// The search model for passages: the shared CPU session plus, where measured faster, a session
/// on one DirectML adapter (in [`CARD`] under `id`) for passages from a length on.
pub struct PassageEmbedder {
    cpu: Arc<OrtEmbedder>,
    model: EmbeddingModel,
    adapters: Vec<DxgiAdapter>,
    state: Mutex<State>,
    events: Option<Events>,
    models: CardModels,
    /// The model's files on disk: an adapter with less memory of its own computes from main memory.
    weights: u64,
    id: u64,
}

impl Drop for PassageEmbedder {
    fn drop(&mut self) {
        CARD.remove(self.id);
    }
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

/// `adapter`'s memory now for the passages: the system's counters, else DXGI's budget, else no
/// room (`compute::card_room`); `room` `None` for a unit computing from main memory (its own memory
/// smaller than the model's files, `weights`). `planned`: `CardModels::planned`.
fn card_now(adapter: &DxgiAdapter, weights: u64, planned: u64) -> CardNow {
    let (own, room_now) = match crate::device_memory::adapter_use(adapter.luid) {
        Some(used) => (used.own, room(adapter.memory, used.all, GPU_MARGIN, planned)),
        None => match crate::compute::dxgi::video_memory(adapter.luid) {
            Some((budget, used)) => (used, room(budget, used, GPU_MARGIN, planned)),
            None => (0, 0),
        },
    };
    CardNow { own, room: (adapter.memory >= weights).then_some(room_now) }
}

/// The model's files on disk (`model.onnx` and its `_data`).
fn weights_of(model_path: Option<&str>) -> u64 {
    let files = model_path.map(|p| [p.to_string(), format!("{p}_data")]).unwrap_or_default();
    files.iter().filter_map(|f| std::fs::metadata(f).ok()).map(|m| m.len()).sum()
}

/// Whether a measurement cut short by room (`WayEvent::Chosen` `cramped`) could now go further
/// with what it measured (`need`; `compute::card_room::next_fits`): on `chosen`, with the CPU chosen
/// on any of `adapters`, the bytes this app's idle models put on that card (`CardModels::idle_on`) counted
/// free — the measurement frees them when it needs them. Asked at the start of an embedding run (services).
pub fn room_for_more(model_path: &str, adapters: &[DxgiAdapter], chosen: Option<u32>, need: Option<&CardNeed>, models: &CardModels) -> bool {
    let planned = (models.planned)();
    let weights = weights_of(Some(model_path));
    adapters.iter().filter(|a| chosen.is_none_or(|c| c == a.index)).any(|a| match card_now(a, weights, planned) {
        CardNow { room: Some(room), .. } => next_fits(need, weights, room.saturating_add((models.idle_on)(a.luid))),
        CardNow { room: None, .. } => false,
    })
}

impl PassageEmbedder {
    /// `cpu`: the model's loaded CPU session (shared with questions); `adapters`: the DirectML
    /// adapters to measure or use (`compute::dxgi::candidates`; empty: always the CPU); `need`: the
    /// kept adapter's measured memory (with [`Start::Graphics`]); `models`: [`CardModels`]. A card's
    /// session loads when a passage needs it, not here.
    pub fn new(cpu: Arc<OrtEmbedder>, model: &EmbeddingModel, adapters: Vec<DxgiAdapter>, start: Start, need: Option<CardNeed>, models: CardModels, events: Option<Events>) -> Self {
        let weights = weights_of(model.model_path.as_deref());
        let measure = start == Start::Measure && !adapters.is_empty();
        let graphics = match start {
            Start::Graphics { adapter, from_tokens } => Some(Graphics { adapter, from_tokens }),
            _ => None,
        };
        let state = State { measure, graphics, need, failures: 0, cpu_classes: Vec::new(), ran: Vec::new(), reloads: Vec::new(), checked: None, asked_idle: None };
        Self { cpu, model: model.clone(), adapters, state: Mutex::new(state), events, models, weights, id: next_id() }
    }

    /// [`CardModels::free_idle`] on adapter `a`.
    fn free_idle(&self, a: u32, missing: u64) -> bool {
        self.adapters.iter().find(|x| x.index == a).is_some_and(|x| (self.models.free_idle)(x.luid, missing))
    }

    /// Adapter `a`'s memory now for the passages ([`card_now`]).
    fn card_now(&self, a: u32) -> Option<CardNow> {
        let adapter = self.adapters.iter().find(|x| x.index == a)?;
        Some(card_now(adapter, self.weights, (self.models.planned)()))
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

    /// Whether a passage of `tokens` tokens goes to the card's session (loaded for it if need be),
    /// by the room (`compute::card_room`; module doc).
    fn to_card(&self, state: &mut State, tokens: usize) -> bool {
        let lengths = ladder(self.cpu.token_limit());
        let Some(adapter) = state.graphics.as_ref().filter(|g| passage_on_card(&lengths, tokens, g.from_tokens, &state.cpu_classes)).map(|g| g.adapter) else {
            return false;
        };
        let class = passage_class(&lengths, tokens);
        let held = CARD.before(self.id);
        if held.is_none() {
            state.ran.clear();
        } else if state.ran.contains(&class) {
            if state.checked.is_some_and(|t| t.elapsed() < RECHECK) {
                return true;
            }
            // Its buffers are held: it goes on unless the card is full (others grew into the margin).
            state.checked = Some(Instant::now());
            if self.card_now(adapter).and_then(|c| c.room) != Some(0) {
                return true;
            }
            CARD.remove(self.id);
            state.ran.clear();
            return false;
        }
        let now = self.card_now(adapter);
        state.checked = Some(Instant::now());
        let need = state.need.clone().filter(|n| !n.at.is_empty());
        let need = need.as_ref();
        let step_at = |now: Option<CardNow>| match (now.and_then(|c| c.room), need) {
            (None, _) => (if held.is_some() { CardStep::Run } else { CardStep::Load }, None, 0),
            // A card with no measured need: nothing known to keep clear of.
            (Some(_), None) => (CardStep::Cpu, None, 0),
            (Some(room), Some(need)) => match need_for(need, tokens) {
                // Longer than any length that fitted while measuring.
                None => (CardStep::CpuKeep, None, 0),
                Some(bytes) => {
                    let grown = held.zip(now).map(|(before, now)| now.own.saturating_sub(before));
                    let short = short_by(bytes, need.after_load, grown, Some(room));
                    (card_step(bytes, need.after_load, grown, Some(room)), Some((bytes, need.after_load)), short)
                }
            },
        };
        let (mut step, mut fresh, short) = step_at(now);
        // Short of room: this app's idle models (no answer under way) give way where their bytes cover it, at most
        // once a [`RECHECK`]; the room is read anew.
        if short > 0 && state.asked_idle.is_none_or(|t| t.elapsed() >= RECHECK) {
            state.asked_idle = Some(Instant::now());
            if self.free_idle(adapter, short) {
                (step, fresh, _) = step_at(self.card_now(adapter));
            }
        }
        let at = state.reloads.iter().position(|(c, _)| *c == class).unwrap_or_else(|| {
            state.reloads.push((class, 0));
            state.reloads.len() - 1
        });
        let (step, reloads) = without_churn(step, held.is_some(), state.reloads[at].1);
        state.reloads[at].1 = reloads;
        let on_card = match step {
            CardStep::Run => true,
            CardStep::Load => self.load(state, fresh),
            CardStep::Cpu => {
                // No room even anew: the card is the other models'.
                CARD.remove(self.id);
                false
            }
            CardStep::CpuKeep => false,
        };
        if on_card && !state.ran.contains(&class) {
            state.ran.push(class);
        }
        on_card
    }

    /// The vector of passage `text` (as given, task prefix included).
    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let (ids, mask) = self.cpu.tokens(text)?;
        let adapter = {
            let mut state = self.lock();
            if state.measure {
                state.measure = false;
                self.measure(&mut state, &ids);
            }
            if self.to_card(&mut state, ids.len()) { state.graphics.as_ref().map(|g| g.adapter) } else { None }
        };
        // `None` from the session: a model took the card meanwhile, this passage on the CPU.
        if let Some(ran) = adapter.and_then(|_| CARD.run(self.id, |g| g.embed_tokens(ids.clone(), mask.clone(), None, None))) {
            let adapter = adapter.expect("checked");
            let mut state = self.lock();
            match ran {
                Ok(v) => {
                    if state.failures > 0 {
                        state.failures = 0;
                        self.emit(WayEvent::GraphicsRecovered { adapter: Some(adapter) });
                    }
                    return Ok(v);
                }
                Err(e) => {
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
    fn load(&self, state: &mut State, need: Option<(u64, u64)>) -> bool {
        let Some(adapter) = state.graphics.as_ref().map(|g| g.adapter) else { return false };
        CARD.remove(self.id);
        state.ran.clear();
        let stand = CARD.stand();
        let now = self.card_now(adapter);
        if need.is_some_and(|(bytes, after_load)| card_step(bytes, after_load, None, now.and_then(|c| c.room)) == CardStep::Cpu) {
            return false;
        }
        match OrtEmbedder::load_on_adapter(&self.model, adapter) {
            Ok(e) => {
                // False: a model took the card while this loaded, it stays the model's.
                CARD.put(self.id, now.map_or(0, |c| c.own), e, stand)
            }
            Err(e) => {
                // No session to try again with: said as such.
                state.graphics = None;
                self.emit(WayEvent::GraphicsFailed { adapter: Some(adapter), error: format!("load: {e}"), failures: state.failures + 1, cpu_from_now: true });
                false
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
        let gave_way = std::cell::Cell::new(false);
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
            &mut |a| {
                let (id, stand) = (next_id(), CARD.stand());
                if !CARD.put(id, 0, OrtEmbedder::load_on_adapter(&self.model, a)?, stand) {
                    gave_way.set(true);
                    return Err(crate::CoreError::Embedding("a model took the card while this loaded".into()));
                }
                Ok(Measuring(id))
            },
            &mut |g: &Measuring, n, limit_ms| {
                let (ids, mask) = input_of(ids, n);
                let run = || CARD.run(g.0, |e| run_within(Duration::from_secs_f64(limit_ms / 1000.0), |o| e.embed_tokens(ids, mask, None, Some(o))));
                match timed(|| Ok(run()))? {
                    (ms, Some(v)) => Ok(v?.map(|v| (ms, v))),
                    // A model took the card: this adapter measured no further, nothing kept.
                    (_, None) => {
                        gave_way.set(true);
                        Ok(None)
                    }
                }
            },
            &mut |a| self.card_now(a),
            &mut |a, missing| self.free_idle(a, missing),
            self.weights,
        );
        state.ran.clear();
        let event = match walked {
            Ok(w) => {
                let (adapter, from_tokens) = (w.chosen.map(|c| c.0), w.chosen.map_or(0, |c| c.1));
                state.graphics = w.chosen.map(|(adapter, from_tokens)| Graphics { adapter, from_tokens });
                state.cpu_classes = w.cpu_classes;
                state.need = w.card_need.clone();
                let cramped = w.cramped || gave_way.get();
                WayEvent::Chosen { adapter, from_tokens, reason: w.reason, clean: w.clean, card_need: w.card_need, cramped, outgrew: w.outgrew }
            }
            Err(e) => WayEvent::Chosen { adapter: None, from_tokens: 0, reason: format!("measuring failed on the CPU: {e}"), clean: false, card_need: None, cramped: gave_way.get(), outgrew: false },
        };
        self.emit(event);
    }
}
