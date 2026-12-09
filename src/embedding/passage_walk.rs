//! The passages' measurement ([`walk`]): CPU and DirectML adapters at the lengths of
//! `compute::ladder`, the memory first and then the time, with made-up units testable
//! (`tests_passage_way.rs`). What is measured and why: `passage_way.rs` module doc; the card's
//! memory: `compute::card_room`.

use crate::compute::card_room::{grew_past, probe_growth, CardNeed, CardNow};
use crate::compute::{graphics_limits, pick_by_length, wins, GraphicsTry, LengthTry, SAME_VECTORS};
use crate::db::embeddings::cosine;
use crate::{CoreError, Result};

/// What a measurement found: the adapter with its start length (`None`: the CPU), the reason (log),
/// `clean`: nothing failed to load or run (a failed run is no result, `compute::pick_by_length`;
/// whether such a measurement is kept is the caller's, `WayEvent::Chosen`), and the chosen adapter's
/// measured memory (`card_need`, with the CPU chosen the first measured adapter's; its `at` empty
/// without memory counters).
pub(crate) struct Walked {
    pub chosen: Option<(u32, usize)>,
    pub reason: String,
    pub clean: bool,
    /// The lengths from the start length on at which the chosen adapter failed: their classes
    /// stay on the CPU (`compute::passage_on_card`).
    pub cpu_classes: Vec<usize>,
    pub card_need: Option<CardNeed>,
    /// Cut short by the card's room (an adapter not loaded, lengths not run): it says what fitted
    /// now, not what the adapter can (services hold it for this program run only).
    pub cramped: bool,
    /// A run grew past its bound: longer lengths stay unmeasured, and measuring again when there
    /// is room would end the same way (held for the program run, not measured again in it).
    pub outgrew: bool,
}

/// One run's time (ms) and vector.
type Ran = (f64, Vec<f32>);

/// A graphics run: session, tokens, time limit (ms) → its time and vector, `None` = stopped.
type GraphicsRun<'a, G> = &'a mut dyn FnMut(&G, usize, f64) -> Result<Option<Ran>>;

/// Adapter `a`'s memory now (`None`: no counters, no limits).
type Card<'a> = &'a mut dyn FnMut(u32) -> Option<CardNow>;

/// This app's idle models give way on adapter `a` for `missing` more bytes, where what their loads put on that card
/// covers it (services `model_residency::free_idle_on_cards`); whether any left.
pub(crate) type FreeIdle<'a> = &'a mut dyn FnMut(u32, u64) -> bool;

/// Adapter `a`'s room for `bound` more bytes: what is free now, or — short — after this app's idle models gave way
/// (`free`), read anew. `None`: no limits.
fn room_for(card: Card<'_>, free: FreeIdle<'_>, a: u32, bound: u64) -> Option<u64> {
    let now = card(a)?;
    let room = now.room?;
    if room >= bound || !free(a, bound - room) {
        return Some(room);
    }
    card(a).and_then(|c| c.room)
}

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
/// no limits); `free`: [`FreeIdle`], asked before a load or a length would be cut short by the room; `load_need`:
/// what a session takes on loading (the model's files), no load without that room. Module doc.
#[allow(clippy::too_many_arguments)]
pub(crate) fn walk<G>(
    lengths: &[usize],
    adapters: &[(u32, String)],
    cpu: &mut dyn FnMut(usize) -> Result<Ran>,
    load: &mut dyn FnMut(u32) -> Result<G>,
    graphics: GraphicsRun<'_, G>,
    card: Card<'_>,
    free: FreeIdle<'_>,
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
    let mut cramped = false;
    let mut outgrew = false;
    for (a, name) in adapters {
        // An adapter that already beats the CPU wins from the longest length down (the walk stops at
        // its first loss), and one adapter takes every passage from its start length up: another
        // could change the choice only by its own run at the longest length.
        if let Some(t) = tries.iter().find(|t: &&LengthTry| t.timed && wins(t.cpu_ms, &t.graphics, SAME_VECTORS).0) {
            notes.push(format!("adapter {a} ({name}): not measured, adapter {} already beats the CPU", t.graphics.adapter));
            continue;
        }
        if let Some(room) = room_for(card, free, *a, load_need).filter(|room| *room < load_need) {
            notes.push(format!("adapter {a} ({name}): {} MB free on the card, the model needs {} MB", room >> 20, load_need >> 20));
            cramped = true;
            continue;
        }
        let before = card(*a).map(|c| c.own);
        let g = match load(*a) {
            Ok(g) => g,
            Err(e) => {
                notes.push(format!("adapter {a} ({name}): load failed: {e}"));
                failed = true;
                continue;
            }
        };
        let grown = |card: Card<'_>| before.and_then(|b| card(*a).map(|c| c.own.saturating_sub(b)));
        // `room`: the next run may grow the session by `bound` bytes; false (noted) if that does
        // not fit what is free on the card now, idle models of this app gone. Without counters: no limits.
        let fits = |card: Card<'_>, free: FreeIdle<'_>, n: usize, bound: u64, notes: &mut Vec<String>| match room_for(card, free, *a, bound) {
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
        if after_load.is_some_and(|after| !fits(card, free, warm, probe_growth(&[], warm, after), &mut notes)) {
            cramped = true;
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
            // Growth beyond the load after each run, the base of the next length's bound.
            let mut points = vec![(warm, last.1.saturating_sub(after))];
            let mut too_long = None;
            for &n in mine.iter().rev() {
                let bound = probe_growth(&points, n, after);
                let room = room_for(card, free, *a, bound);
                if let Some(short) = room.filter(|room| bound > *room) {
                    notes.push(format!("adapter {a}: {n} tokens may need {} MB more, {} MB free on the card", bound >> 20, short >> 20));
                    too_long = Some(n);
                    cramped = true;
                    break;
                }
                let r = graphics(&g, n, first_limit).map_err(|e| e.to_string());
                let held = grown(card).unwrap_or(last.1).max(last.1);
                // Grown past what fitted (e.g. the load's pool took the short runs, the real need starts here):
                // something may have been pushed off, longer lengths stay off (`card_room::grew_past`).
                if grew_past(held - last.1, bound, room, &points) {
                    notes.push(format!("adapter {a}: {n} tokens grew {} MB, more than the {} MB expected; longer lengths not measured", (held - last.1) >> 20, bound >> 20));
                    too_long = Some(n + 1);
                    outgrew = true;
                }
                last = (n, held);
                match &r {
                    Ok(Some(_)) => {
                        need.at.push((n, held));
                        points.push((n, held.saturating_sub(after)));
                    }
                    Ok(None) => too_long = Some(n),
                    // No result (graphics unit first): measured on.
                    Err(_) => {}
                }
                let stopped = matches!(r, Ok(None));
                ran.push((n, r));
                if stopped {
                    notes.push(format!("adapter {a}: {n} tokens over {first_limit:.0} ms, stopped"));
                }
                if too_long.is_some() {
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
                // Over the limit (a run kept from the memory's walk): too slow, its vectors checked all the same.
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
    let (chosen, reason) = pick_by_length(&tries);
    let mut reason = match first {
        Some((i, ms)) => format!("CPU {ms:.0} ms at {} tokens; {reason}", lengths[i]),
        None => reason,
    };
    let cpu_classes = chosen.map_or_else(Vec::new, |(a, from)| {
        tries.iter().filter(|t| t.timed && t.graphics.adapter == a && t.graphics.ms.is_none() && t.tokens >= from).map(|t| t.tokens).collect()
    });
    // The chosen adapter's; with the CPU chosen the first measured one's (a cut-short measurement
    // goes on once that one's next length fits).
    let card_need = match chosen {
        Some((a, _)) => needs.into_iter().find(|(i, _)| *i == a).map(|(_, n)| n),
        None => needs.into_iter().next().map(|(_, n)| n),
    };
    let clean = !failed && !cpu.failed;
    for n in notes {
        reason.push_str("; ");
        reason.push_str(&n);
    }
    Ok(Walked { chosen, reason, clean, cpu_classes, card_need, cramped, outgrew })
}

fn same_length_cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() == b.len() { cosine(a, b) } else { 0.0 }
}

