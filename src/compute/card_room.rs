//! Graphics memory for the search model's passages on a DirectML card (`embedding/passage_way.rs`):
//! never more than is free, so no other model is pushed off the card — this app's chat model or
//! another program's. Windows does that without an error: the card's driver moves the other model to
//! main memory and leaves it there (RX 7900 XTX: another program's chat model went from 20.8 GB on
//! the card to 13.1 GB plus 9.2 GB of main memory while a passages' session took 8.2 GB).
//!
//! - **Room** ([`room`]): the card's memory less what all programs use on it now (core
//!   `device_memory::adapter_use`; without those counters the budget DXGI gives this process less
//!   its use, `dxgi::video_memory`; without both no room), [`GPU_MARGIN`] and what this app is about
//!   to load onto a card (services `model_residency`). Asked before a passage of a length class the
//!   loaded session has not run yet, because the use changes (a chat model loads later); a class it
//!   ran keeps its buffers in the session's pool. A model loading onto the card takes the session
//!   away first (`embedding/card_sessions.rs`).
//! - **Need, measured** ([`CardNeed`]): while measuring, a fresh session's growth on the card after
//!   loading and after a run at each length, from the shortest up; the next length runs only if its
//!   bound ([`probe_growth`]) fits the room, so measuring pushes nothing off either. Longer passages
//!   than the longest that fitted go to the CPU ([`need_for`]).
//! - **Each passage** ([`card_step`]): its run may need its whole work memory anew (the session's
//!   pool keeps buffers of other input sizes: 7.3 GB after passages up to 4 600 tokens), so it runs
//!   on the card only with room for that; else the session is dropped and loaded anew if that makes
//!   the room, else the passage goes to the CPU (and the session is dropped, the card is the others').
//!   A class that had to reload [`RELOADS_IN_A_ROW`] times goes to the CPU while room stays short
//!   ([`without_churn`]).
//! - **A measurement cut short by room** (no load, or lengths not run) is not kept (services
//!   `compute_choice`) and measured again once its next length fits ([`next_fits`]).
//!
//! An adapter whose own memory cannot hold the model computes from main memory (an integrated unit),
//! which services `model_residency` plans: no card room applies there (`room` `None`).

use serde::{Deserialize, Serialize};

/// This app's models on the cards (services `model_residency`), as the passages' way asks them (`embedding::passage_way`).
/// Here, not there: plain callbacks the services build without the `onnx` feature too.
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

/// Graphics memory kept free for the desktop and other programs when a model is placed on the
/// graphics unit (`llama_backend::fit_to_gpu_memory`, `context_on_gpu`, the passages' [`room`]);
/// llama.cpp's own tools keep 1 GiB. Measured against the real use (`handbuch/chat-messungen.md`
/// "Speichergrenze").
pub const GPU_MARGIN: u64 = 1 << 30;

/// Card memory a fresh passages' session holds, in bytes of this process's growth on the adapter
/// since before its load: after loading (`after_load`), and after a run at each length measured
/// (`at`, shortest first; the session keeps its buffers, so each value includes the shorter ones).
/// `at` empty: not measured (no memory counters), no limits.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CardNeed {
    pub after_load: u64,
    pub at: Vec<(usize, u64)>,
}

/// A card's memory now, as the passages see it: this process's use on it (`own`), and the [`room`]
/// (`None`: none applies, module doc).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CardNow {
    pub own: u64,
    pub room: Option<u64>,
}

/// Room on a card for the passages: its memory `total` less what all programs use on it now, the
/// `margin` and `planned` (this app's models about to load onto a card).
pub fn room(total: u64, all_used: u64, margin: u64, planned: u64) -> u64 {
    total.saturating_sub(all_used).saturating_sub(margin).saturating_sub(planned)
}

/// Upper bound of what a run at `next` tokens adds to a session, from its growth beyond its load
/// measured so far (`grown`: tokens and bytes after runs up to them, shortest first). A
/// transformer's work memory is at most `a·n + b·n²` (activations per token, attention), so the two
/// longest measured points (the other at most half as long) fix `a` and `b` (both at least 0: the square caps it, a line is the
/// least) and the bound is that curve at `next`, taken whole as new memory. The pool's rounding up
/// to powers of two needs no factor: the ladder doubles, and a doubled size rounds to the doubled
/// rounded one, so the measured points carry it. One point: the square from it; none (the load's
/// pool took the short runs): the load itself (`after_load`), the only scale known.
pub fn probe_growth(grown: &[(usize, u64)], next: usize, after_load: u64) -> u64 {
    let seen: Vec<(f64, f64)> = grown.iter().filter(|(_, b)| *b > 0).map(|(n, b)| (*n as f64, *b as f64)).collect();
    let next = next as f64;
    let Some(&(n2, g2)) = seen.last() else { return after_load };
    // The other point at most half as long: close lengths turn the counters' rounding into slope.
    let at_next = match seen.iter().rev().find(|(n, _)| *n * 2.0 <= n2) {
        None => g2 / (n2 * n2) * next * next,
        Some(&(n1, g1)) => {
            let b = (g2 / n2 - g1 / n1) / (n2 - n1);
            let a = g1 / n1 - b * n1;
            if b < 0.0 {
                (g1 / n1).max(g2 / n2) * next
            } else if a < 0.0 {
                (g1 / (n1 * n1)).max(g2 / (n2 * n2)) * next * next
            } else {
                a * next + b * next * next
            }
        }
    };
    at_next.ceil() as u64
}

/// Whether a run that grew `grew` bytes past the session's use before it spoils the measurement (`outgrew`,
/// `embedding/passage_walk.rs`: held for the program run only, longer lengths not run), `bound` its
/// [`probe_growth`] from `grown`. What the bound guards is that measuring pushes nothing off the card: with the room
/// before the run known (`room`), a run that still fitted in it pushed nothing off and holds, however far past the
/// curve (L4: 7,712 MB grown, 7,650 MB expected, 23 GB free — measured anew at every start). Without limits only the
/// curve guards: past it by more than the measured points lie off it ([`fit_scatter`]).
pub fn grew_past(grew: u64, bound: u64, room: Option<u64>, grown: &[(usize, u64)]) -> bool {
    match room {
        Some(room) => grew > room,
        None => grew > bound.saturating_add((bound as f64 * fit_scatter(grown)).ceil() as u64),
    }
}

/// How far measured growth points lie off the curve [`probe_growth`] draws through the ones before them: the largest
/// share by which a point missed its prediction (0 before a third point).
fn fit_scatter(grown: &[(usize, u64)]) -> f64 {
    (2..grown.len())
        .filter_map(|i| {
            let want = probe_growth(&grown[..i], grown[i].0, 0) as f64;
            (want > 0.0).then(|| (grown[i].1 as f64 - want).abs() / want)
        })
        .fold(0.0, f64::max)
}

/// Whether a measurement cut short by room could now go one length further with `room` free (no
/// session of ours loaded): with what it measured (`need`: the session's load and its use after the
/// longest length run) that use plus the next length's bound ([`probe_growth`], the ladder doubles);
/// with nothing measured (none loaded, or `None`), loading (`weights`) and the first run, bounded by
/// the load ([`probe_growth`] with no growth seen).
pub fn next_fits(need: Option<&CardNeed>, weights: u64, room: u64) -> bool {
    let wanted = match need.and_then(|n| n.at.last().map(|last| (n, *last))) {
        Some((n, (tokens, held))) => {
            let grown: Vec<(usize, u64)> = n.at.iter().map(|(t, h)| (*t, h.saturating_sub(n.after_load))).collect();
            held.max(n.after_load) + probe_growth(&grown, tokens * 2, n.after_load)
        }
        None => weights + probe_growth(&[], 2, weights),
    };
    room >= wanted
}

/// Card memory a fresh session needs for a passage of `tokens` tokens: what it held after the
/// shortest measured length not below it; `None` beyond the longest (it did not fit, the CPU).
pub fn need_for(need: &CardNeed, tokens: usize) -> Option<u64> {
    need.at.iter().find(|(n, _)| tokens <= *n).map(|(_, b)| (*b).max(need.after_load))
}

/// What a passage on the card does now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardStep {
    /// On the loaded session.
    Run,
    /// Load a session first (none loaded), or drop the loaded one and load it anew (its pool holds
    /// what the run needs), then run.
    Load,
    /// On the CPU; a loaded session is dropped.
    Cpu,
    /// On the CPU, the loaded session kept for other passages.
    CpuKeep,
}

/// Reloads in a row after which a length class goes to the CPU while the room stays short.
pub const RELOADS_IN_A_ROW: u32 = 2;

/// [`card_step`] for a passage of a class whose session had to be loaded anew `reloads` times in a
/// row (`held`: a session is loaded): a class that would reload once more goes to the CPU, the
/// session kept, until a passage of it runs without (each reload costs a load; with less than about
/// twice its need free every passage of it would). The step and the class's new count.
pub fn without_churn(step: CardStep, held: bool, reloads: u32) -> (CardStep, u32) {
    match step {
        CardStep::Run => (CardStep::Run, 0),
        CardStep::Load if held && reloads >= RELOADS_IN_A_ROW => (CardStep::CpuKeep, reloads),
        CardStep::Load if held => (CardStep::Load, reloads + 1),
        other => (other, reloads),
    }
}

/// [`CardStep`] for a passage a fresh session needs `need` bytes for ([`need_for`]), `after_load` of
/// them for the session itself; `held`: what the loaded session holds now (`None`: none loaded);
/// `room`: [`room`] now (`None`: no card room applies, module doc).
pub fn card_step(need: u64, after_load: u64, held: Option<u64>, room: Option<u64>) -> CardStep {
    let Some(room) = room else {
        return if held.is_some() { CardStep::Run } else { CardStep::Load };
    };
    let work = need.saturating_sub(after_load);
    match held {
        Some(_) if room >= work => CardStep::Run,
        Some(h) if room.saturating_add(h) >= need => CardStep::Load,
        None if room >= need => CardStep::Load,
        _ => CardStep::Cpu,
    }
}

/// Bytes the room lacks for [`card_step`] to run the passage on the card (0: it does, or no room applies): what this
/// app's idle models would have to give back first (services `model_residency::free_idle_on_cards`).
pub fn short_by(need: u64, after_load: u64, held: Option<u64>, room: Option<u64>) -> u64 {
    match (card_step(need, after_load, held, room), room) {
        (CardStep::Cpu, Some(room)) => need.saturating_sub(room.saturating_add(held.unwrap_or(0))),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    /// Made-up constellations: a free card, a chat model holding almost all of it, a chat model
    /// coming after the measurement, an integrated unit.
    #[test]
    fn a_passage_runs_on_the_card_only_where_it_pushes_nothing_off() {
        let (after_load, need) = (GB, 3 * GB);
        // A free card: 24 GB, 2 GB in use.
        let free = room(24 * GB, 2 * GB, GPU_MARGIN, 0);
        assert_eq!(card_step(need, after_load, None, Some(free)), CardStep::Load);
        assert_eq!(card_step(need, after_load, Some(5 * GB), Some(free)), CardStep::Run);
        // The chat model holds almost all: nothing loads, a loaded session goes.
        let full = room(24 * GB, 23 * GB, GPU_MARGIN, 0);
        assert_eq!(full, 0);
        assert_eq!(card_step(need, after_load, None, Some(full)), CardStep::Cpu);
        assert_eq!(card_step(need, after_load, Some(after_load), Some(full)), CardStep::Cpu);
        // The chat model came after the measurement: the session's pool (7 GB) makes the room again.
        let later = room(24 * GB, 22 * GB, GPU_MARGIN, 0) + GB / 2;
        assert_eq!(card_step(need, after_load, Some(7 * GB), Some(later)), CardStep::Load);
        // This app is about to load a model onto the card: its bytes are not free.
        assert_eq!(room(24 * GB, 2 * GB, GPU_MARGIN, 20 * GB), GB);
        // An integrated unit computes from main memory: no card room applies.
        assert_eq!(card_step(need, after_load, None, None), CardStep::Load);
        assert_eq!(card_step(need, after_load, Some(9 * GB), None), CardStep::Run);
    }

    /// What idle models of this app would have to give back: exactly the gap to a load (or a run on the held session),
    /// nothing where the passage runs anyway or no card room applies.
    #[test]
    fn the_room_lacks_exactly_the_gap_to_the_card() {
        let (after_load, need) = (GB, 3 * GB);
        assert_eq!(short_by(need, after_load, None, Some(10 * GB)), 0, "a free card");
        assert_eq!(short_by(need, after_load, None, Some(GB / 2)), need - GB / 2, "an idle chat model holds the card");
        assert_eq!(short_by(need, after_load, Some(2 * GB), Some(0)), GB, "the held session's own bytes count");
        assert_eq!(short_by(need, after_load, None, None), 0, "an integrated unit");
        for room in [0, GB / 3, GB, 2 * GB, 3 * GB] {
            for held in [None, Some(GB), Some(2 * GB)] {
                let gap = short_by(need, after_load, held, Some(room));
                assert_ne!(card_step(need, after_load, held, Some(room + gap)), CardStep::Cpu, "{room} {held:?}");
            }
        }
    }

    /// Room for a passage only with a fresh session: twice in a row, then the CPU until it fits.
    #[test]
    fn a_class_that_keeps_reloading_goes_to_the_cpu_while_room_is_short() {
        let mut n = 0;
        let mut steps = Vec::new();
        for _ in 0..4 {
            let (s, c) = without_churn(CardStep::Load, true, n);
            steps.push(s);
            n = c;
        }
        assert_eq!(steps, [CardStep::Load, CardStep::Load, CardStep::CpuKeep, CardStep::CpuKeep]);
        assert_eq!(without_churn(CardStep::Run, true, n), (CardStep::Run, 0), "room again: the card");
        assert_eq!(without_churn(CardStep::Load, false, 5), (CardStep::Load, 5), "a first load is no reload");
        assert_eq!(without_churn(CardStep::Cpu, true, 0).0, CardStep::Cpu);
    }

    /// A measurement cut short beside a chat model goes on once the next length fits again.
    #[test]
    fn a_short_measurement_goes_on_once_the_next_length_fits() {
        let need = CardNeed { after_load: GB, at: vec![(64, GB + (1 << 20)), (2048, 2 * GB)] };
        let wanted = 2 * GB + probe_growth(&[(64, 1 << 20), (2048, GB)], 4096, GB);
        assert!(!next_fits(Some(&need), GB, wanted - 1));
        assert!(next_fits(Some(&need), GB, wanted));
        // Nothing loaded: the model and its first run.
        assert!(!next_fits(None, GB, 2 * GB - 1));
        assert!(next_fits(None, GB, 2 * GB));
        assert!(next_fits(Some(&CardNeed::default()), GB, 2 * GB), "nothing measured: as nothing loaded");
    }

    #[test]
    fn the_need_comes_from_the_shortest_measured_length_not_below_the_passage() {
        let need = CardNeed { after_load: GB, at: vec![(64, GB + 10), (1024, 2 * GB), (4096, 5 * GB)] };
        assert_eq!(need_for(&need, 10), Some(GB + 10));
        assert_eq!(need_for(&need, 1024), Some(2 * GB));
        assert_eq!(need_for(&need, 1025), Some(5 * GB));
        assert_eq!(need_for(&need, 4097), None, "longer than any that fitted: the CPU");
        assert_eq!(need_for(&CardNeed::default(), 10), None);
    }

    /// The bound for the next length holds for any work memory `a·n + b·n²`, whether the pool keeps
    /// only the largest size or every one.
    #[test]
    fn the_next_length_is_bounded_from_the_measured_points() {
        let ladder = [63usize, 64, 128, 256, 512, 1024, 2048, 4096, 8192];
        // Whole bytes at the lengths fitted from (rounding to bytes would shift the fit by a few, which
        // the margin of the room covers many times over).
        for (a, b) in [(0.0, 1.0), (1.0, 0.0), (3.0, 0.25), (1e6, 0.5), (588_000.0, 0.0), (1e5, 50.0)] {
            let work = |n: usize| (a * n as f64 + b * (n * n) as f64).ceil() as u64;
            for keeps_all in [false, true] {
                let mut grown: Vec<(usize, u64)> = Vec::new();
                for &n in &ladder {
                    if let Some(&(_, before)) = grown.last() {
                        let bound = probe_growth(&grown, n, GB);
                        assert!(bound >= work(n), "{a} {b} {keeps_all}: {n}: {bound} < {}", work(n));
                        grown.push((n, if keeps_all { before + work(n) } else { work(n) }));
                    } else {
                        grown.push((n, work(n)));
                    }
                }
            }
        }
        assert_eq!(probe_growth(&[(63, 0)], 64, GB), GB, "no growth seen: the load's size");
        assert_eq!(probe_growth(&[(1024, 100)], 2048, GB), 400, "one point: the square");
    }

    /// The RX 7900 XTX beside another program's chat model (2026-12-09): 8 624 MB free after the
    /// session grew 1 205 MB by 2 048 tokens (its load 1 051 MB), growing about linearly. 4 096
    /// tokens must be measured (the square times two asked for 9 640 MB).
    #[test]
    fn the_pc_measures_4096_tokens_beside_the_chat_model() {
        const MB: u64 = 1 << 20;
        let grown = [(1024, 603 * MB), (2048, 1205 * MB)];
        let bound = probe_growth(&grown, 4096, 1051 * MB);
        assert!((2400 * MB..=8624 * MB).contains(&bound), "{} MB", bound / MB);
    }

    /// Without known room only the curve guards, with the measured scatter as leeway: a run just past a curve its
    /// points scatter around holds, one far past it spoils; with the room known, fitting in it decides.
    #[test]
    fn a_run_spoils_the_measurement_only_past_what_fitted() {
        let mb = 1u64 << 20;
        // Points off the square by about 2 % (counters' rounding): 1 % past the next bound is within that.
        let scattered = [(1024, 480 * mb), (2048, 1_960 * mb), (4096, 7_650 * mb)];
        let bound = probe_growth(&scattered[..2], 4096, 0);
        assert!(super::fit_scatter(&scattered) > 0.0);
        assert!(!grew_past(bound + bound / 200, bound, None, &scattered[..3]), "just past: kept");
        assert!(grew_past(bound * 2, bound, None, &scattered[..3]), "far past: not kept");
        assert!(grew_past(bound + 1, bound, None, &[]), "no scatter measured: the curve itself");
        assert!(!grew_past(7_712 * mb, 7_650 * mb, Some(23_000 * mb), &[]), "fitted the room (L4): kept");
        assert!(grew_past(7_712 * mb, 7_650 * mb, Some(7_700 * mb), &[]), "more than was free: not kept");
    }
}

