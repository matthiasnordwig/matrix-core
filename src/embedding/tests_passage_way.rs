//! The passage measurement's walk (`passage_way.rs`) with made-up units: times and vectors come
//! from the fakes, so the order of the runs, the limits, what stops and what is kept are checked
//! on every platform (the real DirectML way only runs on Windows).

use std::cell::RefCell;
use std::rc::Rc;

use super::passage_walk::walk;
use crate::compute::card_room::{room, CardNeed, CardNow, GPU_MARGIN};
use crate::compute::{graphics_limits, ladder, MIN_SPEEDUP};
use crate::{CoreError, Result};

/// A made-up graphics unit: `fixed` ms per call plus `per` ms per token; `vector` its output.
#[derive(Clone)]
struct Fake {
    fixed: f64,
    per: f64,
    vector: Vec<f32>,
    fail_at: Vec<usize>,
}

const SAME: [f32; 2] = [1.0, 0.0];

fn cpu_ms(n: usize) -> f64 {
    0.05 * n as f64 + 0.00004 * (n * n) as f64
}

/// A made-up session on adapter `a`; while it lives its adapter is in `live` and its memory in
/// `mem` (`held`: what its pool keeps).
struct Session {
    a: u32,
    f: Fake,
    live: Rc<RefCell<Vec<u32>>>,
    mem: Rc<RefCell<Memory>>,
    held: std::cell::Cell<u64>,
    shapes: RefCell<Vec<usize>>,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.live.borrow_mut().retain(|x| *x != self.a);
        self.mem.borrow_mut().own -= self.held.get();
    }
}

/// A made-up card: `total` bytes, `other` used by other programs (`other_after`: after that many
/// graphics calls, e.g. a chat model loading), a session taking `load` on loading and `work(n)`
/// more for each new length `n` it runs (its pool keeps every size); `peak`: the most in use at
/// once. `counters` false: none to read (no limits); `shared`: an integrated unit (no card room).
#[derive(Clone)]
struct Memory {
    total: u64,
    other: u64,
    other_after: Option<(usize, u64)>,
    load: u64,
    work: fn(usize) -> u64,
    counters: bool,
    shared: bool,
    own: u64,
    peak: u64,
    /// The session grew while the card was full (`total` less the margin).
    pushed: bool,
    /// Of `other`, this app's idle models: they give way when that covers what is missing.
    idle: u64,
    /// How often they gave way.
    freed: u32,
}

const GB: u64 = 1 << 30;

impl Memory {
    fn card(other: u64) -> Self {
        Memory { total: 24 * GB, other, other_after: None, load: GB, work: |n| (n * n) as u64 * 64, counters: true, shared: false, own: 0, peak: 0, pushed: false, idle: 0, freed: 0 }
    }

    fn none() -> Self {
        Memory { counters: false, ..Memory::card(0) }
    }

    fn take(&mut self, bytes: u64) {
        self.own += bytes;
        self.peak = self.peak.max(self.own + self.other);
        self.pushed |= bytes > 0 && self.own + self.other > self.total - GPU_MARGIN;
    }
}

/// What a walk did besides its result: the CPU lengths run, every graphics call (adapter, tokens,
/// limit), the sessions alive at each load, those alive at the end (none), the length classes
/// left to the CPU, the chosen adapter's measured memory and the card's.
struct Seen {
    cpu: Vec<usize>,
    calls: Vec<(u32, usize, f64)>,
    alive_at_load: Vec<Vec<u32>>,
    alive_at_end: Vec<u32>,
    cpu_classes: Vec<usize>,
    card_need: Option<CardNeed>,
    cramped: bool,
    outgrew: bool,
    mem: Memory,
}

type Out = Result<(Option<(u32, usize)>, String, bool)>;

/// The walk over `ladder(8192)` with `units` (adapter index = position; `None` = does not load).
fn walked(units: &[Option<Fake>], cpu_fails_at: &[usize]) -> (Out, Seen) {
    walked_on(units, cpu_fails_at, Memory::none())
}

/// [`walked`] on the made-up card `mem`.
fn walked_on(units: &[Option<Fake>], cpu_fails_at: &[usize], mem: Memory) -> (Out, Seen) {
    let cpu_runs = RefCell::new(Vec::new());
    let calls = RefCell::new(Vec::new());
    let live = Rc::new(RefCell::new(Vec::new()));
    let alive_at_load = RefCell::new(Vec::new());
    let mem = Rc::new(RefCell::new(mem));
    let adapters: Vec<(u32, String)> = (0..units.len() as u32).map(|i| (i, format!("unit {i}"))).collect();
    let load_need = mem.borrow().load;
    let walked = walk(
        &ladder(8192),
        &adapters,
        &mut |n| {
            cpu_runs.borrow_mut().push(n);
            if cpu_fails_at.contains(&n) {
                return Err(CoreError::Embedding("out of memory".into()));
            }
            Ok((cpu_ms(n), SAME.to_vec()))
        },
        &mut |a| {
            alive_at_load.borrow_mut().push(live.borrow().clone());
            let f = units[a as usize].clone().ok_or_else(|| CoreError::Embedding("no device".into()))?;
            live.borrow_mut().push(a);
            let load = mem.borrow().load;
            mem.borrow_mut().take(load);
            Ok(Session { a, f, live: live.clone(), mem: mem.clone(), held: std::cell::Cell::new(load), shapes: RefCell::new(Vec::new()) })
        },
        &mut |g: &Session, n, limit| {
            calls.borrow_mut().push((g.a, n, limit));
            let mut m = mem.borrow_mut();
            if !g.shapes.borrow().contains(&n) {
                g.shapes.borrow_mut().push(n);
                let more = (m.work)(n);
                m.take(more);
                g.held.set(g.held.get() + more);
            }
            drop(m);
            if g.f.fail_at.contains(&n) {
                return Err(CoreError::Embedding("8007000E not enough memory".into()));
            }
            let ms = g.f.fixed + g.f.per * n as f64;
            Ok((ms <= limit).then(|| (ms, g.f.vector.clone())))
        },
        &mut |_| {
            let mut m = mem.borrow_mut();
            if let Some((_, other)) = m.other_after.filter(|(after, _)| calls.borrow().len() >= *after) {
                m.other = other;
            }
            m.counters.then(|| CardNow { own: m.own, room: (!m.shared).then(|| room(m.total, m.own + m.other, GPU_MARGIN, 0)) })
        },
        &mut |_, missing| {
            let mut m = mem.borrow_mut();
            let covers = m.idle > 0 && m.idle >= missing;
            if covers {
                m.other -= m.idle;
                m.idle = 0;
                m.freed += 1;
            }
            covers
        },
        load_need,
    );
    let alive_at_end = live.borrow().clone();
    let cpu_classes = walked.as_ref().map(|w| w.cpu_classes.clone()).unwrap_or_default();
    let card_need = walked.as_ref().ok().and_then(|w| w.card_need.clone());
    let cramped = walked.as_ref().is_ok_and(|w| w.cramped);
    let outgrew = walked.as_ref().is_ok_and(|w| w.outgrew);
    let out = walked.map(|w| (w.chosen, w.reason, w.clean));
    let mem = mem.borrow().clone();
    let seen = Seen { cpu: cpu_runs.into_inner(), calls: calls.into_inner(), alive_at_load: alive_at_load.into_inner(), alive_at_end, cpu_classes, card_need, cramped, outgrew, mem };
    (out, seen)
}

#[allow(clippy::type_complexity)]
fn run(units: &[Option<Fake>], cpu_fails_at: &[usize]) -> (Out, Vec<usize>, Vec<(u32, usize, f64)>) {
    let (out, seen) = walked(units, cpu_fails_at);
    (out, seen.cpu, seen.calls)
}

fn card(fixed: f64, per: f64) -> Option<Fake> {
    Some(Fake { fixed, per, vector: SAME.to_vec(), fail_at: vec![] })
}

#[test]
fn no_adapter_measures_nothing() {
    let (got, cpu, calls) = run(&[], &[]);
    let (choice, _, clean) = got.unwrap();
    assert!(clean, "a result, not a failure");
    assert_eq!(choice, None);
    assert!(cpu.is_empty(), "nothing to compare with: the CPU does not run");
    assert!(calls.is_empty());
}

#[test]
fn a_card_faster_from_a_length_on_is_measured_down_to_where_it_loses() {
    let (got, cpu, calls) = run(&[card(200.0, 0.01)], &[]);
    let (choice, reason, clean) = got.unwrap();
    assert_eq!(choice, Some((0, 4096)), "{reason}");
    assert!(clean);
    assert_eq!(cpu, [63, 8192, 4096, 2048], "warm-up below the shortest length; the CPU stops with the last adapter");
    let lengths: Vec<usize> = calls.iter().map(|c| c.1).collect();
    assert_eq!(lengths, [63, 8192, 4096, 2048], "warm-up (its shape fused), then down to the first length it loses at");
    let (first, _) = graphics_limits(cpu_ms(8192));
    assert_eq!(calls[0].2, first, "the warm-up may take a few CPU times (DirectML fuses its graph)");
    for &(_, n, limit) in &calls[1..] {
        assert!((limit - cpu_ms(n) / MIN_SPEEDUP).abs() < 1e-9, "a timed run stops where it could no longer win ({n})");
    }
}

#[test]
fn a_slower_card_costs_one_length_only() {
    let (got, cpu, calls) = run(&[card(3_000.0, 0.1)], &[]);
    let (choice, _, clean) = got.unwrap();
    assert!(clean, "a result, not a failure");
    assert_eq!(choice, None, "too slow is a result");
    assert_eq!(cpu, [63, 8192]);
    assert_eq!(calls.len(), 2);
}

#[test]
fn a_card_with_other_vectors_is_never_chosen() {
    let wrong = Some(Fake { fixed: 1.0, per: 0.001, vector: vec![0.0, 1.0], fail_at: vec![] });
    let (got, _, calls) = run(&[wrong], &[]);
    let (choice, reason, clean) = got.unwrap();
    assert_eq!(choice, None, "{reason}");
    assert!(clean, "other vectors are a result, not a failure");
    assert_eq!(calls.len(), 2, "stopped at the first length");
}

/// Graphics unit first: a card that does not load is not measured (with no card loaded the CPU
/// does not run at all); a failed run is no result — the card is measured on and takes those
/// lengths, as long as it gave the CPU's vectors at a timed length. Such a measurement is not
/// clean (the caller holds it for the running program only).
#[test]
fn a_failed_run_is_no_reason_for_the_cpu() {
    let (got, cpu, calls) = run(&[None], &[]);
    let (choice, reason, clean) = got.unwrap();
    assert_eq!((choice, clean), (None, false));
    assert!(reason.contains("load failed"), "{reason}");
    assert!(cpu.is_empty() && calls.is_empty(), "no card loaded: nothing measured");

    let (got, cpu, _) = run(&[None, card(200.0, 0.01)], &[]);
    let (choice, _, clean) = got.unwrap();
    assert_eq!((choice, clean), (Some((1, 4096)), false), "the card that loads is measured; one failed");
    assert_eq!(cpu, [63, 8192, 4096, 2048]);

    let fails = |at: Vec<usize>| Some(Fake { fixed: 1.0, per: 0.001, vector: SAME.to_vec(), fail_at: at });
    let (got, _, calls) = run(&[fails(vec![1024])], &[]);
    let (choice, reason, clean) = got.unwrap();
    assert_eq!((choice, clean), (Some((0, 64)), false), "measured on past the failure: {reason}");
    assert_eq!(calls.last().map(|c| c.1), Some(64));
    let (choice, _, clean) = run(&[fails(vec![8192])], &[]).0.unwrap();
    assert_eq!((choice, clean), (Some((0, 64)), false), "failing at the longest input: still the card");

    let timed: Vec<usize> = ladder(8192);
    let (choice, reason, clean) = run(&[fails(timed.clone())], &[]).0.unwrap();
    assert_eq!((choice, clean), (None, false), "only the short first run computed: {reason}");
    let mut everywhere = timed;
    everywhere.push(63);
    let (choice, reason, clean) = run(&[fails(everywhere)], &[]).0.unwrap();
    assert_eq!((choice, clean), (None, false), "the card computed nothing: the CPU; {reason}");
    let wrong_first = Some(Fake { fixed: 1.0, per: 0.001, vector: vec![0.0, 1.0], fail_at: ladder(8192) });
    assert_eq!(run(&[wrong_first], &[]).0.unwrap().0, None, "other vectors in the first run: the CPU");
}

/// The card must agree to the bound paired devices must meet, not only to the image encoder's.
#[test]
fn passages_need_the_bound_of_paired_devices() {
    let close = Some(Fake { fixed: 1.0, per: 0.001, vector: vec![1.0, 0.005], fail_at: vec![] }); // cosine ~0.9999875
    assert_eq!(run(&[close], &[]).0.unwrap().0, None);
}

/// The adapter with the most own memory comes first (`PassageEmbedder::measure`); once it beats
/// the CPU the next one (an integrated unit) is not measured at all.
#[test]
fn a_second_adapter_is_measured_only_where_the_first_lost() {
    let (got, cpu, calls) = run(&[card(200.0, 0.01), card(1_000.0, 0.1)], &[]);
    let (choice, reason, clean) = got.unwrap();
    assert_eq!((choice, clean), (Some((0, 4096)), true), "{reason}");
    assert!(reason.contains("adapter 1 (unit 1): not measured"), "{reason}");
    assert!(calls.iter().all(|c| c.0 == 0), "the integrated unit does not run");
    assert_eq!(cpu, [63, 8192, 4096, 2048]);
    // The card loses at the longest length: the integrated unit is measured and kept.
    let (got, _, calls) = run(&[card(20_000.0, 1.0), card(1_000.0, 0.1)], &[]);
    assert_eq!(got.unwrap().0, Some((1, 8192)));
    assert!(calls.iter().any(|c| c.0 == 1));
}

/// A CPU failure leaves that length uncompared, not the measurement; only a CPU that answers at
/// no length ends it (an error: this load stays on the CPU, unkept).
#[test]
fn a_cpu_failure_while_measuring_skips_that_length() {
    let (got, cpu, calls) = run(&[card(200.0, 0.01)], &[4096]);
    let (choice, reason, clean) = got.unwrap();
    assert_eq!((choice, clean), (Some((0, 8192)), false), "{reason}");
    assert_eq!(cpu, [63, 8192, 4096, 2048]);
    assert!(!calls.iter().any(|c| c.1 == 4096), "the card does not run where nothing compares");
    let (got, _, _) = run(&[card(1.0, 0.001)], &[8192, 4096]);
    assert_eq!(got.unwrap().0, Some((0, 64)), "the first length the CPU answers at bounds the first run");
    assert!(run(&[card(200.0, 0.01)], &ladder(8192)).0.is_err());
}

/// The real search model (folder in `MATRIX_SEARCH_MODEL`, EmbeddingGemma 2): passages on the
/// measured way give the CPU's vectors (questions' session), short and long. With DirectML
/// adapters (Windows) the first passage measures them; elsewhere a made-up adapter 99, which does
/// not load, must leave the CPU without measuring, not clean.
#[test]
#[ignore]
fn real_model_passages_match_the_cpu_on_the_measured_way() {
    use std::sync::{Arc, Mutex};

    use super::graphics_way::{Events, Start, WayEvent};
    use super::onnx::OrtEmbedder;
    use super::passage_way::{CardModels, PassageEmbedder};
    use crate::compute::dxgi::{self, DxgiAdapter};
    use crate::compute::MIN_COSINE;
    use crate::embedding::QueryEmbedder;
    use crate::models::{EmbeddingModel, ModelKind};

    let Ok(dir) = std::env::var("MATRIX_SEARCH_MODEL") else {
        eprintln!("skipped: set MATRIX_SEARCH_MODEL");
        return;
    };
    let path = |f: &str| Some(std::path::Path::new(&dir).join(f).to_string_lossy().into_owned());
    let model = EmbeddingModel {
        id: 1,
        identifier: "test".into(),
        kind: ModelKind::LocalOnnx,
        model_path: path("model.onnx"),
        tokenizer_path: path("tokenizer.json"),
        api_config: None,
        execution_provider: None,
        is_matryoshka: true,
        native_dim: 768,
        default_dim: 768,
        normalize: true,
        created_at: 0,
        tpm_limit: None,
        rpm_limit: None,
        max_concurrency: 1,
        query_prefix: None,
        document_prefix: None,
        vision_model_path: None,
    };
    let cpu = Arc::new(OrtEmbedder::load(&model).unwrap());
    let real = dxgi::candidates(cfg!(windows), true, &dxgi::adapters());
    let measured_for_real = !real.is_empty();
    let adapters = if measured_for_real {
        real
    } else {
        vec![DxgiAdapter { index: 99, name: "none".into(), vendor_id: 0x1002, device_id: 0, subsys_id: 0, software: false, memory: 0, luid: 0, driver: String::new() }]
    };
    let seen = Arc::new(Mutex::new(Vec::new()));
    let s = seen.clone();
    let events: Events = Arc::new(move |e| s.lock().unwrap().push(e));
    let passages = PassageEmbedder::new(cpu.clone(), &model, adapters, Start::Measure, None, CardModels { planned: Box::new(|| 0), idle_on: Box::new(|_| 0), free_idle: Box::new(|_, _| false) }, Some(events));
    let line = "fn main() { let total: u64 = (1..=10).map(|x| x * x).sum(); println!(\"{total}\"); }\n";
    for text in ["Kurze Passage über Kreditrisiken.".to_string(), line.repeat(20), line.repeat(200)] {
        let want = cpu.embed_query(&model, &text).unwrap();
        let got = passages.embed(&text).unwrap();
        let cos: f32 = want.iter().zip(&got).map(|(a, b)| a * b).sum();
        eprintln!("{} chars: cosine {cos:.7}, way {:?}", text.len(), passages.graphics());
        assert!(cos >= MIN_COSINE, "{} chars: cosine {cos}", text.len());
        if passages.graphics().is_none() {
            assert_eq!(want, got, "on the CPU the very same vector");
        }
    }
    let seen = seen.lock().unwrap();
    eprintln!("events: {seen:?}");
    match &seen[..] {
        [WayEvent::Chosen { clean, adapter, .. }] if !measured_for_real => assert!(!*clean && adapter.is_none(), "adapter 99 does not load"),
        [WayEvent::Chosen { .. }, ..] => {}
        other => panic!("the first passage measures: {other:?}"),
    }
}

/// The L4 in a VM: one card listed as two adapters (`dxgi::candidates` measures it once; here
/// both get through), faster with the CPU's vectors at 8 192 tokens, out of graphics memory at
/// every shorter length: the card from 8 192 tokens, not the CPU. One adapter after the other,
/// each session dropped before the next loads, at the end only the winner's, loaded anew.
#[test]
fn out_of_graphics_memory_below_a_won_length_keeps_the_card_from_there() {
    let below: Vec<usize> = ladder(8192).into_iter().skip(1).collect();
    let l4 = || Some(Fake { fixed: 1.0, per: 0.03, vector: SAME.to_vec(), fail_at: below.clone() });
    let (got, seen) = walked(&[l4(), l4()], &[]);
    let (choice, reason, clean) = got.unwrap();
    assert_eq!((choice, clean), (Some((0, 8192)), false), "{reason}");
    assert!(reason.contains("not enough memory"), "{reason}");
    assert_eq!(seen.alive_at_load, [Vec::<u32>::new()], "the second listing of the card is not measured once the first wins");
    assert!(seen.alive_at_end.is_empty(), "the winner's session loads with its first passage");
    assert!(seen.cpu_classes.is_empty(), "the failed lengths are below the start length");

    let (got, seen) = walked(&[card(3_000.0, 0.1), None, card(200.0, 0.01)], &[]);
    assert_eq!(got.unwrap().0, Some((2, 4096)));
    assert_eq!(seen.alive_at_load, [Vec::<u32>::new(), vec![], vec![]], "a losing session is dropped before the next loads");
    assert!(seen.alive_at_end.is_empty());
    let (got, seen) = walked(&[card(3_000.0, 0.1)], &[]);
    assert_eq!(got.unwrap().0, None);
    assert!(seen.alive_at_end.is_empty(), "the CPU: no session left on the card");
}

/// A failed length above the start length: its class goes to the CPU right away.
#[test]
fn failed_classes_stay_on_the_cpu() {
    let hole = Some(Fake { fixed: 1.0, per: 0.001, vector: SAME.to_vec(), fail_at: vec![4096] });
    let (got, seen) = walked(&[hole], &[]);
    assert_eq!(got.unwrap().0, Some((0, 64)));
    assert_eq!(seen.cpu_classes, [4096]);
}

/// Measuring pushes nothing off the card: in use at once never more than the card less the margin,
/// with the card free, a chat model on it, one coming while measuring; nothing loads where the
/// model does not fit. Lengths that did not fit are not measured and stay with the CPU.
#[test]
fn measuring_pushes_no_other_model_off_the_card() {
    let fast = || card(20.0, 0.01);
    let limit = 24 * GB - GPU_MARGIN;
    for other in [0, 10 * GB, 18 * GB, 20 * GB, 21 * GB, 22 * GB, 22 * GB + GB / 2, 23 * GB] {
        for arrives in [None, Some((3, 21 * GB)), Some((6, 22 * GB))] {
            let mem = Memory { other_after: arrives, ..Memory::card(other) };
            let (got, seen) = walked_on(&[fast()], &[], mem);
            let (choice, reason, _) = got.unwrap();
            let m = &seen.mem;
            assert!(!m.pushed, "{other} {arrives:?}: grew to {} GB in use; {reason}", m.peak as f64 / GB as f64);
            if arrives.is_none() {
                assert!(m.peak <= limit.max(other), "{other}: {} GB in use; {reason}", m.peak as f64 / GB as f64);
            }
            let measured = seen.card_need.as_ref().map_or(0, |n| n.at.last().map_or(0, |l| l.0));
            if let Some((_, from)) = choice {
                assert!(from <= measured, "{other}: only measured lengths go to the card; {reason}");
            }
        }
    }
    // Free: every length measured once (the memory runs are the timed ones).
    let (got, seen) = walked_on(&[fast()], &[], Memory::card(2 * GB));
    assert_eq!(got.unwrap().0, Some((0, 512)));
    let lengths: Vec<usize> = seen.calls.iter().map(|c| c.1).collect();
    assert_eq!(lengths, [63, 64, 128, 256, 512, 1024, 2048, 4096, 8192]);
    assert!(!seen.cramped, "everything fitted: kept");
    let need = seen.card_need.unwrap();
    assert_eq!(need.after_load, GB);
    assert_eq!(need.at.iter().map(|x| x.0).collect::<Vec<_>>(), [64, 128, 256, 512, 1024, 2048, 4096, 8192]);
    // A chat model holds 20 GB: up to 4 096 tokens fit, longer is not run.
    let (got, seen) = walked_on(&[fast()], &[], Memory::card(20 * GB));
    let (choice, reason, clean) = got.unwrap();
    assert_eq!((choice, clean), (Some((0, 512)), true), "{reason}");
    assert!(seen.calls.iter().all(|c| c.1 <= 4096), "{reason}");
    assert!(reason.contains("8192 tokens may need"), "{reason}");
    assert!(seen.cramped, "cut short by the room: held for this run, not kept");
    assert_eq!(seen.cpu, [63, 8192, 4096, 2048, 1024, 512, 256], "the CPU only where the card may take passages, down to its loss");
    // Almost all: the model itself does not fit, nothing loads.
    let (got, seen) = walked_on(&[fast()], &[], Memory::card(22 * GB + GB / 2));
    let (choice, reason, clean) = got.unwrap();
    assert_eq!((choice, clean), (None, true), "{reason}");
    assert!(seen.alive_at_load.is_empty() && seen.calls.is_empty(), "{reason}");
    assert!(seen.cramped, "the card lost only for want of room: not kept");
    assert!(!walked(&[fast()], &[]).1.cramped, "no counters: nothing cut short");
}

/// A run kept from the memory's walk that is over the timed limit still has its vectors checked:
/// other vectors there put the adapter out, not only \"too slow\".
#[test]
fn a_run_over_the_time_limit_still_has_its_vectors_checked() {
    let slow_and_wrong = Some(Fake { fixed: 3_000.0, per: 0.1, vector: vec![0.0, 1.0], fail_at: vec![] });
    let (got, _) = walked_on(&[slow_and_wrong], &[], Memory::card(0));
    let (choice, reason, _) = got.unwrap();
    assert_eq!(choice, None);
    assert!(reason.contains("other vectors at 8192 tokens"), "{reason}");
}

/// The RX 7900 XTX (2026-12-09): 24 516 MB, another program's chat model and the desktop 12 613 MB,
/// the session 1 051 MB after loading and growing about linearly (1 205 MB by 2 048 tokens; here a
/// pool keeping every size). 4 096 and 8 192 tokens are measured, nothing pushed off.
#[test]
fn the_pc_beside_a_chat_model_measures_the_long_lengths() {
    const MB: u64 = 1 << 20;
    let mem = Memory { total: 24_516 * MB, other: 12_613 * MB, load: 1051 * MB, work: |n| n as u64 * 304_000, ..Memory::card(0) };
    let (got, seen) = walked_on(&[card(20.0, 0.01)], &[], mem);
    let (choice, reason, _) = got.unwrap();
    assert!(choice.is_some(), "{reason}");
    let measured: Vec<usize> = seen.card_need.unwrap().at.iter().map(|x| x.0).collect();
    assert!(measured.contains(&4096) && measured.contains(&8192), "{measured:?}; {reason}");
    assert!(!seen.mem.pushed && !seen.cramped, "{reason}");
}

/// The load's pool takes the short runs (no growth seen), then every run from 1 024 tokens adds 3 GB: 1 024 grew past
/// its bound (the load's size) but fitted the room, so nothing was pushed off and the walk goes on (not `outgrew`). The
/// card does run short later, and rightly so: after 4 096 tokens 9 GB are held and 11 GB free, and 8 192 would need at
/// least another 3 GB in this series and up to 24 GB by the curve through the measured growth — that length is left
/// out (`cramped`, held for this program run: it says what fitted now).
#[test]
fn a_run_past_its_bound_that_fitted_the_room_holds() {
    let mem = Memory { work: |n| if n < 1024 { 0 } else { 3 * GB }, ..Memory::card(2 * GB) };
    let (got, seen) = walked_on(&[card(20.0, 0.01)], &[], mem);
    let (_, reason, _) = got.unwrap();
    assert!(!reason.contains("more than the"), "{reason}");
    assert!(seen.calls.iter().any(|c| c.1 == 4096), "longer lengths measured: {reason}");
    assert!(reason.contains("8192 tokens may need"), "{reason}");
    assert!(!seen.outgrew && !seen.mem.pushed && seen.cramped, "{reason}");
}

/// Growth of a length run so far, as the walk records it: what every run since the load added (the fake keeps it all).
fn grown_up_to(work: fn(usize) -> u64, lengths: &[usize]) -> Vec<(usize, u64)> {
    let mut sum = 0;
    lengths.iter().map(|&n| { sum += work(n); (n, sum) }).collect()
}

/// L4 (24 GB, 2026-12-09): 8 192 tokens grew 7,712 MB against 7,650 MB expected (+0.8 %) with far more free; that
/// measurement was held for one program run only and every start measured again. Here the growth at 8 192 is the bound
/// plus 0.8 %: nothing was pushed off, nothing cut short — a clean measurement services keep across program runs
/// (`compute_choice/measured.rs`: kept unless `outgrew` or `cramped`).
#[test]
fn a_run_just_past_its_bound_with_room_to_spare_is_kept() {
    fn quadratic(n: usize) -> u64 {
        (n * n) as u64 * 85
    }
    fn l4(n: usize) -> u64 {
        if n < 8192 {
            return quadratic(n);
        }
        let mut lengths = vec![63];
        lengths.extend(ladder(4096).into_iter().rev());
        let bound = crate::compute::card_room::probe_growth(&grown_up_to(quadratic, &lengths), 8192, GB);
        bound + bound / 125
    }
    let mem = Memory { work: l4, ..Memory::card(2 * GB) };
    let (got, seen) = walked_on(&[card(20.0, 0.01)], &[], mem);
    let (_, reason, _) = got.unwrap();
    let at = seen.card_need.as_ref().unwrap().at.clone();
    let held = |n| at.iter().find(|x| x.0 == n).map(|x| x.1).unwrap_or_else(|| panic!("{n} not measured: {reason}"));
    let grown: Vec<(usize, u64)> = at.iter().filter(|x| x.0 < 8192).map(|&(n, h)| (n, h - GB)).collect();
    let bound = crate::compute::card_room::probe_growth(&grown, 8192, GB);
    assert!(held(8192) - held(4096) > bound, "the series is past its bound at 8192: {reason}");
    assert!(!seen.outgrew && !seen.cramped && !seen.mem.pushed, "{reason}");
}

/// The jump at 1 024 tokens is larger than the room the card had: something was pushed off, that length is kept,
/// longer ones are not measured, and the measurement holds for this program run only.
#[test]
fn a_run_grown_past_the_room_stops_the_longer_lengths() {
    let mem = Memory { work: |n| if n < 1024 { 0 } else { 6 * GB }, ..Memory::card(20 * GB) };
    let (got, seen) = walked_on(&[card(20.0, 0.01)], &[], mem);
    let (_, reason, _) = got.unwrap();
    assert!(reason.contains("1024 tokens grew 6144 MB, more than the 1024 MB expected"), "{reason}");
    assert!(seen.calls.iter().all(|c| c.1 <= 1024), "{reason}");
    assert_eq!(seen.card_need.unwrap().at.last().map(|x| x.0), Some(1024));
    assert!(seen.outgrew, "{reason}");
}

/// An integrated unit computes from main memory: no card room, every length measured.
#[test]
fn an_integrated_unit_has_no_card_room() {
    let (got, seen) = walked_on(&[card(20.0, 0.01)], &[], Memory { shared: true, ..Memory::card(23 * GB) });
    assert_eq!(got.unwrap().0, Some((0, 512)));
    assert_eq!(seen.card_need.unwrap().at.len(), 8, "its memory measured all the same");
}

/// This app's idle chat model gives way to the measurement only where the passages do not fit without and do with it:
/// a free card, a chat model that fits beside, one too small to make the difference and an integrated unit free
/// nothing; an idle one holding almost all goes, and every length is measured without pushing anything off.
#[test]
fn an_idle_chat_model_gives_way_only_where_the_passages_then_fit() {
    let fast = || card(20.0, 0.01);
    let idle = |other: u64, idle: u64| Memory { idle, ..Memory::card(other) };
    // Almost all held by an idle chat model: it goes, the long lengths are measured.
    let (got, seen) = walked_on(&[fast()], &[], idle(22 * GB + GB / 2, 22 * GB));
    let (choice, reason, _) = got.unwrap();
    assert_eq!((choice, seen.mem.freed), (Some((0, 512)), 1), "{reason}");
    assert_eq!(seen.card_need.unwrap().at.len(), 8, "{reason}");
    assert!(!seen.cramped && !seen.mem.pushed, "{reason}");
    // A free card, or a chat model that fits beside the passages: nothing freed.
    for other in [2 * GB, 10 * GB] {
        let (_, seen) = walked_on(&[fast()], &[], idle(other, other));
        assert_eq!((seen.mem.freed, seen.cramped), (0, false), "{other}");
    }
    // The chat model answers (not idle), or what is idle would not make the room: nothing freed, the CPU's.
    for (other, spare) in [(22 * GB + GB / 2, 0), (22 * GB + GB / 2, GB / 4)] {
        let (got, seen) = walked_on(&[fast()], &[], idle(other, spare));
        assert_eq!((got.unwrap().0, seen.mem.freed), (None, 0));
        assert!(seen.cramped);
    }
    // An integrated unit computes from main memory: no card room, nothing to free.
    let (_, seen) = walked_on(&[fast()], &[], Memory { shared: true, ..idle(23 * GB, 23 * GB) });
    assert_eq!(seen.mem.freed, 0);
}
