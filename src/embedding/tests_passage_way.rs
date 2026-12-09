//! The passage measurement's walk (`passage_way.rs`) with made-up units: times and vectors come
//! from the fakes, so the order of the runs, the limits, what stops and what is kept are checked
//! on every platform (the real DirectML way only runs on Windows).

use std::cell::RefCell;
use std::rc::Rc;

use super::passage_way::walk;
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

/// A made-up session on adapter `a`; while it lives its adapter is in `live`.
struct Session {
    a: u32,
    f: Fake,
    live: Rc<RefCell<Vec<u32>>>,
}

impl Drop for Session {
    fn drop(&mut self) {
        self.live.borrow_mut().retain(|x| *x != self.a);
    }
}

/// What a walk did besides its result: the CPU lengths run, every graphics call (adapter, tokens,
/// limit), the sessions alive at each load, those alive at the end (the winner's only), and the
/// length classes left to the CPU.
struct Seen {
    cpu: Vec<usize>,
    calls: Vec<(u32, usize, f64)>,
    alive_at_load: Vec<Vec<u32>>,
    alive_at_end: Vec<u32>,
    cpu_classes: Vec<usize>,
}

/// The walk over `ladder(8192)` with `units` (adapter index = position; `None` = does not load).
#[allow(clippy::type_complexity)]
fn walked(units: &[Option<Fake>], cpu_fails_at: &[usize]) -> (Result<(Option<(u32, usize)>, String, bool)>, Seen) {
    let cpu_runs = RefCell::new(Vec::new());
    let calls = RefCell::new(Vec::new());
    let live = Rc::new(RefCell::new(Vec::new()));
    let alive_at_load = RefCell::new(Vec::new());
    let adapters: Vec<(u32, String)> = (0..units.len() as u32).map(|i| (i, format!("unit {i}"))).collect();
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
            Ok(Session { a, f, live: live.clone() })
        },
        &mut |g: &Session, n, limit| {
            calls.borrow_mut().push((g.a, n, limit));
            if g.f.fail_at.contains(&n) {
                return Err(CoreError::Embedding("8007000E not enough memory".into()));
            }
            let ms = g.f.fixed + g.f.per * n as f64;
            Ok((ms <= limit).then(|| (ms, g.f.vector.clone())))
        },
    );
    let alive_at_end = live.borrow().clone();
    let cpu_classes = walked.as_ref().map(|w| w.cpu_classes.clone()).unwrap_or_default();
    let out = walked.map(|w| {
        if let Some((a, _, g)) = &w.chosen {
            assert_eq!(g.a, *a, "the chosen adapter's own session is kept");
        }
        (w.chosen.map(|(a, from, _)| (a, from)), w.reason, w.clean)
    });
    let seen = Seen { cpu: cpu_runs.into_inner(), calls: calls.into_inner(), alive_at_load: alive_at_load.into_inner(), alive_at_end, cpu_classes };
    (out, seen)
}

#[allow(clippy::type_complexity)]
fn run(units: &[Option<Fake>], cpu_fails_at: &[usize]) -> (Result<(Option<(u32, usize)>, String, bool)>, Vec<usize>, Vec<(u32, usize, f64)>) {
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

#[test]
fn of_two_adapters_the_one_that_saves_more_is_kept_with_its_session() {
    // The integrated unit wins only at the longest length and stops walking there; the card goes on.
    let (got, cpu, _) = run(&[card(1_000.0, 0.1), card(200.0, 0.01)], &[]);
    let (choice, reason, clean) = got.unwrap();
    assert_eq!((choice, clean), (Some((1, 4096)), true), "{reason}");
    assert_eq!(cpu, [63, 8192, 4096, 2048]);
    // Only the integrated unit is fast enough: kept although it stopped walking first.
    let (got, _, _) = run(&[card(1_000.0, 0.1), card(20_000.0, 1.0)], &[]);
    assert_eq!(got.unwrap().0, Some((0, 8192)));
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
    use super::passage_way::PassageEmbedder;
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
        vec![DxgiAdapter { index: 99, name: "none".into(), vendor_id: 0x1002, device_id: 0, subsys_id: 0, software: false, memory: 0, driver: String::new() }]
    };
    let seen = Arc::new(Mutex::new(Vec::new()));
    let s = seen.clone();
    let events: Events = Arc::new(move |e| s.lock().unwrap().push(e));
    let passages = PassageEmbedder::new(cpu.clone(), &model, adapters, Start::Measure, Some(events));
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
    assert_eq!(seen.alive_at_load, [Vec::<u32>::new(), vec![], vec![]], "each session is gone before the next loads, the winner's anew");
    assert_eq!(seen.alive_at_end, [0], "only the winner's fresh session lives on");
    assert!(seen.cpu_classes.is_empty(), "the failed lengths are below the start length");

    let (got, seen) = walked(&[card(3_000.0, 0.1), None, card(200.0, 0.01)], &[]);
    assert_eq!(got.unwrap().0, Some((2, 4096)));
    assert_eq!(seen.alive_at_load, [Vec::<u32>::new(), vec![], vec![], vec![]], "a losing session is dropped before the next loads");
    assert_eq!(seen.alive_at_end, [2]);
    let (got, seen) = walked(&[card(3_000.0, 0.1)], &[]);
    assert_eq!(got.unwrap().0, None);
    assert!(seen.alive_at_end.is_empty(), "the CPU: no session left on the card");
}

/// A failed length above the start length: its class goes to the CPU right away; the winner's
/// fresh session not loading after measuring leaves this load on the CPU, not clean.
#[test]
fn failed_classes_stay_on_the_cpu_and_a_winner_that_does_not_load_again_leaves_the_cpu() {
    let hole = Some(Fake { fixed: 1.0, per: 0.001, vector: SAME.to_vec(), fail_at: vec![4096] });
    let (got, seen) = walked(&[hole], &[]);
    assert_eq!(got.unwrap().0, Some((0, 64)));
    assert_eq!(seen.cpu_classes, [4096]);

    let loads = RefCell::new(0);
    let walked = walk(
        &ladder(8192),
        &[(0, "unit 0".into())],
        &mut |n| Ok((cpu_ms(n), SAME.to_vec())),
        &mut |_| {
            *loads.borrow_mut() += 1;
            if *loads.borrow() > 1 { Err(CoreError::Embedding("8007000E not enough memory".into())) } else { Ok(()) }
        },
        &mut |_: &(), n, limit| {
            let ms = 1.0 + 0.001 * n as f64;
            Ok((ms <= limit).then(|| (ms, SAME.to_vec())))
        },
    )
    .unwrap();
    assert!(walked.chosen.is_none() && !walked.clean, "{}", walked.reason);
    assert!(walked.reason.contains("load after measuring failed"), "{}", walked.reason);
}
