//! The passage measurement's walk (`passage_way.rs`) with made-up units: times and vectors come
//! from the fakes, so the order of the runs, the limits, what stops and what is kept are checked
//! on every platform (the real DirectML way only runs on Windows).

use std::cell::RefCell;

use super::passage_way::walk;
use crate::compute::{graphics_limits, ladder, MIN_SPEEDUP};
use crate::{CoreError, Result};

/// A made-up graphics unit: `fixed` ms per call plus `per` ms per token; `vector` its output.
#[derive(Clone)]
struct Fake {
    fixed: f64,
    per: f64,
    vector: Vec<f32>,
    fail_at: Option<usize>,
}

const SAME: [f32; 2] = [1.0, 0.0];

fn cpu_ms(n: usize) -> f64 {
    0.05 * n as f64 + 0.00004 * (n * n) as f64
}

/// The walk over `ladder(8192)` with `units` (adapter index = position; `None` = does not load);
/// also the CPU lengths run and every graphics call (adapter, tokens, limit).
#[allow(clippy::type_complexity)]
fn run(units: &[Option<Fake>], cpu_fails_at: Option<usize>) -> (Result<(Option<(u32, usize)>, String, bool)>, Vec<usize>, Vec<(u32, usize, f64)>) {
    let cpu_runs = RefCell::new(Vec::new());
    let calls = RefCell::new(Vec::new());
    let adapters: Vec<(u32, String)> = (0..units.len() as u32).map(|i| (i, format!("unit {i}"))).collect();
    let walked = walk(
        &ladder(8192),
        &adapters,
        &mut |n| {
            cpu_runs.borrow_mut().push(n);
            if cpu_fails_at == Some(n) {
                return Err(CoreError::Embedding("out of memory".into()));
            }
            Ok((cpu_ms(n), SAME.to_vec()))
        },
        &mut |a| units[a as usize].clone().map(|f| (a, f)).ok_or_else(|| CoreError::Embedding("no device".into())),
        &mut |(a, f): &(u32, Fake), n, limit| {
            calls.borrow_mut().push((*a, n, limit));
            if f.fail_at == Some(n) {
                return Err(CoreError::Embedding("device lost".into()));
            }
            let ms = f.fixed + f.per * n as f64;
            Ok((ms <= limit).then(|| (ms, f.vector.clone())))
        },
    );
    let out = walked.map(|w| {
        if let Some((a, _, g)) = &w.chosen {
            assert_eq!(g.0, *a, "the chosen adapter's own session is kept");
        }
        (w.chosen.map(|(a, from, _)| (a, from)), w.reason, w.clean)
    });
    (out, cpu_runs.into_inner(), calls.into_inner())
}

fn card(fixed: f64, per: f64) -> Option<Fake> {
    Some(Fake { fixed, per, vector: SAME.to_vec(), fail_at: None })
}

#[test]
fn no_adapter_measures_nothing() {
    let (got, cpu, calls) = run(&[], None);
    let (choice, _, clean) = got.unwrap();
    assert!(clean, "a result, not a failure");
    assert_eq!(choice, None);
    assert!(cpu.is_empty(), "nothing to compare with: the CPU does not run");
    assert!(calls.is_empty());
}

#[test]
fn a_card_faster_from_a_length_on_is_measured_down_to_where_it_loses() {
    let (got, cpu, calls) = run(&[card(200.0, 0.01)], None);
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
    let (got, cpu, calls) = run(&[card(3_000.0, 0.1)], None);
    let (choice, _, clean) = got.unwrap();
    assert!(clean, "a result, not a failure");
    assert_eq!(choice, None, "too slow is a result");
    assert_eq!(cpu, [63, 8192]);
    assert_eq!(calls.len(), 2);
}

#[test]
fn a_card_with_other_vectors_is_never_chosen() {
    let wrong = Some(Fake { fixed: 1.0, per: 0.001, vector: vec![0.0, 1.0], fail_at: None });
    let (got, _, calls) = run(&[wrong], None);
    let (choice, reason, clean) = got.unwrap();
    assert_eq!(choice, None, "{reason}");
    assert!(clean, "other vectors are a result, not a failure");
    assert_eq!(calls.len(), 2, "stopped at the first length");
}

/// A card that does not load or fails to run counts as not winning, and the measurement is not
/// clean (the caller keeps it only for the running program); with no card loaded the CPU does not
/// run at all.
#[test]
fn load_and_run_failures_count_as_not_winning() {
    let (got, cpu, calls) = run(&[None], None);
    let (choice, reason, clean) = got.unwrap();
    assert_eq!((choice, clean), (None, false));
    assert!(reason.contains("load failed"), "{reason}");
    assert!(cpu.is_empty() && calls.is_empty(), "no card loaded: nothing measured");

    let (got, cpu, _) = run(&[None, card(200.0, 0.01)], None);
    let (choice, _, clean) = got.unwrap();
    assert_eq!((choice, clean), (Some((1, 4096)), false), "the card that loads is measured; one failed");
    assert_eq!(cpu, [63, 8192, 4096, 2048]);

    let failing = Some(Fake { fixed: 1.0, per: 0.001, vector: SAME.to_vec(), fail_at: Some(1024) });
    let (got, _, _) = run(&[failing], None);
    let (choice, reason, clean) = got.unwrap();
    assert_eq!((choice, clean), (Some((0, 2048)), false), "the lengths it won above the failure: {reason}");
    let out_of_memory = Some(Fake { fixed: 1.0, per: 0.001, vector: SAME.to_vec(), fail_at: Some(8192) });
    let (choice, _, clean) = run(&[out_of_memory], None).0.unwrap();
    assert_eq!((choice, clean), (None, false), "failing at the longest input: the CPU, not clean");
}

/// The card must agree to the bound paired devices must meet, not only to the image encoder's.
#[test]
fn passages_need_the_bound_of_paired_devices() {
    let close = Some(Fake { fixed: 1.0, per: 0.001, vector: vec![1.0, 0.005], fail_at: None }); // cosine ~0.9999875
    assert_eq!(run(&[close], None).0.unwrap().0, None);
}

#[test]
fn of_two_adapters_the_one_that_saves_more_is_kept_with_its_session() {
    // The integrated unit wins only at the longest length and stops walking there; the card goes on.
    let (got, cpu, _) = run(&[card(1_000.0, 0.1), card(200.0, 0.01)], None);
    let (choice, reason, clean) = got.unwrap();
    assert_eq!((choice, clean), (Some((1, 4096)), true), "{reason}");
    assert_eq!(cpu, [63, 8192, 4096, 2048]);
    // Only the integrated unit is fast enough: kept although it stopped walking first.
    let (got, _, _) = run(&[card(1_000.0, 0.1), card(20_000.0, 1.0)], None);
    assert_eq!(got.unwrap().0, Some((0, 8192)));
}

#[test]
fn a_cpu_failure_while_measuring_is_an_error() {
    let (got, _, _) = run(&[card(200.0, 0.01)], Some(4096));
    assert!(got.is_err());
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
        vec![DxgiAdapter { index: 99, name: "none".into(), vendor_id: 0x1002, software: false, memory: 0, driver: String::new() }]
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
