use super::*;

fn gpu(name: &str, integrated: bool) -> Gpu {
    Gpu { name: name.into(), integrated, memory_total: 8 << 30, driver: "1.0".into() }
}

#[test]
fn rule_without_a_test() {
    assert_eq!(gguf_verdict(true, &[], None), Verdict::Use(Unit::Gpu, "Metal"));
    assert!(matches!(gguf_verdict(false, &[], Some(Fit::All)), Verdict::Use(Unit::Cpu, _)));
    let card = [gpu("Radeon RX 7900 XTX", false)];
    assert!(matches!(gguf_verdict(false, &card, Some(Fit::All)), Verdict::Use(Unit::Gpu, _)));
    assert!(matches!(gguf_verdict(false, &card, None), Verdict::Use(Unit::Gpu, _)));
    assert!(matches!(gguf_verdict(false, &card, Some(Fit::Nothing)), Verdict::Use(Unit::Cpu, _)));
}

#[test]
fn unclear_cases_get_a_test() {
    let card = [gpu("Radeon RX 7900 XTX", false)];
    assert!(matches!(gguf_verdict(false, &card, Some(Fit::Part)), Verdict::Probe(_)));
    let igpu = [gpu("Radeon(TM) Graphics", true)];
    assert!(matches!(gguf_verdict(false, &igpu, Some(Fit::All)), Verdict::Probe(_)));
    // An integrated unit beside a card: llama.cpp uses only the card.
    let both = [gpu("Radeon(TM) Graphics", true), gpu("Radeon RX 7900 XTX", false)];
    assert!(matches!(gguf_verdict(false, &both, Some(Fit::All)), Verdict::Use(Unit::Gpu, _)));
}

#[test]
fn judge_errs_towards_the_cpu() {
    let t = |ms| Some(Timing { ms });
    assert_eq!(judge(&Probe { gpu: None, cpu: t(100.0), agree: true }).0, Unit::Cpu);
    assert_eq!(judge(&Probe { gpu: t(10.0), cpu: t(100.0), agree: false }).0, Unit::Cpu);
    assert_eq!(judge(&Probe { gpu: t(80.0), cpu: t(100.0), agree: true }).0, Unit::Cpu);
    assert_eq!(judge(&Probe { gpu: t(50.0), cpu: t(100.0), agree: true }).0, Unit::Gpu);
    assert_eq!(judge(&Probe { gpu: t(50.0), cpu: None, agree: true }).0, Unit::Gpu);
}

#[test]
fn cpu_stops_once_clearly_slower() {
    // 64 of 256 tokens in 400 ms → about 1600 ms projected; graphics took 500 ms.
    assert!(cpu_clearly_slower(400.0, 64, 256, 500.0));
    assert!(!cpu_clearly_slower(300.0, 64, 256, 500.0));
    assert!(!cpu_clearly_slower(0.0, 0, 256, 500.0));
}

#[test]
fn key_changes_with_device_driver_model_and_build() {
    let a = probe_key("chat", "/m/Qwen3-4B.gguf", 100, &[gpu("iGPU", true)], "0.2.7");
    assert_eq!(a, probe_key("chat", r"C:\m\Qwen3-4B.gguf", 100, &[gpu("iGPU", true)], "0.2.7"));
    let mut newer = gpu("iGPU", true);
    newer.driver = "2.0".into();
    assert_ne!(a, probe_key("chat", "/m/Qwen3-4B.gguf", 100, &[newer], "0.2.7"));
    assert_ne!(a, probe_key("chat", "/m/Qwen3-4B.gguf", 101, &[gpu("iGPU", true)], "0.2.7"));
    assert_ne!(a, probe_key("chat", "/m/Qwen3-4B.gguf", 100, &[gpu("iGPU", true)], "0.2.8"));
}

#[test]
fn dedicated_memory_is_the_largest_card_and_ignores_integrated_units() {
    let mut big = gpu("Radeon RX 7900 XTX", false);
    big.memory_total = 24 << 30;
    let mut igpu = gpu("Radeon Graphics", true);
    igpu.memory_total = 64 << 30;
    assert_eq!(dedicated_memory(&[]), None);
    assert_eq!(dedicated_memory(&[igpu.clone()]), None);
    assert_eq!(dedicated_memory(&[gpu("GeForce", false), big, igpu]), Some(24 << 30));
}

#[test]
fn small_models_go_to_metal_or_a_card_else_the_cpu() {
    assert_eq!(small_model_unit(true, &[]), Unit::Gpu, "Metal");
    assert_eq!(small_model_unit(false, &[gpu("Radeon RX 7900 XTX", false)]), Unit::Gpu, "Vulkan with a card");
    assert_eq!(small_model_unit(false, &[gpu("Radeon(TM) Graphics", true)]), Unit::Cpu, "integrated unit alone");
    assert_eq!(small_model_unit(false, &[]), Unit::Cpu, "no Vulkan driver, or no GPU build");
}

mod driver_notice {
    use super::gpu;
    use crate::compute::driver::*;

    fn adapter(name: &str, hardware_id: &str) -> Adapter {
        Adapter { name: name.into(), vendor_id: pci_vendor(hardware_id).expect("PCI id") }
    }

    #[test]
    fn vendor_comes_from_the_pci_id() {
        assert_eq!(pci_vendor(r"PCI\VEN_10DE&DEV_2684&SUBSYS_16F310DE&REV_A1"), Some(0x10DE));
        assert_eq!(pci_vendor(r"pci\ven_1002&dev_744c"), Some(0x1002));
        assert_eq!(pci_vendor(r"ROOT\BasicDisplay"), None);
        assert_eq!(pci_vendor(r"PCI\VEN_10D&DEV_1"), None);
        assert_eq!(pci_vendor(r"PCI\CC_0300"), None);
        assert_eq!(vendor(0x10DE), Some(Vendor::Nvidia));
        assert_eq!(vendor(0x1002), Some(Vendor::Amd));
        assert_eq!(vendor(0x8086), Some(Vendor::Intel));
        assert_eq!(vendor(0x5143), Some(Vendor::Other));
        for virtual_or_server in [0x1414, 0x15AD, 0x80EE, 0x1234, 0x1AF4, 0x1B36, 0x1A03, 0x102B] {
            assert_eq!(vendor(virtual_or_server), None, "{virtual_or_server:04x}");
        }
    }

    #[test]
    fn known_makers_get_their_driver_page_others_none() {
        for v in [Vendor::Nvidia, Vendor::Amd, Vendor::Intel] {
            assert!(driver_page(v).is_some_and(|u| u.starts_with("https://www.")), "{v:?}");
        }
        assert_eq!(driver_page(Vendor::Other), None);
    }

    fn none() -> Vec<crate::compute::Gpu> {
        Vec::new()
    }

    fn never() -> Vec<crate::compute::Gpu> {
        panic!("llama.cpp must not be started")
    }

    /// The rule: local chat model × graphics unit through Vulkan or not (regression: a hosted
    /// model never gets the notice and never starts llama.cpp).
    #[test]
    fn notice_only_for_a_local_chat_model_without_vulkan() {
        let card = [adapter("NVIDIA GeForce RTX 4070", r"PCI\VEN_10DE&DEV_2786")];
        let works = || vec![gpu("NVIDIA GeForce RTX 4070", false)];
        assert!(notice(true, &card, none).is_some(), "local, no Vulkan");
        assert_eq!(notice(true, &card, works), None, "local, Vulkan works");
        assert_eq!(notice(false, &card, never), None, "hosted, no Vulkan");
        assert_eq!(notice(false, &card, never), None, "hosted, Vulkan works");
        // No card at all: llama.cpp is not asked either.
        assert_eq!(notice(true, &[], never), None);
    }

    #[test]
    fn a_card_without_vulkan_gets_the_notice() {
        let card = [adapter("NVIDIA GeForce RTX 4070", r"PCI\VEN_10DE&DEV_2786")];
        let n = notice(true, &card, none).expect("notice");
        assert_eq!(n.gpu.as_deref(), Some("NVIDIA GeForce RTX 4070"));
        assert_eq!(n.vendor, Vendor::Nvidia);
        assert_eq!(n.driver_url, driver_page(Vendor::Nvidia));
    }

    #[test]
    fn a_card_without_any_driver_is_named_by_its_maker() {
        let basic = [adapter("Microsoft Basic Display Adapter", r"PCI\VEN_1002&DEV_744C")];
        let n = notice(true, &basic, none).expect("notice");
        assert_eq!((n.gpu, n.vendor), (None, Vendor::Amd));
    }

    #[test]
    fn no_card_virtual_or_server_chips_give_no_notice() {
        let vm = [adapter("Microsoft Hyper-V Video", r"PCI\VEN_1414&DEV_5353"), adapter("ASPEED Graphics Family", r"PCI\VEN_1A03&DEV_2000")];
        assert_eq!(notice(true, &vm, never), None);
    }

    #[test]
    fn dedicated_maker_first_unknown_maker_without_link() {
        let both = [adapter("Intel(R) UHD Graphics 770", r"PCI\VEN_8086&DEV_4680"), adapter("AMD Radeon RX 7900 XTX", r"PCI\VEN_1002&DEV_744C")];
        assert_eq!(notice(true, &both, none).map(|n| n.vendor), Some(Vendor::Amd));
        let other = [adapter("Some Graphics", r"PCI\VEN_5143&DEV_0001")];
        let n = notice(true, &other, none).expect("notice");
        assert_eq!((n.vendor, n.driver_url), (Vendor::Other, None));
    }
}

#[test]
fn simulator_and_vm_force_cpu() {
    assert!(cpu_only_host(true, false));
    assert!(cpu_only_host(false, true));
    assert!(!cpu_only_host(false, false));
}

#[test]
fn whisper_takes_the_card_the_rule_chose() {
    use DeviceKind::{Gpu as Card, IntegratedGpu as Igpu, Other};
    // Ryzen PC: CPU, integrated Radeon, RX 7900 XTX — whisper's number 1, not 0.
    assert_eq!(whisper_gpu_device(Unit::Gpu, &[Other, Igpu, Card]), Some(1));
    // Integrated unit registered after the card.
    assert_eq!(whisper_gpu_device(Unit::Gpu, &[Card, Igpu, Other]), Some(0));
    // Two cards: the first, as llama.cpp's placement of the small models.
    assert_eq!(whisper_gpu_device(Unit::Gpu, &[Other, Card, Card]), Some(0));
    assert_eq!(whisper_gpu_device(Unit::Gpu, &[Igpu, Other, Card, Card]), Some(1));
    // Metal (reported as integrated) or another unit the rule took alone.
    assert_eq!(whisper_gpu_device(Unit::Gpu, &[Igpu, Other]), Some(0));
    // The rule chose the CPU (an integrated unit alone on a PC, a simulator, …): no graphics device.
    assert_eq!(whisper_gpu_device(Unit::Cpu, &[Other, Igpu, Card]), None);
    // Nothing whisper can use.
    assert_eq!(whisper_gpu_device(Unit::Gpu, &[Other, Other]), None);
    assert_eq!(whisper_gpu_device(Unit::Gpu, &[]), None);
}

#[test]
fn whisper_device_follows_the_rule_on_made_up_machines() {
    use DeviceKind::{Gpu as Card, IntegratedGpu as Igpu, Other};
    let gpus = |kinds: &[DeviceKind]| -> Vec<Gpu> {
        kinds.iter().filter(|k| **k != Other).map(|k| gpu("x", *k == Igpu)).collect()
    };
    for (kinds, metal, want) in [
        (vec![Other, Igpu, Card], false, Some(1)),
        (vec![Other, Card, Card], false, Some(0)),
        (vec![Other, Igpu], false, None),
        (vec![Other], false, None),
        (vec![Igpu, Other], true, Some(0)),
    ] {
        let unit = small_model_unit(metal, &gpus(&kinds));
        assert_eq!(whisper_gpu_device(unit, &kinds), want, "{kinds:?} metal {metal}");
    }
}

/// The image encoder's choice after measuring its first image: from made-up rates and cosines,
/// never from the kind of device.
#[test]
fn image_encoder_keeps_the_fastest_way_that_computes_the_same() {
    let t = |adapter, ms, cosine| GraphicsTry { adapter, ms, cosine: Some(cosine) };
    let cases: [(&str, f64, Vec<GraphicsTry>, Option<u32>); 9] = [
        ("one adapter, 3.5x faster, same output", 600.0, vec![t(0, Some(170.0), 0.9999999)], Some(0)),
        ("one adapter, slower than the CPU", 600.0, vec![t(0, Some(900.0), 1.0)], None),
        ("faster, but only a little (noise)", 600.0, vec![t(0, Some(550.0), 1.0)], None),
        ("faster, but different output", 600.0, vec![t(0, Some(100.0), 0.99)], None),
        ("its run failed", 600.0, vec![t(0, None, 0.0)], None),
        ("two adapters: the faster one", 600.0, vec![t(0, Some(400.0), 1.0), t(1, Some(150.0), 1.0)], Some(1)),
        ("two adapters: the faster one deviates", 600.0, vec![t(0, Some(400.0), 1.0), t(1, Some(150.0), 0.98)], Some(0)),
        ("no adapter to try", 600.0, vec![], None),
        ("stopped at its time limit (not compared)", 600.0, vec![GraphicsTry { adapter: 0, ms: Some(470.0), cosine: None }], None),
    ];
    for (what, cpu, tries, want) in cases {
        let (got, reason) = pick_graphics(cpu, &tries);
        assert_eq!(got, want, "{what}: {reason}");
        assert!(!reason.is_empty());
    }
}

/// The measurement's time limits come from the CPU's time for the same image, not from a fixed
/// number: the timed graphics run stops where it could no longer win, the first one (DirectML
/// fuses its graph there) gets more room.
#[test]
fn measuring_limits_follow_the_cpu_time() {
    for cpu_ms in [40.0, 600.0, 5000.0] {
        let (first, timed) = graphics_limits(cpu_ms);
        assert!((timed - cpu_ms / MIN_SPEEDUP).abs() < 1e-9, "a slower run cannot win ({cpu_ms})");
        assert!(first > cpu_ms && first > timed, "the first run may fuse the graph ({cpu_ms})");
        let (first2, timed2) = graphics_limits(2.0 * cpu_ms);
        assert!((first2 - 2.0 * first).abs() < 1e-6 && (timed2 - 2.0 * timed).abs() < 1e-6, "proportional");
    }
}

#[test]
fn one_failure_keeps_nothing_three_in_a_row_keep_the_cpu() {
    // Regression: a single failure (graphics memory taken by a game) kept the CPU for good.
    assert_eq!(after_failure(0), (1, false));
    assert_eq!(after_failure(1), (2, false));
    assert_eq!(after_failure(2), (3, true));
    assert_eq!(after_failure(u32::MAX), (u32::MAX, true));
}

/// Which DirectML adapters the image encoder tries: real ones with a driver, only in a DirectML
/// build and only for an encoder file prepared for it.
#[test]
fn image_encoder_tries_only_real_adapters() {
    use crate::compute::dxgi::{candidates, DxgiAdapter};
    let a = |index, name: &str, vendor_id, software| DxgiAdapter { index, name: name.into(), vendor_id, device_id: index, subsys_id: 0, software, memory: 0, luid: index as u64, driver: String::new() };
    let all = [
        a(0, "Intel(R) UHD Graphics 770", 0x8086, false),
        a(1, "NVIDIA GeForce RTX 4070 Laptop GPU", 0x10DE, false),
        a(2, "Microsoft Basic Render Driver", 0x1414, true),
        a(3, "Microsoft Hyper-V Video", 0x1414, false),
    ];
    let idx = |v: Vec<DxgiAdapter>| v.iter().map(|x| x.index).collect::<Vec<_>>();
    assert_eq!(idx(candidates(true, true, &all)), [0, 1], "both real adapters are measured, with their own index");
    assert_eq!(idx(candidates(true, false, &all)), Vec::<u32>::new(), "unknown encoder file");
    assert_eq!(idx(candidates(false, true, &all)), Vec::<u32>::new(), "no DirectML (Mac, iPhone, Linux)");
    assert_eq!(idx(candidates(true, true, &all[2..])), Vec::<u32>::new(), "software and virtual adapters only");
    // One card listed three times (a VM's virtual displays): measured once, at its lowest index.
    let l4 = |index| DxgiAdapter { index, name: "NVIDIA L4".into(), vendor_id: 0x10DE, device_id: 0x27B8, subsys_id: 0x16CA10DE, software: false, memory: 24 << 30, luid: index as u64, driver: "32.0.15.9686".into() };
    assert_eq!(idx(candidates(true, true, &[l4(0), l4(1), l4(2)])), [0]);
    let other_driver = DxgiAdapter { driver: "32.0.15.9999".into(), ..l4(1) };
    let less_memory = DxgiAdapter { memory: 16 << 30, ..l4(2) };
    assert_eq!(idx(candidates(true, true, &[l4(0), other_driver, less_memory])), [0, 1, 2], "same name, other hardware or driver");
}

/// A passage falls in the class of the shortest measured length it does not exceed; a class
/// where the card failed stays on the CPU, the rest from the start length on goes to the card.
#[test]
fn passages_in_a_failed_class_stay_on_the_cpu() {
    for cap in [8192, 6000, 512] {
        let lengths = ladder(cap);
        assert_eq!(passage_class(&lengths, 1), *lengths.last().unwrap(), "{cap}: shorter than all");
        assert_eq!(passage_class(&lengths, cap + 1), cap, "{cap}: longer than all");
        for w in lengths.windows(2) {
            assert_eq!(passage_class(&lengths, w[1] + 1), w[0], "{cap}: just above a length");
            assert_eq!(passage_class(&lengths, w[1]), w[1], "{cap}: on a length");
        }
    }
    let lengths = ladder(8192);
    // Won at 8192 and 2048, failed at 4096 while measuring: the card around the hole.
    let failed = [4096];
    let on = |t| passage_on_card(&lengths, t, 2048, &failed);
    assert!(!on(2047), "below the start length");
    assert!(on(2048) && on(4097) && on(8192));
    assert!(!on(2049) && !on(4096), "the failed class: the CPU right away");
    assert!(passage_on_card(&lengths, 3000, 2048, &[]), "nothing failed");
}

/// The lengths the search model's passages are measured at: from the device's longest input
/// halved down, never below the shortest, at least one.
#[test]
fn passage_ladder_halves_from_the_longest_input() {
    assert_eq!(ladder(8192), [8192, 4096, 2048, 1024, 512, 256, 128, 64]);
    assert_eq!(ladder(2048), [2048, 1024, 512, 256, 128, 64]);
    assert_eq!(ladder(3000), [3000, 1500, 750, 375, 187, 93]);
    assert_eq!(ladder(100), [100]);
    assert_eq!(ladder(LADDER_FROM), [LADDER_FROM]);
    assert_eq!(ladder(0), [1]);
}

/// The search model's passage choice from made-up rates in several constellations: a fixed
/// cost per graphics call plus work that grows with the length, against a CPU whose time grows
/// faster than the length (attention) — never from the kind of device.
#[test]
fn passages_go_to_the_graphics_unit_only_from_the_length_where_it_wins() {
    let lengths = ladder(8192);
    let cpu = |t: usize| 0.05 * t as f64 + 0.00004 * (t * t) as f64;
    // Made-up graphics unit: `fixed` ms per call plus `per` ms per token, cosine `cos`.
    let card = |adapter: u32, fixed: f64, per: f64, cos: f32| -> Vec<LengthTry> {
        lengths
            .iter()
            .map(|&t| LengthTry { tokens: t, cpu_ms: cpu(t), timed: true, graphics: GraphicsTry { adapter, ms: Some(fixed + per * t as f64), cosine: Some(cos) } })
            .collect()
    };
    let with = |mut v: Vec<LengthTry>, tokens: usize, f: &dyn Fn(&mut GraphicsTry)| {
        v.iter_mut().filter(|t| t.tokens == tokens).for_each(|t| f(&mut t.graphics));
        v
    };
    let all_failed = |v: Vec<LengthTry>| v.into_iter().map(|mut t| {
        (t.graphics.ms, t.graphics.cosine) = (None, None);
        t
    }).collect::<Vec<_>>();
    let first_run = |mut v: Vec<LengthTry>, cos: f32| {
        v.push(LengthTry { tokens: 63, cpu_ms: 0.0, timed: false, graphics: GraphicsTry { adapter: 0, ms: Some(5_000.0), cosine: Some(cos) } });
        v
    };
    let both = |a: Vec<LengthTry>, b: Vec<LengthTry>| a.into_iter().chain(b).collect::<Vec<_>>();
    type Case = (&'static str, Vec<LengthTry>, Option<(u32, usize)>);
    let cases: Vec<Case> = vec![
        ("no graphics unit", vec![], None),
        ("card slower at every length", card(0, 5_000.0, 1.0, 1.0), None),
        // 200 ms per call: at 2048 tokens only 1.2x (CPU 270 ms, card 220 ms), from 4096 on clearly.
        ("card faster from a length on", card(0, 200.0, 0.01, 1.0), Some((0, 4096))),
        ("card faster everywhere", card(0, 1.0, 0.001, 1.0), Some((0, 64))),
        ("card faster, other vectors at one length", with(card(0, 1.0, 0.001, 1.0), 256, &|g| g.cosine = Some(0.99)), None),
        // Graphics unit first: a failed run is no result, the CPU only by a measured loss.
        ("measuring failed at the longest length, the card computes", with(card(0, 200.0, 0.01, 1.0), 8192, &|g| (g.ms, g.cosine) = (None, None)), Some((0, 4096))),
        ("every timed run failed, only the short first run gave the CPU's vectors", first_run(all_failed(card(0, 1.0, 0.001, 1.0)), 1.0), None),
        // The L4: faster with the CPU's vectors at the longest length, out of graphics memory below.
        ("out of memory below the length it won at: the card from there", first_run(with(all_failed(card(0, 1.0, 0.001, 1.0)), 8192, &|g| (g.ms, g.cosine) = (Some(280.0), Some(1.0))), 1.0), Some((0, 8192))),
        ("the card fails everywhere", all_failed(card(0, 1.0, 0.001, 1.0)), None),
        ("failed runs, the CPU's vectors only where the card was slower: the lengths above", with(all_failed(card(0, 1.0, 0.001, 1.0)), 64, &|g| (g.ms, g.cosine) = (Some(1e9), Some(1.0))), Some((0, 128))),
        ("failed runs, other vectors in the first run", first_run(all_failed(card(0, 1.0, 0.001, 1.0)), 0.9), None),
        ("failed above, faster with the CPU's vectors below", with(card(0, 1.0, 0.001, 1.0), 4096, &|g| (g.ms, g.cosine) = (None, None)), Some((0, 64))),
        ("failed runs below the CPU's vectors: not below them", with(with(card(0, 1.0, 0.001, 1.0), 1024, &|g| (g.ms, g.cosine) = (None, None)), 512, &|g| (g.ms, g.cosine) = (None, None)).into_iter().filter(|t| t.tokens >= 512).collect(), Some((0, 2048))),
        ("stopped at its time limit at the longest length", with(card(0, 200.0, 0.01, 1.0), 8192, &|g| g.cosine = None), None),
        ("a gap: only the lengths above it count", with(card(0, 1.0, 0.001, 1.0), 1024, &|g| g.ms = Some(1e9)), Some((0, 2048))),
        ("integrated unit and card: the one that saves more", both(card(0, 1_000.0, 0.1, 1.0), card(1, 200.0, 0.01, 1.0)), Some((1, 4096))),
        ("the card gives other vectors: the integrated unit", both(card(0, 1_000.0, 0.1, 1.0), card(1, 200.0, 0.01, 0.9)), Some((0, 8192))),
    ];
    for (what, tries, want) in cases {
        let (got, reason) = pick_by_length(&tries);
        assert_eq!(got, want, "{what}: {reason}");
        assert!(!reason.is_empty(), "{what}");
    }
}

proptest::proptest! {
    /// Rules of the passage choice for any measurement: the ladder halves from the longest input and
    /// never goes below its floor; a chosen adapter takes passages only where it won or was not
    /// measured (failed run) at that length and every longer one, gave the CPU's vectors somewhere and
    /// other vectors nowhere; with no choice, every adapter gave other or no equal vectors, or lost a
    /// measurement at the longest length (the CPU only by a measured loss).
    #[test]
    fn passage_choice_only_takes_lengths_won_from_the_top(
        cap in 1usize..20_000,
        runs in proptest::collection::vec((0u32..3, 0usize..8, proptest::option::of(1.0f64..5_000.0), proptest::option::of(0.99998f32..1.0), 1.0f64..5_000.0), 0..24),
    ) {
        let lengths = ladder(cap);
        proptest::prop_assert_eq!(lengths[0], cap.max(1));
        proptest::prop_assert!(lengths.windows(2).all(|w| w[1] == w[0] / 2 && w[1] >= LADDER_FROM));
        let mut tries: Vec<LengthTry> = Vec::new();
        for (adapter, i, ms, cosine, cpu_ms) in runs {
            let tokens = lengths[i % lengths.len()];
            if tries.iter().any(|t| t.graphics.adapter == adapter && t.tokens == tokens) {
                continue;
            }
            tries.push(LengthTry { tokens, cpu_ms, timed: true, graphics: GraphicsTry { adapter, ms, cosine } });
        }
        let of = |a: u32| tries.iter().filter(move |t| t.graphics.adapter == a);
        let deviates = |a: u32| of(a).any(|t| t.graphics.cosine.is_some_and(|c| c < SAME_VECTORS));
        let (choice, _) = pick_by_length(&tries);
        let same = |a: u32| of(a).any(|t| t.graphics.cosine.is_some_and(|c| c >= SAME_VECTORS));
        let taken = |t: &LengthTry| t.graphics.ms.is_none() || wins(t.cpu_ms, &t.graphics, SAME_VECTORS).0;
        match choice {
            Some((a, from)) => {
                proptest::prop_assert!(!deviates(a) && same(a));
                proptest::prop_assert!(of(a).any(|t| t.tokens == from));
                proptest::prop_assert!(of(a).filter(|t| t.tokens >= from).all(taken), "only lengths won or not measured");
            }
            None => {
                for a in 0..3 {
                    let top = of(a).max_by_key(|t| t.tokens);
                    proptest::prop_assert!(deviates(a) || !same(a) || top.is_none_or(|t| !taken(t)), "the CPU only by a measured loss");
                }
            }
        }
    }
}
