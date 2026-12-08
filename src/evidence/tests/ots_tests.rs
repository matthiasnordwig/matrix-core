//! `.ots` reader and writer (`ots.rs`), calendar answers (`calendar.rs`): fixed cases of the strict reader, the
//! round-trip property over random trees, and the real calendar answers of AP0/R3.
//!
//! Real data (`fixtures/`, origin: AP0/R3 on 2026-12-07, `/Volumes/externe SSD/matrix-auslagerung/worktrees/
//! ap0-klaerungen/r3/`): `r3-<calendar>.bin` are the bodies the four calendars and the pool aggregator answered to
//! `POST /digest` with the root in `root.hex`; `root.ots` is the four merged into one `.ots` by the reference library;
//! `probe.txt.ots` is what `ots stamp probe.txt` (client 0.8.0) wrote.

use proptest::prelude::*;

use super::attrappe::Rng;
use crate::evidence::calendar::{read_answer, CalendarAnswer};
use crate::evidence::ots::{self, decode_ops, encode_ops, Attestation, DetachedFile, Op, OtsError, Timestamp};

const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/evidence/tests/fixtures");

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{FIX}/{name}")).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn root() -> Vec<u8> {
    let hex = String::from_utf8(fixture("root.hex")).unwrap();
    (0..32).map(|i| u8::from_str_radix(&hex.trim()[2 * i..2 * i + 2], 16).unwrap()).collect()
}

const CALENDARS: [&str; 5] = [
    "alice.btc.calendar.opentimestamps.org",
    "bob.btc.calendar.opentimestamps.org",
    "btc.calendar.catallaxy.com",
    "finney.calendar.eternitywall.com",
    "a.pool.opentimestamps.org",
];

#[test]
fn real_calendar_answers_are_read_and_written_back_unchanged() {
    let root = root();
    for c in CALENDARS {
        let body = fixture(&format!("r3-{c}.bin"));
        let CalendarAnswer::Stamp(t) = read_answer(200, &body, &root) else { panic!("{c}: not accepted") };
        assert_eq!(t.to_bytes(), body, "{c}");
        let atts = t.attestations();
        assert_eq!(atts.len(), 1, "{c}");
        // the address names the calendar itself (pool: the aggregator's calendars), only as data
        assert!(matches!(atts[0].1, Attestation::Pending { .. }), "{c}");
        assert!((10..=12).contains(&t.op_count()), "{c}: {} operations", t.op_count());
    }
}

#[test]
fn real_ots_files_are_read_and_written_back_unchanged() {
    for name in ["root.ots", "probe.txt.ots"] {
        let b = fixture(name);
        let f = DetachedFile::read(&b, ots::FILE).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(f.to_bytes(), b, "{name}");
    }
    let f = DetachedFile::read(&fixture("root.ots"), ots::FILE).unwrap();
    assert_eq!(f.digest(), root());
    let probe = DetachedFile::read(&fixture("probe.txt.ots"), ots::FILE).unwrap();
    assert_eq!(probe.digest(), super::attrappe::sha(&fixture("probe.txt")));
}

#[test]
fn calendar_answer_statuses() {
    let root = root();
    assert_eq!(read_answer(404, b"Pending confirmation in Bitcoin blockchain", &root), CalendarAnswer::Open);
    assert_eq!(read_answer(404, b"waiting for 6 confirmations", &root), CalendarAnswer::Open);
    assert_eq!(read_answer(500, b"", &root), CalendarAnswer::Refused { status: 500 });
    assert_eq!(read_answer(301, b"", &root), CalendarAnswer::Refused { status: 301 });
    assert!(matches!(read_answer(200, b"<html>", &root), CalendarAnswer::Invalid(_)));
}

#[test]
fn calendar_answer_caps_size_and_operations() {
    let root = root();
    // 256 operations accepted, 257 refused
    let chain = |n: usize| {
        let ops: Vec<Op> = (0..n).map(|i| if i % 2 == 0 { Op::Append(vec![1]) } else { Op::Sha256 }).collect();
        super::attrappe::stamp(&root, &ops, Attestation::Pending { uri: "https://a.example".into() })
    };
    // depth also caps at 255: build a bushy tree with 256 operations instead of one chain
    let mut wide = Timestamp::new(root.clone());
    for i in 0..128u16 {
        wide.chain(&[Op::Append(i.to_be_bytes().to_vec()), Op::Sha256])
            .unwrap()
            .attest(Attestation::Bitcoin { height: 1 });
    }
    assert_eq!(wide.op_count(), 256);
    assert!(matches!(read_answer(200, &wide.to_bytes(), &root), CalendarAnswer::Stamp(_)));
    wide.chain(&[Op::Prepend(vec![9])]).unwrap().attest(Attestation::Bitcoin { height: 2 });
    assert_eq!(read_answer(200, &wide.to_bytes(), &root), CalendarAnswer::Invalid(OtsError::TooManyOps(256)));
    // 10 000 bytes
    let big = super::attrappe::stamp(&root, &[Op::Append(vec![0; 4000]), Op::Sha256, Op::Append(vec![0; 4000])], Attestation::Bitcoin { height: 1 });
    assert!(big.to_bytes().len() < 10_000);
    assert!(matches!(read_answer(200, &big.to_bytes(), &root), CalendarAnswer::Stamp(_)));
    let more = [Op::Append(vec![0; 4000]), Op::Sha256, Op::Append(vec![0; 4000]), Op::Sha256, Op::Append(vec![0; 2100])];
    let bigger = super::attrappe::stamp(&root, &more, Attestation::Bitcoin { height: 1 });
    assert!(bigger.to_bytes().len() > 10_000);
    assert_eq!(read_answer(200, &bigger.to_bytes(), &root), CalendarAnswer::Invalid(OtsError::TooLarge(10_000)));
    // a chain of 255 operations is the deepest the reference client reads
    assert!(Timestamp::read(&chain(255).to_bytes(), &root, ots::FILE).is_ok());
    assert_eq!(Timestamp::read(&chain(256).to_bytes(), &root, ots::FILE), Err(OtsError::TooDeep));
}

/// A `.ots` from bytes built by hand: magic, version, SHA-256, digest, then `rest`.
fn file_with(rest: &[u8]) -> Vec<u8> {
    [ots::MAGIC.as_slice(), &[1, 0x08], &[0xab; 32], rest].concat()
}

const BITCOIN_7: &[u8] = &[0x00, 0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01, 0x01, 0x07];

#[test]
fn strict_reader_refuses_what_matrix_does_not_write() {
    let ok = file_with(BITCOIN_7);
    let f = DetachedFile::read(&ok, ots::FILE).unwrap();
    assert_eq!(f.timestamp.attestations()[0].1, &Attestation::Bitcoin { height: 7 });
    assert_eq!(f.to_bytes(), ok);
    let cases: Vec<(&str, Vec<u8>, OtsError)> = vec![
        ("magic", [b"\x01".as_slice(), &ok[1..]].concat(), OtsError::BadMagic),
        ("version 2", { let mut b = ok.clone(); b[31] = 2; b }, OtsError::BadVersion(2)),
        ("file hash RIPEMD-160", { let mut b = ok.clone(); b[32] = 0x03; b }, OtsError::UnsupportedOp(0x03)),
        ("RIPEMD-160 operation", file_with(&[0x03, 0x00]), OtsError::UnsupportedOp(0x03)),
        ("SHA-1 operation", file_with(&[0x02, 0x00]), OtsError::UnsupportedOp(0x02)),
        ("reverse operation", file_with(&[0xf2, 0x00]), OtsError::UnsupportedOp(0xf2)),
        ("trailing byte", [ok.as_slice(), &[0]].concat(), OtsError::Trailing),
        ("truncated", ok[..ok.len() - 1].to_vec(), OtsError::Truncated),
        ("litecoin attestation", file_with(&[0x00, 0x06, 0x86, 0x9a, 0x0d, 0x73, 0xd7, 0x1b, 0x45, 0x01, 0x07]), OtsError::UnsupportedAttestation),
        ("empty append", file_with(&[0xf0, 0x00, 0x00]), OtsError::BadArgument),
        ("non-minimal varuint", file_with(&[0x00, 0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01, 0x02, 0x87, 0x00]), OtsError::NotCanonical),
        ("height over 32 bits", file_with(&[0x00, 0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01, 0x05, 0x80, 0x80, 0x80, 0x80, 0x10]), OtsError::BadAttestation),
        ("payload longer than height", file_with(&[0x00, 0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01, 0x02, 0x07, 0x00]), OtsError::BadAttestation),
        ("address with ?", file_with(&[0x00, 0x83, 0xdf, 0xe3, 0x0d, 0x2e, 0xf9, 0x0c, 0x8e, 0x03, 0x02, b'a', b'?']), OtsError::BadAttestation),
        // operation before attestation, and two equal operations: valid for the reference reader, not canonical
        ("op before attestation", file_with(&[0xff, 0x08, 0x00, 0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01, 0x01, 0x07, 0x00, 0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01, 0x01, 0x07]), OtsError::NotCanonical),
        ("same op twice", file_with(&[0xff, 0x08, 0x00, 0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01, 0x01, 0x07, 0x08, 0x00, 0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01, 0x01, 0x07]), OtsError::NotCanonical),
        ("same attestation twice", file_with(&[0xff, 0x00, 0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01, 0x01, 0x07, 0x00, 0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01, 0x01, 0x07]), OtsError::NotCanonical),
    ];
    for (what, bytes, want) in cases {
        assert_eq!(DetachedFile::read(&bytes, ots::FILE), Err(want), "{what}");
    }
    assert_eq!(DetachedFile::read(&ok, ots::Limits { max_bytes: ok.len() - 1, max_ops: 10 }), Err(OtsError::TooLarge(ok.len() - 1)));
}

/// A calendar that answers more and more (the same pending stamp again and again, or a bloated one) never grows the
/// stored stamp past what reading accepts: the merge that would cross the bound is refused and changes nothing.
#[test]
fn merge_at_stops_at_the_bound() {
    let mut t = Timestamp::new(vec![1; 32]);
    t.chain(&[Op::Append(vec![7; 16]), Op::Sha256]).unwrap().attest(Attestation::Pending { uri: "https://a.example".into() });
    let commitment = t.attestations()[0].0.to_vec();
    let mut grew = 0;
    loop {
        let mut answer = Timestamp::new(commitment.clone());
        answer.chain(&[Op::Append((grew as u32).to_le_bytes().repeat(8)), Op::Sha256]).unwrap().attest(Attestation::Pending { uri: "https://a.example".into() });
        let before = t.to_bytes();
        match t.merge_at(&answer, ots::FILE) {
            Ok(n) => {
                assert_eq!(n, 1);
                grew += 1;
            }
            Err(e) => {
                assert!(matches!(e, OtsError::TooManyOps(_) | OtsError::TooLarge(_)), "{e}");
                assert_eq!(t.to_bytes(), before, "a refused merge changes nothing");
                break;
            }
        }
        assert!(grew < 10_000, "no bound");
    }
    assert!(grew > 10, "ordinary upgrades still merge");
    let b = t.to_bytes();
    assert!(Timestamp::read(&b, &[1; 32], ots::FILE).is_ok(), "what was kept still reads");
}

/// A calendar's answer for a commitment this proof does not contain is merged nowhere: the proof stays as it was.
#[test]
fn merge_at_ignores_an_answer_for_another_commitment() {
    let mut rng = Rng(9);
    let mut t = random_tree(&mut rng, vec![1; 32], 3);
    let before = t.to_bytes();
    let mut foreign = Timestamp::new(vec![2; 32]);
    foreign.chain(&[Op::Sha256]).unwrap().attest(Attestation::Bitcoin { height: 1 });
    assert_eq!(t.merge_at(&foreign, ots::FILE).unwrap(), 0);
    assert_eq!(t.to_bytes(), before);
}

#[test]
fn stored_chain_round_trip() {
    let ops = vec![Op::Append(vec![1, 2]), Op::Sha256, Op::Prepend(vec![0; 300])];
    assert_eq!(decode_ops(&encode_ops(&ops), ots::FILE).unwrap(), ops);
    assert_eq!(decode_ops(&[], ots::FILE).unwrap(), vec![]);
    assert_eq!(decode_ops(&[0xf0], ots::FILE), Err(OtsError::Truncated));
    assert_eq!(decode_ops(&[0x00], ots::FILE), Err(OtsError::UnsupportedOp(0)));
}

/// A random tree: at each node a few attestations and operations, depth-limited.
fn random_tree(rng: &mut Rng, msg: Vec<u8>, depth: u32) -> Timestamp {
    let mut t = Timestamp::new(msg);
    let atts = rng.below(3);
    let ops = if depth == 0 { 0 } else { rng.below(3) };
    for _ in 0..atts {
        t.attest(if rng.next().is_multiple_of(2) {
            Attestation::Bitcoin { height: rng.next() as u32 >> rng.below(32) }
        } else {
            let n = rng.below(30) as usize;
            Attestation::Pending { uri: (0..n).map(|_| b"https://abc.calendar-0/:"[rng.below(24) as usize] as char).collect() }
        });
    }
    for _ in 0..ops {
        let op = match rng.below(3) {
            0 => Op::Sha256,
            1 => { let n = 1 + rng.below(40) as usize; Op::Append(rng.vec(n)) }
            _ => { let n = 1 + rng.below(40) as usize; Op::Prepend(rng.vec(n)) }
        };
        let sub = random_tree(rng, op.apply(t.msg()).unwrap(), depth - 1);
        let node = t.chain(std::slice::from_ref(&op)).unwrap();
        node.merge(&sub).unwrap();
    }
    if atts == 0 && ops == 0 {
        t.attest(Attestation::Bitcoin { height: 0 });
    }
    t
}

proptest! {
    #![proptest_config(crate::props::config())]

    /// Whatever Matrix writes it reads back identically; and whatever it accepts it writes back byte for byte.
    #[test]
    fn written_trees_read_back_identically(seed: u64) {
        let mut rng = Rng(seed);
        let digest: [u8; 32] = rng.bytes();
        let mut f = DetachedFile::new(digest);
        let t = random_tree(&mut rng, digest.to_vec(), 6);
        f.timestamp.merge(&t).unwrap();
        let bytes = f.to_bytes();
        let back = DetachedFile::read(&bytes, ots::FILE).unwrap();
        prop_assert_eq!(&back, &f);
        prop_assert_eq!(back.to_bytes(), bytes);
        let inner = Timestamp::read(&t.to_bytes(), &digest, ots::FILE).unwrap();
        prop_assert_eq!(inner, t);
    }

    /// Any single changed byte is either refused or read as a different proof that is again canonical.
    #[test]
    fn changed_bytes_never_read_as_the_same_proof(seed: u64, pos: usize, val: u8) {
        let mut rng = Rng(seed);
        let digest: [u8; 32] = rng.bytes();
        let mut f = DetachedFile::new(digest);
        f.timestamp.merge(&random_tree(&mut rng, digest.to_vec(), 4)).unwrap();
        let mut bytes = f.to_bytes();
        let i = pos % bytes.len();
        prop_assume!(bytes[i] != val);
        bytes[i] = val;
        if let Ok(g) = DetachedFile::read(&bytes, ots::FILE) {
            prop_assert_ne!(&g, &f);
            prop_assert_eq!(g.to_bytes(), bytes);
        }
    }
}
