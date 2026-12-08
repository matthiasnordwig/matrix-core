//! The real round R3 confirmed in Bitcoin (plan R3): the calendars' answers to `POST /digest` (`r3-<calendar>.bin`,
//! see `ots_tests.rs`) upgraded with their real answers to `GET /timestamp/<commitment>` (`r3-up-<calendar>.bin`:
//! alice, bob and the pool aggregator answered with a Bitcoin attestation, catallaxy and finney still „pending“), and the
//! real headers of the confirming block 979 201 and its eleven followers (`headers-979201.txt`, "height hex" per
//! line). `root-bestaetigt.ots` and `probe.txt-bestaetigt.ots` are what `ots upgrade` (client 0.8.0) made of
//! `root.ots` and `probe.txt.ots`. All fetched 2026-12-08 from the calendars, blockstream.info and mempool.space (both
//! explorers identical).
//!
//! What it shows: the strict reader takes the real upgrade answers, merging them gives attestations whose block
//! checks against the real headers (work over the fixed bound, chain, Merkle root), the reference client's upgraded
//! file verifies with the earliest block 979 201 and its day, and a changed stored header takes the date away.

use crate::evidence::block::{check_block, CheckedBlock, Header, FOLLOW};
use crate::evidence::calendar::{read_answer, CalendarAnswer};
use crate::evidence::date::proof_time;
use crate::evidence::ots::{self, Attestation, DetachedFile, Timestamp};
use crate::evidence::proof::{verify, StoredBlock};

const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/evidence/tests/fixtures");
const HEIGHT: u32 = 979_201;

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{FIX}/{name}")).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn root() -> [u8; 32] {
    let hex = String::from_utf8(fixture("root.hex")).unwrap();
    std::array::from_fn(|i| u8::from_str_radix(&hex.trim()[2 * i..2 * i + 2], 16).unwrap())
}

fn headers() -> Vec<Header> {
    let text = String::from_utf8(fixture("headers-979201.txt")).unwrap();
    text.lines().map(|l| Header::from_hex(l.split_whitespace().nth(1).unwrap().as_bytes()).unwrap()).collect()
}

fn stored(headers: &[Header]) -> (Vec<u8>, Vec<u8>) {
    (headers[0].0.to_vec(), headers[1..].iter().flat_map(|h| h.0).collect())
}

/// `(calendar, status of the upgrade answer)` as they answered on 2026-12-08.
const ANSWERS: [(&str, u16); 5] = [
    ("alice.btc.calendar.opentimestamps.org", 200),
    ("bob.btc.calendar.opentimestamps.org", 200),
    ("a.pool.opentimestamps.org", 200),
    ("btc.calendar.catallaxy.com", 404),
    ("finney.calendar.eternitywall.com", 404),
];

#[test]
fn real_upgrades_merge_into_a_checked_block() {
    let root = root();
    let h = headers();
    assert_eq!(h.len(), 1 + FOLLOW);
    let mut confirmed = 0;
    for (cal, status) in ANSWERS {
        let mut t = Timestamp::read(&fixture(&format!("r3-{cal}.bin")), &root, ots::FILE).unwrap();
        let open: Vec<Vec<u8>> = t.attestations().iter().map(|(m, _)| m.to_vec()).collect();
        assert_eq!(open.len(), 1, "{cal}");
        match read_answer(status, &fixture(&format!("r3-up-{cal}.bin")), &open[0]) {
            CalendarAnswer::Stamp(u) => assert!(t.merge_at(&u, ots::FILE).unwrap() > 0, "{cal}"),
            CalendarAnswer::Open => {
                assert_eq!(status, 404, "{cal}");
                continue;
            }
            other => panic!("{cal}: {other:?}"),
        }
        let bitcoin: Vec<(Vec<u8>, u32)> = t
            .attestations()
            .into_iter()
            .filter_map(|(m, a)| match a {
                Attestation::Bitcoin { height } => Some((m.to_vec(), *height)),
                Attestation::Pending { .. } => None,
            })
            .collect();
        assert_eq!(bitcoin.iter().map(|b| b.1).collect::<Vec<_>>(), [HEIGHT], "{cal}");
        // both explorers gave the same headers: the check takes them as two sources
        let b = check_block(HEIGHT, &bitcoin[0].0, &h, &h).unwrap_or_else(|e| panic!("{cal}: {e}"));
        let (head, follow) = stored(&h);
        assert_eq!(CheckedBlock::recheck(HEIGHT, &head, &follow, &bitcoin[0].0).unwrap(), b);
        // written back and read again, the merged stamp is the same
        assert_eq!(Timestamp::read(&t.to_bytes(), &root, ots::FILE).unwrap().to_bytes(), t.to_bytes());
        confirmed += 1;
    }
    assert_eq!(confirmed, 3, "two calendars and the pool confirm (plan: at least two)");
}

#[test]
fn reference_upgraded_files_verify_with_block_and_day() {
    let h = headers();
    let (head, follow) = stored(&h);
    let blocks = [StoredBlock { height: HEIGHT, header: &head, follow: &follow }];
    for (name, digest) in [("root-bestaetigt.ots", root()), ("probe.txt-bestaetigt.ots", super::attrappe::sha(&fixture("probe.txt")))] {
        let b = fixture(name);
        let f = DetachedFile::read(&b, ots::FILE).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(f.to_bytes(), b, "{name}: written back unchanged");
        let v = verify(&f, &digest, &blocks).unwrap();
        let best = v.earliest().unwrap_or_else(|| panic!("{name}: {v:?}"));
        assert_eq!(best.height(), HEIGHT, "{name}");
        assert!(v.failed.is_empty() && v.unchecked.is_empty(), "{name}: {v:?}");
        assert_eq!(proof_time(best, "UTC").unwrap().day().to_string(), "2026-12-07", "{name}");
    }
}

#[test]
fn a_changed_stored_header_takes_the_date_away() {
    let h = headers();
    let (head, mut follow) = stored(&h);
    follow[80 * 5 + 70] ^= 1; // the time of a following block
    let blocks = [StoredBlock { height: HEIGHT, header: &head, follow: &follow }];
    let f = DetachedFile::read(&fixture("root-bestaetigt.ots"), ots::FILE).unwrap();
    let v = verify(&f, &root(), &blocks).unwrap();
    assert!(v.earliest().is_none() && !v.failed.is_empty(), "{v:?}");
}
