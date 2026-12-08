//! Entries of the fuzz targets of the proof readers (`app/fuzz`, list `fuzz_input::ZIELE` in services, which hands
//! the input of these targets straight here): each reads untrusted bytes and asserts what must hold for every input —
//! never a panic, and whatever is accepted is written back byte for byte (the readers accept only canonical form).
//! A failed assertion is a finding like a crash. Returns how many bytes were accepted (the time measurement relates
//! time to input plus output).
//!
//! Inputs: `ots` a `.ots` file (starts with the magic) or else a stored operation chain; `kalender` one byte for the
//! length of the requested message (0–64), the message, then the answer body; `blockkopf` one byte for the mode
//! (even: 160 hex digits as an explorer sends; odd: raw 80-byte headers, checked as a block with its following
//! blocks under an easy test bound, then dated); `feldgruppen` one byte for the group (path, device, place, rest),
//! then the JSON; `gespeichert` a row as the database keeps it once opened (`stored.rs`): the record's four lines, a
//! zero byte, the five nonce lines (a damaged or foreign database file reaches this reader).

use super::block::{check_block_with, without_line_end, CheckedBlock, Floor, Header};
use super::calendar::{read_answer, CalendarAnswer};
use super::date::proof_time;
use super::fields::{Group, GroupValue};
use super::ots::{self, DetachedFile};
use super::stored::{nonces_text, read_row, record_text};

/// The targets of this module.
pub const ZIELE: [&str; 5] = ["ots", "kalender", "blockkopf", "feldgruppen", "gespeichert"];

/// Runs one input of target `ziel` (one of [`ZIELE`]).
pub fn lauf(ziel: &str, data: &[u8]) -> usize {
    match ziel {
        "ots" => ots_lesen(data),
        "kalender" => kalender(data),
        "blockkopf" => blockkopf(data),
        "feldgruppen" => feldgruppen(data),
        "gespeichert" => gespeichert(data),
        other => panic!("no proof fuzz target {other}"),
    }
}

fn ots_lesen(data: &[u8]) -> usize {
    if data.starts_with(ots::MAGIC) {
        let Ok(f) = DetachedFile::read(data, ots::FILE) else { return 0 };
        assert_eq!(f.to_bytes(), data, "accepted .ots is not written back unchanged");
        assert!(f.timestamp.op_count() <= ots::FILE.max_ops);
        let digest: [u8; 32] = f.digest().try_into().expect("sha256 digest");
        let v = super::proof::verify(&f, &digest, &[]).expect("own digest");
        assert!(v.earliest().is_none(), "a date without any stored block");
        data.len()
    } else {
        let Ok(ops) = ots::decode_ops(data, ots::FILE) else { return 0 };
        assert_eq!(ots::encode_ops(&ops), data, "accepted chain is not written back unchanged");
        let _ = super::merkle::run(&[0u8; 32], &ops);
        data.len()
    }
}

fn kalender(data: &[u8]) -> usize {
    let Some((&n, rest)) = data.split_first() else { return 0 };
    let n = usize::from(n % 65).min(rest.len());
    let (msg, body) = rest.split_at(n);
    match read_answer(200, body, msg) {
        CalendarAnswer::Stamp(t) => {
            assert_eq!(t.to_bytes(), body, "accepted answer is not written back unchanged");
            assert!(t.op_count() <= ots::CALENDAR.max_ops && body.len() <= ots::CALENDAR.max_bytes);
            body.len()
        }
        _ => 0,
    }
}

fn blockkopf(data: &[u8]) -> usize {
    let Some((&mode, rest)) = data.split_first() else { return 0 };
    if mode % 2 == 0 {
        let Ok(h) = Header::from_hex(rest) else { return 0 };
        // an explorer's line end is cut off by the reader, so compared without it
        assert_eq!(h.to_hex().as_bytes(), without_line_end(rest).to_ascii_lowercase(), "header hex not read back");
        return rest.len();
    }
    let headers: Vec<Header> = rest.chunks_exact(80).map(|c| Header::from_bytes(c).expect("80 bytes")).collect();
    let Some(first) = headers.first() else { return 0 };
    let floor = Floor::for_tests(0x207f_ffff);
    let Ok(b) = check_block_with(7, first.merkle_root(), &headers, &headers, floor) else { return 0 };
    let again = CheckedBlock::recheck_with(7, &first.0, &b.follow_bytes(), first.merkle_root(), floor);
    assert_eq!(again.as_ref(), Ok(&b), "stored headers do not check again");
    for zone in ["UTC", "Europe/Berlin", "Pacific/Kiritimati", "Pacific/Pago_Pago"] {
        let d = proof_time(&b, zone).expect("bundled zone");
        let tz = super::date::time_zone(zone).expect("bundled zone");
        assert!(d.day() >= d.block_time.to_zoned(tz).date(), "proof day before the block's own day");
        assert!(d.at.timestamp() >= d.block_time && d.at.timestamp().as_second() % 60 == 0, "not rounded up to the minute");
    }
    rest.len()
}

fn feldgruppen(data: &[u8]) -> usize {
    let Some((&g, json)) = data.split_first() else { return 0 };
    let group = Group::ALL[1 + usize::from(g % 4)];
    let Ok(v) = GroupValue::parse(group, json) else { return 0 };
    assert_eq!(v.to_bytes(group).as_deref(), Ok(json), "accepted field group is not written back unchanged");
    json.len()
}

fn gespeichert(data: &[u8]) -> usize {
    let Some(cut) = data.iter().position(|&b| b == 0) else { return 0 };
    let (Ok(record), Ok(nonces)) = (std::str::from_utf8(&data[..cut]), std::str::from_utf8(&data[cut + 1..])) else { return 0 };
    let Ok(row) = read_row(record, nonces) else { return 0 };
    assert_eq!(record_text(&row.record).as_deref(), Ok(record), "accepted record is not written back unchanged");
    assert_eq!(nonces_text(&row.nonces), nonces, "accepted nonces are not written back unchanged");
    // what was read gives a root and every group's path to it (the record came from the canonical form)
    row.root().expect("root of an accepted row");
    for g in Group::ALL {
        row.group_path(g).expect("path of an accepted row");
    }
    data.len()
}
