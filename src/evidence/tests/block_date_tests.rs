//! Block check and date (`block.rs`, `date.rs`, `proof.rs`; plan §9 „Richtigkeit von Datum und Prüfung“): headers
//! with wrong work, below the fixed bound (also a following block), broken chain → refused; real older blocks above
//! the bound → accepted; explorer double that lies, disagrees, gives the wrong height or an orphan → never a date;
//! calendars confirming in different blocks and the 48-h second round → the earliest fully checked confirmation;
//! the time property over random times and zones (rounded up to the minute, never before the day of either instant,
//! local time and offset give back the instant), and fixed cases for day boundaries and daylight saving.
//!
//! Real headers (`fixtures/headers-<height>.txt`, "height hex" per line): blocks 830 000–830 011 (February 2024) and
//! 600 000–600 011 (October 2019), fetched 2026-12-07 from blockstream.info and mempool.space, both identical.

use proptest::prelude::*;

use super::attrappe::{self, floor, mine, verify_own, Calendar, Chain, Rng, EASY};
use crate::evidence::block::{check_block, check_block_with, target, BlockError, CheckedBlock, Floor, Header, FOLLOW};
use crate::evidence::date::{proof_instant, proof_time, round_up_to_minute, time_zone, DateError};
use crate::evidence::fields::Group;
use crate::evidence::merkle::Tree;
use crate::evidence::proof::{assemble, RoundProof, StoredBlock};

const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/evidence/tests/fixtures");

fn real(height: u32) -> Vec<Header> {
    let text = std::fs::read_to_string(format!("{FIX}/headers-{height}.txt")).unwrap();
    text.lines().map(|l| Header::from_hex(l.split_whitespace().nth(1).unwrap().as_bytes()).unwrap()).collect()
}

#[test]
fn floor_is_fixed() {
    // set once (2026-12-07), never raised: changing this line fails older real proofs
    assert_eq!(Floor::MAINNET, Floor::for_tests(0x1714_0000));
}

#[test]
fn compact_targets_as_bitcoin_core() {
    let t = |bits| target(bits).map(|t| crate::evidence::fields::hex(&t));
    assert_eq!(t(0x1d00ffff).unwrap(), format!("00000000ffff{}", "0".repeat(52)));
    assert_eq!(t(0x01123456).unwrap(), format!("{}12", "0".repeat(62)));
    assert_eq!(t(0x02123456).unwrap(), format!("{}1234", "0".repeat(60)));
    assert_eq!(t(0x05009234).unwrap(), format!("{}92340000", "0".repeat(56)));
    assert_eq!(t(0x01003456), None, "shifted out to zero");
    assert_eq!(t(0x04923456), None, "negative");
    assert_eq!(t(0x00000000), None, "zero");
    assert_eq!(t(0x21010000), None, "over 256 bits");
    assert_eq!(t(0xff123456), None, "over 256 bits");
}

#[test]
fn real_block_above_the_bound_is_accepted_and_dated() {
    let h = real(830_000);
    let b = check_block(830_000, h[0].merkle_root(), &h, &h).unwrap();
    // block time 2024-02-11 18:17:37 UTC, median of the 11 following 20:05:36 UTC → 20:06, rounded up
    let utc = proof_time(&b, "UTC").unwrap();
    assert_eq!(utc.day().to_string(), "2024-02-11");
    assert_eq!(utc.statement(), "existed no later than 2024-02-11 20:06 UTC (Bitcoin block 830000)");
    assert_eq!(utc.block_time_utc(), "2024-02-11 18:17 UTC");
    let tokyo = proof_time(&b, "Asia/Tokyo").unwrap();
    assert_eq!(tokyo.statement(), "existed no later than 2024-02-12 05:06 Asia/Tokyo (UTC+09:00, Bitcoin block 830000)");
    assert_eq!(proof_time(&b, "America/Los_Angeles").unwrap().local(), "2024-02-11 12:06");
    assert_eq!(proof_time(&b, "America/St_Johns").unwrap().offset(), "UTC-03:30");
    assert_eq!(proof_time(&b, "Asia/Kathmandu").unwrap().offset(), "UTC+05:45");
    assert_eq!(proof_time(&b, "Mars/Olympus"), Err(DateError::UnknownZone("Mars/Olympus".into())));
}

#[test]
fn real_block_below_the_bound_is_refused() {
    let h = real(600_000);
    assert!(check_block_with(600_000, h[0].merkle_root(), &h, &h, Floor::for_tests(EASY)).is_ok());
    assert_eq!(check_block(600_000, h[0].merkle_root(), &h, &h), Err(BlockError::BelowFloor(0)));
}

/// Every single changed bit of the twelve real headers fails under the real bound — also in the last following
/// header, which is chained to nothing after it and rests on its work alone.
#[test]
fn every_changed_bit_of_real_headers_fails() {
    let h = real(830_000);
    let msg = h[0].merkle_root().to_vec();
    let header = h[0].0.to_vec();
    let follow: Vec<u8> = h[1..].iter().flat_map(|x| x.0).collect();
    assert!(CheckedBlock::recheck(830_000, &header, &follow, &msg).is_ok());
    for bit in 0..80 * 8 {
        let mut a = header.clone();
        a[bit / 8] ^= 1 << (bit % 8);
        assert!(CheckedBlock::recheck(830_000, &a, &follow, &msg).is_err(), "header bit {bit}");
    }
    for bit in 0..FOLLOW * 80 * 8 {
        let mut f = follow.clone();
        f[bit / 8] ^= 1 << (bit % 8);
        assert!(CheckedBlock::recheck(830_000, &header, &f, &msg).is_err(), "following bit {bit}");
    }
}

/// Twelve headers chained from a fixed start, with the given bits and times.
fn chain_of(bits: [u32; 12], times: [u32; 12], merkle: [u8; 32]) -> Vec<Header> {
    let mut out: Vec<Header> = Vec::new();
    for i in 0..12 {
        let prev = out.last().map_or([3u8; 32], Header::hash);
        let m = if i == 0 { merkle } else { [i as u8; 32] };
        out.push(mine(prev, &m, times[i], bits[i]));
    }
    out
}

#[test]
fn wrong_work_low_difficulty_and_broken_chain_are_refused() {
    let hard = 0x2000_ffff; // about one hash in 256
    let fl = Floor::for_tests(hard);
    let times = [1_800_000_000; 12];
    let good = chain_of([hard; 12], times, [9; 32]);
    assert!(check_block_with(1, &[9; 32], &good, &good, fl).is_ok());
    // a header that was never mined: its hash misses its own target
    let mut raw = good[0].0;
    raw[72..76].copy_from_slice(&0x1e00_ffffu32.to_le_bytes());
    let mut unmined = good.clone();
    unmined[0] = Header(raw);
    assert_eq!(check_block_with(1, &[9; 32], &unmined, &unmined, fl), Err(BlockError::NoWork(0)));
    // a following block mined with less work than the bound
    let mut bits = [hard; 12];
    bits[4] = EASY;
    let weak = chain_of(bits, times, [9; 32]);
    assert_eq!(check_block_with(1, &[9; 32], &weak, &weak, fl), Err(BlockError::BelowFloor(4)));
    // a following block on another predecessor
    let mut broken = good.clone();
    broken[6] = mine([0xee; 32], &[6; 32], times[6], hard);
    assert_eq!(check_block_with(1, &[9; 32], &broken, &broken, fl), Err(BlockError::BrokenChain(6)));
    // only ten following blocks: no checked block, so no date
    assert_eq!(check_block_with(1, &[9; 32], &good[..11], &good[..11], fl), Err(BlockError::Count(11)));
    assert_eq!(check_block_with(1, &[8; 32], &good, &good, fl), Err(BlockError::MerkleMismatch));
    assert_eq!(Header::from_hex(&[b'0'; 158]), Err(BlockError::BadLength));
    assert_eq!(Header::from_hex(&[b'g'; 160]), Err(BlockError::BadHex));
}

/// An explorer's answer may end with one line end (some add `\n`): cut off; anything else around the digits is refused.
#[test]
fn explorer_header_with_line_end() {
    let hex = good_hex();
    let want = Header::from_hex(hex.as_bytes()).unwrap();
    for ok in [format!("{hex}\n"), format!("{hex}\r\n")] {
        assert_eq!(Header::from_hex(ok.as_bytes()), Ok(want), "{ok:?}");
    }
    for bad in [format!("{hex}\n\n"), format!("{hex} "), format!(" {hex}"), format!("\n{hex}"), format!("{hex}\r")] {
        assert!(Header::from_hex(bad.as_bytes()).is_err(), "{bad:?}");
    }
}

/// The fuzz target `blockkopf` takes an explorer answer with its line end as the reader does (no false finding).
#[test]
fn fuzz_target_takes_header_hex_with_line_end() {
    for end in ["\n", "\r\n"] {
        let input = [&[0u8][..], good_hex().as_bytes(), end.as_bytes()].concat();
        assert_eq!(crate::evidence::fuzz::lauf("blockkopf", &input), input.len() - 1);
    }
}

fn good_hex() -> String {
    real(830_000)[0].to_hex()
}

/// A row's root confirmed by calendar `cal` into `chain`: the block's Merkle root and height.
fn confirmed_row(chain: &mut Chain, cal: &mut Calendar, rng: &mut Rng) -> (Vec<u8>, u32) {
    let root = attrappe::row(rng).root().unwrap();
    let (_, height, ops) = attrappe::confirm(cal, &root, chain, rng);
    (crate::evidence::merkle::run(&root, &ops).unwrap(), height)
}

#[test]
fn lying_explorers_never_give_a_date() {
    let mut rng = Rng(11);
    let mut chain = Chain::new(950_000);
    chain.grow(3, &mut rng);
    let mut cal = Calendar::new("alice", 1);
    let (msg, h) = confirmed_row(&mut chain, &mut cal, &mut rng);
    chain.grow(2, &mut rng);
    let truth = chain.twelve(h);
    assert!(check_block_with(h, &msg, &truth, &truth, floor()).is_ok());
    // both lie alike: a mined header with another Merkle root (the real followers do not build on it)
    let mut forged = truth.clone();
    forged[0] = mine(*truth[0].prev().first_chunk().unwrap(), &[0xab; 32], truth[0].time(), EASY);
    assert_eq!(check_block_with(h, &msg, &forged, &forged, floor()), Err(BlockError::BrokenChain(1)));
    // … and with a whole chain of their own on top: work and chain hold, the Merkle root does not
    let mut own = vec![forged[0]];
    for i in 1..12 {
        own.push(mine(own[i - 1].hash(), &[i as u8; 32], truth[i].time(), EASY));
    }
    assert_eq!(check_block_with(h, &msg, &own, &own, floor()), Err(BlockError::MerkleMismatch));
    // they disagree (one changed a following header)
    let mut other = truth.clone();
    other[11] = mine(truth[10].hash(), &[0xcd; 32], truth[11].time(), EASY);
    assert_eq!(check_block_with(h, &msg, &truth, &other, floor()), Err(BlockError::ExplorersDisagree));
    // the wrong height
    let shifted = chain.twelve(h + 1);
    assert_eq!(check_block_with(h, &msg, &shifted, &shifted, floor()), Err(BlockError::MerkleMismatch));
    // an orphan at that height: right Merkle root, real work, but the following blocks build on the main block
    let mut orphan = truth.clone();
    orphan[0] = mine(*truth[0].prev().first_chunk().unwrap(), &msg, truth[0].time() + 1, EASY);
    assert_ne!(orphan[0], truth[0]);
    assert_eq!(check_block_with(h, &msg, &orphan, &orphan, floor()), Err(BlockError::BrokenChain(1)));
}

/// Two calendars confirm the same root in different blocks; the later one is complete first. The proof takes the
/// earliest **fully checked** one; once the earlier block has its 11 followers, that one.
#[test]
fn earliest_fully_checked_confirmation_wins() {
    let mut rng = Rng(21);
    let row = attrappe::row(&mut rng);
    let root = row.root().unwrap();
    let mut chain = Chain::new(960_000);
    let (mut a, mut b) = (Calendar::new("alice", 2), Calendar::new("bob", 3));
    let (sa, ha, _) = attrappe::confirm(&mut a, &root, &mut chain, &mut rng);
    let (sb, hb, _) = attrappe::confirm(&mut b, &root, &mut chain, &mut rng);
    assert!(ha < hb);
    let file = assemble(&row, Group::File, &[RoundProof { chain: &[], stamps: &[sa, sb] }]).unwrap();
    let (a_head, a_follow) = chain.stored(ha);
    let (b_head, b_follow) = chain.stored(hb);
    // the earlier block stored without its followers yet: it does not count
    let only_b = [StoredBlock { height: hb, header: &b_head, follow: &b_follow }];
    let v = verify_own(&file, &only_b);
    assert_eq!(v.earliest().map(CheckedBlock::height), Some(hb));
    assert_eq!(v.unchecked, vec![ha]);
    let partial = [StoredBlock { height: ha, header: &a_head, follow: &a_follow[..5 * 80] }, only_b[0]];
    let v = verify_own(&file, &partial);
    assert_eq!(v.best.as_ref().map(CheckedBlock::height), Some(hb));
    // a stored block that fails: shown as damaged, never as „stamped“, though another block checked
    assert_eq!(v.earliest(), None);
    assert_eq!(v.failed, vec![(ha, BlockError::Count(6))]);
    let both = [StoredBlock { height: ha, header: &a_head, follow: &a_follow }, only_b[0]];
    let v = verify_own(&file, &both);
    assert_eq!(v.earliest().map(CheckedBlock::height), Some(ha));
    assert!(v.failed.is_empty() && v.unchecked.is_empty());
}

/// The 48-h second round: the row is in two rounds; whichever round is confirmed fully and earliest gives the date.
#[test]
fn second_round_after_48_hours() {
    let mut rng = Rng(31);
    let rows: Vec<_> = (0..5).map(|_| attrappe::row(&mut rng)).collect();
    let mine_row = rows[2].clone();
    let roots = |rs: &[crate::evidence::fields::Row]| Tree::build(&rs.iter().map(|r| r.root().unwrap()).collect::<Vec<_>>()).unwrap();
    let first = roots(&rows);
    let mut chain = Chain::new(970_000);
    let mut cal = Calendar::new("alice", 4);
    // round 1: only the calendar's promise so far
    let pending = attrappe::pending(&mut cal, &first.root());
    // round 2 two days later, with other rows beside it
    let second_rows = vec![attrappe::row(&mut rng), mine_row.clone()];
    let second = roots(&second_rows);
    let (s2, h2, _) = attrappe::confirm(&mut cal, &second.root(), &mut chain, &mut rng);
    let p1 = first.path(2).unwrap();
    let p2 = second.path(1).unwrap();
    let both = |s1: &[crate::evidence::ots::Timestamp]| {
        assemble(&mine_row, Group::Rest, &[RoundProof { chain: &p1, stamps: s1 }, RoundProof { chain: &p2, stamps: std::slice::from_ref(&s2) }]).unwrap()
    };
    let stored = |c: &Chain, h| c.stored(h);
    let (h2a, h2b) = stored(&chain, h2);
    let v = verify_own(&both(std::slice::from_ref(&pending)), &[StoredBlock { height: h2, header: &h2a, follow: &h2b }]);
    assert_eq!(v.earliest().map(CheckedBlock::height), Some(h2));
    assert_eq!(v.pending, 2);
    // round 1 is confirmed after all, in a block before round 2's (a longer chain where it came first)
    let mut chain1 = Chain::new(969_000);
    chain1.start = 1_799_000_000;
    let (s1, h1, _) = attrappe::confirm(&mut cal, &first.root(), &mut chain1, &mut rng);
    let (h1a, h1b) = stored(&chain1, h1);
    let blocks = [StoredBlock { height: h1, header: &h1a, follow: &h1b }, StoredBlock { height: h2, header: &h2a, follow: &h2b }];
    let v = verify_own(&both(&[s1]), &blocks);
    assert_eq!(v.earliest().map(CheckedBlock::height), Some(h1));
}

/// A checked block with confirming time `t` and all 11 following times `m` (median `m`).
fn dated(t: u32, m: u32) -> CheckedBlock {
    let mut times = [m; 12];
    times[0] = t;
    let h = chain_of([EASY; 12], times, [5; 32]);
    check_block_with(1, &[5; 32], &h, &h, floor()).unwrap()
}

#[test]
fn day_boundaries_and_daylight_saving() {
    let day = |t, m, z| proof_time(&dated(t, m), z).unwrap().day().to_string();
    let at = |t, m, z| { let p = proof_time(&dated(t, m), z).unwrap(); format!("{} {}", p.local(), p.offset()) };
    // 2026-03-28 23:30 / 23:40 UTC: still the 28th in UTC, already the 29th in Berlin (CET, UTC+1)
    assert_eq!(day(1_774_740_600, 1_774_741_200, "UTC"), "2026-03-28");
    assert_eq!(day(1_774_740_600, 1_774_741_200, "Europe/Berlin"), "2026-03-29");
    // block 2026-06-30 21:50 UTC (23:50 in Berlin), median 22:05 UTC (00:05): the later instant decides
    assert_eq!(day(1_782_856_200, 1_782_857_100, "Europe/Berlin"), "2026-07-01");
    assert_eq!(day(1_782_856_200, 1_782_857_100, "UTC"), "2026-06-30");
    // a block time after the median: the block time decides
    assert_eq!(day(1_782_857_100, 1_782_856_200, "Europe/Berlin"), "2026-07-01");
    // summer time: 2026-10-24 22:30 UTC is 00:30 on the 25th (CEST, UTC+2); in winter 22:30 UTC stays the same day
    assert_eq!(day(1_792_881_000, 1_792_881_000, "Europe/Berlin"), "2026-10-25");
    assert_eq!(day(1_796_682_600, 1_796_682_600, "Europe/Berlin"), "2026-12-07");
    // 2026-11-01 04:30 UTC: New York is still on summer time (UTC−4) until 06:00 UTC → 00:30 on 1 November
    assert_eq!(day(1_793_507_400, 1_793_507_400, "America/New_York"), "2026-11-01");
    // 2026-03-29 00:30 UTC, before Berlin's switch at 01:00 UTC: 01:30 CET
    assert_eq!(day(1_774_744_200, 1_774_744_200, "Europe/Berlin"), "2026-03-29");
    // spring forward: 00:59:01 UTC is 01:59:01 CET, rounded up to 01:00 UTC = 03:00 CEST (02:xx does not exist)
    assert_eq!(at(1_774_745_941, 1_774_745_941, "Europe/Berlin"), "2026-03-29 03:00 UTC+02:00");
    // fall back: 02:30 occurs twice on 2026-10-25 in Berlin, the offset tells which
    assert_eq!(at(1_792_888_200, 1_792_888_200, "Europe/Berlin"), "2026-10-25 02:30 UTC+02:00");
    assert_eq!(at(1_792_891_800, 1_792_891_800, "Europe/Berlin"), "2026-10-25 02:30 UTC+01:00");
    // rounded up, never down: a full minute stays, 1 s past goes to the next; 23:59:30 becomes the next day
    assert_eq!(at(1_796_682_600, 1_796_682_600, "UTC"), "2026-12-07 22:30 UTC+00:00");
    assert_eq!(at(1_796_682_601, 1_796_682_601, "UTC"), "2026-12-07 22:31 UTC+00:00");
    assert_eq!(day(1_796_687_970, 1_796_687_970, "UTC"), "2026-12-08");
    assert_eq!(round_up_to_minute(-61), -60);
}

const ZONES: [&str; 9] = [
    "UTC", "Europe/Berlin", "America/New_York", "Asia/Kolkata", "Pacific/Kiritimati", "Pacific/Pago_Pago",
    "Australia/Lord_Howe", "America/St_Johns", "Asia/Kathmandu",
];

/// `target` the plain way: mantissa × 256^(exp − 3) as a number of any length, then Bitcoin Core's rules (sign bit
/// with a nonzero mantissa: negative; over 256 bits; zero).
fn target_plain(bits: u32) -> Option<[u8; 32]> {
    let exp = (bits >> 24) as usize;
    let mant = bits & 0x007f_ffff;
    let mut big = vec![0u8; 300]; // little-endian, room for exp up to 255
    let m = if exp < 3 { mant >> (8 * (3 - exp)) } else { mant };
    for (k, b) in m.to_le_bytes().iter().enumerate() {
        big[exp.saturating_sub(3) + k] = *b;
    }
    if bits & 0x0080_0000 != 0 && m != 0 || big[32..].iter().any(|b| *b != 0) || big.iter().all(|b| *b == 0) {
        return None;
    }
    let mut t = [0u8; 32];
    for (i, b) in big[..32].iter().enumerate() {
        t[31 - i] = *b;
    }
    Some(t)
}

proptest! {
    #![proptest_config(crate::props::config())]

    /// `block::target` agrees with the plain computation for any `bits`, small exponents favoured.
    #[test]
    fn target_matches_plain_computation(exp in prop_oneof![0u32..40, any::<u32>().prop_map(|x| x >> 24)], low in any::<u32>()) {
        let bits = (exp << 24) | (low & 0x00ff_ffff);
        prop_assert_eq!(target(bits), target_plain(bits), "bits {:#010x}", bits);
    }

    /// The instant: never before the block time nor the median of the 11 followers; nothing without 11.
    #[test]
    fn instant_never_before_block_or_median(t: u32, follow in proptest::collection::vec(any::<u32>(), 0..15)) {
        match proof_instant(t, &follow) {
            None => prop_assert_ne!(follow.len(), FOLLOW),
            Some(i) => {
                let mut s = follow.clone();
                s.sort_unstable();
                prop_assert!(i >= i64::from(t) && i >= i64::from(s[5]));
                prop_assert!(i == i64::from(t) || i == i64::from(s[5]));
            }
        }
    }

    /// The time: in every zone the later of block time and median, rounded up to the full minute (never before it,
    /// less than a minute after); its day holds that minute, computed the other way round from the day's start in the
    /// zone, and is never before the day of either instant; date, time of day and offset as written give back exactly
    /// that instant (daylight saving both ways, odd offsets, date-line zones).
    #[test]
    fn time_is_the_later_instant_rounded_up(t in 1_500_000_000u32..2_200_000_000, jitter in proptest::collection::vec(-7200i64..7200, 11), z in 0usize..ZONES.len()) {
        let follow: Vec<u32> = jitter.iter().map(|j| (i64::from(t) + j) as u32).collect();
        let mut times = [0u32; 12];
        times[0] = t;
        times[1..].copy_from_slice(&follow);
        let h = chain_of([EASY; 12], times, [5; 32]);
        let b = check_block_with(1, &[5; 32], &h, &h, floor()).unwrap();
        let p = proof_time(&b, ZONES[z]).unwrap();
        let tz = time_zone(ZONES[z]).unwrap();
        let mut s = follow.clone();
        s.sort_unstable();
        let later = i64::from(t.max(s[5]));
        let at = p.at.timestamp().as_second();
        prop_assert!(at >= later && at - later < 60 && at % 60 == 0, "{} for {}", at, later);
        let start = p.day().to_zoned(tz.clone()).unwrap().timestamp().as_second();
        let next = p.day().tomorrow().unwrap().to_zoned(tz.clone()).unwrap().timestamp().as_second();
        prop_assert!(start <= at && at < next, "{} not in [{start}, {next})", at);
        for x in [i64::from(t), i64::from(s[5])] {
            let own = jiff::Timestamp::from_second(x).unwrap().to_zoned(tz.clone()).date();
            prop_assert!(p.day() >= own);
        }
        let written = format!("{}:00{}", p.local(), p.offset().trim_start_matches("UTC"));
        let back: jiff::Timestamp = written.replace(' ', "T").parse().unwrap();
        prop_assert_eq!(back.as_second(), at, "{}", written);
        prop_assert_eq!(p.zone.as_str(), ZONES[z]);
    }
}
