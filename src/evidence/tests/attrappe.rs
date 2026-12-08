//! Test doubles for the proofs: a chain of headers mined under an easy bound, explorers that tell the truth or lie,
//! calendars that answer like the real ones (operations as measured in AP0/R3: append a nonce, SHA-256, prepend and
//! append small values, pending attestation; later the path through a transaction and the block's Merkle tree to a
//! Bitcoin attestation), and random records.

use sha2::{Digest, Sha256};

use crate::evidence::block::{target, Floor, Header, FOLLOW};
use crate::evidence::fields::{Device, Place, Record, Rest, Row};
use crate::evidence::ots::{Attestation, DetachedFile, Op, Timestamp};
use crate::evidence::proof::{verify_with, StoredBlock, Verdict};

/// Easy target (regtest): about every second hash meets it.
pub const EASY: u32 = 0x207f_ffff;

pub fn floor() -> Floor {
    Floor::for_tests(EASY)
}

/// `verify` of the file the `.ots` was made for, under the easy bound.
pub fn verify_own(file: &DetachedFile, blocks: &[StoredBlock]) -> Verdict {
    verify_with(file, file.digest().try_into().unwrap(), blocks, floor()).unwrap()
}

/// Small deterministic random source (splitmix64).
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    pub fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let mut out = [0u8; N];
        for b in out.iter_mut() {
            *b = self.next() as u8;
        }
        out
    }
    pub fn vec(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

/// A header with these fields, nonce searched until the hash meets `bits`.
pub fn mine(prev: [u8; 32], merkle: &[u8], time: u32, bits: u32) -> Header {
    let mut h = [0u8; 80];
    h[0..4].copy_from_slice(&0x2000_0000u32.to_le_bytes());
    h[4..36].copy_from_slice(&prev);
    h[36..68].copy_from_slice(merkle);
    h[68..72].copy_from_slice(&time.to_le_bytes());
    h[72..76].copy_from_slice(&bits.to_le_bytes());
    let t = target(bits).expect("valid bits");
    for nonce in 0u32.. {
        h[76..80].copy_from_slice(&nonce.to_le_bytes());
        let mut hash = Header(h).hash();
        hash.reverse();
        if hash <= t {
            return Header(h);
        }
    }
    unreachable!()
}

/// A main chain of mined headers starting at `base` height.
pub struct Chain {
    pub base: u32,
    /// time of the first block
    pub start: u32,
    pub headers: Vec<Header>,
    pub bits: u32,
}

impl Chain {
    pub fn new(base: u32) -> Self {
        Self { base, start: 1_800_000_000, headers: Vec::new(), bits: EASY }
    }

    pub fn next_height(&self) -> u32 {
        self.base + self.headers.len() as u32
    }

    fn tip_hash(&self) -> [u8; 32] {
        self.headers.last().map_or([7u8; 32], Header::hash)
    }

    /// Appends a block with Merkle root `merkle` at `time`; its height.
    pub fn push(&mut self, merkle: &[u8], time: u32) -> u32 {
        let h = mine(self.tip_hash(), merkle, time, self.bits);
        self.headers.push(h);
        self.next_height() - 1
    }

    /// Appends `n` blocks with random roots, times 10 min apart from the tip (with jitter, not monotonic).
    pub fn grow(&mut self, n: usize, rng: &mut Rng) {
        for _ in 0..n {
            let t = self.headers.last().map_or(self.start, Header::time);
            let time = (t as i64 + 600 + rng.below(1800) as i64 - 900).max(0) as u32;
            self.push(&rng.bytes::<32>(), time);
        }
    }

    /// The header at `height` and its 11 followers, as a truthful explorer gives them.
    pub fn twelve(&self, height: u32) -> Vec<Header> {
        let i = (height - self.base) as usize;
        self.headers[i..i + 1 + FOLLOW].to_vec()
    }

    /// The stored form of the block at `height`: header bytes and 880 bytes of followers.
    pub fn stored(&self, height: u32) -> (Vec<u8>, Vec<u8>) {
        let t = self.twelve(height);
        (t[0].0.to_vec(), t[1..].iter().flat_map(|h| h.0).collect())
    }
}

/// A calendar double. Its answers are operation chains ending in one attestation, like the real ones.
pub struct Calendar {
    pub uri: String,
    pub rng: Rng,
}

impl Calendar {
    pub fn new(name: &str, seed: u64) -> Self {
        Self { uri: format!("https://{name}.calendar.example"), rng: Rng(seed) }
    }

    /// Operations of a `POST /digest` answer: from the root to the commitment (append nonce, SHA-256, prepend 4,
    /// append 8 bytes, as measured).
    pub fn digest_ops(&mut self) -> Vec<Op> {
        vec![
            Op::Append(self.rng.vec(16)),
            Op::Sha256,
            Op::Prepend(self.rng.vec(4)),
            Op::Append(self.rng.vec(8)),
        ]
    }

    /// Operations of a `GET /timestamp/<commitment>` answer: through a transaction (prefix, suffix, double SHA-256)
    /// and the block's Merkle tree (`depth` levels of double SHA-256) to the block's Merkle root.
    pub fn upgrade_ops(&mut self, depth: usize) -> Vec<Op> {
        let mut ops = vec![Op::Prepend(self.rng.vec(42)), Op::Append(self.rng.vec(10)), Op::Sha256, Op::Sha256];
        for _ in 0..depth {
            let sibling = self.rng.vec(32);
            ops.push(if self.rng.next().is_multiple_of(2) { Op::Append(sibling) } else { Op::Prepend(sibling) });
            ops.push(Op::Sha256);
            ops.push(Op::Sha256);
        }
        ops
    }
}

/// A timestamp for `msg` along `ops`, ending in `att`.
pub fn stamp(msg: &[u8], ops: &[Op], att: Attestation) -> Timestamp {
    let mut t = Timestamp::new(msg.to_vec());
    t.chain(ops).expect("valid ops").attest(att);
    t
}

/// A calendar's whole story for one round root: digest answer (pending), then upgrade into a new block of `chain`
/// followed by 11 blocks. Returns the merged stamp (root → commitment with pending, → block with Bitcoin) and the
/// block's height and the whole chain of operations from the root to the block.
pub fn confirm(cal: &mut Calendar, root: &[u8], chain: &mut Chain, rng: &mut Rng) -> (Timestamp, u32, Vec<Op>) {
    let digest = cal.digest_ops();
    let mut t = stamp(root, &digest, Attestation::Pending { uri: cal.uri.clone() });
    let commitment = crate::evidence::merkle::run(root, &digest).expect("ops");
    let up = cal.upgrade_ops(1 + rng.below(12) as usize);
    let merkle = crate::evidence::merkle::run(&commitment, &up).expect("ops");
    let time = chain.headers.last().map_or(chain.start, |h| h.time() + 600);
    let height = chain.push(&merkle, time);
    let upgrade = stamp(&commitment, &up, Attestation::Bitcoin { height });
    assert_eq!(t.merge_at(&upgrade, crate::evidence::ots::FILE).unwrap(), 1);
    chain.grow(FOLLOW, rng);
    (t, height, [digest, up].concat())
}

/// Only the pending part of a calendar's answer.
pub fn pending(cal: &mut Calendar, root: &[u8]) -> Timestamp {
    let ops = cal.digest_ops();
    stamp(root, &ops, Attestation::Pending { uri: cal.uri.clone() })
}

fn text(rng: &mut Rng, max: u64) -> String {
    const CHARS: &[char] = &['a', 'Z', '0', '/', ' ', 'ä', 'ß', '"', '\\', '\n', '\u{1}', '日', '😀', '.', '-'];
    (0..rng.below(max + 1)).map(|_| CHARS[rng.below(CHARS.len() as u64) as usize]).collect()
}

fn opt<T>(rng: &mut Rng, f: impl FnOnce(&mut Rng) -> T) -> Option<T> {
    (!rng.next().is_multiple_of(3)).then(|| f(rng))
}

/// A random record (every optional value sometimes missing, odd characters in texts).
pub fn record(rng: &mut Rng) -> Record {
    Record {
        sha256: rng.bytes(),
        path: text(rng, 40),
        device: Device { device_id: text(rng, 12), name: opt(rng, |r| text(r, 10)), model: opt(rng, |r| text(r, 10)) },
        place: opt(rng, |r| Place {
            lat: (r.below(180_000_000) as f64) / 1e6 - 90.0,
            lon: (r.below(360_000_000) as f64) / 1e6 - 180.0,
            acc: opt(r, |r| r.below(5000) as f64 / 10.0),
        }),
        rest: Rest {
            size: rng.next() >> rng.below(64),
            seen_at: rng.next() as i64,
            taken_at: opt(rng, |r| r.next() as i64),
            tz: opt(rng, |r| r.below(1681) as i32 - 840),
            origin: opt(rng, |r| text(r, 10)),
        },
    }
}

pub fn row(rng: &mut Rng) -> Row {
    Row { record: record(rng), nonces: [rng.bytes(), rng.bytes(), rng.bytes(), rng.bytes(), rng.bytes()] }
}

/// SHA-256 helper.
pub fn sha(b: &[u8]) -> [u8; 32] {
    Sha256::digest(b).into()
}
