//! Checking a Bitcoin block ourselves instead of trusting a calendar or explorer (`handbuch/nachweise.md`
//! „Blockprüfung“, plan §5.9): the 80-byte header, its proof of work (hash ≤ target from `bits`), a **fixed lower
//! bound** of the difficulty ([`Floor::MAINNET`], set once, never raised: older real blocks must keep passing), the
//! 11 following headers (chained by the previous-block hash, each with work over the same bound) and the Merkle root
//! = the result of the proof's operations. Only a [`CheckedBlock`] gives a date (`date.rs`); it exists only through
//! [`check_block`] or [`CheckedBlock::recheck`], so "no date without 11 checked following blocks" holds by type;
//! both are fixed to [`Floor::MAINNET`] (an easier bound only crate-internally, for tests with mined headers).
//!
//! Byte orders: hashes as in the header (internal order); compared with the target as a little-endian number.
//! Explorers deliver the header as 160 hex digits ([`Header::from_hex`], strict but for one line end).

use sha2::{Digest, Sha256};

/// Following blocks needed for a date (and for depth: the usual 6 confirmations are covered).
pub const FOLLOW: usize = 11;

/// Why a block is not accepted.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BlockError {
    #[error("block header must be 80 bytes / 160 hex digits")]
    BadLength,
    #[error("block header is no hex")]
    BadHex,
    #[error("block {0}: invalid target")]
    BadTarget(usize),
    #[error("block {0}: difficulty below the fixed lower bound")]
    BelowFloor(usize),
    #[error("block {0}: proof of work does not meet its target")]
    NoWork(usize),
    #[error("block {0} does not follow the block before it")]
    BrokenChain(usize),
    #[error("need the block and {FOLLOW} following blocks, got {0} blocks")]
    Count(usize),
    #[error("block's Merkle root is not the proof's result")]
    MerkleMismatch,
    #[error("the two explorers disagree")]
    ExplorersDisagree,
}

/// An 80-byte block header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header(pub [u8; 80]);

impl Header {
    pub fn from_bytes(b: &[u8]) -> Result<Self, BlockError> {
        Ok(Header(b.try_into().map_err(|_| BlockError::BadLength)?))
    }

    /// Exactly 160 hex digits (either case) — an explorer's `/block/<hash>/header` answer. One line end after them
    /// (`\n` or `\r\n`, as some explorers and proxies add) is cut off; any other byte, before, inside or after, is refused.
    pub fn from_hex(text: &[u8]) -> Result<Self, BlockError> {
        let text = without_line_end(text);
        if text.len() != 160 {
            return Err(BlockError::BadLength);
        }
        let mut out = [0u8; 80];
        for (i, o) in out.iter_mut().enumerate() {
            let d = |c: u8| (c as char).to_digit(16).ok_or(BlockError::BadHex);
            *o = (d(text[2 * i])? * 16 + d(text[2 * i + 1])?) as u8;
        }
        Ok(Header(out))
    }

    pub fn to_hex(&self) -> String {
        super::fields::hex(&self.0)
    }

    /// Double SHA-256 of the header (internal byte order).
    pub fn hash(&self) -> [u8; 32] {
        Sha256::digest(Sha256::digest(self.0)).into()
    }

    pub fn prev(&self) -> &[u8] {
        &self.0[4..36]
    }

    pub fn merkle_root(&self) -> &[u8] {
        &self.0[36..68]
    }

    /// Block time as the miner set it (Unix seconds).
    pub fn time(&self) -> u32 {
        u32::from_le_bytes(self.0[68..72].try_into().expect("4 bytes"))
    }

    pub fn bits(&self) -> u32 {
        u32::from_le_bytes(self.0[72..76].try_into().expect("4 bytes"))
    }

    /// Hash ≤ the header's own target, and that target no easier than `floor`; `i` names the block in errors.
    fn check_work(&self, floor: Floor, i: usize) -> Result<(), BlockError> {
        let own = target(self.bits()).ok_or(BlockError::BadTarget(i))?;
        if own > target(floor.0).expect("valid floor") {
            return Err(BlockError::BelowFloor(i));
        }
        let mut h = self.hash();
        h.reverse(); // little-endian number → big-endian bytes, comparable with the target
        if h > own {
            return Err(BlockError::NoWork(i));
        }
        Ok(())
    }
}

/// `text` without one line end at its end (`\n` or `\r\n`): what [`Header::from_hex`] cuts off.
pub(crate) fn without_line_end(text: &[u8]) -> &[u8] {
    text.strip_suffix(b"\r\n").or_else(|| text.strip_suffix(b"\n")).unwrap_or(text)
}

/// The target of compact `bits` as a 256-bit big-endian number; `None` if negative, zero or over 256 bits (as
/// Bitcoin Core's `SetCompact` with its overflow and negative flags).
pub fn target(bits: u32) -> Option<[u8; 32]> {
    let exp = (bits >> 24) as usize;
    let mant = bits & 0x007f_ffff;
    if bits & 0x0080_0000 != 0 && mant != 0 {
        return None;
    }
    let mut t = [0u8; 32];
    for i in 0..3 {
        let byte = ((mant >> (8 * (2 - i))) & 0xff) as u8;
        // weight 256^(exp-1-i); bytes below 256^0 are shifted out
        let Some(power) = exp.checked_sub(1 + i) else { continue };
        if power >= 32 {
            if byte != 0 {
                return None;
            }
            continue;
        }
        t[31 - power] = byte;
    }
    (t != [0u8; 32]).then_some(t)
}

/// Lower bound of the difficulty, as the easiest accepted target in compact form. Crate-internal: the public checks
/// are fixed to [`Floor::MAINNET`]; only tests in this crate mine headers under an easier bound (`*_with`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Floor(u32);

impl Floor {
    /// **Fixed, never raised** (plan §5.9): about a tenth of the difficulty when it was set (2026-12-07, block
    /// 979 202 had 1.45 × 10¹⁴; this target is difficulty 1.41 × 10¹³, last met by real blocks in early 2020).
    /// Raising it would fail older real proofs in the self-check; a block with this much work costs more than any
    /// proof is worth to fake.
    pub(crate) const MAINNET: Floor = Floor(0x1714_0000);

    /// Another bound, for tests that mine their own headers (the app always uses [`Floor::MAINNET`]).
    pub(crate) fn for_tests(bits: u32) -> Self {
        assert!(target(bits).is_some(), "invalid bits");
        Floor(bits)
    }
}

/// A block whose header, work and 11 following headers were checked: the only source of a date.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedBlock {
    height: u32,
    header: Header,
    follow: [Header; FOLLOW],
}

impl CheckedBlock {
    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn follow(&self) -> &[Header; FOLLOW] {
        &self.follow
    }

    /// The 11 following headers as stored (`stamp_round_blocks.follow_headers`, 880 bytes).
    pub fn follow_bytes(&self) -> Vec<u8> {
        self.follow.iter().flat_map(|h| h.0).collect()
    }

    /// Checks stored headers again (no network): `header` and `follow` (880 bytes) as saved, against `msg`.
    pub fn recheck(height: u32, header: &[u8], follow: &[u8], msg: &[u8]) -> Result<Self, BlockError> {
        Self::recheck_with(height, header, follow, msg, Floor::MAINNET)
    }

    pub(crate) fn recheck_with(height: u32, header: &[u8], follow: &[u8], msg: &[u8], floor: Floor) -> Result<Self, BlockError> {
        let header = Header::from_bytes(header)?;
        if !follow.len().is_multiple_of(80) {
            return Err(BlockError::BadLength);
        }
        let follow: Vec<Header> = follow.chunks(80).map(Header::from_bytes).collect::<Result<_, _>>()?;
        checked(height, header, &follow, msg, floor)
    }
}

/// The block at `height` that the proof's operations end in (`msg`), from two explorers: each gave the block and
/// the 11 following headers in height order. Both must agree; work, bound, chain and Merkle root are checked.
pub fn check_block(height: u32, msg: &[u8], from_a: &[Header], from_b: &[Header]) -> Result<CheckedBlock, BlockError> {
    check_block_with(height, msg, from_a, from_b, Floor::MAINNET)
}

pub(crate) fn check_block_with(height: u32, msg: &[u8], from_a: &[Header], from_b: &[Header], floor: Floor) -> Result<CheckedBlock, BlockError> {
    if from_a != from_b {
        return Err(BlockError::ExplorersDisagree);
    }
    let (first, follow) = from_a.split_first().ok_or(BlockError::Count(0))?;
    checked(height, *first, follow, msg, floor)
}

fn checked(height: u32, header: Header, follow: &[Header], msg: &[u8], floor: Floor) -> Result<CheckedBlock, BlockError> {
    let follow: [Header; FOLLOW] = follow.try_into().map_err(|_| BlockError::Count(1 + follow.len()))?;
    header.check_work(floor, 0)?;
    let mut prev = header.hash();
    for (i, h) in follow.iter().enumerate() {
        if h.prev() != prev {
            return Err(BlockError::BrokenChain(i + 1));
        }
        h.check_work(floor, i + 1)?;
        prev = h.hash();
    }
    if header.merkle_root() != msg {
        return Err(BlockError::MerkleMismatch);
    }
    Ok(CheckedBlock { height, header, follow })
}
