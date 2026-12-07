//! A row's `.ots` for one leaf, and checking a `.ots` against stored block headers without network
//! (`handbuch/nachweise.md` „Prüfen“, plan §5.9/§5.10).
//!
//! The proof of leaf `g` of a row: from the leaf's digest the row's own path (nonce, then the five-leaf tree,
//! `fields.rs`), then per round the path to that round's root (`merkle.rs`, stored per row), then the calendars'
//! answers for that root (`calendar.rs`, upgrades merged in). A row in two rounds (second round after 48 h) gets both
//! branches in one tree. Checking takes **the earliest fully checked confirmation** (by its proof instant, `date.rs`);
//! a Bitcoin attestation whose stored block no longer checks is reported, never skipped (silent self-check, §5.9).

use super::block::{BlockError, CheckedBlock, Floor};
use super::date::proof_instant;
use super::fields::{FieldError, Group, Row};
use super::ots::{Attestation, DetachedFile, Op, OtsError, Timestamp};

/// One round a row is in: the path from the row's root to the round's root, and the calendar answers for that root.
#[derive(Debug, Clone, Copy)]
pub struct RoundProof<'a> {
    pub chain: &'a [Op],
    pub stamps: &'a [Timestamp],
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ProofError {
    #[error(transparent)]
    Field(#[from] FieldError),
    #[error(transparent)]
    Ots(#[from] OtsError),
}

/// The `.ots` of leaf `g` of `row` over `rounds`.
pub fn assemble(row: &Row, g: Group, rounds: &[RoundProof]) -> Result<DetachedFile, ProofError> {
    let mut file = DetachedFile::new(row.record.group_digest(g)?);
    let to_row_root = row.group_path(g)?;
    for round in rounds {
        let node = file.timestamp.chain(&[to_row_root.as_slice(), round.chain].concat())?;
        for stamp in round.stamps {
            node.merge(stamp)?;
        }
    }
    // the reference client reads at most 255 operations in a chain
    if file.timestamp.depth() >= 256 {
        return Err(ProofError::Ots(OtsError::TooDeep));
    }
    Ok(file)
}

/// A confirming block as stored (`stamp_rounds.block_height`, `block_header`, `follow_headers`).
#[derive(Debug, Clone, Copy)]
pub struct StoredBlock<'a> {
    pub height: u32,
    pub header: &'a [u8],
    pub follow: &'a [u8],
}

/// Result of checking a `.ots`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Verdict {
    /// The earliest confirmation that checked fully: the proof's date comes from it (`date::proof_day`).
    pub earliest: Option<CheckedBlock>,
    /// Bitcoin attestations whose stored block failed the check (database damaged or changed: say so loudly).
    pub failed: Vec<(u32, BlockError)>,
    /// Bitcoin attestations without a stored block yet (still being fetched).
    pub unchecked: Vec<u32>,
    /// Calendar promises not yet upgraded.
    pub pending: usize,
}

/// Checks `file` against `blocks` with bound `floor` (the app: [`Floor::MAINNET`]).
pub fn verify(file: &DetachedFile, blocks: &[StoredBlock], floor: Floor) -> Verdict {
    let mut v = Verdict::default();
    for (msg, att) in file.timestamp.attestations() {
        match att {
            Attestation::Pending { .. } => v.pending += 1,
            Attestation::Bitcoin { height } => {
                let stored: Vec<_> = blocks.iter().filter(|b| b.height == *height).collect();
                if stored.is_empty() {
                    v.unchecked.push(*height);
                }
                for b in stored {
                    match CheckedBlock::recheck(b.height, b.header, b.follow, msg, floor) {
                        Ok(c) => {
                            if v.earliest.as_ref().is_none_or(|e| key(&c) < key(e)) {
                                v.earliest = Some(c);
                            }
                        }
                        Err(e) => v.failed.push((*height, e)),
                    }
                }
            }
        }
    }
    v
}

/// Order of confirmations: proof instant, then height.
fn key(b: &CheckedBlock) -> (i64, u32) {
    let times: Vec<u32> = b.follow().iter().map(|h| h.time()).collect();
    (proof_instant(b.header().time(), &times).expect("11 following blocks"), b.height())
}
