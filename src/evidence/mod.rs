//! Proofs that a file existed no later than a day (`handbuch/nachweise.md`; plan `PLAN-ordner-nachweise.md` §4,
//! §5.7–5.10, §7): the pure core — no database, no network, no interface. The format is OpenTimestamps (`.ots`,
//! checkable by anyone with the free `ots` tool); the date comes only from Bitcoin block headers this module checks
//! itself.
//!
//! - `fields.rs`: the record of one file version, its five leaves (file, path, device, place, rest), each with its
//!   own nonce; fixed for good.
//! - `merkle.rs`: the tree of a row and of a round, in the OpenTimestamps client's layout; paths per leaf.
//! - `ots.rs`: `.ots` and timestamp trees, read strictly (canonical form, limits) and written.
//! - `calendar.rs`: what a calendar's HTTP answer means (stamp, still open, refused, invalid).
//! - `block.rs`: header, proof of work, the fixed lower bound of the difficulty, the 11 following blocks.
//! - `date.rs`: the one date function `proof_time`.
//! - `proof.rs`: a leaf's `.ots` over its rounds; checking a `.ots` against stored headers.
//! - `keys.rs`: the fixed evidence key with versions (procedure only; the secrets come from the app repo).
//! - `stored.rs`: a row's record and nonces as stored (canonical field groups, nonces as hex).
//! - `fuzz.rs`: entries of the fuzz targets `ots`, `kalender`, `blockkopf`, `feldgruppen`, `gespeichert`.

pub mod block;
pub mod calendar;
pub mod date;
pub mod fields;
pub mod fuzz;
pub mod keys;
pub mod merkle;
pub mod ots;
pub mod proof;
pub mod stored;

#[cfg(test)]
pub(crate) mod tests;
