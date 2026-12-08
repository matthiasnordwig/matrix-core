//! OpenTimestamps proofs: the standard `.ots` file (`DetachedTimestampFile` of the reference client
//! `python-opentimestamps` 0.5, format version 1), the timestamp tree inside it, and a short encoding of an operation
//! chain (the path of one row up to the root of its round, `handbuch/nachweise.md` „Baum“).
//!
//! **Strict reader** (`handbuch/nachweise.md` „Strenger Leser“): only what Matrix itself writes and the calendars
//! answer is accepted — the file hash SHA-256, the operations append, prepend and SHA-256, the attestations
//! "pending" (calendar address) and "Bitcoin block". Everything else (RIPEMD-160, unknown attestations, …) is an
//! error, never skipped. The reader also demands the **canonical form** the reference client writes (attestations
//! before operations, each sorted and unique, varuints minimal), so a file it accepts is written back byte for byte
//! ([`DetachedFile::to_bytes`]); that is the round-trip property of the fuzz target `ots` (`fuzz.rs`).
//! Limits: input size and number of operations per [`Limits`] (calendar answers [`CALENDAR`]: 10 000 bytes like the
//! client, 256 operations), nesting depth 256 and message length 4 096 as in the reference client.
//!
//! Encoding (reference `opentimestamps/core/timestamp.py`): a node lists its items — attestations sorted, then
//! operations sorted (tag, then argument) — each but the last preceded by `0xff`; an attestation item is `0x00`, an
//! 8-byte tag and its payload as varbytes; an operation item is its tag (`0x08` SHA-256, `0xf0` append, `0xf1`
//! prepend; the latter two with the argument as varbytes, 1–4 096 bytes) followed by the node of its result.

use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

/// Start of every `.ots` file.
pub const MAGIC: &[u8; 31] = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94";
const MAJOR_VERSION: u8 = 1;
const TAG_SHA256: u8 = 0x08;
const TAG_APPEND: u8 = 0xf0;
const TAG_PREPEND: u8 = 0xf1;
const ATT_BITCOIN: [u8; 8] = [0x05, 0x88, 0x96, 0x0d, 0x73, 0xd7, 0x19, 0x01];
const ATT_PENDING: [u8; 8] = [0x83, 0xdf, 0xe3, 0x0d, 0x2e, 0xf9, 0x0c, 0x8e];
/// Longest message and operation argument (reference `Op.MAX_MSG_LENGTH`, `MAX_RESULT_LENGTH`).
const MAX_MSG: usize = 4096;
/// Nesting depth of a timestamp (reference `_recursion_limit`): a chain holds at most 255 operations.
const MAX_DEPTH: usize = 256;
const MAX_PAYLOAD: usize = 8192;
const MAX_URI: usize = 1000;
const URI_CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._/:";

/// Caps of one read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub max_bytes: usize,
    pub max_ops: usize,
}

/// A calendar's answer (§5.8: ≤ 10 000 bytes like the client; measured 12 operations pending, 38 complete).
pub const CALENDAR: Limits = Limits { max_bytes: 10_000, max_ops: 256 };
/// A whole `.ots` file or stored path: one row in a few rounds with up to four calendars stays far below.
pub const FILE: Limits = Limits { max_bytes: 100_000, max_ops: 4096 };

/// Why bytes are no acceptable proof.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OtsError {
    #[error("proof ends early")]
    Truncated,
    #[error("proof larger than {0} bytes")]
    TooLarge(usize),
    #[error("proof has more than {0} operations")]
    TooManyOps(usize),
    #[error("proof nested deeper than {MAX_DEPTH}")]
    TooDeep,
    #[error("not an OpenTimestamps file")]
    BadMagic,
    #[error("unsupported .ots version {0}")]
    BadVersion(u8),
    #[error("unsupported operation 0x{0:02x}")]
    UnsupportedOp(u8),
    #[error("unsupported attestation")]
    UnsupportedAttestation,
    #[error("invalid attestation payload")]
    BadAttestation,
    #[error("invalid operation argument")]
    BadArgument,
    #[error("message longer than {MAX_MSG} bytes")]
    MsgTooLong,
    #[error("not in canonical form")]
    NotCanonical,
    #[error("bytes after the end of the proof")]
    Trailing,
    #[error("messages do not match")]
    MsgMismatch,
}

/// One operation on the message.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Op {
    // Declaration order = tag order (0x08 < 0xf0 < 0xf1): the derived ordering is the reference client's.
    Sha256,
    Append(Vec<u8>),
    Prepend(Vec<u8>),
}

impl Op {
    /// The result of the operation on `msg`.
    pub fn apply(&self, msg: &[u8]) -> Result<Vec<u8>, OtsError> {
        if msg.len() > MAX_MSG {
            return Err(OtsError::MsgTooLong);
        }
        let r = match self {
            Op::Sha256 => Sha256::digest(msg).to_vec(),
            Op::Append(a) => [msg, a].concat(),
            Op::Prepend(a) => [a, msg].concat(),
        };
        if r.len() > MAX_MSG {
            return Err(OtsError::MsgTooLong);
        }
        Ok(r)
    }

    fn write(&self, out: &mut Vec<u8>) {
        match self {
            Op::Sha256 => out.push(TAG_SHA256),
            Op::Append(a) => {
                out.push(TAG_APPEND);
                write_varbytes(out, a);
            }
            Op::Prepend(a) => {
                out.push(TAG_PREPEND);
                write_varbytes(out, a);
            }
        }
    }
}

/// What vouches for the message of a node.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Attestation {
    // Declaration order = tag order (05… < 83…), as the reference client sorts.
    /// The message is the Merkle root of the Bitcoin block at this height.
    Bitcoin { height: u32 },
    /// A calendar promised a Bitcoin attestation; its address (never contacted by Matrix, §5.8).
    Pending { uri: String },
}

impl Attestation {
    fn write(&self, out: &mut Vec<u8>) {
        let mut payload = Vec::new();
        match self {
            Attestation::Bitcoin { height } => {
                out.extend_from_slice(&ATT_BITCOIN);
                write_varuint(&mut payload, u64::from(*height));
            }
            Attestation::Pending { uri } => {
                out.extend_from_slice(&ATT_PENDING);
                write_varbytes(&mut payload, uri.as_bytes());
            }
        }
        write_varbytes(out, &payload);
    }
}

/// A node of the timestamp tree: its message, the attestations of that message and the operations leading on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Timestamp {
    msg: Vec<u8>,
    attestations: BTreeSet<Attestation>,
    ops: BTreeMap<Op, Timestamp>,
}

impl Timestamp {
    pub fn new(msg: Vec<u8>) -> Self {
        Self { msg, attestations: BTreeSet::new(), ops: BTreeMap::new() }
    }

    pub fn msg(&self) -> &[u8] {
        &self.msg
    }

    pub fn attest(&mut self, a: Attestation) {
        self.attestations.insert(a);
    }

    /// Follows (adding where missing) the chain `ops` from this node; the node at its end.
    pub fn chain(&mut self, ops: &[Op]) -> Result<&mut Timestamp, OtsError> {
        let mut node = self;
        for op in ops {
            if !node.ops.contains_key(op) {
                let next = Timestamp::new(op.apply(&node.msg)?);
                node.ops.insert(op.clone(), next);
            }
            node = node.ops.get_mut(op).expect("inserted above");
        }
        Ok(node)
    }

    /// Adds everything of `other` (same message) to this node.
    pub fn merge(&mut self, other: &Timestamp) -> Result<(), OtsError> {
        if self.msg != other.msg {
            return Err(OtsError::MsgMismatch);
        }
        self.attestations.extend(other.attestations.iter().cloned());
        for (op, sub) in &other.ops {
            match self.ops.get_mut(op) {
                Some(mine) => mine.merge(sub)?,
                None => {
                    self.ops.insert(op.clone(), sub.clone());
                }
            }
        }
        Ok(())
    }

    /// Merges `other` into every node whose message is `other`'s (a calendar's upgrade for a pending commitment,
    /// like `ots upgrade`); how many nodes took it. Refused, with nothing merged, when the result could exceed
    /// `limits` (bound before merging: a calendar answering more and more must never grow a stored stamp past what
    /// reading accepts).
    pub fn merge_at(&mut self, other: &Timestamp, limits: Limits) -> Result<usize, OtsError> {
        let hits = self.nodes_with(&other.msg);
        if hits == 0 {
            return Ok(0);
        }
        if self.op_count() + hits * other.op_count() > limits.max_ops {
            return Err(OtsError::TooManyOps(limits.max_ops));
        }
        if self.to_bytes().len() + hits * other.to_bytes().len() > limits.max_bytes {
            return Err(OtsError::TooLarge(limits.max_bytes));
        }
        Ok(self.merge_into(other))
    }

    fn nodes_with(&self, msg: &[u8]) -> usize {
        usize::from(self.msg == msg) + self.ops.values().map(|s| s.nodes_with(msg)).sum::<usize>()
    }

    fn merge_into(&mut self, other: &Timestamp) -> usize {
        let mut n = 0;
        if self.msg == other.msg && self.merge(other).is_ok() {
            n += 1;
        }
        for sub in self.ops.values_mut() {
            n += sub.merge_into(other);
        }
        n
    }

    /// Every attestation with the message it vouches for, depth first in canonical order.
    pub fn attestations(&self) -> Vec<(&[u8], &Attestation)> {
        let mut out = Vec::new();
        self.collect(&mut out);
        out
    }

    fn collect<'a>(&'a self, out: &mut Vec<(&'a [u8], &'a Attestation)>) {
        out.extend(self.attestations.iter().map(|a| (self.msg.as_slice(), a)));
        for sub in self.ops.values() {
            sub.collect(out);
        }
    }

    /// Number of operations in the tree.
    pub fn op_count(&self) -> usize {
        self.ops.values().map(|s| 1 + s.op_count()).sum()
    }

    /// Longest chain of operations from this node.
    pub fn depth(&self) -> usize {
        self.ops.values().map(|s| 1 + s.depth()).max().unwrap_or(0)
    }

    /// Serialized as the reference client does (no header, no message).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.write(&mut out);
        out
    }

    fn write(&self, out: &mut Vec<u8>) {
        let n = self.attestations.len() + self.ops.len();
        let mut i = 0;
        for a in &self.attestations {
            i += 1;
            if i < n {
                out.push(0xff);
            }
            out.push(0x00);
            a.write(out);
        }
        for (op, sub) in &self.ops {
            i += 1;
            if i < n {
                out.push(0xff);
            }
            op.write(out);
            sub.write(out);
        }
    }

    /// Reads a timestamp for message `msg` that fills all of `data` (a calendar answer, see `calendar.rs`).
    pub fn read(data: &[u8], msg: &[u8], limits: Limits) -> Result<Self, OtsError> {
        if data.len() > limits.max_bytes {
            return Err(OtsError::TooLarge(limits.max_bytes));
        }
        if msg.len() > MAX_MSG {
            return Err(OtsError::MsgTooLong);
        }
        let mut r = Reader { data, pos: 0, ops: 0, max_ops: limits.max_ops };
        let t = r.timestamp(msg.to_vec(), MAX_DEPTH)?;
        r.end()?;
        Ok(t)
    }
}

/// A `.ots` file: the SHA-256 of a file and the timestamp tree from it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetachedFile {
    pub timestamp: Timestamp,
}

impl DetachedFile {
    /// An empty proof for the file with SHA-256 `digest`; operations and attestations come via [`Timestamp`].
    pub fn new(digest: [u8; 32]) -> Self {
        Self { timestamp: Timestamp::new(digest.to_vec()) }
    }

    /// The file's SHA-256.
    pub fn digest(&self) -> &[u8] {
        &self.timestamp.msg
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.push(MAJOR_VERSION);
        out.push(TAG_SHA256);
        out.extend_from_slice(&self.timestamp.msg);
        self.timestamp.write(&mut out);
        out
    }

    /// Reads a `.ots` file (strict, canonical, [`FILE`] limits unless told otherwise).
    pub fn read(data: &[u8], limits: Limits) -> Result<Self, OtsError> {
        if data.len() > limits.max_bytes {
            return Err(OtsError::TooLarge(limits.max_bytes));
        }
        let mut r = Reader { data, pos: 0, ops: 0, max_ops: limits.max_ops };
        if r.bytes(MAGIC.len())? != MAGIC {
            return Err(OtsError::BadMagic);
        }
        let version = r.byte()?;
        if version != MAJOR_VERSION {
            return Err(OtsError::BadVersion(version));
        }
        let hash_op = r.byte()?;
        if hash_op != TAG_SHA256 {
            return Err(OtsError::UnsupportedOp(hash_op));
        }
        let digest = r.bytes(32)?.to_vec();
        let timestamp = r.timestamp(digest, MAX_DEPTH)?;
        r.end()?;
        Ok(Self { timestamp })
    }
}

/// An operation chain as stored per row (`evidence_proofs.proof_enc`): the operations back to back.
pub fn encode_ops(ops: &[Op]) -> Vec<u8> {
    let mut out = Vec::new();
    for op in ops {
        op.write(&mut out);
    }
    out
}

/// Reads [`encode_ops`] (empty bytes = empty chain).
pub fn decode_ops(data: &[u8], limits: Limits) -> Result<Vec<Op>, OtsError> {
    if data.len() > limits.max_bytes {
        return Err(OtsError::TooLarge(limits.max_bytes));
    }
    let mut r = Reader { data, pos: 0, ops: 0, max_ops: limits.max_ops };
    let mut ops = Vec::new();
    while r.pos < data.len() {
        let tag = r.byte()?;
        ops.push(r.op(tag)?);
    }
    Ok(ops)
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    ops: usize,
    max_ops: usize,
}

impl<'a> Reader<'a> {
    fn byte(&mut self) -> Result<u8, OtsError> {
        Ok(self.bytes(1)?[0])
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8], OtsError> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len()).ok_or(OtsError::Truncated)?;
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn end(&self) -> Result<(), OtsError> {
        if self.pos == self.data.len() { Ok(()) } else { Err(OtsError::Trailing) }
    }

    /// LEB128, at most 9 bytes (63 bits) like the reference; minimal (no trailing zero group).
    fn varuint(&mut self) -> Result<u64, OtsError> {
        let mut value = 0u64;
        for i in 0..9 {
            let b = self.byte()?;
            value |= u64::from(b & 0x7f) << (7 * i);
            if b & 0x80 == 0 {
                if i > 0 && b == 0 {
                    return Err(OtsError::NotCanonical);
                }
                return Ok(value);
            }
        }
        Err(OtsError::BadArgument)
    }

    fn varbytes(&mut self, max: usize, min: usize) -> Result<&'a [u8], OtsError> {
        let n = self.varuint()?;
        if n > max as u64 || n < min as u64 {
            return Err(OtsError::BadArgument);
        }
        self.bytes(n as usize)
    }

    fn op(&mut self, tag: u8) -> Result<Op, OtsError> {
        self.ops += 1;
        if self.ops > self.max_ops {
            return Err(OtsError::TooManyOps(self.max_ops));
        }
        Ok(match tag {
            TAG_SHA256 => Op::Sha256,
            TAG_APPEND => Op::Append(self.varbytes(MAX_MSG, 1)?.to_vec()),
            TAG_PREPEND => Op::Prepend(self.varbytes(MAX_MSG, 1)?.to_vec()),
            other => return Err(OtsError::UnsupportedOp(other)),
        })
    }

    fn attestation(&mut self) -> Result<Attestation, OtsError> {
        let tag = self.bytes(8)?;
        let payload = self.varbytes(MAX_PAYLOAD, 0)?;
        let mut p = Reader { data: payload, pos: 0, ops: 0, max_ops: 0 };
        let a = if tag == ATT_BITCOIN {
            let h = p.varuint()?;
            Attestation::Bitcoin { height: u32::try_from(h).map_err(|_| OtsError::BadAttestation)? }
        } else if tag == ATT_PENDING {
            let uri = p.varbytes(MAX_URI, 0)?;
            if !uri.iter().all(|c| URI_CHARS.contains(c)) {
                return Err(OtsError::BadAttestation);
            }
            Attestation::Pending { uri: String::from_utf8(uri.to_vec()).map_err(|_| OtsError::BadAttestation)? }
        } else {
            return Err(OtsError::UnsupportedAttestation);
        };
        p.end().map_err(|_| OtsError::BadAttestation)?;
        Ok(a)
    }

    fn timestamp(&mut self, msg: Vec<u8>, depth: usize) -> Result<Timestamp, OtsError> {
        if depth == 0 {
            return Err(OtsError::TooDeep);
        }
        let mut t = Timestamp::new(msg);
        loop {
            let mut tag = self.byte()?;
            let more = tag == 0xff;
            if more {
                tag = self.byte()?;
            }
            if tag == 0x00 {
                let a = self.attestation()?;
                // canonical: attestations first, strictly increasing
                if !t.ops.is_empty() || t.attestations.last().is_some_and(|l| *l >= a) {
                    return Err(OtsError::NotCanonical);
                }
                t.attestations.insert(a);
            } else {
                let op = self.op(tag)?;
                if t.ops.last_key_value().is_some_and(|(l, _)| *l >= op) {
                    return Err(OtsError::NotCanonical);
                }
                let result = op.apply(&t.msg)?;
                let sub = self.timestamp(result, depth - 1)?;
                t.ops.insert(op, sub);
            }
            if !more {
                return Ok(t);
            }
        }
    }
}

fn write_varuint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn write_varbytes(out: &mut Vec<u8>, b: &[u8]) {
    write_varuint(out, b.len() as u64);
    out.extend_from_slice(b);
}
