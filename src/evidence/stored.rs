//! A row's record and nonces as stored (`evidence.meta_enc`, `evidence.nonces_enc`, before sealing with `keys.rs`):
//! the record as its four canonical field groups (`fields.rs`), one per line, so what is read back gives exactly the
//! leaves that were stamped (no second serialisation that could round a number differently); the five nonces as hex,
//! one per line. Canonical JSON escapes control characters, so a group never contains a line break.

use super::fields::{hex, FieldError, Group, GroupValue, Nonce, Record, Row, NONCE_LEN};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StoredError {
    #[error(transparent)]
    Field(#[from] FieldError),
    #[error("stored record or nonces have the wrong form")]
    Form,
    #[error("the field groups of a stored record name different files")]
    Mixed,
}

const GROUPS: [Group; 4] = [Group::Path, Group::Device, Group::Place, Group::Rest];

/// The record as stored: the canonical JSON of path, device, place, rest, one per line.
pub fn record_text(r: &Record) -> Result<String, FieldError> {
    let mut lines = Vec::with_capacity(4);
    for g in GROUPS {
        let b = r.group_bytes(g)?.expect("not the file group");
        lines.push(String::from_utf8(b).expect("canonical JSON is UTF-8"));
    }
    Ok(lines.join("\n"))
}

/// Reads [`record_text`] back.
pub fn read_record(text: &str) -> Result<Record, StoredError> {
    let lines: Vec<&str> = text.split('\n').collect();
    let [p, d, pl, r] = lines.as_slice() else { return Err(StoredError::Form) };
    let (GroupValue::Path { sha256, path }, GroupValue::Device { sha256: s2, device }, GroupValue::Place { sha256: s3, place }, GroupValue::Rest { sha256: s4, rest }) = (
        GroupValue::parse(Group::Path, p.as_bytes())?,
        GroupValue::parse(Group::Device, d.as_bytes())?,
        GroupValue::parse(Group::Place, pl.as_bytes())?,
        GroupValue::parse(Group::Rest, r.as_bytes())?,
    ) else {
        unreachable!("parse returns the variant of its group")
    };
    if [s2, s3, s4] != [sha256; 3] {
        return Err(StoredError::Mixed);
    }
    Ok(Record { sha256, path, device, place, rest })
}

/// The five nonces as stored: hex, one per line.
pub fn nonces_text(n: &[Nonce; 5]) -> String {
    n.iter().map(|x| hex(x)).collect::<Vec<_>>().join("\n")
}

/// Reads [`nonces_text`] back.
pub fn read_nonces(text: &str) -> Result<[Nonce; 5], StoredError> {
    let mut out = [[0u8; NONCE_LEN]; 5];
    let lines: Vec<&str> = text.split('\n').collect();
    if lines.len() != 5 {
        return Err(StoredError::Form);
    }
    for (o, l) in out.iter_mut().zip(lines) {
        if l.len() != 2 * NONCE_LEN {
            return Err(StoredError::Form);
        }
        for (i, b) in o.iter_mut().enumerate() {
            *b = u8::from_str_radix(l.get(2 * i..2 * i + 2).ok_or(StoredError::Form)?, 16).map_err(|_| StoredError::Form)?;
        }
    }
    Ok(out)
}

/// A row from its stored texts.
pub fn read_row(record: &str, nonces: &str) -> Result<Row, StoredError> {
    Ok(Row { record: read_record(record)?, nonces: read_nonces(nonces)? })
}
