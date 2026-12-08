//! Carrying proofs to another database (plan 5.16): „Back up all proofs“, „Restore proofs“ and „Include proofs“ when
//! a collection is sent or exported. Only the storage steps are here; what may be taken in decides the caller after
//! checking every row and round itself (services `evidence/transfer.rs`: a row's path must lead to its round's root, a
//! round's calendar answers read strictly, its blocks check again). Nothing here trusts a value from elsewhere beyond
//! storing it.
//!
//! Invariants: a received round is matched by its root (`UNIQUE (root)`), a received row by its file and record
//! (`UNIQUE (sha256, meta_sha256)`), so carrying the same proofs twice changes nothing; `device_id` stays the one in
//! the row's record (the device that stamped it); a received row is never `open` (it is in a round already, it must
//! not be stamped again here). Sealed values are sealed again under this database's ids.

use std::collections::BTreeMap;

use rusqlite::{params, OptionalExtension};

use super::evidence::{err, info, INFO_COLUMNS};
use super::models::{EvidenceInfo, ReceivedEvidence, ReceivedRound};
use super::{Database, Result};
use crate::evidence::fields::hex;
use crate::evidence::keys::EvidenceKeys;
use crate::evidence::stored;

impl Database {
    /// The rows a transfer carries: sent or stamped (open rows have no proof yet), of collection `context_id` — by
    /// the collection noted with the row or its document's — or of every collection, also deleted ones (`None`).
    pub fn evidence_to_carry(&self, context_id: Option<i64>) -> Result<Vec<EvidenceInfo>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {INFO_COLUMNS} FROM evidence WHERE state IN ('sent', 'stamped')
               AND (?1 IS NULL OR context_id = ?1 OR document_id IN (SELECT id FROM documents WHERE context_id = ?1))
             ORDER BY id"
        ))?;
        let rows = stmt.query_map([context_id], info)?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// The round with `r.root`, recorded when it is new (`pending`, no blocks; the caller adds them with
    /// `update_round`). Returns its id and whether it is new.
    pub fn receive_round(&self, keys: &EvidenceKeys, r: &ReceivedRound) -> Result<(i64, bool)> {
        if let Some(id) = self.round_by_root(&r.root)? {
            return Ok((id, false));
        }
        self.in_savepoint("receive_round", || {
            self.conn.execute(
                "INSERT INTO stamp_rounds (root, leaves, sent_at, calendars_enc, state, key_gen) VALUES (?1, ?2, ?3, '', 'pending', ?4)",
                params![r.root.as_slice(), r.leaves, r.sent_at, keys.current()],
            )?;
            let id = self.conn.last_insert_rowid();
            let m: BTreeMap<&str, String> = r.calendars.iter().map(|(k, v)| (k.as_str(), hex(v))).collect();
            let text = serde_json::to_string(&m)?;
            let (version, cal) = keys.seal("stamp_rounds", "calendars_enc", id, &text);
            self.conn.execute("UPDATE stamp_rounds SET calendars_enc = ?1, key_gen = ?2 WHERE id = ?3", params![cal, version, id])?;
            Ok((id, true))
        })
    }

    /// The row of `e` (state `sent`; the caller's `update_round` marks it stamped). A row with the same file and
    /// record is kept and only gets the document when it had none. Returns its id and whether it is new.
    pub fn receive_evidence(&self, keys: &EvidenceKeys, e: &ReceivedEvidence) -> Result<(i64, bool)> {
        let record = &e.row.record;
        let sha = hex(&record.sha256);
        let meta = hex(&record.meta_sha256().map_err(err)?);
        let record_text = stored::record_text(record).map_err(err)?;
        let nonces_text = stored::nonces_text(&e.row.nonces);
        self.in_savepoint("receive_evidence", || {
            let known: Option<i64> = self
                .conn
                .query_row("SELECT id FROM evidence WHERE sha256 = ?1 AND meta_sha256 = ?2", params![sha, meta], |r| r.get(0))
                .optional()?;
            if let Some(id) = known {
                if let Some(doc) = e.document_id {
                    self.conn.execute(
                        "UPDATE evidence SET document_id = ?1, context_id = COALESCE(context_id, ?2) WHERE id = ?3 AND document_id IS NULL",
                        params![doc, e.context_id, id],
                    )?;
                }
                return Ok((id, false));
            }
            self.conn.execute(
                "INSERT INTO evidence (sha256, byte_size, meta_sha256, meta_enc, nonces_enc, device_id, document_id,
                     context_id, root_id, why, seen_at, state, key_gen)
                 VALUES (?1, ?2, ?3, '', '', ?4, ?5, ?6, NULL, ?7, ?8, 'sent', ?9)",
                params![
                    sha,
                    record.rest.size as i64,
                    meta,
                    record.device.device_id,
                    e.document_id,
                    e.context_id,
                    e.why,
                    e.seen_at,
                    keys.current()
                ],
            )?;
            let id = self.conn.last_insert_rowid();
            let (version, meta_enc) = keys.seal("evidence", "meta_enc", id, &record_text);
            let (_, nonces_enc) = keys.seal("evidence", "nonces_enc", id, &nonces_text);
            self.conn.execute(
                "UPDATE evidence SET meta_enc = ?1, nonces_enc = ?2, key_gen = ?3 WHERE id = ?4",
                params![meta_enc, nonces_enc, version, id],
            )?;
            Ok((id, true))
        })
    }

    /// Row `evidence_id` is in round `round_id` by `path` (`ots::encode_ops`); `false` when it was known already.
    pub fn receive_proof(&self, keys: &EvidenceKeys, evidence_id: i64, round_id: i64, path: &[u8]) -> Result<bool> {
        let known: bool = self.conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM evidence_proofs WHERE evidence_id = ?1 AND round_id = ?2)",
            params![evidence_id, round_id],
            |r| r.get(0),
        )?;
        if known {
            return Ok(false);
        }
        let (version, enc) = keys.seal("evidence_proofs", "proof_enc", super::evidence_rounds::proof_aad_id(evidence_id, round_id), &hex(path));
        self.conn.execute(
            "INSERT INTO evidence_proofs (evidence_id, round_id, proof_enc, key_gen) VALUES (?1, ?2, ?3, ?4)",
            params![evidence_id, round_id, enc, version],
        )?;
        self.conn.execute("UPDATE evidence SET state = 'sent' WHERE id = ?1 AND state = 'open'", [evidence_id])?;
        Ok(true)
    }

    /// The row with this file and record, if any (`UNIQUE (sha256, meta_sha256)`).
    pub fn evidence_by_record(&self, sha256: &str, meta_sha256: &str) -> Result<Option<i64>> {
        Ok(self
            .conn
            .query_row("SELECT id FROM evidence WHERE sha256 = ?1 AND meta_sha256 = ?2", params![sha256, meta_sha256], |r| r.get(0))
            .optional()?)
    }

    /// An item of a restored case at the end: a proof here (`evidence_id`) or one on another device
    /// (`remote`: device id and its proof's number there). `None` when the case shows it already.
    pub fn restore_case_item(
        &self,
        keys: &EvidenceKeys,
        case_id: i64,
        evidence_id: Option<i64>,
        remote: Option<(&str, i64)>,
        shown: &str,
        hash_only: bool,
    ) -> Result<Option<i64>> {
        match (evidence_id, remote) {
            (Some(id), _) => self.add_case_item(keys, case_id, id, shown, hash_only),
            (None, Some((device, number))) => self.in_savepoint("restore_case_item", || {
                let known: bool = self.conn.query_row(
                    "SELECT EXISTS (SELECT 1 FROM evidence_case_items WHERE case_id = ?1 AND remote_device = ?2 AND remote_evidence = ?3)",
                    params![case_id, device, number],
                    |r| r.get(0),
                )?;
                if known {
                    return Ok(None);
                }
                let position: i64 = self.conn.query_row(
                    "SELECT COALESCE(MAX(position) + 1, 0) FROM evidence_case_items WHERE case_id = ?1",
                    [case_id],
                    |r| r.get(0),
                )?;
                self.conn.execute(
                    "INSERT INTO evidence_case_items (case_id, remote_device, remote_evidence, shown_enc, hash_only, position)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![case_id, device, number, super::evidence_case_items::sealed(keys, case_id, position, shown), hash_only as i64, position],
                )?;
                Ok(Some(position))
            }),
            (None, None) => Ok(None),
        }
    }

    /// The meta checksum of a row (`evidence.meta_sha256`), to name it in a backup.
    pub fn evidence_meta_sha(&self, id: i64) -> Result<Option<String>> {
        Ok(self.conn.query_row("SELECT meta_sha256 FROM evidence WHERE id = ?1", [id], |r| r.get(0)).optional()?)
    }
}
