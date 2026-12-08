//! Carrying proofs to another database (plan 5.16): „Back up all proofs“, „Restore proofs“ and „Include proofs“ when
//! a collection is sent or exported. Only the storage steps are here; what may be taken in decides the caller after
//! checking every row and round itself (services `evidence/transfer.rs`: a row's path must lead to its round's root, a
//! round's calendar answers read strictly, its blocks check again). Nothing here trusts a value from elsewhere beyond
//! storing it.
//!
//! Invariants: a received round is matched by its root (`UNIQUE (root)`), a received row by its file and record
//! (`UNIQUE (sha256, meta_sha256)`), so carrying the same proofs twice changes nothing; `device_id` stays the one in
//! the row's record (the device that stamped it); a received row is never `open` (it is in a round already, it must
//! not be stamped again here). Sealed values are sealed again under this database's ids. Items of restored cases go in
//! through `add_case_item`/`add_remote_case_item` (`evidence_case_items.rs`).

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
    /// the collection noted with the row or a linked document's, `document_id` then its document in that collection
    /// (`None` without one) — or of every collection, also deleted ones (`None`).
    pub fn evidence_to_carry(&self, context_id: Option<i64>) -> Result<Vec<EvidenceInfo>> {
        const IN_CONTEXT: &str = "SELECT l.document_id FROM evidence_documents l JOIN documents d ON d.id = l.document_id
                                  WHERE l.evidence_id = e.id AND d.context_id = ?1";
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {INFO_COLUMNS}, (SELECT MIN(document_id) FROM ({IN_CONTEXT})) FROM evidence e WHERE e.state IN ('sent', 'stamped')
               AND (?1 IS NULL OR e.context_id = ?1 OR EXISTS ({IN_CONTEXT}))
             ORDER BY e.id"
        ))?;
        let rows = stmt.query_map([context_id], |r| {
            let i = info(r)?;
            Ok(match context_id {
                Some(_) => EvidenceInfo { document_id: r.get(10)?, ..i },
                None => i,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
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
    /// record is kept; it gets the document as well with `link_known` (a collection's bundle: the same bundle in a
    /// second collection links it there too), otherwise only while no document links it (a restored backup). Returns
    /// its id and whether it is new.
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
                    let linked: bool =
                        self.conn.query_row("SELECT EXISTS (SELECT 1 FROM evidence_documents WHERE evidence_id = ?1)", [id], |r| r.get(0))?;
                    if e.link_known || !linked {
                        self.conn.execute("INSERT OR IGNORE INTO evidence_documents (evidence_id, document_id) VALUES (?1, ?2)", params![id, doc])?;
                        self.conn.execute("UPDATE evidence SET context_id = COALESCE(context_id, ?1) WHERE id = ?2", params![e.context_id, id])?;
                    }
                }
                return Ok((id, false));
            }
            self.conn.execute(
                "INSERT INTO evidence (sha256, byte_size, meta_sha256, meta_enc, nonces_enc, device_id,
                     context_id, root_id, why, seen_at, state, key_gen)
                 VALUES (?1, ?2, ?3, '', '', ?4, ?5, NULL, ?6, ?7, 'sent', ?8)",
                params![
                    sha,
                    record.rest.size as i64,
                    meta,
                    record.device.device_id,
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
            if let Some(doc) = e.document_id {
                self.conn.execute("INSERT INTO evidence_documents (evidence_id, document_id) VALUES (?1, ?2)", params![id, doc])?;
            }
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

    /// The meta checksum of a row (`evidence.meta_sha256`), to name it in a backup.
    pub fn evidence_meta_sha(&self, id: i64) -> Result<Option<String>> {
        Ok(self.conn.query_row("SELECT meta_sha256 FROM evidence WHERE id = ?1", [id], |r| r.get(0)).optional()?)
    }
}
