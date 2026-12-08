//! CRUD for `evidence` (schema_v92): one row per stamped version of a file, its record and nonces sealed with the
//! fixed evidence key (`evidence/keys.rs`, `evidence/stored.rs`). Rounds and their paths: `evidence_rounds.rs`.
//!
//! Invariants: the same file version with the same record is one row (`UNIQUE (sha256, meta_sha256)`); a file has at
//! most one *open* version — a newer one replaces it while nothing was sent (plan 5.2 „ständig geänderte Dateien“);
//! a version that was sent or stamped stays and points to the newer one (`superseded_by`). Nothing here deletes a sent
//! or stamped row.

use rusqlite::{params, OptionalExtension};

use super::models::{EvidenceCandidate, EvidenceCounts, EvidenceInfo, NewEvidence};
use super::{CoreError, Database, Result};
use crate::evidence::fields::{hex, Row};
use crate::evidence::keys::EvidenceKeys;
use crate::evidence::stored;

pub(super) fn err(e: impl std::fmt::Display) -> CoreError {
    CoreError::Evidence(e.to_string())
}

pub(super) const INFO_COLUMNS: &str =
    "id, sha256, byte_size, device_id, document_id, context_id, superseded_by, why, seen_at, state";

pub(super) fn info(r: &rusqlite::Row) -> rusqlite::Result<EvidenceInfo> {
    Ok(EvidenceInfo {
        id: r.get(0)?,
        sha256: r.get(1)?,
        byte_size: r.get(2)?,
        device_id: r.get(3)?,
        document_id: r.get(4)?,
        context_id: r.get(5)?,
        superseded_by: r.get(6)?,
        why: r.get(7)?,
        seen_at: r.get(8)?,
        state: r.get(9)?,
    })
}

impl Database {
    /// Stores a file version to stamp (state `open`). `None` when the same version with the same record is already
    /// there. An open version of the same document with another content is replaced; sent or stamped versions of it
    /// point to the new one.
    pub fn add_evidence(&self, keys: &EvidenceKeys, e: &NewEvidence) -> Result<Option<i64>> {
        let record = &e.row.record;
        let sha = hex(&record.sha256);
        let meta = hex(&record.meta_sha256().map_err(err)?);
        let record_text = stored::record_text(record).map_err(err)?;
        let nonces_text = stored::nonces_text(&e.row.nonces);
        self.in_savepoint("add_evidence", || {
            let known: Option<i64> = self
                .conn
                .query_row("SELECT id FROM evidence WHERE sha256 = ?1 AND meta_sha256 = ?2", params![sha, meta], |r| r.get(0))
                .optional()?;
            if known.is_some() {
                return Ok(None);
            }
            if let Some(doc) = e.document_id {
                // open rows are in no round and no case: replaced, not kept
                self.drop_open_versions(doc, &sha)?;
            }
            self.conn.execute(
                "INSERT INTO evidence (sha256, byte_size, meta_sha256, meta_enc, nonces_enc, device_id, document_id,
                     context_id, root_id, why, seen_at, state, key_gen)
                 VALUES (?1, ?2, ?3, '', '', ?4, ?5, ?6, ?7, ?8, ?9, 'open', ?10)",
                params![
                    sha,
                    record.rest.size as i64,
                    meta,
                    record.device.device_id,
                    e.document_id,
                    e.context_id,
                    e.root_id,
                    e.why.as_str(),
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
                self.conn.execute(
                    "UPDATE evidence SET superseded_by = ?1
                     WHERE document_id = ?2 AND id <> ?1 AND sha256 <> ?3 AND superseded_by IS NULL",
                    params![id, doc, sha],
                )?;
            }
            Ok(Some(id))
        })
    }

    /// The open columns of one row.
    pub fn evidence_info(&self, id: i64) -> Result<Option<EvidenceInfo>> {
        Ok(self
            .conn
            .query_row(&format!("SELECT {INFO_COLUMNS} FROM evidence WHERE id = ?1"), [id], info)
            .optional()?)
    }

    /// The row's record and nonces, opened.
    pub fn evidence_row(&self, keys: &EvidenceKeys, id: i64) -> Result<Row> {
        let (version, meta, nonces): (u32, String, String) = self
            .conn
            .query_row("SELECT key_gen, meta_enc, nonces_enc FROM evidence WHERE id = ?1", [id], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?))
            })
            .optional()?
            .ok_or_else(|| CoreError::NotFound(format!("evidence {id}")))?;
        let meta = keys.open(version, "evidence", "meta_enc", id, &meta).map_err(err)?;
        let nonces = keys.open(version, "evidence", "nonces_enc", id, &nonces).map_err(err)?;
        stored::read_row(&meta, &nonces).map_err(err)
    }

    /// Open rows in the order they came (the order of a round's leaves), at most `limit`.
    pub fn open_evidence(&self, limit: i64) -> Result<Vec<i64>> {
        let mut stmt = self.conn.prepare("SELECT id FROM evidence WHERE state = 'open' ORDER BY id LIMIT ?1")?;
        let ids = stmt.query_map([limit], |r| r.get(0))?.collect::<rusqlite::Result<Vec<i64>>>()?;
        Ok(ids)
    }

    /// The newest row's id (0 without rows): rows noted later have a larger one.
    pub fn last_evidence_id(&self) -> Result<i64> {
        Ok(self.conn.query_row("SELECT COALESCE(MAX(id), 0) FROM evidence", [], |r| r.get(0))?)
    }

    /// Rows noted after row `after_id` that went out (no longer open): „Stamp now“ for files still to be added.
    pub fn evidence_out_after(&self, after_id: i64) -> Result<i64> {
        Ok(self.conn.query_row("SELECT COUNT(*) FROM evidence WHERE id > ?1 AND state <> 'open'", [after_id], |r| r.get(0))?)
    }

    /// The versions stamped (or on their way) for a document, newest first.
    pub fn evidence_of_document(&self, document_id: i64) -> Result<Vec<EvidenceInfo>> {
        let mut stmt = self.conn.prepare(&format!("SELECT {INFO_COLUMNS} FROM evidence WHERE document_id = ?1 ORDER BY id DESC"))?;
        let rows = stmt.query_map([document_id], info)?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// The rows of the document `document_id` of the content it holds now, newest first. The content is the hash of
    /// its confirmed places; a document without a place keeps the content of its newest row. Rows of an older content
    /// are not among them: they give „changed since stamp“ only, never the status or a case's proof of the file as it
    /// is now (plan §4). Rows of a copy elsewhere neither: they carry another file's path, device and place, and their
    /// time is not this file's (it gets its own row, [`Self::evidence_candidates`]).
    pub fn evidence_of_current(&self, document_id: i64) -> Result<Vec<EvidenceInfo>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {INFO_COLUMNS} FROM evidence WHERE document_id = ?1 AND sha256 IN (
                 SELECT sha256 FROM source_files WHERE document_id = ?1 AND pending = 0
                 UNION ALL
                 SELECT sha256 FROM (SELECT sha256 FROM evidence WHERE document_id = ?1 ORDER BY id DESC LIMIT 1)
                  WHERE NOT EXISTS (SELECT 1 FROM source_files WHERE document_id = ?1 AND pending = 0))
             ORDER BY id DESC"
        ))?;
        let rows = stmt.query_map([document_id], info)?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// When the bytes `sha256` were first noted as stock (`why = existing`, ms), if ever: a copy of them in a document
    /// read before then was stock too (`enqueue`).
    pub fn evidence_stock_seen(&self, sha256: &str) -> Result<Option<i64>> {
        Ok(self.conn.query_row("SELECT MIN(seen_at) FROM evidence WHERE sha256 = ?1 AND why = 'existing'", [sha256], |r| r.get(0))?)
    }

    /// Whether a file hash has any row (vormerken skips known content quickly).
    pub fn evidence_has_sha(&self, sha256: &str) -> Result<bool> {
        Ok(self.conn.query_row("SELECT EXISTS (SELECT 1 FROM evidence WHERE sha256 = ?1)", [sha256], |r| r.get(0))?)
    }

    /// Rows by state, and rounds still waiting.
    pub fn evidence_counts(&self) -> Result<EvidenceCounts> {
        let mut c = EvidenceCounts::default();
        let mut stmt = self.conn.prepare("SELECT state, COUNT(*) FROM evidence GROUP BY state")?;
        for row in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))? {
            let (state, n) = row?;
            match state.as_str() {
                "open" => c.open = n,
                "sent" => c.sent = n,
                _ => c.stamped = n,
            }
        }
        (c.rounds_waiting, c.oldest_waiting_at, c.rounds_failed) = self.conn.query_row(
            "SELECT COUNT(*) FILTER (WHERE state IN ('pending', 'confirming')),
                    MIN(sent_at) FILTER (WHERE state IN ('pending', 'confirming')),
                    COUNT(*) FILTER (WHERE state = 'failed')
             FROM stamp_rounds",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        Ok(c)
    }

    /// Deletes a proof the user chose to delete. Refused while a case shows it; the version chain is relinked first
    /// (a row pointing to it points to its successor).
    pub fn delete_evidence(&self, id: i64) -> Result<bool> {
        self.in_savepoint("delete_evidence", || {
            let in_case: bool = self
                .conn
                .query_row("SELECT EXISTS (SELECT 1 FROM evidence_case_items WHERE evidence_id = ?1)", [id], |r| r.get(0))?;
            if in_case {
                return Ok(false);
            }
            let next: Option<i64> = self
                .conn
                .query_row("SELECT superseded_by FROM evidence WHERE id = ?1", [id], |r| r.get(0))
                .optional()?
                .flatten();
            self.conn.execute("UPDATE evidence SET superseded_by = ?1 WHERE superseded_by = ?2", params![next, id])?;
            Ok(self.conn.execute("DELETE FROM evidence WHERE id = ?1", [id])? == 1)
        })
    }

    /// Deletes the open versions of document `doc` other than content `sha` (in no round and no case); an older
    /// version pointing to one loses the pointer, the caller points it to the newest.
    fn drop_open_versions(&self, doc: i64, sha: &str) -> Result<()> {
        const OPEN: &str = "SELECT id FROM evidence WHERE document_id = ?1 AND state = 'open' AND sha256 <> ?2";
        self.conn.execute(&format!("UPDATE evidence SET superseded_by = NULL WHERE superseded_by IN ({OPEN})"), params![doc, sha])?;
        self.conn.execute(&format!("DELETE FROM evidence WHERE id IN ({OPEN})"), params![doc, sha])?;
        Ok(())
    }

    /// Hands the proofs of document `old` to `new`, the same file read again (`replace_document_by`, plan §4
    /// „Löschen und Ändern“): with `new` already marked, its open older versions go and the others point to `new`'s
    /// newest row, as [`Self::add_evidence`] does within one document; otherwise the next marking links them.
    pub(super) fn hand_evidence_over(&self, old: i64, new: i64) -> Result<()> {
        let newest: Option<(i64, String)> = self
            .conn
            .query_row("SELECT id, sha256 FROM evidence WHERE document_id = ?1 ORDER BY id DESC LIMIT 1", [new], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .optional()?;
        if let Some((id, sha)) = newest {
            self.drop_open_versions(old, &sha)?;
            self.conn.execute(
                "UPDATE evidence SET superseded_by = ?1 WHERE document_id = ?2 AND sha256 <> ?3 AND superseded_by IS NULL",
                params![id, old, sha],
            )?;
        }
        self.conn.execute("UPDATE evidence SET document_id = ?2 WHERE document_id = ?1", [old, new])?;
        Ok(())
    }

    /// Files present with a hash and no proof yet, at most `limit`: places of documents (finished reading, not missing)
    /// whose document has no row of that content, and hashed files without reader whose content has no row at all. A
    /// document gets its own row even when the same bytes were stamped elsewhere: a case and its report show the path,
    /// device and place of the document's own row, never those of a copy in another collection (Fable on AP8).
    pub fn evidence_candidates(&self, limit: i64) -> Result<Vec<EvidenceCandidate>> {
        let mut stmt = self.conn.prepare(
            "SELECT document_id, context_id, root_id, path, sha256, byte_size FROM (
                 SELECT s.document_id, s.context_id, s.root_id, s.path, s.sha256, s.byte_size, 0 AS k, s.id AS o FROM source_files s
                 WHERE s.pending = 0 AND s.missing_since IS NULL AND s.sha256 <> ''
                 UNION ALL
                 SELECT NULL, h.context_id, h.root_id, h.path, h.sha256, h.byte_size, 1, h.id FROM hashed_files h
                 WHERE h.missing_since IS NULL AND h.sha256 <> '') c
             WHERE NOT EXISTS (SELECT 1 FROM evidence e WHERE e.sha256 = c.sha256 AND (c.document_id IS NULL OR e.document_id = c.document_id))
             ORDER BY k, o LIMIT ?1",
        )?;
        let rows = stmt
            .query_map([limit], |r| {
                Ok(EvidenceCandidate {
                    document_id: r.get(0)?,
                    context_id: r.get(1)?,
                    root_id: r.get(2)?,
                    path: r.get(3)?,
                    sha256: r.get(4)?,
                    byte_size: r.get(5)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Documents without any place (added by an older program) and without a proof: `(document, collection)`. Their
    /// copy kept under `originals/` is hashed once in the background (plan 5.7).
    pub fn documents_without_place_or_evidence(&self, limit: i64) -> Result<Vec<(i64, i64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT d.id, d.context_id FROM documents d
             WHERE NOT EXISTS (SELECT 1 FROM source_files s WHERE s.document_id = d.id)
               AND NOT EXISTS (SELECT 1 FROM evidence e WHERE e.document_id = d.id) ORDER BY d.id LIMIT ?1",
        )?;
        let rows = stmt.query_map([limit], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }
}
