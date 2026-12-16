//! CRUD for `evidence` (schema_v92): one row per stamped version of a file, its record and nonces sealed with the
//! fixed evidence key (`evidence/keys.rs`, `evidence/stored.rs`), linked to every document that holds the file
//! (`evidence_documents`, schema_v94). Rounds and their paths: `evidence_rounds.rs`.
//!
//! Invariants: the same file version with the same record is one row (`UNIQUE (sha256, meta_sha256)`), and the same
//! file in several collections (bytes, path, device, place, rest; only the time noted aside, `Record::same_file`) is
//! one row each of their documents links to; a document has at most one *open* version — a newer one replaces it
//! while nothing was sent (plan 5.2 „ständig geänderte Dateien“), an open row goes with its last link; a version that
//! was sent or stamped stays and points to the newer one (`superseded_by`). Nothing here deletes a sent or stamped row
//! but „Delete proof“ ([`Database::delete_evidence`]); deleting a document only drops its links.

use rusqlite::{params, OptionalExtension};

use super::models::{EvidenceCandidate, EvidenceCounts, EvidenceInfo, NewEvidence, UnlinkedEvidence};
use super::{CoreError, Database, Result};
use crate::evidence::fields::{hex, Row};
use crate::evidence::keys::EvidenceKeys;
use crate::evidence::stored;

pub(super) fn err(e: impl std::fmt::Display) -> CoreError {
    CoreError::Evidence(e.to_string())
}

/// The open columns of `evidence e`; `document_id` is the earliest document linked (callers listing a document's rows
/// put that document in its place).
pub(super) const INFO_COLUMNS: &str = "e.id, e.sha256, e.byte_size, e.device_id,
    (SELECT MIN(l.document_id) FROM evidence_documents l WHERE l.evidence_id = e.id), e.context_id, e.superseded_by,
    e.why, e.seen_at, e.state";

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
    /// Stores a file version to stamp (state `open`) for its document. `None` when the same version with the same
    /// record is already there, or for a document the same file noted at another time ([`Self::evidence_same_file`]:
    /// in another collection, or before the document was deleted and read again): the document is linked to that row,
    /// so it has the earlier proof and every collection holding the file points to one row. An open version of the
    /// same document with another content goes (with its last link); sent or stamped versions of it point to the new
    /// one.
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
            if let Some(id) = known {
                if let Some(doc) = e.document_id {
                    self.link_document(id, doc, &sha)?;
                }
                return Ok(None);
            }
            if let Some(doc) = e.document_id {
                if let Some(id) = self.evidence_same_file(keys, record)? {
                    self.link_document(id, doc, &sha)?;
                    return Ok(None);
                }
            }
            self.conn.execute(
                "INSERT INTO evidence (sha256, byte_size, meta_sha256, meta_enc, nonces_enc, device_id,
                     context_id, root_id, why, seen_at, state, key_gen)
                 VALUES (?1, ?2, ?3, '', '', ?4, ?5, ?6, ?7, ?8, 'open', ?9)",
                params![
                    sha,
                    record.rest.size as i64,
                    meta,
                    record.device.device_id,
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
                self.link_document(id, doc, &sha)?;
            }
            Ok(Some(id))
        })
    }

    /// Links document `doc` to row `id` of content `sha`, as for a new row: the document's open versions of another
    /// content go, its other versions point to this one. `false` if it was linked already.
    fn link_document(&self, id: i64, doc: i64, sha: &str) -> Result<bool> {
        // open rows in no round and no case are replaced, not kept (`drop_open_versions`)
        self.drop_open_versions(doc, sha)?;
        let new = self.conn.execute("INSERT OR IGNORE INTO evidence_documents (evidence_id, document_id) VALUES (?1, ?2)", params![id, doc])? == 1;
        self.supersede(id, doc, sha)?;
        Ok(new)
    }

    /// The versions of document `doc` with another content than `sha` and no newer one point to row `id`; never one
    /// `id` itself leads to (a document changed back to a content it had shares that content's earlier row: its later
    /// version stays the end of the chain, no circle).
    fn supersede(&self, id: i64, doc: i64, sha: &str) -> Result<()> {
        self.conn.execute(
            "WITH RECURSIVE later(id) AS (
                 SELECT superseded_by FROM evidence WHERE id = ?1 AND superseded_by IS NOT NULL
                 UNION SELECT e.superseded_by FROM evidence e JOIN later l ON e.id = l.id WHERE e.superseded_by IS NOT NULL)
             UPDATE evidence SET superseded_by = ?1
             WHERE id IN (SELECT evidence_id FROM evidence_documents WHERE document_id = ?2)
               AND id <> ?1 AND sha256 <> ?3 AND superseded_by IS NULL AND id NOT IN (SELECT id FROM later)",
            params![id, doc, sha],
        )?;
        Ok(())
    }

    /// The row of the same file as `record` ([`crate::evidence::fields::Record::same_file`]: bytes, path, device,
    /// place, rest; the time noted aside), the earliest if there are several; rows that do not open are passed over.
    pub fn evidence_same_file(&self, keys: &EvidenceKeys, record: &crate::evidence::fields::Record) -> Result<Option<i64>> {
        let ids: Vec<i64> = {
            let mut stmt = self.conn.prepare("SELECT id FROM evidence WHERE sha256 = ?1 AND device_id = ?2 ORDER BY id")?;
            let rows = stmt.query_map(params![hex(&record.sha256), record.device.device_id], |r| r.get(0))?;
            rows.collect::<rusqlite::Result<_>>()?
        };
        for id in ids {
            if self.evidence_row(keys, id).is_ok_and(|row| row.record.same_file(record)) {
                return Ok(Some(id));
            }
        }
        Ok(None)
    }

    /// The documents linked to row `id`, by id.
    pub fn evidence_documents_of(&self, id: i64) -> Result<Vec<i64>> {
        let mut stmt = self.conn.prepare("SELECT document_id FROM evidence_documents WHERE evidence_id = ?1 ORDER BY document_id")?;
        let docs = stmt.query_map([id], |r| r.get(0))?.collect::<rusqlite::Result<Vec<i64>>>()?;
        Ok(docs)
    }

    /// The open columns of one row.
    pub fn evidence_info(&self, id: i64) -> Result<Option<EvidenceInfo>> {
        Ok(self
            .conn
            .query_row(&format!("SELECT {INFO_COLUMNS} FROM evidence e WHERE e.id = ?1"), [id], info)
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
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {INFO_COLUMNS} FROM evidence e JOIN evidence_documents d ON d.evidence_id = e.id WHERE d.document_id = ?1 ORDER BY e.id DESC"
        ))?;
        of_document(stmt.query_map([document_id], info)?, document_id)
    }

    /// The rows of the document `document_id` of the content it holds now, newest first. The content is the hash of
    /// its confirmed places; a document without a place keeps the content of its newest row. Rows of an older content
    /// are not among them: they give „changed since stamp“ only, never the status or a case's proof of the file as it
    /// is now (plan §4). Rows of a copy elsewhere neither: they carry another file's path, device and place, and their
    /// time is not this file's (it gets its own row, [`Self::evidence_candidates`]).
    pub fn evidence_of_current(&self, document_id: i64) -> Result<Vec<EvidenceInfo>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {INFO_COLUMNS} FROM evidence e JOIN evidence_documents d ON d.evidence_id = e.id
             WHERE d.document_id = ?1 AND e.sha256 IN (
                 SELECT sha256 FROM source_files WHERE document_id = ?1 AND pending = 0
                 UNION ALL
                 SELECT sha256 FROM (SELECT x.sha256 FROM evidence x JOIN evidence_documents y ON y.evidence_id = x.id
                                      WHERE y.document_id = ?1 ORDER BY x.id DESC LIMIT 1)
                  WHERE NOT EXISTS (SELECT 1 FROM source_files WHERE document_id = ?1 AND pending = 0))
             ORDER BY e.id DESC"
        ))?;
        of_document(stmt.query_map([document_id], info)?, document_id)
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

    /// Deletes a proof the user chose to delete, for every document linked to it (they hold the same file). Refused
    /// while a case shows it; the version chain is relinked first (a row pointing to it points to its successor).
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

    /// Unlinks document `doc` from its open versions other than content `sha` (in no round) and deletes those no other
    /// document links to; an older version pointing to a deleted one loses the pointer, the caller points it to the
    /// newest. A row a case shows is spared (a case may take a file's row before it went out): it stays a version of
    /// the document and is stamped like any other.
    fn drop_open_versions(&self, doc: i64, sha: &str) -> Result<()> {
        let open: Vec<i64> = {
            let mut stmt = self.conn.prepare(
                "SELECT e.id FROM evidence e JOIN evidence_documents d ON d.evidence_id = e.id
                 WHERE d.document_id = ?1 AND e.state = 'open' AND e.sha256 <> ?2
                   AND NOT EXISTS (SELECT 1 FROM evidence_case_items i WHERE i.evidence_id = e.id)",
            )?;
            let rows = stmt.query_map(params![doc, sha], |r| r.get(0))?;
            rows.collect::<rusqlite::Result<_>>()?
        };
        for id in open {
            self.conn.execute("DELETE FROM evidence_documents WHERE evidence_id = ?1 AND document_id = ?2", params![id, doc])?;
            let linked: bool = self.conn.query_row("SELECT EXISTS (SELECT 1 FROM evidence_documents WHERE evidence_id = ?1)", [id], |r| r.get(0))?;
            if !linked {
                self.conn.execute("UPDATE evidence SET superseded_by = NULL WHERE superseded_by = ?1", [id])?;
                self.conn.execute("DELETE FROM evidence WHERE id = ?1", [id])?;
            }
        }
        Ok(())
    }

    /// Hands the proofs of document `old` to `new`, the same file read again (`replace_document_by`, plan §4
    /// „Löschen und Ändern“): with `new` already marked, `old`'s open older versions go (with their last link) and the
    /// others point to `new`'s newest row, as [`Self::add_evidence`] does within one document; otherwise the next
    /// marking links them. Then `old`'s links become `new`'s (other documents linked to the same rows keep theirs).
    pub(super) fn hand_evidence_over(&self, old: i64, new: i64) -> Result<()> {
        let newest: Option<(i64, String)> = self
            .conn
            .query_row(
                "SELECT e.id, e.sha256 FROM evidence e JOIN evidence_documents d ON d.evidence_id = e.id
                 WHERE d.document_id = ?1 ORDER BY e.id DESC LIMIT 1",
                [new],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        if let Some((id, sha)) = newest {
            self.drop_open_versions(old, &sha)?;
            self.supersede(id, old, &sha)?;
        }
        self.conn.execute(
            "INSERT OR IGNORE INTO evidence_documents (evidence_id, document_id) SELECT evidence_id, ?2 FROM evidence_documents WHERE document_id = ?1",
            [old, new],
        )?;
        self.conn.execute("DELETE FROM evidence_documents WHERE document_id = ?1", [old])?;
        Ok(())
    }

    /// Files present with a hash and no proof yet, at most `limit`: places of documents (read, not missing) whose
    /// document links no row of that content, and hashed files without reader whose content has no row at all. A place
    /// still `pending` (a folder update confirms its documents only when the whole job ends, hours for a large folder)
    /// counts at once — its bytes were hashed while reading; only one replacing a document at the same path waits for
    /// the job, which hands the old proofs over (`replace_document_by`), so it is noted as `changed`.
    /// A document never takes the row of a copy elsewhere (other path, device or place): a case and its report show
    /// the path, device and place of the document's own row (Fable on AP8); the same file in another collection
    /// shares its row (`enqueue` links it, [`Self::evidence_same_file`]). Files of the collections `skip` (their files
    /// are not stamped by themselves) are left out, except the documents in `take` (asked for one by one).
    pub fn evidence_candidates(&self, limit: i64, skip: &[i64], take: &[i64]) -> Result<Vec<EvidenceCandidate>> {
        let mut stmt = self.conn.prepare(
            "SELECT document_id, context_id, root_id, path, sha256, byte_size FROM (
                 SELECT s.document_id, s.context_id, s.root_id, s.path, s.sha256, s.byte_size, 0 AS k, s.id AS o FROM source_files s
                 WHERE s.missing_since IS NULL AND s.sha256 <> ''
                   AND (s.pending = 0 OR NOT EXISTS (SELECT 1 FROM source_files r
                                                     WHERE r.context_id = s.context_id AND r.path = s.path AND r.pending = 0))
                 UNION ALL
                 SELECT NULL, h.context_id, h.root_id, h.path, h.sha256, h.byte_size, 1, h.id FROM hashed_files h
                 WHERE h.missing_since IS NULL AND h.sha256 <> '') c
             WHERE NOT CASE WHEN c.document_id IS NULL THEN EXISTS (SELECT 1 FROM evidence e WHERE e.sha256 = c.sha256)
                   ELSE EXISTS (SELECT 1 FROM evidence_documents l JOIN evidence e ON e.id = l.evidence_id
                                WHERE l.document_id = c.document_id AND e.sha256 = c.sha256) END
               AND (c.context_id NOT IN (SELECT value FROM json_each(?2)) OR c.document_id IN (SELECT value FROM json_each(?3)))
             ORDER BY k, o LIMIT ?1",
        )?;
        let json = |v: &[i64]| serde_json::to_string(v).unwrap_or_else(|_| "[]".into());
        let rows = stmt
            .query_map(params![limit, json(skip), json(take)], |r| {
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

    /// The rows of collection `context_id` noted on device `device_id` that no document links to and no newer version
    /// replaced, with their path (rows that do not open are passed over). A file read again after its document went
    /// (a folder update cut off after noting it) takes such a row of its path over as its older version
    /// ([`Self::link_evidence`], services `enqueue`).
    pub fn unlinked_evidence(&self, keys: &EvidenceKeys, context_id: i64, device_id: &str) -> Result<Vec<UnlinkedEvidence>> {
        let ids: Vec<(i64, String)> = {
            let mut stmt = self.conn.prepare(
                "SELECT e.id, e.sha256 FROM evidence e
                 WHERE e.context_id = ?1 AND e.device_id = ?2 AND e.superseded_by IS NULL
                   AND NOT EXISTS (SELECT 1 FROM evidence_documents l WHERE l.evidence_id = e.id) ORDER BY e.id",
            )?;
            let rows = stmt.query_map(params![context_id, device_id], |r| Ok((r.get(0)?, r.get(1)?)))?;
            rows.collect::<rusqlite::Result<_>>()?
        };
        Ok(ids
            .into_iter()
            .filter_map(|(id, sha256)| self.evidence_row(keys, id).ok().map(|row| UnlinkedEvidence { id, sha256, path: row.record.path }))
            .collect())
    }

    /// Links row `id` to document `doc` as one of its versions; the next row of the document points to it
    /// ([`Self::add_evidence`]: an open one goes, a sent one is superseded).
    pub fn link_evidence(&self, id: i64, doc: i64) -> Result<()> {
        self.conn.execute("INSERT OR IGNORE INTO evidence_documents (evidence_id, document_id) VALUES (?1, ?2)", params![id, doc])?;
        Ok(())
    }

    /// Open rows of the collections `contexts` (taken off stamping) dropped, so nothing of them goes out with the next
    /// round; their files become candidates again once asked for or the collection is stamped again. Kept: a row a case
    /// shows, one also linked to a document of another collection or to one of the documents `keep` (asked for), and
    /// every row already sent. How many went.
    pub fn drop_open_evidence_of(&self, contexts: &[i64], keep: &[i64]) -> Result<usize> {
        let json = |v: &[i64]| serde_json::to_string(v).unwrap_or_else(|_| "[]".into());
        let ids: Vec<i64> = {
            let mut stmt = self.conn.prepare(
                "SELECT e.id FROM evidence e WHERE e.state = 'open'
                   AND NOT EXISTS (SELECT 1 FROM evidence_case_items i WHERE i.evidence_id = e.id)
                   AND NOT EXISTS (SELECT 1 FROM evidence_documents l JOIN documents d ON d.id = l.document_id
                                   WHERE l.evidence_id = e.id AND (d.context_id NOT IN (SELECT value FROM json_each(?1))
                                                                   OR d.id IN (SELECT value FROM json_each(?2))))
                   AND (EXISTS (SELECT 1 FROM evidence_documents l WHERE l.evidence_id = e.id)
                        OR e.context_id IN (SELECT value FROM json_each(?1)))",
            )?;
            let rows = stmt.query_map(params![json(contexts), json(keep)], |r| r.get(0))?;
            rows.collect::<rusqlite::Result<_>>()?
        };
        for id in &ids {
            self.conn.execute("DELETE FROM evidence_documents WHERE evidence_id = ?1", [id])?;
            self.conn.execute("UPDATE evidence SET superseded_by = NULL WHERE superseded_by = ?1", [id])?;
            self.conn.execute("DELETE FROM evidence WHERE id = ?1", [id])?;
        }
        Ok(ids.len())
    }

    /// When the documents `ids` that still exist were read (`ingested_at`, seconds): `(id, ingested_at)`, without their
    /// text — the „stamp soon“ window (app `evidence/worker.rs` `Soon::asked`) asks every minute for half an hour.
    pub fn ingested_at_of(&self, ids: &[i64]) -> Result<Vec<(i64, i64)>> {
        let json = serde_json::to_string(ids).unwrap_or_else(|_| "[]".into());
        let mut stmt =
            self.conn.prepare("SELECT id, ingested_at FROM documents WHERE id IN (SELECT value FROM json_each(?1)) ORDER BY id")?;
        let rows = stmt.query_map([json], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Documents without any place (added by an older program) and without a proof: `(document, collection)`. Their
    /// copy kept under `originals/` is hashed once in the background (plan 5.7).
    pub fn documents_without_place_or_evidence(&self, limit: i64) -> Result<Vec<(i64, i64)>> {
        let mut stmt = self.conn.prepare(
            "SELECT d.id, d.context_id FROM documents d
             WHERE NOT EXISTS (SELECT 1 FROM source_files s WHERE s.document_id = d.id)
               AND NOT EXISTS (SELECT 1 FROM evidence_documents l WHERE l.document_id = d.id) ORDER BY d.id LIMIT ?1",
        )?;
        let rows = stmt.query_map([limit], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }
}

/// A document's rows with that document as theirs (a row may be linked to several).
fn of_document(rows: impl Iterator<Item = rusqlite::Result<EvidenceInfo>>, document_id: i64) -> Result<Vec<EvidenceInfo>> {
    Ok(rows.map(|r| r.map(|i| EvidenceInfo { document_id: Some(document_id), ..i })).collect::<rusqlite::Result<Vec<_>>>()?)
}
