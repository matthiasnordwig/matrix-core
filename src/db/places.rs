//! Places of a document (schema_v88): the same content added again — an upload of the same bytes, a copy in
//! another shared folder, the same archive twice — is read and indexed once and keeps every place it came from,
//! one `source_files` row per path. Search, Tables and the graph see one document; hits name the other places
//! (`also_filed_in`, `duplicate_homes` in `chunk_duplicates.rs`); the update of a collection follows each place on
//! its own (added, moved, gone), and a document is missing only when every place of it is (`source_files.rs`).
//!
//! "Same content" = same SHA-256 of the file's bytes, within one collection. Rows still `pending` (an update that
//! has not finished) never count. [`Database::merge_duplicate_files`] folds documents stored twice before
//! schema_v88 into one of them at open (the one with the most passages, the oldest among equals): only documents that are their whole file — every path gave only
//! this document and ends with its file name (`zip_entry`, else `name`). The entries of a zip or the attachments of
//! a mail are never folded, not even when each has its own copy of the file (an import of a bundle made before the
//! export wrote each file once: same content, different paths, entry names that may repeat or match). The other
//! documents' places move to the kept one, then they are deleted the way the app deletes a document (graph evidence
//! parked and adopted by the same text, repeats handed over: `delete_document_parking`).
//! Tests: `places_tests.rs`.

use std::collections::HashMap;

use rusqlite::params;

use super::models::SourceFile;
use super::{Database, Result};

impl Database {
    /// Documents of `context_id` read from content `sha256`, oldest first: confirmed rows, and the still `pending` rows
    /// of the documents in `own` (a job's own new versions, confirmed together at its end).
    pub fn documents_with_content(&self, context_id: i64, sha256: &str, own: &[i64]) -> Result<Vec<i64>> {
        let mut stmt = self.conn.prepare(
            "SELECT document_id, MIN(pending) FROM source_files
             WHERE context_id = ?1 AND sha256 = ?2 GROUP BY document_id ORDER BY document_id",
        )?;
        let rows = stmt.query_map(params![context_id, sha256], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, bool>(1)?)))?;
        let rows = rows.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows.into_iter().filter(|(id, pending)| !pending || own.contains(id)).map(|(id, _)| id).collect())
    }

    /// Adds `f.path` as a further place of `f.document_id`, present and confirmed (the same path again only
    /// refreshes its size and time).
    pub fn add_place(&self, f: &SourceFile) -> Result<()> {
        self.record_source_file(f, false)
    }

    /// Removes the place `path` of `document_id`; returns how many places the document has left.
    pub fn remove_place(&self, context_id: i64, document_id: i64, path: &str) -> Result<usize> {
        self.conn.execute(
            "DELETE FROM source_files WHERE context_id = ?1 AND document_id = ?2 AND path = ?3",
            params![context_id, document_id, path],
        )?;
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM source_files WHERE document_id = ?1",
            [document_id],
            |r| r.get::<_, i64>(0),
        )? as usize)
    }

    /// The places of each of `document_ids` (confirmed rows): `(path, missing)` in the order they were added.
    pub fn places_of(&self, document_ids: &[i64]) -> Result<HashMap<i64, Vec<(String, bool)>>> {
        let mut stmt = self.conn.prepare(
            "SELECT path, missing_since IS NOT NULL FROM source_files WHERE document_id = ?1 AND pending = 0 ORDER BY id",
        )?;
        let mut out = HashMap::new();
        for &id in document_ids {
            let rows = stmt.query_map([id], |r| Ok((r.get(0)?, r.get(1)?)))?;
            let places = rows.collect::<rusqlite::Result<Vec<(String, bool)>>>()?;
            if !places.is_empty() {
                out.insert(id, places);
            }
        }
        Ok(out)
    }

    /// Folds documents stored twice before schema_v88 (same content in one collection, each its whole file:
    /// [`Self::whole_file`]) into the one with the most passages (the oldest among equals); returns how many were folded. Runs at every open and finds nothing once done.
    pub(crate) fn merge_duplicate_files(&self) -> Result<usize> {
        let groups: Vec<(i64, String, i64)> = {
            let mut stmt = self.conn.prepare(
                "SELECT s.context_id, s.sha256, s.document_id FROM source_files s
                 WHERE s.pending = 0
                   AND (SELECT COUNT(DISTINCT t.document_id) FROM source_files t
                         WHERE t.context_id = s.context_id AND t.path = s.path) = 1
                   AND EXISTS (SELECT 1 FROM source_files o
                         WHERE o.context_id = s.context_id AND o.sha256 = s.sha256 AND o.pending = 0
                           AND o.document_id <> s.document_id)
                 GROUP BY s.context_id, s.sha256, s.document_id
                 ORDER BY s.context_id, s.sha256, s.document_id",
            )?;
            let rows = stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
            rows.collect::<rusqlite::Result<Vec<_>>>()?
        };
        // Whole-file documents per content, oldest first.
        let mut same: Vec<((i64, String), Vec<i64>)> = Vec::new();
        for (context_id, sha, document_id) in groups {
            if !self.whole_file(document_id)? {
                continue;
            }
            match same.last_mut() {
                Some((key, docs)) if key.0 == context_id && key.1 == sha => docs.push(document_id),
                _ => same.push(((context_id, sha), vec![document_id])),
            }
        }
        let mut folded = 0;
        for (_, docs) in same {
            // Kept: the document with the most passages (a copy an older version could not read stays empty),
            // the oldest among equals.
            let mut keep = docs[0];
            let mut most = -1i64;
            for &d in &docs {
                let n: i64 = self.conn.query_row("SELECT COUNT(*) FROM chunks WHERE document_id = ?1", [d], |r| r.get(0))?;
                if n > most {
                    (keep, most) = (d, n);
                }
            }
            for document_id in docs.into_iter().filter(|d| *d != keep) {
                // Its places move to the kept document (a path both have stays once), then it goes: both or neither.
                self.in_savepoint("fold_duplicate", || -> Result<()> {
                    self.conn.execute(
                        "UPDATE OR IGNORE source_files SET document_id = ?1 WHERE document_id = ?2",
                        params![keep, document_id],
                    )?;
                    self.delete_document_parking(document_id)?;
                    Ok(())
                })?;
                folded += 1;
            }
        }
        Ok(folded)
    }

    /// Whether `document_id` is the whole file at each of its paths: no other document shares a path (an archive
    /// with several entries) and every path ends with the document's file name — an entry of an archive or an
    /// attachment of a mail (`<mail> › <file>`) is named apart from the file that holds it.
    fn whole_file(&self, document_id: i64) -> Result<bool> {
        let shared: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM source_files s WHERE s.document_id = ?1
               AND EXISTS (SELECT 1 FROM source_files t
                     WHERE t.context_id = s.context_id AND t.path = s.path AND t.document_id <> s.document_id)",
            [document_id],
            |r| r.get(0),
        )?;
        if shared > 0 {
            return Ok(false);
        }
        let file: String =
            self.conn.query_row("SELECT COALESCE(zip_entry, name) FROM documents WHERE id = ?1", [document_id], |r| r.get(0))?;
        let mut stmt = self.conn.prepare("SELECT path FROM source_files WHERE document_id = ?1")?;
        let paths = stmt.query_map([document_id], |r| r.get::<_, String>(0))?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(!file.trim().is_empty() && paths.iter().all(|p| std::path::Path::new(p).ends_with(&file)))
    }
}
