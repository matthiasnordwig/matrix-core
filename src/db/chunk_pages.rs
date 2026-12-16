//! A collection's passages page by page, in the order its list shows them (document, then position): a paired
//! device fills its table rows from a shared collection this way (app `peer/collections/rows_host.rs`), without
//! reading the whole collection for every page. The page after `after` (document id, chunk index) — a key, not an
//! offset, so a passage added or deleted meanwhile neither repeats a row nor skips one before it.

use rusqlite::params;

use super::chunks::row_to_chunk;
use super::models::Chunk;
use super::{Database, Result};

impl Database {
    /// At most `limit` passages of `context_id` that are not left out, after `after` in (document, chunk index)
    /// order; only documents in `documents` when given.
    pub fn list_chunks_after(&self, context_id: i64, after: Option<(i64, i64)>, documents: Option<&[i64]>, limit: usize) -> Result<Vec<Chunk>> {
        let (doc, idx) = after.unwrap_or((i64::MIN, i64::MIN));
        let docs = documents.map(|d| serde_json::to_string(d).unwrap_or_else(|_| "[]".into()));
        let mut stmt = self.conn.prepare(
            "SELECT * FROM chunks WHERE context_id = ?1 AND is_omitted = 0 AND (document_id, chunk_index) > (?2, ?3)
               AND (?4 IS NULL OR document_id IN (SELECT value FROM json_each(?4)))
             ORDER BY document_id, chunk_index LIMIT ?5",
        )?;
        let rows = stmt.query_map(params![context_id, doc, idx, docs, i64::try_from(limit).unwrap_or(i64::MAX)], row_to_chunk)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }
}

#[cfg(test)]
#[path = "chunk_pages_tests.rs"]
mod tests;
