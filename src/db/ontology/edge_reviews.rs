//! CRUD for `ontology_edge_reviews` — the non-blocking review list for edges the
//! pipeline's structural lints flagged (`lint: <rule>: …`, see
//! `app/crates/services/src/ontology/extract/lint.rs`). Unlike
//! `ontology_quarantine` (s. `quarantine.rs`), rows here never block the pipeline.
//!
//! Older databases also hold `LLM verdict: …`/`verification call failed: …` rows
//! of a removed polarity check; they stay ordinary review rows. `attempts` only
//! counted that check's failed calls (0 otherwise) and is carried along unchanged.
use crate::db::{Database, Result};
use crate::db::models::OntologyEdgeReview;

impl Database {
    pub fn insert_ontology_edge_review(
        &self,
        context_id: i64,
        edge_id: i64,
        chunk_id: Option<i64>,
        relation_type: &str,
        evidence: Option<&str>,
        reason: &str,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO ontology_edge_reviews (context_id, edge_id, chunk_id, relation_type, evidence, reason)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            rusqlite::params![context_id, edge_id, chunk_id, relation_type, evidence, reason],
        )?;
        Ok(())
    }

    /// Joins the reviewed edge's source/target node labels (never orphaned:
    /// `ontology_edge_reviews.edge_id` cascades on edge deletion) so the UI
    /// viewer can render the triplet without a second round-trip.
    pub fn list_ontology_edge_reviews(&self, context_id: i64) -> Result<Vec<OntologyEdgeReview>> {
        let mut stmt = self.conn.prepare(
            "SELECT r.id, r.context_id, r.edge_id, r.chunk_id, r.relation_type, r.evidence, r.reason, r.created_at, r.attempts, s.label, t.label
             FROM ontology_edge_reviews r
             JOIN ontology_edges e ON e.id = r.edge_id
             JOIN ontology_nodes s ON s.id = e.source_id
             JOIN ontology_nodes t ON t.id = e.target_id
             WHERE r.context_id = ?1"
        )?;
        let rows = stmt.query_map([context_id], |row| {
            Ok(OntologyEdgeReview {
                id: row.get(0)?,
                context_id: row.get(1)?,
                edge_id: row.get(2)?,
                chunk_id: row.get(3)?,
                relation_type: row.get(4)?,
                evidence: row.get(5)?,
                reason: row.get(6)?,
                created_at: row.get(7)?,
                attempts: row.get(8)?,
                source_label: row.get(9)?,
                target_label: row.get(10)?,
            })
        })?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub fn delete_ontology_edge_review(&self, id: i64) -> Result<()> {
        self.conn.execute("DELETE FROM ontology_edge_reviews WHERE id = ?1", [id])?;
        Ok(())
    }

    /// Single-row fetch (same join as `list_ontology_edge_reviews`) — used by
    /// the "re-check" action, which needs one review row's `edge_id`/`reason`
    /// to re-run the originating lint rule.
    pub fn get_ontology_edge_review(&self, id: i64) -> Result<Option<OntologyEdgeReview>> {
        let mut stmt = self.conn.prepare(
            "SELECT r.id, r.context_id, r.edge_id, r.chunk_id, r.relation_type, r.evidence, r.reason, r.created_at, r.attempts, s.label, t.label
             FROM ontology_edge_reviews r
             JOIN ontology_edges e ON e.id = r.edge_id
             JOIN ontology_nodes s ON s.id = e.source_id
             JOIN ontology_nodes t ON t.id = e.target_id
             WHERE r.id = ?1"
        )?;
        let mut rows = stmt.query_map([id], |row| {
            Ok(OntologyEdgeReview {
                id: row.get(0)?,
                context_id: row.get(1)?,
                edge_id: row.get(2)?,
                chunk_id: row.get(3)?,
                relation_type: row.get(4)?,
                evidence: row.get(5)?,
                reason: row.get(6)?,
                created_at: row.get(7)?,
                attempts: row.get(8)?,
                source_label: row.get(9)?,
                target_label: row.get(10)?,
            })
        })?;
        match rows.next() {
            Some(r) => Ok(Some(r?)),
            None => Ok(None),
        }
    }

    /// Bulk "keep edge": drop review rows by id in one statement instead of N
    /// round-trips from the frontend (triage of large review batches — see
    /// `handbuch/ontology.md` „Quarantäne vs. Edge-Reviews“). Returns the number of rows
    /// actually deleted. `rusqlite` has no native slice-bind for `IN (...)`,
    /// so the placeholder list is built manually (ids are i64s from our own
    /// DB, never user text — no injection surface).
    pub fn bulk_delete_ontology_edge_reviews(&self, ids: &[i64]) -> Result<usize> {
        self.delete_by_ids("ontology_edge_reviews", ids)
    }

    /// Bulk "delete edge": removes the flagged edges themselves; their review
    /// rows cascade away with them (same FK as the single-edge
    /// `discard_ontology_edge_review` command). Returns the number of edges
    /// actually deleted.
    pub fn bulk_delete_ontology_edges(&self, edge_ids: &[i64]) -> Result<usize> {
        self.delete_by_ids("ontology_edges", edge_ids)
    }

    /// `DELETE FROM table WHERE id IN (ids)` in one transaction, in pieces: one statement takes at most
    /// 32 766 variables, a longer list failed as a whole ("too many SQL variables").
    fn delete_by_ids(&self, table: &str, ids: &[i64]) -> Result<usize> {
        let tx = self.conn.unchecked_transaction()?;
        let mut n = 0;
        for piece in ids.chunks(10_000) {
            let placeholders = vec!["?"; piece.len()].join(",");
            n += tx.execute(&format!("DELETE FROM {table} WHERE id IN ({placeholders})"), rusqlite::params_from_iter(piece.iter()))?;
        }
        tx.commit()?;
        Ok(n)
    }
}
