//! Merging graph nodes (`merge_ontology_nodes`): the loser's edges move to the winner; an edge that would
//! double one of the winner's collapses into it and hands over what hangs at it — evidence passages with their
//! quotes, open reviews, parked evidence — before it goes. Tests: `tests/nodes_edges.rs`.

use rusqlite::OptionalExtension;

use crate::db::{Database, Result};

impl Database {
    /// Merges each `(keep, drop)` pair: rewires the loser's edges onto the
    /// winner, collapses would-be duplicate edges (evidence chunks with their quotes,
    /// open reviews and parked evidence carried over), logs the loser's label/type to `ontology_merge_log` (schema_v38,
    /// see ISSUES.md "ontology_dedup_cache — keine Merge-Historie ..." — the
    /// log write and the DELETE below happen in the same transaction, so the
    /// history survives the hard-delete atomically), then hard-deletes the
    /// loser node. `ontology_merge_log` has deliberately NO FK on the node ids:
    /// the loser row is hard-deleted, and an FK would either block that DELETE
    /// or cascade the log row away — the table exists to survive exactly that.
    /// Returns the pairs actually executed: a pair whose WINNER no
    /// longer exists is skipped instead of failing the whole transaction —
    /// with `PRAGMA foreign_keys = ON`, the edge-rewire UPDATE would otherwise
    /// hit a FOREIGN KEY error and roll back every merge in the batch (seen in
    /// production when a stale dedup candidate elected an already-merged node
    /// as winner; chain resolution happens in the caller, this is the
    /// last-line safety net). A pair whose LOSER no longer exists (already
    /// merged away by an earlier pair in the same batch) is skipped the same
    /// way — nothing left to log or delete. A pair whose nodes belong to two
    /// collections is skipped too. After rewiring, self-loops on the
    /// winner are deleted: an edge keep<->drop becomes keep->keep, a meaningless
    /// "A -> A" artefact the duplicate-edge collapse does not catch.
    pub fn merge_ontology_nodes(&self, merges: &[(i64, i64)]) -> Result<Vec<(i64, i64)>> {
        let tx = self.conn.unchecked_transaction()?;
        let mut executed = Vec::with_capacity(merges.len());
        for &(keep_id, drop_id) in merges {
            let keeper_context: Option<i64> = tx
                .query_row("SELECT context_id FROM ontology_nodes WHERE id = ?1", [keep_id], |row| row.get(0))
                .optional()?;
            let Some(keeper_context) = keeper_context else {
                continue;
            };
            let loser: Option<(i64, String, String)> = tx
                .query_row(
                    "SELECT context_id, label, entity_type FROM ontology_nodes WHERE id = ?1",
                    [drop_id],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .optional()?;
            let Some((context_id, loser_label, loser_entity_type)) = loser else {
                continue;
            };
            // Node ids are global: a pair of two collections would move edges across them. Skipped like a missing node.
            if context_id != keeper_context {
                continue;
            }
            tx.execute("
                INSERT INTO ontology_edge_chunks (edge_id, chunk_id, evidence)
                SELECT keep_edge.id, drop_chunk.chunk_id, drop_chunk.evidence
                FROM ontology_edges drop_edge
                JOIN ontology_edges keep_edge
                  ON drop_edge.target_id = keep_edge.target_id
                 AND LOWER(drop_edge.relation_type) = LOWER(keep_edge.relation_type)
                 AND keep_edge.source_id = ?1
                JOIN ontology_edge_chunks drop_chunk ON drop_chunk.edge_id = drop_edge.id
                WHERE drop_edge.source_id = ?2
                ON CONFLICT (edge_id, chunk_id) DO UPDATE SET evidence = COALESCE(evidence, excluded.evidence)
            ", rusqlite::params![keep_id, drop_id])?;

            // What else hangs at the edge that goes — open reviews, parked evidence — moves to the edge that stays.
            tx.execute("
                UPDATE ontology_edge_reviews SET edge_id = (
                    SELECT keep_edge.id FROM ontology_edges drop_edge
                    JOIN ontology_edges keep_edge
                      ON drop_edge.target_id = keep_edge.target_id
                     AND LOWER(drop_edge.relation_type) = LOWER(keep_edge.relation_type)
                     AND keep_edge.source_id = ?1
                    WHERE drop_edge.id = ontology_edge_reviews.edge_id AND drop_edge.source_id = ?2)
                WHERE edge_id IN (
                    SELECT drop_edge.id FROM ontology_edges drop_edge
                    JOIN ontology_edges keep_edge
                      ON drop_edge.target_id = keep_edge.target_id
                     AND LOWER(drop_edge.relation_type) = LOWER(keep_edge.relation_type)
                     AND keep_edge.source_id = ?1
                    WHERE drop_edge.source_id = ?2)
            ", rusqlite::params![keep_id, drop_id])?;

            tx.execute("
                UPDATE ontology_parked_evidence SET edge_id = (
                    SELECT keep_edge.id FROM ontology_edges drop_edge
                    JOIN ontology_edges keep_edge
                      ON drop_edge.target_id = keep_edge.target_id
                     AND LOWER(drop_edge.relation_type) = LOWER(keep_edge.relation_type)
                     AND keep_edge.source_id = ?1
                    WHERE drop_edge.id = ontology_parked_evidence.edge_id AND drop_edge.source_id = ?2)
                WHERE edge_id IN (
                    SELECT drop_edge.id FROM ontology_edges drop_edge
                    JOIN ontology_edges keep_edge
                      ON drop_edge.target_id = keep_edge.target_id
                     AND LOWER(drop_edge.relation_type) = LOWER(keep_edge.relation_type)
                     AND keep_edge.source_id = ?1
                    WHERE drop_edge.source_id = ?2)
            ", rusqlite::params![keep_id, drop_id])?;

            tx.execute("
                DELETE FROM ontology_edges
                WHERE id IN (
                    SELECT drop_edge.id
                    FROM ontology_edges drop_edge
                    JOIN ontology_edges keep_edge
                      ON drop_edge.target_id = keep_edge.target_id
                     AND LOWER(drop_edge.relation_type) = LOWER(keep_edge.relation_type)
                     AND keep_edge.source_id = ?1
                    WHERE drop_edge.source_id = ?2
                )
            ", rusqlite::params![keep_id, drop_id])?;

            tx.execute("UPDATE OR IGNORE ontology_edges SET source_id = ?1 WHERE source_id = ?2", rusqlite::params![keep_id, drop_id])?;

            tx.execute("
                INSERT INTO ontology_edge_chunks (edge_id, chunk_id, evidence)
                SELECT keep_edge.id, drop_chunk.chunk_id, drop_chunk.evidence
                FROM ontology_edges drop_edge
                JOIN ontology_edges keep_edge
                  ON drop_edge.source_id = keep_edge.source_id
                 AND LOWER(drop_edge.relation_type) = LOWER(keep_edge.relation_type)
                 AND keep_edge.target_id = ?1
                JOIN ontology_edge_chunks drop_chunk ON drop_chunk.edge_id = drop_edge.id
                WHERE drop_edge.target_id = ?2
                ON CONFLICT (edge_id, chunk_id) DO UPDATE SET evidence = COALESCE(evidence, excluded.evidence)
            ", rusqlite::params![keep_id, drop_id])?;

            tx.execute("
                UPDATE ontology_edge_reviews SET edge_id = (
                    SELECT keep_edge.id FROM ontology_edges drop_edge
                    JOIN ontology_edges keep_edge
                      ON drop_edge.source_id = keep_edge.source_id
                     AND LOWER(drop_edge.relation_type) = LOWER(keep_edge.relation_type)
                     AND keep_edge.target_id = ?1
                    WHERE drop_edge.id = ontology_edge_reviews.edge_id AND drop_edge.target_id = ?2)
                WHERE edge_id IN (
                    SELECT drop_edge.id FROM ontology_edges drop_edge
                    JOIN ontology_edges keep_edge
                      ON drop_edge.source_id = keep_edge.source_id
                     AND LOWER(drop_edge.relation_type) = LOWER(keep_edge.relation_type)
                     AND keep_edge.target_id = ?1
                    WHERE drop_edge.target_id = ?2)
            ", rusqlite::params![keep_id, drop_id])?;

            tx.execute("
                UPDATE ontology_parked_evidence SET edge_id = (
                    SELECT keep_edge.id FROM ontology_edges drop_edge
                    JOIN ontology_edges keep_edge
                      ON drop_edge.source_id = keep_edge.source_id
                     AND LOWER(drop_edge.relation_type) = LOWER(keep_edge.relation_type)
                     AND keep_edge.target_id = ?1
                    WHERE drop_edge.id = ontology_parked_evidence.edge_id AND drop_edge.target_id = ?2)
                WHERE edge_id IN (
                    SELECT drop_edge.id FROM ontology_edges drop_edge
                    JOIN ontology_edges keep_edge
                      ON drop_edge.source_id = keep_edge.source_id
                     AND LOWER(drop_edge.relation_type) = LOWER(keep_edge.relation_type)
                     AND keep_edge.target_id = ?1
                    WHERE drop_edge.target_id = ?2)
            ", rusqlite::params![keep_id, drop_id])?;

            tx.execute("
                DELETE FROM ontology_edges
                WHERE id IN (
                    SELECT drop_edge.id
                    FROM ontology_edges drop_edge
                    JOIN ontology_edges keep_edge
                      ON drop_edge.source_id = keep_edge.source_id
                     AND LOWER(drop_edge.relation_type) = LOWER(keep_edge.relation_type)
                     AND keep_edge.target_id = ?1
                    WHERE drop_edge.target_id = ?2
                )
            ", rusqlite::params![keep_id, drop_id])?;

            tx.execute("UPDATE OR IGNORE ontology_edges SET target_id = ?1 WHERE target_id = ?2", rusqlite::params![keep_id, drop_id])?;

            // Rewiring can turn an edge that connected the two merged nodes
            // (keep<->drop) into a self-loop keep->keep — a meaningless "A
            // relates to A" artifact the duplicate-collapse above doesn't
            // catch (it only merges edges sharing the *other* endpoint). Drop
            // any self-loop on the winner; evidence rows cascade with the edge.
            tx.execute("DELETE FROM ontology_edges WHERE source_id = ?1 AND target_id = ?1", rusqlite::params![keep_id])?;

            tx.execute(
                "INSERT INTO ontology_merge_log (context_id, winner_id, loser_id, loser_label, loser_entity_type)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
                rusqlite::params![context_id, keep_id, drop_id, loser_label, loser_entity_type],
            )?;

            tx.execute("DELETE FROM ontology_nodes WHERE id = ?1", rusqlite::params![drop_id])?;
            executed.push((keep_id, drop_id));
        }
        tx.commit()?;
        Ok(executed)
    }
}
