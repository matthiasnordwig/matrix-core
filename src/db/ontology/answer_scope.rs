//! What of a knowledge graph may reach an answer, and what is new to it.
//!
//! **Answers.** A deleted document's graph evidence is parked (without text) for 30 days so that adding the same file
//! again restores it (`evidence_parking.rs`); its nodes and edges stay in the graph. Until the evidence is back (the
//! file returns, or a later extraction states the same relation from another passage), they must not reach answers:
//! whoever deletes a file expects its content to be gone from them. An edge is *withdrawn* when it has no evidence at a
//! live chunk (`ontology_edge_chunks`) but parked evidence; a node is withdrawn when it has edges and all of them are
//! withdrawn; a community is withdrawn when one of its members is (its summary was written from them). Hand-made nodes
//! and edges never had evidence and stay. The Graph tab still shows everything (`list_ontology_nodes_for_active_lens`);
//! the chat/grid retrieval (`retrieval.rs`) and Ask's concept links (`list_ontology_nodes_for_answers`) leave the
//! withdrawn parts out.
//!
//! **New documents.** `count_documents_new_to_graph`: documents with an extractable passage the graph has not read yet
//! (not extracted, not in quarantine), once the graph has read anything — the pipeline window's note "new files since
//! the last run". Adding files never rebuilds the graph by itself.
use crate::db::models::OntologyNode;
use crate::db::{Database, Result};

/// SQL: the edge `e` (alias) may reach answers.
pub(crate) fn edge_answerable(e: &str) -> String {
    format!(
        "(EXISTS (SELECT 1 FROM ontology_edge_chunks aec WHERE aec.edge_id = {e}.id) \
          OR NOT EXISTS (SELECT 1 FROM ontology_parked_evidence ape WHERE ape.edge_id = {e}.id))"
    )
}

/// SQL: the node `n` (alias) may reach answers — no edges, or one edge that may.
pub(crate) fn node_answerable(n: &str) -> String {
    format!(
        "(NOT EXISTS (SELECT 1 FROM ontology_edges ane WHERE ane.source_id = {n}.id OR ane.target_id = {n}.id) \
          OR EXISTS (SELECT 1 FROM ontology_edges ane WHERE (ane.source_id = {n}.id OR ane.target_id = {n}.id) AND {}))",
        edge_answerable("ane")
    )
}

/// SQL: the community `co` (alias) may reach answers — none of its members is withdrawn.
pub(crate) fn community_answerable(co: &str) -> String {
    format!(
        "NOT EXISTS (SELECT 1 FROM ontology_community_members acm JOIN ontology_nodes acn ON acn.id = acm.node_id \
                     WHERE acm.community_id = {co}.id AND NOT {})",
        node_answerable("acn")
    )
}

impl Database {
    /// The active lens's nodes that may reach answers (Ask's concept links and its "Use knowledge graph" switch);
    /// same rows as `list_ontology_nodes_for_active_lens` without the withdrawn ones (module comment).
    pub fn list_ontology_nodes_for_answers(&self, context_id: i64) -> Result<Vec<OntologyNode>> {
        let keep: std::collections::HashSet<i64> = {
            let sql = format!("SELECT n.id FROM ontology_nodes n WHERE n.context_id = ?1 AND {}", node_answerable("n"));
            let mut stmt = self.conn.prepare(&sql)?;
            let ids = stmt.query_map([context_id], |r| r.get::<_, i64>(0))?;
            ids.collect::<std::result::Result<_, _>>()?
        };
        Ok(self.list_ontology_nodes_for_active_lens(context_id)?.into_iter().filter(|n| keep.contains(&n.id)).collect())
    }

    /// Documents with a passage the graph has not read yet (module comment); 0 before the first run.
    pub fn count_documents_new_to_graph(&self, context_id: i64) -> Result<i64> {
        Ok(self.conn.query_row(
            &format!(
                "SELECT COUNT(DISTINCT c.document_id) FROM chunks c
                 WHERE c.context_id = ?1 AND c.is_omitted = 0 AND {}
                   AND NOT EXISTS (SELECT 1 FROM ontology_extracted_chunks e WHERE e.context_id = ?1 AND e.chunk_id = c.id)
                   AND NOT EXISTS (SELECT 1 FROM ontology_quarantine q WHERE q.chunk_id = c.id)
                   AND EXISTS (SELECT 1 FROM ontology_extracted_chunks e WHERE e.context_id = ?1)",
                crate::db::chunk_kinds::EXTRACTABLE_SQL
            ),
            [context_id],
            |row| row.get(0),
        )?)
    }
}
