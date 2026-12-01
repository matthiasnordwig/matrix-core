//! GraphRAG retrieval: brute-force cosine search over node/community
//! embeddings followed by a recursive-CTE hop expansion, formatted into
//! plain-text `GraphContext` snippets for the chat prompt.
//!
//! Lens: both functions join each context's own `contexts.active_lens_id`
//! against `ontology_lens_node_types`/`ontology_lens_edge_verdicts` (no extra
//! parameter needed — `context_id` is on every row). Type labels are
//! `COALESCE(lens value, raw)`, `deleted` edges are excluded from traversal and
//! display, `reversed` only swaps the displayed source/target (via `CASE`), not
//! the stored edge. The community cosine scan is per-lens too: only communities
//! of the active lens or with `lens_id IS NULL` (raw view/legacy) may match.
//! Both scans only read vectors written by the context's model
//! (`vector_model_id`, schema_v67) — never a vector of another space.
//!
//! Withdrawn parts (evidence only parked, the document deleted: `answer_scope.rs`) are never seeds, never walked and
//! never shown; a community with a withdrawn member is not offered.
//!
//! `retrieve_graph_with` and `retrieve_graph_batch` implement the same
//! algorithm; the batch variant caches the node/community embedding scan
//! once across all rows of a Grid run instead of re-scanning per row. Kept
//! as two separate functions (rather than one generalized over a single vs.
//! multi query) to avoid restructuring working, performance-sensitive code
//! without a compiler available to verify the refactor.
use super::answer_scope::{community_answerable, edge_answerable, node_answerable};
use crate::db::{Database, Result};

impl Database {
    pub fn retrieve_graph_with(
        &self,
        context_ids: &[i64],
        query_by_model: &std::collections::HashMap<i64, Vec<f32>>,
        top_k_nodes: usize,
        hops: usize,
        top_k_communities: usize,
    ) -> Result<crate::db::models::GraphContext> {
        let edge_ok = edge_answerable("e");
        let mut hit_node_ids = Vec::new();
        let mut hit_community_ids = Vec::new();
        // 1. Find top K nodes across contexts
        for (model_id, ctxs) in self.contexts_by_model(context_ids)? {
            let Some(qvec) = query_by_model.get(&model_id) else { continue; };
            for cid in ctxs {
                // Brute force cosine on ontology_nodes
                let mut stmt = self.conn.prepare(&format!("SELECT n.id, n.vector_blob FROM ontology_nodes n WHERE n.context_id = ?1 AND n.vector_blob IS NOT NULL AND n.vector_model_id = ?2 AND {}", node_answerable("n")))?;
                let iter = stmt.query_map(rusqlite::params![cid, model_id], |row| {
                    let id: i64 = row.get(0)?;
                    let blob: Vec<u8> = row.get(1)?;
                    let vec = crate::db::embeddings::blob_to_vector(&blob).unwrap_or_default();
                    Ok((id, vec))
                })?;

                let mut scored = Vec::new();
                for item in iter {
                    if let Ok((id, vec)) = item
                        && vec.len() == qvec.len() && !vec.is_empty() {
                            let score = crate::db::embeddings::cosine(qvec, &vec);
                            scored.push((score, id));
                        }
                }
                scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                scored.truncate(top_k_nodes);
                hit_node_ids.extend(scored.into_iter().map(|s| s.1));

                // Brute force cosine on ontology_communities. Communities are
                // per-lens since schema_v37 — only the context's active lens
                // (plus lens_id NULL = raw-view/legacy rows) may match, same
                // active_lens_id-join pattern as the edge traversal below;
                // otherwise a community computed under a non-active lens
                // would leak into retrieval.
                let mut stmt_comm = self.conn.prepare(&format!(
                    "SELECT co.id, co.vector_blob FROM ontology_communities co
                     JOIN contexts c ON c.id = co.context_id
                     WHERE co.context_id = ?1 AND co.vector_blob IS NOT NULL AND co.vector_model_id = ?2
                       AND (co.lens_id = c.active_lens_id OR co.lens_id IS NULL) AND {}", community_answerable("co")))?;
                let iter_comm = stmt_comm.query_map(rusqlite::params![cid, model_id], |row| {
                    let id: i64 = row.get(0)?;
                    let blob: Vec<u8> = row.get(1)?;
                    let vec = crate::db::embeddings::blob_to_vector(&blob).unwrap_or_default();
                    Ok((id, vec))
                })?;

                let mut scored_comms = Vec::new();
                for item in iter_comm {
                    if let Ok((id, vec)) = item
                        && vec.len() == qvec.len() && !vec.is_empty() {
                            let score = crate::db::embeddings::cosine(qvec, &vec);
                            scored_comms.push((score, id));
                        }
                }
                scored_comms.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                scored_comms.truncate(top_k_communities);
                hit_community_ids.extend(scored_comms.into_iter().map(|s| s.1));
            }
        }

        let mut community_summaries = Vec::new();
        if !hit_community_ids.is_empty() {
            let placeholders = std::iter::repeat_n("?", hit_community_ids.len()).collect::<Vec<_>>().join(",");
            // Defensive re-check of the lens filter (ids above are already
                // lens-filtered, but keep the invariant local to the query).
                let query = format!(
                    "SELECT co.community_label, co.summary_text FROM ontology_communities co
                     JOIN contexts c ON c.id = co.context_id
                     WHERE co.id IN ({}) AND (co.lens_id = c.active_lens_id OR co.lens_id IS NULL)", placeholders);
            let mut stmt = self.conn.prepare_cached(&query)?;
            let summaries = stmt.query_map(rusqlite::params_from_iter(hit_community_ids.iter()), |row| {
                let label: String = row.get(0)?;
                let text: String = row.get(1)?;
                Ok(format!("{}: {}", label, text))
            })?.filter_map(|r| r.ok()).collect::<Vec<_>>();
            community_summaries = summaries;
        }

        // 2. Recursive CTE to get hops
        if hit_node_ids.is_empty() {
            return Ok(crate::db::models::GraphContext { nodes: vec![], edges: vec![], community_summaries });
        }

        // Construct CTE query
        let in_placeholders = std::iter::repeat_n("?", hit_node_ids.len()).collect::<Vec<_>>().join(",");

        // The two traversal branches join each context's own `active_lens_id`
        // (edges carry `context_id` directly) so multi-context retrieval
        // applies each context's own lens rather than needing a single lens
        // id passed in — a lens-`deleted` edge is excluded from traversal;
        // reversal doesn't affect *reachability* here (the CTE already unions
        // both directions), only the display formatting below.
        let query = format!("
            WITH RECURSIVE traverse(node_id, depth) AS (
                SELECT id, 0 FROM ontology_nodes WHERE id IN ({})
                UNION
                SELECT e.target_id, t.depth + 1
                FROM traverse t
                JOIN ontology_edges e ON e.source_id = t.node_id
                JOIN contexts c ON c.id = e.context_id
                LEFT JOIN ontology_lens_edge_verdicts v ON v.edge_id = e.id AND v.lens_id = c.active_lens_id
                WHERE t.depth < ? AND COALESCE(v.verdict, 'valid') != 'deleted' AND {edge_ok}
                UNION
                SELECT e.source_id, t.depth + 1
                FROM traverse t
                JOIN ontology_edges e ON e.target_id = t.node_id
                JOIN contexts c ON c.id = e.context_id
                LEFT JOIN ontology_lens_edge_verdicts v ON v.edge_id = e.id AND v.lens_id = c.active_lens_id
                WHERE t.depth < ? AND COALESCE(v.verdict, 'valid') != 'deleted' AND {edge_ok}
            )
            SELECT DISTINCT node_id FROM traverse;
        ", in_placeholders);

        let mut stmt = self.conn.prepare_cached(&query)?;

        let mut params: Vec<rusqlite::types::Value> = hit_node_ids.iter().map(|&id| rusqlite::types::Value::Integer(id)).collect();
        params.push(rusqlite::types::Value::Integer(hops as i64));
        params.push(rusqlite::types::Value::Integer(hops as i64));

        let expanded_node_ids: Vec<i64> = stmt.query_map(rusqlite::params_from_iter(params), |row| row.get(0))?
            .filter_map(|r| r.ok())
            .collect();

        if expanded_node_ids.is_empty() {
            return Ok(crate::db::models::GraphContext { nodes: vec![], edges: vec![], community_summaries });
        }

        let exp_placeholders = std::iter::repeat_n("?", expanded_node_ids.len()).collect::<Vec<_>>().join(",");

        // Node type shown to the LLM is the active-lens-resolved type,
        // falling back to the raw type where no lens/no mapping row exists
        // (NULL active_lens_id, e.g. a pre-Lens context, naturally produces
        // no LEFT JOIN match here).
        let mut n_stmt = self.conn.prepare_cached(&format!("
            SELECT n.label, COALESCE(lnt.resolved_type, n.raw_entity_type), n.description
            FROM ontology_nodes n
            JOIN contexts c ON c.id = n.context_id
            LEFT JOIN ontology_lens_node_types lnt ON lnt.node_id = n.id AND lnt.lens_id = c.active_lens_id
            WHERE n.id IN ({exp_placeholders})
        "))?;
        let nodes = n_stmt.query_map(rusqlite::params_from_iter(expanded_node_ids.iter()), |row| {
            let label: String = row.get(0)?;
            let entity_type: String = row.get(1)?;
            let desc: String = row.get(2)?;
            Ok(format!("{} ({}): {}", label, entity_type, desc))
        })?.filter_map(|r| r.ok()).collect();

        // Reversed edges swap source/target in the SELECT rather than
        // mutating the underlying row (the lens is a display-time overlay,
        // see `handbuch/ontology.md` „Lens-System“); deleted edges are excluded outright.
        let mut e_stmt = self.conn.prepare_cached(&format!("
            SELECT
                CASE WHEN v.verdict = 'reversed' THEN t.label ELSE s.label END,
                COALESCE(v.resolved_relation_type, e.raw_relation_type),
                CASE WHEN v.verdict = 'reversed' THEN s.label ELSE t.label END
            FROM ontology_edges e
            JOIN ontology_nodes s ON e.source_id = s.id
            JOIN ontology_nodes t ON e.target_id = t.id
            JOIN contexts c ON c.id = e.context_id
            LEFT JOIN ontology_lens_edge_verdicts v ON v.edge_id = e.id AND v.lens_id = c.active_lens_id
            WHERE e.source_id IN ({exp_placeholders}) AND e.target_id IN ({exp_placeholders})
              AND COALESCE(v.verdict, 'valid') != 'deleted' AND {edge_ok}
        "))?;

        let mut double_params = Vec::with_capacity(expanded_node_ids.len() * 2);
        double_params.extend_from_slice(&expanded_node_ids);
        double_params.extend_from_slice(&expanded_node_ids);

        let edges = e_stmt.query_map(rusqlite::params_from_iter(double_params), |row| {
            let src: String = row.get(0)?;
            let rel: String = row.get(1)?;
            let tgt: String = row.get(2)?;
            Ok(format!("{} -[{}]-> {}", src, rel, tgt))
        })?.filter_map(|r| r.ok()).collect();

        Ok(crate::db::models::GraphContext { nodes, edges, community_summaries })
    }

    pub fn retrieve_graph_batch(
        &self,
        context_ids: &[i64],
        queries_by_row: &[std::collections::HashMap<i64, Vec<f32>>],
        top_k_nodes: usize,
        hops: usize,
        top_k_communities: usize,
    ) -> Result<Vec<crate::db::models::GraphContext>> {
        let edge_ok = edge_answerable("e");
        // 1. Cache nodes and communities
        let mut cached_nodes: Vec<(i64, i64, Vec<f32>)> = Vec::new();
        let mut cached_communities: Vec<(i64, i64, Vec<f32>)> = Vec::new();

        for (model_id, ctxs) in self.contexts_by_model(context_ids)? {
            for cid in ctxs {
                let mut stmt = self.conn.prepare(&format!("SELECT n.id, n.vector_blob FROM ontology_nodes n WHERE n.context_id = ?1 AND n.vector_blob IS NOT NULL AND n.vector_model_id = ?2 AND {}", node_answerable("n")))?;
                let iter = stmt.query_map(rusqlite::params![cid, model_id], |row| {
                    let id: i64 = row.get(0)?;
                    let blob: Vec<u8> = row.get(1)?;
                    let vec = crate::db::embeddings::blob_to_vector(&blob).unwrap_or_default();
                    Ok((id, model_id, vec))
                })?;
                for i in iter.flatten() { cached_nodes.push(i); }

                // Per-lens filter — same reasoning as retrieve_graph_with above.
                let mut stmt_comm = self.conn.prepare(&format!(
                    "SELECT co.id, co.vector_blob FROM ontology_communities co
                     JOIN contexts c ON c.id = co.context_id
                     WHERE co.context_id = ?1 AND co.vector_blob IS NOT NULL AND co.vector_model_id = ?2
                       AND (co.lens_id = c.active_lens_id OR co.lens_id IS NULL) AND {}", community_answerable("co")))?;
                let iter_comm = stmt_comm.query_map(rusqlite::params![cid, model_id], |row| {
                    let id: i64 = row.get(0)?;
                    let blob: Vec<u8> = row.get(1)?;
                    let vec = crate::db::embeddings::blob_to_vector(&blob).unwrap_or_default();
                    Ok((id, model_id, vec))
                })?;
                for i in iter_comm.flatten() { cached_communities.push(i); }
            }
        }

        // 2. Loop over queries
        let mut batch_results = Vec::with_capacity(queries_by_row.len());
        for query_by_model in queries_by_row {
            let mut hit_node_ids = Vec::new();
            let mut hit_community_ids = Vec::new();

            for (model_id, qvec) in query_by_model {
                let mut scored_nodes = Vec::new();
                for (id, m_id, vec) in &cached_nodes {
                    if m_id == model_id && vec.len() == qvec.len() && !vec.is_empty() {
                        let score = crate::db::embeddings::cosine(qvec, vec);
                        scored_nodes.push((score, *id));
                    }
                }
                scored_nodes.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                scored_nodes.truncate(top_k_nodes);
                hit_node_ids.extend(scored_nodes.into_iter().map(|s| s.1));

                let mut scored_comms = Vec::new();
                for (id, m_id, vec) in &cached_communities {
                    if m_id == model_id && vec.len() == qvec.len() && !vec.is_empty() {
                        let score = crate::db::embeddings::cosine(qvec, vec);
                        scored_comms.push((score, *id));
                    }
                }
                scored_comms.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                scored_comms.truncate(top_k_communities);
                hit_community_ids.extend(scored_comms.into_iter().map(|s| s.1));
            }

            let mut community_summaries = Vec::new();
            if !hit_community_ids.is_empty() {
                let placeholders = std::iter::repeat_n("?", hit_community_ids.len()).collect::<Vec<_>>().join(",");
                // Defensive re-check of the lens filter (ids above are already
                // lens-filtered, but keep the invariant local to the query).
                let query = format!(
                    "SELECT co.community_label, co.summary_text FROM ontology_communities co
                     JOIN contexts c ON c.id = co.context_id
                     WHERE co.id IN ({}) AND (co.lens_id = c.active_lens_id OR co.lens_id IS NULL)", placeholders);
                let mut stmt = self.conn.prepare_cached(&query)?;
                let summaries = stmt.query_map(rusqlite::params_from_iter(hit_community_ids.iter()), |row| {
                    let label: String = row.get(0)?;
                    let text: String = row.get(1)?;
                    Ok(format!("{}: {}", label, text))
                })?.filter_map(|r| r.ok()).collect::<Vec<_>>();
                community_summaries = summaries;
            }

            if hit_node_ids.is_empty() {
                batch_results.push(crate::db::models::GraphContext { nodes: vec![], edges: vec![], community_summaries });
                continue;
            }

            let placeholders = std::iter::repeat_n("?", hit_node_ids.len()).collect::<Vec<_>>().join(",");
            let query = format!("
                WITH RECURSIVE traverse(node_id, depth) AS (
                    SELECT id, 0 FROM ontology_nodes WHERE id IN ({})
                    UNION
                    SELECT e.target_id, t.depth + 1
                    FROM traverse t
                    JOIN ontology_edges e ON e.source_id = t.node_id
                    JOIN contexts c ON c.id = e.context_id
                    LEFT JOIN ontology_lens_edge_verdicts v ON v.edge_id = e.id AND v.lens_id = c.active_lens_id
                    WHERE t.depth < ? AND COALESCE(v.verdict, 'valid') != 'deleted' AND {edge_ok}
                    UNION
                    SELECT e.source_id, t.depth + 1
                    FROM traverse t
                    JOIN ontology_edges e ON e.target_id = t.node_id
                    JOIN contexts c ON c.id = e.context_id
                    LEFT JOIN ontology_lens_edge_verdicts v ON v.edge_id = e.id AND v.lens_id = c.active_lens_id
                    WHERE t.depth < ? AND COALESCE(v.verdict, 'valid') != 'deleted' AND {edge_ok}
                )
                SELECT DISTINCT node_id FROM traverse;
            ", placeholders);

            let mut stmt = self.conn.prepare_cached(&query)?;
            let mut params: Vec<rusqlite::types::Value> = hit_node_ids.iter().map(|&id| rusqlite::types::Value::Integer(id)).collect();
            params.push(rusqlite::types::Value::Integer(hops as i64));
            params.push(rusqlite::types::Value::Integer(hops as i64));

            let expanded_node_ids: Vec<i64> = stmt.query_map(rusqlite::params_from_iter(params), |row| row.get(0))?
                .filter_map(|r| r.ok())
                .collect();

            if expanded_node_ids.is_empty() {
                batch_results.push(crate::db::models::GraphContext { nodes: vec![], edges: vec![], community_summaries });
                continue;
            }

            let exp_placeholders = std::iter::repeat_n("?", expanded_node_ids.len()).collect::<Vec<_>>().join(",");

            let mut n_stmt = self.conn.prepare_cached(&format!("
                SELECT n.label, COALESCE(lnt.resolved_type, n.raw_entity_type), n.description
                FROM ontology_nodes n
                JOIN contexts c ON c.id = n.context_id
                LEFT JOIN ontology_lens_node_types lnt ON lnt.node_id = n.id AND lnt.lens_id = c.active_lens_id
                WHERE n.id IN ({exp_placeholders})
            "))?;
            let nodes = n_stmt.query_map(rusqlite::params_from_iter(expanded_node_ids.iter()), |row| {
                let label: String = row.get(0)?;
                let entity_type: String = row.get(1)?;
                let desc: String = row.get(2)?;
                Ok(format!("{} ({}): {}", label, entity_type, desc))
            })?.filter_map(|r| r.ok()).collect();

            let mut e_stmt = self.conn.prepare_cached(&format!("
                SELECT
                    CASE WHEN v.verdict = 'reversed' THEN t.label ELSE s.label END,
                    COALESCE(v.resolved_relation_type, e.raw_relation_type),
                    CASE WHEN v.verdict = 'reversed' THEN s.label ELSE t.label END
                FROM ontology_edges e
                JOIN ontology_nodes s ON e.source_id = s.id
                JOIN ontology_nodes t ON e.target_id = t.id
                JOIN contexts c ON c.id = e.context_id
                LEFT JOIN ontology_lens_edge_verdicts v ON v.edge_id = e.id AND v.lens_id = c.active_lens_id
                WHERE e.source_id IN ({exp_placeholders}) AND e.target_id IN ({exp_placeholders})
                  AND COALESCE(v.verdict, 'valid') != 'deleted' AND {edge_ok}
            "))?;

            let mut double_params = Vec::with_capacity(expanded_node_ids.len() * 2);
            double_params.extend_from_slice(&expanded_node_ids);
            double_params.extend_from_slice(&expanded_node_ids);

            let edges = e_stmt.query_map(rusqlite::params_from_iter(double_params), |row| {
                let src: String = row.get(0)?;
                let rel: String = row.get(1)?;
                let tgt: String = row.get(2)?;
                Ok(format!("{} -[{}]-> {}", src, rel, tgt))
            })?.filter_map(|r| r.ok()).collect();

            batch_results.push(crate::db::models::GraphContext { nodes, edges, community_summaries });
        }

        Ok(batch_results)
    }
}
