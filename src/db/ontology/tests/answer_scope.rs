//! What of a graph reaches answers once a document is deleted (`answer_scope.rs`), and which documents are new to
//! the graph. Zustandstest GR14 (Teil Wissensgraph): concepts of a deleted file came back in answers.
use crate::db::embeddings::vector_to_blob;
use crate::db::models::*;
use crate::db::Database;
use super::fixtures::{db, edge, model_of, node, seed_context_with_chunk};

fn doc_chunk(db: &Database, ctx: i64, name: &str, text: &str) -> (i64, i64) {
    let d = db
        .create_document(&NewDocument {
            context_id: ctx,
            name: name.into(),
            zip_entry: None,
            byte_size: None,
            page_count: None,
            content_hash: None,
            extracted_text: Some(text.into()),
        })
        .unwrap()
        .id;
    let c = db
        .create_chunk(&NewChunk {
            context_id: ctx,
            document_id: d,
            chunk_index: 0,
            char_start: 0,
            char_end: text.len() as i64,
            text: text.into(),
            signature: None,
            is_omitted: false,
            metadata: "{}".into(),
        })
        .unwrap()
        .id;
    (d, c)
}

fn labels(nodes: Vec<OntologyNode>) -> Vec<String> {
    let mut out: Vec<String> = nodes.into_iter().map(|n| n.label).collect();
    out.sort();
    out
}

/// Clause1 —REQUIRES→ Tenant from file one, Clause2 —REQUIRES→ Tenant from file two, a hand-made node; a community
/// of each clause with the tenant. All nodes point the same way as the query.
fn graph(db: &Database) -> (i64, i64, i64) {
    let (ctx, _) = seed_context_with_chunk(db, "lease");
    let (d1, c1) = doc_chunk(db, ctx, "one.md", "Lease clause one. The tenant pays the rent.");
    let (_, c2) = doc_chunk(db, ctx, "two.md", "Lease clause two. The tenant pays the rent.");
    let model = model_of(db, ctx);
    let mut ids = vec![];
    for label in ["Clause1", "Clause2", "Tenant", "Note by hand"] {
        let n = node(db, ctx, label, "CONCEPT");
        db.update_ontology_node_vector(n.id, &vector_to_blob(&[1.0, 0.0]), model).unwrap();
        ids.push(n.id);
    }
    edge(db, ctx, c1, ids[0], ids[2], "REQUIRES");
    edge(db, ctx, c2, ids[1], ids[2], "REQUIRES");
    for (i, clause) in [ids[0], ids[1]].into_iter().enumerate() {
        let co = db.create_ontology_community(ctx, &format!("Theme {}", i + 1), 2, &format!("About clause {}", i + 1), None, None).unwrap();
        db.set_community_members(co, &[clause, ids[2]]).unwrap();
        db.update_community_vector(co, &vector_to_blob(&[1.0, 0.0]), model).unwrap();
    }
    db.insert_extracted_chunk(ctx, c1).unwrap();
    db.insert_extracted_chunk(ctx, c2).unwrap();
    (ctx, d1, model)
}

fn context(db: &Database, ctx: i64, model: i64) -> GraphContext {
    let query = std::collections::HashMap::from([(model, vec![1.0f32, 0.0])]);
    db.retrieve_graph_with(&[ctx], &query, 10, 2, 10).unwrap()
}

#[test]
fn a_deleted_files_concepts_leave_answers_until_it_comes_back() {
    let db = db();
    let (ctx, d1, model) = graph(&db);
    let before = context(&db, ctx, model);
    assert!(before.nodes.iter().any(|n| n.starts_with("Clause1 ")));
    assert_eq!(before.community_summaries.len(), 2);

    db.delete_document_parking(d1).unwrap();
    // The Graph tab still shows everything, answers no longer see Clause1 (its only evidence is parked).
    assert_eq!(labels(db.list_ontology_nodes_for_active_lens(ctx).unwrap()), ["Clause1", "Clause2", "Note by hand", "Tenant"]);
    assert_eq!(labels(db.list_ontology_nodes_for_answers(ctx).unwrap()), ["Clause2", "Note by hand", "Tenant"]);
    let after = context(&db, ctx, model);
    assert!(!after.nodes.iter().any(|n| n.starts_with("Clause1 ")), "{:?}", after.nodes);
    assert!(after.nodes.iter().any(|n| n.starts_with("Tenant ")));
    assert!(!after.edges.iter().any(|e| e.starts_with("Clause1")), "{:?}", after.edges);
    assert_eq!(after.community_summaries, ["Theme 2: About clause 2"], "the theme written from Clause1 is not offered");
    let batch = db.retrieve_graph_batch(&[ctx], &[std::collections::HashMap::from([(model, vec![1.0f32, 0.0])])], 10, 2, 10).unwrap();
    assert!(!batch[0].nodes.iter().any(|n| n.starts_with("Clause1 ")) && batch[0].community_summaries.len() == 1);

    // The same file again: its evidence is adopted, Clause1 answers again.
    let (d, _) = doc_chunk(&db, ctx, "one.md", "Lease clause one. The tenant pays the rent.");
    db.adopt_parked_graph(d).unwrap();
    assert_eq!(labels(db.list_ontology_nodes_for_answers(ctx).unwrap()), ["Clause1", "Clause2", "Note by hand", "Tenant"]);
    assert!(context(&db, ctx, model).nodes.iter().any(|n| n.starts_with("Clause1 ")));
}

#[test]
fn new_documents_count_only_after_a_run_and_not_in_quarantine() {
    let db = db();
    let (ctx, _) = seed_context_with_chunk(&db, "fresh");
    let (_, c1) = doc_chunk(&db, ctx, "one.md", "one");
    assert_eq!(db.count_documents_new_to_graph(ctx).unwrap(), 0, "no graph yet: nothing is new to it");
    db.insert_extracted_chunk(ctx, c1).unwrap();
    // The fixture's own chunk was never extracted either.
    assert_eq!(db.count_documents_new_to_graph(ctx).unwrap(), 1);
    let (_, c2) = doc_chunk(&db, ctx, "two.md", "two");
    let (_, c3) = doc_chunk(&db, ctx, "three.md", "three");
    assert_eq!(db.count_documents_new_to_graph(ctx).unwrap(), 3);
    db.insert_quarantined_chunk(ctx, c2, "{}", "unreadable").unwrap();
    db.insert_extracted_chunk(ctx, c3).unwrap();
    assert_eq!(db.count_documents_new_to_graph(ctx).unwrap(), 1);
}
