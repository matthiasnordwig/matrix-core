use super::fixtures::{db, edge, node, seed_context_with_chunk};

// --- metrics (rolling last-3-runs window) -----------------------------------

#[test]
fn phase_metrics_keep_only_last_three_runs() {
    let db = db();
    for ms in [100.0, 200.0, 300.0, 400.0] {
        db.insert_phase_metric("extract", "model-a", ms).unwrap();
    }
    let avg = db.get_phase_averages("model-a").unwrap()["extract"];
    // Only the last 3 (200, 300, 400) must survive the rolling window.
    assert!((avg - 300.0).abs() < 1e-6, "expected avg of last 3 runs, got {avg}");
}

// --- dedup cache --------------------------------------------------------------

#[test]
fn dedup_cache_round_trip() {
    let db = db();
    let (ctx, _chunk) = seed_context_with_chunk(&db, "Ctx10");
    db.cache_dedup_decision(ctx, 1, 2, true).unwrap();
    db.cache_dedup_decision(ctx, 3, 4, false).unwrap();

    let cache = db.get_dedup_cache(ctx).unwrap();
    assert!(cache[&(1, 2)]);
    assert!(!cache[&(3, 4)]);
}

// --- quarantine + chunk-state resumability ----------------------------------

#[test]
fn quarantine_round_trip() {
    let db = db();
    let (ctx, chunk_id) = seed_context_with_chunk(&db, "Ctx11");
    db.insert_quarantined_chunk(ctx, chunk_id, "{\"nodes\":[]}", "JSON parse error").unwrap();

    let rows = db.get_quarantined_chunks(ctx).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].error_reason, "JSON parse error");

    db.delete_quarantined_chunk(chunk_id).unwrap();
    assert!(db.get_quarantined_chunks(ctx).unwrap().is_empty());
}

#[test]
fn unextracted_and_quarantine_counts_match_list_based_results() {
    let db = db();
    let (ctx, chunk_id) = seed_context_with_chunk(&db, "Ctx11b");
    assert_eq!(db.count_unextracted_chunks(ctx).unwrap(), 1);
    assert_eq!(db.count_quarantined_chunks(ctx).unwrap(), 0);
    db.insert_extracted_chunk(ctx, chunk_id).unwrap();
    assert_eq!(db.count_unextracted_chunks(ctx).unwrap(), 0);
    db.insert_quarantined_chunk(ctx, chunk_id, "{}", "x").unwrap();
    assert_eq!(db.count_quarantined_chunks(ctx).unwrap(), 1);
    assert_eq!(
        db.count_quarantined_chunks(ctx).unwrap() as usize,
        db.get_quarantined_chunks(ctx).unwrap().len()
    );
}

// --- persistent ontology run log (schema_v43) -------------------------------

#[test]
fn run_log_round_trip() {
    let db = db();
    let (ctx, _chunk) = seed_context_with_chunk(&db, "runlog");
    db.insert_ontology_run_log(
        "run-1", ctx, "community_summarization",
        1000, Some(1050),
        10, 7, 3,
        Some("boom"),
    ).unwrap();

    let rows = db.list_ontology_run_log(ctx).unwrap();
    assert_eq!(rows.len(), 1);
    let row = &rows[0];
    assert_eq!(row.run_id, "run-1");
    assert_eq!(row.context_id, ctx);
    assert_eq!(row.phase, "community_summarization");
    assert_eq!(row.started_at, 1000);
    assert_eq!(row.finished_at, Some(1050));
    assert_eq!(row.attempted, 10);
    assert_eq!(row.succeeded, 7);
    assert_eq!(row.failed, 3);
    assert_eq!(row.sample_error, Some("boom".to_string()));
}

#[test]
fn run_log_orders_most_recent_first() {
    let db = db();
    let (ctx, _chunk) = seed_context_with_chunk(&db, "runlog2");
    db.insert_ontology_run_log("run-a", ctx, "community_summarization", 1000, Some(1010), 1, 1, 0, None).unwrap();
    db.insert_ontology_run_log("run-b", ctx, "community_summarization", 2000, Some(2010), 1, 1, 0, None).unwrap();

    let rows = db.list_ontology_run_log(ctx).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].started_at, 2000);
    assert_eq!(rows[0].run_id, "run-b");
    assert_eq!(rows[1].started_at, 1000);
    assert_eq!(rows[1].run_id, "run-a");
}

#[test]
fn run_log_nullable_fields_round_trip_as_none() {
    let db = db();
    let (ctx, _chunk) = seed_context_with_chunk(&db, "runlog3");
    db.insert_ontology_run_log("run-c", ctx, "community_summarization", 3000, None, 0, 0, 0, None).unwrap();

    let rows = db.list_ontology_run_log(ctx).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].finished_at, None);
    assert_eq!(rows[0].sample_error, None);
}

/// Node ids are global: a merge across two collections would move one collection's edges into the other and
/// delete a node there. The pair is skipped like one with a missing node.
#[test]
fn merge_skips_a_pair_of_two_collections() {
    let db = db();
    let (first, chunk_id) = seed_context_with_chunk(&db, "MergeFirst");
    let (second, other_chunk) = seed_context_with_chunk(&db, "MergeSecond");
    let keep = node(&db, first, "Acme", "ORG");
    let foreign = node(&db, second, "Acme", "ORG");
    let partner = node(&db, second, "Zebra", "ORG");
    edge(&db, second, other_chunk, foreign.id, partner.id, "OWNS");
    let twin = node(&db, first, "ACME", "ORG");
    edge(&db, first, chunk_id, twin.id, keep.id, "PART_OF");

    let executed = db.merge_ontology_nodes(&[(keep.id, foreign.id), (keep.id, twin.id)]).unwrap();
    assert_eq!(executed, vec![(keep.id, twin.id)], "only the pair of one collection is merged");
    assert_eq!(db.list_ontology_nodes(second).unwrap().len(), 2, "the other collection keeps its node");
    assert_eq!(db.list_ontology_edges(second).unwrap().len(), 1);
    assert!(db.list_ontology_merge_log(second).unwrap().is_empty());
}
