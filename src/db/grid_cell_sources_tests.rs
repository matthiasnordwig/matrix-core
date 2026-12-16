//! schema_v76: `cell_sources` of a grid result — written by `set_grid_cell_sources`, read back with
//! the row, cleared when the row is written again (a re-run must not keep the old answer's origins); the order rows come back in.

use super::models::*;
use super::Database;

fn upsert(db: &Database, status: ChatStatus) -> GridChatResult {
    db.upsert_grid_chat_result(&GridChatUpsert {
        run_id: "r".into(),
        row_uid: "u".into(),
        row_ref_type: RowRefType::Chunk,
        row_ref_id: 1,
        prompt: "p".into(),
        columns_context: None,
        retrieved_refs: None,
        response: Some("{}".into()),
        status,
        error: None,
        prompt_snapshot: None,
        row_source_text: None,
    })
    .unwrap()
}

#[test]
fn cell_sources_round_trip_and_are_cleared_by_the_next_write() {
    let db = Database::open_in_memory().unwrap();
    assert_eq!(upsert(&db, ChatStatus::Queued).cell_sources, None);
    db.set_grid_cell_sources("r", "u", r#"[{"a":{"from":"own"}}]"#).unwrap();
    let stored = db.list_grid_chat_results("r").unwrap();
    assert_eq!(stored[0].cell_sources.as_deref(), Some(r#"[{"a":{"from":"own"}}]"#));
    assert_eq!(upsert(&db, ChatStatus::Done).cell_sources, None);
}

/// State tests (2026-12-01): a table run's row collection deleted while the run went on — the late answers brought the
/// run's rows back (an orphan run under passage numbers SQLite gives again). Only a listed row takes its answer.
#[test]
fn a_late_answer_writes_only_a_row_still_listed() {
    let db = Database::open_in_memory().unwrap();
    upsert(&db, ChatStatus::Queued);
    let done = GridChatUpsert {
        run_id: "r".into(), row_uid: "u".into(), row_ref_type: RowRefType::Chunk, row_ref_id: 1, prompt: "p".into(),
        columns_context: None, retrieved_refs: None, response: Some("answer".into()), status: ChatStatus::Done, error: None,
        prompt_snapshot: None, row_source_text: None,
    };
    assert!(db.store_grid_row_result(&done).unwrap());
    assert_eq!(db.list_grid_chat_results("r").unwrap()[0].response.as_deref(), Some("answer"));
    db.delete_grid_chat_run("r").unwrap(); // as deleting its collection takes the row out
    assert!(!db.store_grid_row_result(&done).unwrap());
    assert!(db.list_grid_chat_results("r").unwrap().is_empty(), "the gone row stays gone");
}

/// State tests (2026-12-01): a file deleted during a table run left its rows in the stored run under passage numbers
/// SQLite gives again; loaded later, such a row showed another passage. Its rows go with it, as with a collection.
#[test]
fn deleting_a_document_takes_its_table_rows_out() {
    let db = Database::open_in_memory().unwrap();
    let ctx_id = db.create_context(&NewContext { name: "c".into(), chunking_strategy: "structural".into(), ..Default::default() }).unwrap().id;
    let doc_id = db
        .create_document(&NewDocument {
            context_id: ctx_id, name: "a.md".into(), zip_entry: None, byte_size: None, page_count: None, content_hash: None,
            extracted_text: Some("abc".into()),
        })
        .unwrap()
        .id;
    let chunk = db
        .create_chunk(&NewChunk {
            context_id: ctx_id, document_id: doc_id, chunk_index: 0, char_start: 0, char_end: 3, text: "abc".into(),
            signature: None, is_omitted: false, metadata: "{}".into(),
        })
        .unwrap();
    let row = |uid: &str, ref_id: i64| GridChatUpsert {
        run_id: "run-doc".into(), row_uid: uid.into(), prompt_snapshot: None, row_ref_type: RowRefType::Chunk, row_ref_id: ref_id,
        prompt: "p".into(), columns_context: None, retrieved_refs: None, response: None, status: ChatStatus::Queued, error: None,
        row_source_text: None,
    };
    db.upsert_grid_chat_result(&row("mine", chunk.id)).unwrap();
    db.upsert_grid_chat_result(&row("other", chunk.id + 1000)).unwrap();
    assert!(db.delete_document(doc_id).unwrap());
    let left: Vec<String> = db.list_grid_chat_results("run-doc").unwrap().into_iter().map(|r| r.row_uid).collect();
    assert_eq!(left, vec!["other".to_string()]);
}

/// Rows numbered downwards (a file's rows -1, -2, …; a paired device's passages under virtual ids) come back in their
/// table's order, as rows of passages do: after a restart or under “Earlier runs” they stood reversed.
mod order {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]
        #[test]
        fn rows_come_back_in_the_tables_order(ids in proptest::collection::btree_set(1i64..(1 << 40), 1..12), down in any::<bool>()) {
            let db = Database::open_in_memory().unwrap();
            let ids: Vec<i64> = ids.into_iter().map(|i| if down { -i } else { i }).collect();
            for &id in ids.iter().rev() {
                db.upsert_grid_chat_result(&GridChatUpsert {
                    run_id: "r".into(), row_uid: id.to_string(), row_ref_type: RowRefType::Chunk, row_ref_id: id, prompt: "p".into(),
                    columns_context: None, retrieved_refs: None, response: None, status: ChatStatus::Queued, error: None,
                    prompt_snapshot: None, row_source_text: None,
                }).unwrap();
            }
            let got: Vec<i64> = db.list_grid_chat_results("r").unwrap().into_iter().map(|r| r.row_ref_id).collect();
            prop_assert_eq!(got, ids);
        }
    }
}
