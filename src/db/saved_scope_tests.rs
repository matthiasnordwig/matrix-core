//! schema_v89: what a chat or a table run searched, kept with it (`saved_scope.rs`) — round trip, a chat or
//! run that kept nothing (also one migrated from v88) reads `None`, a run without meta row keeps nothing.

use super::models::*;
use super::vision_tests::migrate_to;
use super::Database;

fn entries() -> Vec<SavedScopeEntry> {
    vec![
        SavedScopeEntry { device_id: None, id: 3, created_at: Some(1_700_000_000), name: "Lease".into(), device_name: None },
        SavedScopeEntry { device_id: Some("ab12".into()), id: 7, created_at: None, name: "Notes".into(), device_name: Some("Mac A".into()) },
    ]
}

#[test]
fn a_chat_keeps_its_scope_and_a_new_one_keeps_none() {
    let db = Database::open_in_memory().unwrap();
    let s = db.create_chat_session("q").unwrap();
    assert_eq!(db.chat_scope(s.id).unwrap(), None, "nothing kept yet: the current choice stays");
    db.set_chat_scope(s.id, &entries()).unwrap();
    assert_eq!(db.chat_scope(s.id).unwrap(), Some(entries()));
    db.set_chat_scope(s.id, &[]).unwrap();
    assert_eq!(db.chat_scope(s.id).unwrap(), Some(vec![]), "an empty choice (the help) is kept as such");
    assert_eq!(db.chat_scope(s.id + 1).unwrap(), None);
}

#[test]
fn a_run_keeps_its_sources_only_with_its_meta_row() {
    let db = Database::open_in_memory().unwrap();
    db.set_grid_run_scope("r", &entries()).unwrap();
    assert_eq!(db.grid_run_scope("r").unwrap(), None, "no meta row: nothing kept");
    db.upsert_grid_run_meta("r", "sys", None).unwrap();
    assert_eq!(db.grid_run_scope("r").unwrap(), None);
    db.set_grid_run_scope("r", &entries()).unwrap();
    db.upsert_grid_run_meta("r", "sys 2", None).unwrap();
    assert_eq!(db.grid_run_scope("r").unwrap(), Some(entries()), "a re-run's meta keeps the sources until they are set again");
}

#[test]
fn v89_leaves_existing_chats_and_runs_without_a_kept_scope() {
    let conn = migrate_to(88);
    conn.execute_batch(
        "INSERT INTO chat_sessions (id, title) VALUES (4, 'old chat');
         INSERT INTO grid_run_meta (run_id, system_prompt) VALUES ('old', 'sys');",
    )
    .unwrap();
    let db = Database::init(conn).unwrap();
    assert_eq!(db.schema_version().unwrap(), super::MIGRATIONS.len() as i64);
    assert_eq!(db.chat_scope(4).unwrap(), None);
    assert_eq!(db.grid_run_scope("old").unwrap(), None);
    db.set_chat_scope(4, &entries()).unwrap();
    assert_eq!(db.chat_scope(4).unwrap(), Some(entries()));
}
