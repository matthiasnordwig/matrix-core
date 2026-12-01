//! schema_v90: a collection's number is never given again — after deleting the newest collection, the next one
//! gets a new number; also on a database migrated from v89 with collections, documents, passages and kept chat and
//! run choices (rows, children, indexes and triggers stay; kept choices of replaced or deleted collections become 0).

use super::models::*;
use super::vision_tests::migrate_to;
use super::Database;

fn new(db: &Database, name: &str) -> i64 {
    db.create_context(&NewContext { name: name.into(), ..Default::default() }).unwrap().id
}

#[test]
fn a_deleted_collections_number_is_not_given_again() {
    let db = Database::open_in_memory().unwrap();
    let a = new(&db, "A");
    let b = new(&db, "B");
    assert!(db.delete_context(b).unwrap());
    let c = new(&db, "C");
    assert!(c > b, "the newest collection deleted: the next one gets a new number ({c} after {b})");
    db.delete_context(a).unwrap();
    db.delete_context(c).unwrap();
    assert!(new(&db, "D") > c, "also when no collection is left");
}

#[test]
fn v90_keeps_an_existing_database_and_stops_reuse() {
    let conn = migrate_to(89);
    conn.execute_batch(
        r#"INSERT INTO contexts (id, name, created_at) VALUES (1, 'Lease', 100), (2, 'Notes', 200), (3, 'Old', 300);
         INSERT INTO documents (id, context_id, name) VALUES (10, 1, 'a.pdf'), (11, 2, 'b.pdf');
         INSERT INTO chunks (id, context_id, document_id, chunk_index, char_start, char_end, text) VALUES (20, 1, 10, 0, 0, 4, 'text');
         DELETE FROM contexts WHERE id = 3;
         INSERT INTO chat_sessions (id, title, scope_json) VALUES (4, 'chat',
           '[{"device_id":null,"id":1,"created_at":100,"name":"Lease"},{"device_id":null,"id":2,"created_at":150,"name":"Earlier notes"},{"device_id":null,"id":3,"created_at":300,"name":"Old"},{"device_id":"ab12","id":3,"created_at":7,"name":"Remote"}]');
         INSERT INTO grid_run_meta (run_id, system_prompt, scope_json) VALUES ('r', 'sys', '[{"id":2,"created_at":200,"name":"Notes"}]');"#,
    )
    .unwrap();
    let own = "SELECT name FROM sqlite_master WHERE tbl_name = 'contexts' AND type IN ('index', 'trigger') ORDER BY name";
    let before: Vec<String> = conn.prepare(own).unwrap().query_map([], |r| r.get(0)).unwrap().map(Result::unwrap).collect();
    let db = Database::init(conn).unwrap();
    assert_eq!(db.schema_version().unwrap(), super::MIGRATIONS.len() as i64);

    let after: Vec<String> = db.conn.prepare(own).unwrap().query_map([], |r| r.get(0)).unwrap().map(Result::unwrap).collect();
    assert_eq!(after, before, "the table's own indexes and triggers are back");
    let lease = db.context(1).unwrap().unwrap();
    assert_eq!((lease.name.as_str(), lease.created_at), ("Lease", 100));
    let kids: i64 = db.conn.query_row("SELECT (SELECT COUNT(*) FROM documents) + (SELECT COUNT(*) FROM chunks)", [], |r| r.get(0)).unwrap();
    assert_eq!(kids, 3, "the rebuild cascades into no child");
    // Triggers of other tables still update the rebuilt table.
    let v = |db: &Database| db.conn.query_row("SELECT search_version FROM contexts WHERE id = 1", [], |r| r.get::<_, i64>(0)).unwrap();
    let was = v(&db);
    db.conn.execute("UPDATE chunks SET text = 'new' WHERE id = 20", []).unwrap();
    assert!(v(&db) > was);

    // Number 3 was deleted before v90 (lost to SQLite); from v90 on no number comes back.
    let d = new(&db, "D");
    db.delete_context(d).unwrap();
    assert!(new(&db, "E") > d);

    let chat = db.chat_scope(4).unwrap().unwrap();
    let ids: Vec<i64> = chat.iter().map(|e| e.id).collect();
    assert_eq!(ids, vec![1, 0, 0, 3], "kept: same collection; 0: replaced under its number or deleted; a paired device's stays");
    assert_eq!(chat[1].name, "Earlier notes");
    assert_eq!(db.grid_run_scope("r").unwrap().unwrap()[0].id, 2);
}
