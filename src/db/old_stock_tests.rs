//! Databases of earlier releases, filled in every table, taken through all later migrations and the open: every
//! row and every value that was there arrives, except what a migration removes on purpose ([`EXPECTED`]).
//! The schema versions are those the releases shipped with (0.2.2 = 58 … 0.2.13 = 87); the rows are generic
//! (two per table, numbers as ids so foreign keys hold), not what the app of that time wrote — migrations that
//! depend on particular content have their own tests (`*_migration_tests.rs`, `places_tests.rs`, `context_ids_tests.rs`).

use std::collections::BTreeMap;

use rusqlite::types::Value;
use rusqlite::Connection;

use super::vision_tests::migrate_to;
use super::Database;

/// Schema versions of the shipped releases (0.2.2, 0.2.4, 0.2.5, 0.2.6/7, 0.2.9/10, 0.2.12, 0.2.13, …, 0.2.18 = 90) and the
/// one before the newest.
const RELEASES: [usize; 10] = [58, 68, 72, 77, 79, 84, 87, 89, 90, 93];

/// `(table, column or "*" for the whole table, why)`: what later migrations change on purpose.
const EXPECTED: &[(&str, &str, &str)] = &[
    ("grid_sheets", "*", "schema_v70: tables no code read or wrote any more"),
    ("grid_rows", "*", "schema_v70: as grid_sheets"),
    ("ontology_communities", "vector_blob", "schema_v67: vectors of unknown origin are computed again"),
    ("ontology_parked_documents", "*", "the open drops parked evidence past its keeping time (the seeded time is 1970)"),
    ("ontology_parked_chunks", "*", "as ontology_parked_documents"),
    ("ontology_parked_evidence", "*", "as ontology_parked_documents"),
    ("evidence", "document_id", "schema_v94: a row's documents moved to `evidence_documents` (`evidence_documents_tests.rs`)"),
    ("evidence_cases", "transaction_id", "schema_v96: moved into `purchases` (`evidence_tests.rs`)"),
    ("evidence_cases", "receipt", "schema_v96: moved into `purchases` (`evidence_tests.rs`)"),
    ("evidence_cases", "paid_at", "schema_v96: moved into `purchases` (`evidence_tests.rs`)"),
    ("evidence_cases", "paid_items", "schema_v96: moved into `purchases` (`evidence_tests.rs`)"),
];

type Rows = BTreeMap<i64, BTreeMap<String, Value>>;

fn tables(conn: &Connection) -> Vec<(String, String)> {
    conn.prepare(
        "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
           AND sql NOT LIKE 'CREATE VIRTUAL%' AND name NOT LIKE '%_fts_%' ORDER BY name",
    )
    .unwrap()
    .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
    .unwrap()
    .map(Result::unwrap)
    .collect()
}

/// Two rows in every table (one where only one fits): integers are the row number (so every reference finds its row), texts the first
/// value their CHECK allows, else `<column><n>`.
fn seed(conn: &Connection) -> Vec<String> {
    conn.execute_batch("PRAGMA foreign_keys = OFF;").unwrap();
    let mut unseeded = Vec::new();
    for (table, sql) in tables(conn) {
        let cols: Vec<(String, String)> = conn
            .prepare(&format!("SELECT name, type FROM pragma_table_info('{table}')"))
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get::<_, String>(1)?.to_uppercase())))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        // a table of one row (`CHECK (id = 1)`, e.g. `evidence_lease`) gets one
        let rows = if sql.contains("CHECK (id = 1)") { 1 } else { 2 };
        for n in 1..=rows {
            let values: Vec<Value> = cols
                .iter()
                .map(|(name, ty)| {
                    let allowed = regex::Regex::new(&format!(r"(?s)\b{name}\s+IN\s*\(\s*('[^']*'|\d+)")).unwrap();
                    if let Some(c) = allowed.captures(&sql) {
                        let first = c[1].to_string();
                        return match first.parse::<i64>() {
                            Ok(_) => Value::Integer(n % 2),
                            Err(_) => Value::Text(first.trim_matches('\'').to_string()),
                        };
                    }
                    if ty.contains("INT") || ty.contains("BOOL") {
                        Value::Integer(n)
                    } else if ty.contains("REAL") || ty.contains("FLOAT") {
                        Value::Real(n as f64)
                    } else if ty.contains("BLOB") {
                        Value::Blob(vec![n as u8; 8])
                    } else {
                        Value::Text(format!("{name}{n}"))
                    }
                })
                .collect();
            let names = cols.iter().map(|(c, _)| format!("\"{c}\"")).collect::<Vec<_>>().join(", ");
            let marks = (1..=cols.len()).map(|i| format!("?{i}")).collect::<Vec<_>>().join(", ");
            let done = conn.execute(
                &format!("INSERT OR IGNORE INTO \"{table}\" ({names}) VALUES ({marks})"),
                rusqlite::params_from_iter(values.iter()),
            );
            if !matches!(done, Ok(1)) {
                unseeded.push(format!("{table} row {n}: {done:?}"));
            }
        }
    }
    let broken: i64 = conn.query_row("SELECT COUNT(*) FROM pragma_foreign_key_check", [], |r| r.get(0)).unwrap();
    assert_eq!(broken, 0, "the seeded rows reference each other");
    conn.execute_batch("PRAGMA foreign_keys = ON;").unwrap();
    unseeded
}

fn read(conn: &Connection) -> BTreeMap<String, Rows> {
    let mut all = BTreeMap::new();
    for (table, sql) in tables(conn) {
        let key = if sql.contains("WITHOUT ROWID") { "0" } else { "rowid" };
        let mut stmt = conn.prepare(&format!("SELECT {key}, * FROM \"{table}\"")).unwrap();
        let names: Vec<String> = stmt.column_names().iter().map(|s| s.to_string()).collect();
        let mut rows = Rows::new();
        let mut q = stmt.query([]).unwrap();
        let mut i = 0;
        while let Some(r) = q.next().unwrap() {
            i += 1;
            let id = if key == "0" { i } else { r.get(0).unwrap() };
            rows.insert(id, (1..names.len()).map(|c| (names[c].clone(), r.get::<_, Value>(c).unwrap())).collect());
        }
        all.insert(table, rows);
    }
    all
}

fn expected(table: &str, column: &str) -> bool {
    EXPECTED.iter().any(|(t, c, _)| *t == table && (*c == column || *c == "*"))
}

/// What of `before` is not in `after` (rows, values), `EXPECTED` left out.
fn missing(version: usize, before: &BTreeMap<String, Rows>, after: &BTreeMap<String, Rows>) -> Vec<String> {
    let mut lost = Vec::new();
    for (table, rows) in before {
        let Some(now) = after.get(table) else {
            if !expected(table, "*") {
                lost.push(format!("v{version}: table {table} gone ({} rows)", rows.len()));
            }
            continue;
        };
        for (id, row) in rows {
            let Some(kept) = now.get(id) else {
                if !expected(table, "*") {
                    lost.push(format!("v{version}: {table} row {id} gone"));
                }
                continue;
            };
            for (column, value) in row {
                if kept.get(column) != Some(value) && !expected(table, column) {
                    lost.push(format!("v{version}: {table}.{column} row {id}: {value:?} -> {:?}", kept.get(column)));
                }
            }
        }
    }
    lost
}

#[test]
fn every_row_of_an_earlier_release_arrives() {
    let mut lost = Vec::new();
    for version in RELEASES {
        let conn = migrate_to(version);
        let unseeded = seed(&conn);
        assert!(unseeded.is_empty(), "v{version}: not seeded: {unseeded:#?}");
        let before = read(&conn);
        let db = Database::init(conn).unwrap_or_else(|e| panic!("v{version} does not open: {e}"));
        assert_eq!(db.schema_version().unwrap(), super::MIGRATIONS.len() as i64);
        lost.extend(missing(version, &before, &read(&db.conn)));
    }
    assert!(lost.is_empty(), "{lost:#?}");
}

/// The update stops at any point because the disk is full (the page limit stands for it): the file stays a sound
/// database at a whole schema version with every row, and the next open — with room again — finishes the update.
#[test]
fn an_update_stopped_by_a_full_disk_loses_nothing_and_continues() {
    let path = std::env::temp_dir().join(format!("matrix-old-stock-{}.sqlite", std::process::id()));
    let clean = |p: &std::path::Path| {
        for ext in ["", "-wal", "-shm"] {
            let _ = std::fs::remove_file(format!("{}{ext}", p.display()));
        }
    };
    let mut stopped_at = std::collections::BTreeSet::new();
    for room in [0i64, 1, 2, 3, 5, 8, 12, 17, 23, 30, 40, 55, 75, 100] {
        clean(&path);
        let mut conn = Connection::open(&path).unwrap();
        conn.execute_batch("PRAGMA foreign_keys = ON; PRAGMA journal_mode = WAL;").unwrap();
        Database::migrate_until(&mut conn, 58).unwrap();
        assert!(seed(&conn).is_empty());
        let before = read(&conn);
        let pages: i64 = conn.query_row("PRAGMA page_count", [], |r| r.get(0)).unwrap();
        let _: i64 = conn.query_row(&format!("PRAGMA max_page_count = {}", pages + room), [], |r| r.get(0)).unwrap();
        let first = Database::init(conn).map(|db| db.schema_version().unwrap());

        let conn = Connection::open(&path).unwrap();
        let sound: String = conn.query_row("PRAGMA integrity_check", [], |r| r.get(0)).unwrap();
        assert_eq!(sound, "ok", "room {room}");
        let broken: i64 = conn.query_row("SELECT COUNT(*) FROM pragma_foreign_key_check", [], |r| r.get(0)).unwrap();
        assert_eq!(broken, 0, "room {room}: references hold after the stop");
        let version: i64 = conn.pragma_query_value(None, "user_version", |r| r.get(0)).unwrap();
        if first.is_err() {
            stopped_at.insert(version);
        }
        let db = Database::init(conn).unwrap_or_else(|e| panic!("room {room}: stopped at v{version}, does not continue: {e}"));
        assert_eq!(db.schema_version().unwrap(), super::MIGRATIONS.len() as i64);
        let lost = missing(58, &before, &read(&db.conn));
        assert!(lost.is_empty(), "room {room}, stopped at v{version}: {lost:#?}");
    }
    clean(&path);
    assert!(stopped_at.len() >= 3, "the update was stopped at several versions: {stopped_at:?}");
}

/// Two programs open the same old database at once (two windows of an agent each start the stdio program on one
/// data folder): the second read the old version, waited for the first to finish its step, and then ran the same
/// step again on the already updated tables. Each step now looks at the version again once it holds the write lock.
#[test]
fn a_second_program_opening_during_the_update_does_not_repeat_a_step() {
    let path = std::env::temp_dir().join(format!("matrix-two-openers-{}.sqlite", std::process::id()));
    let clean = |p: &std::path::Path| {
        for ext in ["", "-wal", "-shm"] {
            let _ = std::fs::remove_file(format!("{}{ext}", p.display()));
        }
    };
    clean(&path);
    let mut first = Connection::open(&path).unwrap();
    first.execute_batch("PRAGMA foreign_keys = ON; PRAGMA journal_mode = WAL;").unwrap();
    Database::migrate_until(&mut first, 88).unwrap();
    assert!(seed(&first).is_empty());
    let before = read(&first);
    // The first program is in the middle of step 89 …
    first.execute_batch(&format!("BEGIN IMMEDIATE; {}", super::MIGRATIONS[88])).unwrap();
    // … when the second one opens the file: it sees version 88 and waits for the write lock.
    let second = {
        let path = path.clone();
        std::thread::spawn(move || Database::open(&path).map(|db| (db.schema_version().unwrap(), read(&db.conn))))
    };
    std::thread::sleep(std::time::Duration::from_millis(400));
    first.execute_batch("PRAGMA user_version = 89; COMMIT;").unwrap();
    drop(first);
    let (version, after) = second.join().unwrap().unwrap_or_else(|e| panic!("the second program does not open: {e}"));
    assert_eq!(version, super::MIGRATIONS.len() as i64);
    let lost = missing(88, &before, &after);
    assert!(lost.is_empty(), "{lost:#?}");
    clean(&path);
}

/// A database written by a newer Matrix (an older plugin or app started on the same data folder): the open
/// used to succeed and the older program then read and wrote tables it does not know. It is refused with a
/// message that says what to do, and nothing in the file is written.
#[test]
fn a_database_of_a_newer_version_is_refused_and_left_untouched() {
    let path = std::env::temp_dir().join(format!("matrix-newer-{}.sqlite", std::process::id()));
    let clean = |p: &std::path::Path| {
        for ext in ["", "-wal", "-shm"] {
            let _ = std::fs::remove_file(format!("{}{ext}", p.display()));
        }
    };
    clean(&path);
    let newer = super::MIGRATIONS.len() as i64 + 1;
    {
        let db = Database::open(&path).unwrap();
        // What the newer version did: a table rebuilt in a way this program does not know.
        db.conn.execute_batch(&format!("ALTER TABLE documents RENAME COLUMN name TO title; PRAGMA user_version = {newer};")).unwrap();
        db.conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);").unwrap();
    }
    let bytes = std::fs::read(&path).unwrap();
    let Err(e) = Database::open(&path) else { panic!("a newer database must not open") };
    let text = e.to_string();
    assert!(text.contains("newer version of Matrix") && text.contains("update"), "{text}");
    assert!(matches!(e, super::CoreError::NewerDatabase { found, supported } if found == newer && supported == newer - 1));
    assert_eq!(std::fs::read(&path).unwrap(), bytes, "the file is as it was");
    clean(&path);
}
