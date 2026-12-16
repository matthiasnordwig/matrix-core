//! A savepoint or transaction whose commit fails never stays open. Here a deferred foreign key makes the commit fail;
//! in the app a full disk did (state tests X03/X07, part "knapp"): the outermost `RELEASE` failed, the savepoint stayed
//! open as a transaction, every later `BEGIN` failed with "cannot start a transaction within a transaction" (rename:
//! "Something went wrong.") and every later write waited uncommitted in it.
use super::{CoreError, Database};

fn db_with_deferred_key() -> Database {
    let db = Database::open_in_memory().unwrap();
    db.conn
        .execute_batch(
            "PRAGMA foreign_keys = ON;
             CREATE TABLE parent(id INTEGER PRIMARY KEY);
             CREATE TABLE child(p INTEGER REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED);",
        )
        .unwrap();
    db
}

fn children(db: &Database) -> i64 {
    db.conn.query_row("SELECT COUNT(*) FROM child", [], |r| r.get(0)).unwrap()
}

#[test]
fn a_savepoint_whose_release_fails_is_rolled_back_and_closed() {
    let db = db_with_deferred_key();
    let res: Result<(), CoreError> = db.in_savepoint("t", || {
        db.conn.execute("INSERT INTO child(p) VALUES (7)", [])?;
        Ok(())
    });
    assert!(res.is_err(), "the commit of the savepoint must fail");
    assert!(db.conn.is_autocommit(), "no transaction may stay open");
    assert_eq!(children(&db), 0);
    db.begin_transaction().unwrap();
    db.commit_transaction().unwrap();
}

#[test]
fn a_nested_savepoint_whose_release_fails_leaves_the_outer_transaction_to_its_owner() {
    let db = db_with_deferred_key();
    db.begin_transaction().unwrap();
    db.conn.execute("INSERT INTO parent(id) VALUES (1)", []).unwrap();
    let res: Result<(), CoreError> = db.in_savepoint("t", || Ok(()));
    assert!(res.is_ok());
    assert!(!db.conn.is_autocommit(), "the caller's transaction stays open");
    db.commit_transaction().unwrap();
    assert_eq!(db.conn.query_row("SELECT COUNT(*) FROM parent", [], |r| r.get::<_, i64>(0)).unwrap(), 1);
}

#[test]
fn a_transaction_whose_commit_fails_is_rolled_back() {
    let db = db_with_deferred_key();
    db.begin_transaction().unwrap();
    db.conn.execute("INSERT INTO child(p) VALUES (7)", []).unwrap();
    assert!(db.commit_transaction().is_err());
    assert!(db.conn.is_autocommit(), "no transaction may stay open");
    assert_eq!(children(&db), 0);
    db.begin_transaction().unwrap();
    db.commit_transaction().unwrap();
}
