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
fn an_inner_failure_rolls_back_only_its_savepoint_and_the_outer_transaction_keeps_its_writes() {
    let db = db_with_deferred_key();
    let parents = |db: &Database| -> Vec<i64> {
        let mut st = db.conn.prepare("SELECT id FROM parent ORDER BY id").unwrap();
        st.query_map([], |r| r.get(0)).unwrap().map(|r| r.unwrap()).collect()
    };
    db.begin_transaction().unwrap();
    db.conn.execute("INSERT INTO parent(id) VALUES (1)", []).unwrap();
    let kept: Result<(), CoreError> = db.in_savepoint("inner_ok", || {
        db.conn.execute("INSERT INTO parent(id) VALUES (2)", [])?;
        Ok(())
    });
    assert!(kept.is_ok());
    let failed: Result<(), CoreError> = db.in_savepoint("inner_fails", || {
        db.conn.execute("INSERT INTO parent(id) VALUES (3)", [])?;
        Err(CoreError::NotFound("inner step".into()))
    });
    assert!(failed.is_err());
    assert!(!db.conn.is_autocommit(), "the caller's transaction stays open");
    assert_eq!(parents(&db), vec![1, 2], "only the failed savepoint's write is gone");
    db.commit_transaction().unwrap();
    assert_eq!(parents(&db), vec![1, 2]);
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
