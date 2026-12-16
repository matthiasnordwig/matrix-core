//! Nestable atomic sections: `SAVEPOINT` starts a transaction when none is open
//! and nests inside one otherwise (unlike `BEGIN`, which fails inside an open
//! transaction). Writers that may run inside a larger replacement — e.g.
//! `insert_chunks_in_order` while a document's chunks are being replaced
//! (`ontology/evidence_carry_db.rs`) — use [`Database::in_savepoint`].
//! A failing commit never leaves a transaction open: the outermost `RELEASE`
//! commits, and when that fails (disk full) SQLite keeps the transaction, so
//! every later `BEGIN` failed and every later write waited uncommitted in it
//! (app state tests X03/X07; `savepoint_tests.rs`). Same for `commit_transaction`.
use super::{CoreError, Database};

impl Database {
    /// Run `f` atomically under the savepoint `name` (an SQL identifier): its
    /// changes are released on `Ok` and rolled back on `Err`. The error type
    /// is the caller's, so app code can run its own steps inside.
    pub fn in_savepoint<T, E: From<CoreError>>(
        &self,
        name: &str,
        f: impl FnOnce() -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        let outermost = self.conn.is_autocommit();
        self.conn.execute_batch(&format!("SAVEPOINT {name}")).map_err(|e| E::from(e.into()))?;
        match f() {
            Ok(v) => match self.conn.execute_batch(&format!("RELEASE {name}")) {
                Ok(()) => Ok(v),
                Err(e) => {
                    self.undo_savepoint(name, outermost);
                    Err(E::from(e.into()))
                }
            },
            Err(e) => {
                self.undo_savepoint(name, outermost);
                Err(e)
            }
        }
    }

    /// Back to before `SAVEPOINT name`; was it the outermost, no transaction stays open.
    fn undo_savepoint(&self, name: &str, outermost: bool) {
        let _ = self.conn.execute_batch(&format!("ROLLBACK TO {name}; RELEASE {name}"));
        if outermost && !self.conn.is_autocommit() {
            let _ = self.conn.execute_batch("ROLLBACK");
        }
    }
}
