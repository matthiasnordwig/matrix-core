//! Which tables the statements of the database read and write — for the measuring build of the app's state tests
//! (`matrix-web-server` feature `zustand-messen`, `scripts/app_state_messung.py`, `handbuch/app-modell.md` §5
//! „Abhängigkeiten“). The test groups its actions by what they share: one that writes a table the other reads or
//! writes depends on it. Read from SQLite's authorizer, which names every table a statement touches when it is
//! prepared; the statement cache is switched off while watching, so every run of a cached statement is prepared
//! (and seen) again. Never called in a shipped build.

use rusqlite::hooks::{AuthAction, AuthContext, Authorization};

use super::Database;

/// A table a statement touches: read, or written (insert, update, delete).
pub fn table_access(action: &AuthAction<'_>) -> Option<(String, bool)> {
    match action {
        AuthAction::Read { table_name, .. } => Some((table_name.to_string(), false)),
        AuthAction::Insert { table_name } | AuthAction::Delete { table_name } => Some((table_name.to_string(), true)),
        AuthAction::Update { table_name, .. } => Some((table_name.to_string(), true)),
        _ => None,
    }
}

impl Database {
    /// From now on `seen(table, writes)` for every table each statement reads or writes; allows everything.
    pub fn watch_tables(&self, mut seen: impl FnMut(&str, bool) + Send + 'static) {
        self.conn.set_prepared_statement_cache_capacity(0);
        self.conn.authorizer(Some(move |ctx: AuthContext<'_>| {
            if let Some((table, writes)) = table_access(&ctx.action) {
                seen(&table, writes);
            }
            Authorization::Allow
        }));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    #[test]
    fn reads_and_writes_are_seen_also_for_a_cached_statement() {
        let db = Database::open_in_memory().unwrap();
        let log: Arc<Mutex<Vec<(String, bool)>>> = Arc::default();
        let l = log.clone();
        db.watch_tables(move |t, w| l.lock().unwrap().push((t.to_string(), w)));
        db.conn.execute_batch("CREATE TABLE zz (a INTEGER)").unwrap();
        for _ in 0..2 {
            db.conn.prepare_cached("INSERT INTO zz (a) VALUES (1)").unwrap().execute([]).unwrap();
        }
        let n: i64 = db.conn.query_row("SELECT count(*) FROM zz", [], |r| r.get(0)).unwrap();
        assert_eq!(n, 2);
        let log = log.lock().unwrap();
        assert_eq!(log.iter().filter(|(t, w)| t == "zz" && *w).count(), 2, "{log:?}");
        assert!(log.iter().any(|(t, w)| t == "zz" && !*w), "{log:?}");
    }
}
