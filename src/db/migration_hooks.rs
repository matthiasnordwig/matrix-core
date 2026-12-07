//! The Rust hooks of `Database::migrate` (`mod.rs`) for the migrations plain SQL
//! cannot do: v9 (structural profiles -> `structural_patterns` rows), v50
//! (promote the legacy `reranker_model_dir` setting), v51/v52 (table rebuilds
//! that widen a `kind` CHECK with foreign-key enforcement off; their `.sql`
//! files are no-ops), v90 (`contexts` rebuilt with AUTOINCREMENT, same way) and v91 (each place linked to its
//! root by a prefix match on canonical paths, which SQL cannot do component-wise).
//! Each runs once, in migration order.

use rusqlite::{params, Connection, OptionalExtension};

use super::{CoreError, Result};

pub(super) fn migrate_v8_to_v9_profiles(tx: &rusqlite::Transaction) -> rusqlite::Result<()> {
    let mut stmt = tx.prepare("SELECT id, heading_triggers, definition_triggers, ignore_patterns, target_chunk_size FROM structural_profiles")?;
    
    struct OldProf {
        id: i64,
        headings: String,
        defs: String,
        ignores: String,
        target: i64,
    }
    
    let old_profiles: Vec<OldProf> = stmt.query_map([], |row| {
        Ok(OldProf {
            id: row.get(0)?,
            headings: row.get(1)?,
            defs: row.get(2)?,
            ignores: row.get(3)?,
            target: row.get(4)?,
        })
    })?.collect::<rusqlite::Result<Vec<_>>>()?;
    
    for p in old_profiles {
        tx.execute("UPDATE structural_profiles SET max_chunk_chars = ?1, min_chunk_chars = 200 WHERE id = ?2", rusqlite::params![p.target, p.id])?;
        
        let mut insert = tx.prepare("INSERT INTO structural_patterns (profile_id, group_name, role, regex, flags, priority, sort_order) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)")?;
        
        if !p.headings.trim().is_empty() {
            let list: Vec<&str> = p.headings.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
            if !list.is_empty() {
                let regex = format!("^((?:{})\\s*[\\d.a-zA-Z]+)\\s*(.*)", list.join("|"));
                insert.execute(rusqlite::params![p.id, "Überschriften", "heading_l1", regex, "i", 100, 0])?;
            }
        }
        
        if !p.defs.trim().is_empty() {
            let list: Vec<&str> = p.defs.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
            if !list.is_empty() {
                let regex = format!("\\b(?:{})", list.join("|"));
                insert.execute(rusqlite::params![p.id, "Definitionen", "definition", regex, "i", 50, 1])?;
            }
        }
        
        if !p.ignores.trim().is_empty() {
            let list: Vec<&str> = p.ignores.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
            if !list.is_empty() {
                let regex = format!("(?:{})", list.join("|"));
                insert.execute(rusqlite::params![p.id, "Ignorieren", "ignore", regex, "i", 200, 2])?;
            }
        }
    }
    
    Ok(())
}

/// MODEL_INFRA_PLAN.md AP2: promote a pre-existing `reranker_model_dir` setting
/// into a first-class, active `local_onnx` reranker row so rerank behavior does
/// not silently change across the migration. Idempotent (safe on re-run and on
/// DBs that never had the setting): does nothing if the setting is
/// absent/empty, if a `reranker_models` row already exists, or if
/// `active_reranker_id` is already set. Removes the now-obsolete
/// `reranker_model_dir` key afterwards.
pub(super) fn migrate_v49_to_v50_reranker(tx: &rusqlite::Transaction) -> rusqlite::Result<()> {
    // Settings are stored JSON-encoded (see settings.rs); a String value is a
    // quoted JSON string, so decode it.
    let raw: Option<String> = tx
        .query_row(
            "SELECT value FROM app_settings WHERE key = 'reranker_model_dir'",
            [],
            |row| row.get(0),
        )
        .optional()?;
    let dir = raw
        .and_then(|json| serde_json::from_str::<String>(&json).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    // Don't clobber an already-migrated registry (idempotency + defensive
    // against a partially-applied run).
    let existing_rows: i64 =
        tx.query_row("SELECT COUNT(*) FROM reranker_models", [], |r| r.get(0))?;
    let active_set: bool = tx
        .query_row(
            "SELECT 1 FROM app_settings WHERE key = 'active_reranker_id'",
            [],
            |_| Ok(()),
        )
        .optional()?
        .is_some();

    if let Some(dir) = dir
        && existing_rows == 0 && !active_set {
            tx.execute(
                "INSERT INTO reranker_models (name, kind, model_dir, execution_provider)
                 VALUES ('Local reranker (migrated)', 'local_onnx', ?1, NULL)",
                rusqlite::params![dir],
            )?;
            let id = tx.last_insert_rowid();
            // Store JSON-encoded to match settings.rs's set_setting encoding.
            tx.execute(
                "INSERT INTO app_settings (key, value) VALUES ('active_reranker_id', ?1)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                rusqlite::params![id.to_string()],
            )?;
        }

    // Old key is obsolete regardless of whether a row was created (idempotent).
    tx.execute("DELETE FROM app_settings WHERE key = 'reranker_model_dir'", [])?;
    Ok(())
}

/// MODEL_INFRA_PLAN.md AP4b: widen `embedding_models.kind`'s CHECK to accept
/// `local_gguf` (the GGUF/llama.cpp on-device embedder). SQLite cannot ALTER a
/// CHECK constraint, so this is a full table rebuild (create new → copy → drop
/// old → rename), preserving every column (v1 base + v6 rate-limit columns) and
/// every row `id` verbatim so the FK links from `contexts.embedding_model_id`
/// (SET NULL), `embeddings.embedding_model_id` (CASCADE) and
/// `ontology_type_vector_cache.embedding_model_id` (CASCADE) stay valid.
///
/// FK enforcement MUST be off during the rebuild: with it on, `DROP TABLE`
/// fires the children's ON DELETE actions and destroys their rows (verified).
/// `PRAGMA foreign_keys` is a no-op inside a transaction, so we toggle it
/// outside and wrap only the DDL/DML in the transaction, running
/// `foreign_key_check` before commit as a guard. No indexes/triggers exist on
/// this table (verified across all schema_v*.sql), so none need recreating.
/// Idempotent: bails out early if the widened CHECK is already in place.
pub(super) fn migrate_v50_to_v51_embedding_kind(conn: &mut Connection) -> Result<()> {
    // Idempotency guard: if a prior (partial) run already rebuilt the table,
    // the `local_gguf` token is present in the stored table SQL — skip.
    let already: bool = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='embedding_models'",
            [],
            |row| row.get::<_, String>(0),
        )
        .map(|sql| sql.contains("local_gguf"))
        .unwrap_or(false);

    // Toggle FK off OUTSIDE a transaction (it is a no-op inside one). Restore to
    // ON afterwards to match the connection's normal invariant (set in `init`).
    conn.pragma_update(None, "foreign_keys", false)?;
    let result = (|| -> Result<()> {
        if !already {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            if done_elsewhere(&tx, 51)? {
                return Ok(());
            }
            tx.execute_batch(
                "CREATE TABLE embedding_models_new (
                    id                 INTEGER PRIMARY KEY,
                    identifier         TEXT    NOT NULL UNIQUE,
                    kind               TEXT    NOT NULL CHECK (kind IN ('local_onnx', 'local_gguf', 'remote_api')),
                    model_path         TEXT,
                    tokenizer_path     TEXT,
                    api_config         TEXT,
                    execution_provider TEXT    CHECK (execution_provider IN ('ane', 'coreml', 'cpu')),
                    is_matryoshka      INTEGER NOT NULL DEFAULT 0,
                    native_dim         INTEGER NOT NULL,
                    default_dim        INTEGER NOT NULL,
                    normalize          INTEGER NOT NULL DEFAULT 1,
                    created_at         INTEGER NOT NULL DEFAULT (unixepoch()),
                    tpm_limit          INTEGER,
                    rpm_limit          INTEGER,
                    max_concurrency    INTEGER NOT NULL DEFAULT 1
                 );
                 INSERT INTO embedding_models_new (
                    id, identifier, kind, model_path, tokenizer_path, api_config,
                    execution_provider, is_matryoshka, native_dim, default_dim,
                    normalize, created_at, tpm_limit, rpm_limit, max_concurrency
                 )
                 SELECT
                    id, identifier, kind, model_path, tokenizer_path, api_config,
                    execution_provider, is_matryoshka, native_dim, default_dim,
                    normalize, created_at, tpm_limit, rpm_limit, max_concurrency
                 FROM embedding_models;
                 DROP TABLE embedding_models;
                 ALTER TABLE embedding_models_new RENAME TO embedding_models;",
            )?;
            // Guard: no dangling FKs introduced by the rebuild.
            let violations: i64 =
                tx.query_row("SELECT COUNT(*) FROM pragma_foreign_key_check", [], |r| r.get(0))?;
            if violations != 0 {
                // Defensive guard (should never fire): surface as a DB error so
                // the whole migration aborts and FK enforcement is restored.
                return Err(CoreError::Sqlite(rusqlite::Error::SqliteFailure(
                    rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_CONSTRAINT),
                    Some(format!(
                        "schema_v51 rebuild left {violations} foreign-key violations"
                    )),
                )));
            }
            tx.pragma_update(None, "user_version", 51i64)?;
            tx.commit()?;
        } else {
            // Table already widened by a partial run; just bump the version (never back from a later one).
            raise_version(conn, 51)?;
        }
        Ok(())
    })();
    // Always restore FK enforcement, even on error.
    conn.pragma_update(None, "foreign_keys", true)?;
    result
}

/// Whether step `target` is already done, asked under the write lock of `tx`: another program on the same file
/// finished it while this one waited.
fn done_elsewhere(tx: &rusqlite::Transaction, target: i64) -> Result<bool> {
    Ok(tx.pragma_query_value(None, "user_version", |r| r.get::<_, i64>(0))? >= target)
}

/// Sets `user_version` to `target` unless it is already there or further (another program on the same file
/// went on meanwhile: writing the lower number would run every later step again on its tables).
fn raise_version(conn: &mut Connection, target: i64) -> Result<()> {
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    let now: i64 = tx.pragma_query_value(None, "user_version", |r| r.get(0))?;
    if now < target {
        tx.pragma_update(None, "user_version", target)?;
    }
    tx.commit()?;
    Ok(())
}

/// RERANKER_PERF_PLAN.md Phase 2: widen `reranker_models.kind`'s CHECK to accept
/// `local_gguf` (the GGUF/llama.cpp on-device reranker). SQLite cannot ALTER a
/// CHECK constraint, so this is a full table rebuild (create new → copy → drop
/// old → rename), preserving every column + every row `id` verbatim.
///
/// Unlike the v51 `embedding_models` rebuild, `reranker_models` has NO incoming
/// foreign keys (the active reranker is the plain settings value
/// `active_reranker_id`, not an FK), so `DROP TABLE` cannot cascade into any
/// child — FK enforcement need not be toggled here. The structure is kept
/// identical to v51 otherwise (own transaction, `foreign_key_check` guard,
/// idempotent) for parity. No indexes/triggers exist on this table (verified
/// across all schema_v*.sql), so none need recreating. Idempotent: bails out
/// early if the widened CHECK is already in place.
pub(super) fn migrate_v51_to_v52_reranker_kind(conn: &mut Connection) -> Result<()> {
    // Idempotency guard: if a prior (partial) run already rebuilt the table, the
    // `local_gguf` token is present in the stored table SQL — skip the rebuild.
    let already: bool = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='reranker_models'",
            [],
            |row| row.get::<_, String>(0),
        )
        .map(|sql| sql.contains("local_gguf"))
        .unwrap_or(false);

    if already {
        raise_version(conn, 52)?;
        return Ok(());
    }

    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    if done_elsewhere(&tx, 52)? {
        return Ok(());
    }
    tx.execute_batch(
        "CREATE TABLE reranker_models_new (
            id                 INTEGER PRIMARY KEY,
            name               TEXT NOT NULL,
            kind               TEXT NOT NULL CHECK (kind IN ('local_onnx', 'local_gguf', 'remote_api')),
            model_dir          TEXT,
            api_config         TEXT,
            execution_provider TEXT CHECK (execution_provider IN ('ane', 'coreml', 'cpu')),
            created_at         INTEGER NOT NULL DEFAULT (strftime('%s','now'))
         );
         INSERT INTO reranker_models_new (
            id, name, kind, model_dir, api_config, execution_provider, created_at
         )
         SELECT
            id, name, kind, model_dir, api_config, execution_provider, created_at
         FROM reranker_models;
         DROP TABLE reranker_models;
         ALTER TABLE reranker_models_new RENAME TO reranker_models;",
    )?;
    // Guard: no dangling FKs introduced by the rebuild (there are none by
    // construction, but keep the check for parity with schema_v51).
    let violations: i64 =
        tx.query_row("SELECT COUNT(*) FROM pragma_foreign_key_check", [], |r| r.get(0))?;
    if violations != 0 {
        return Err(CoreError::Sqlite(rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_CONSTRAINT),
            Some(format!(
                "schema_v52 rebuild left {violations} foreign-key violations"
            )),
        )));
    }
    tx.pragma_update(None, "user_version", 52i64)?;
    tx.commit()?;
    Ok(())
}

/// schema_v90: a collection's number is never given again. SQLite reuses the highest `rowid` after a delete
/// unless the key is `INTEGER PRIMARY KEY AUTOINCREMENT` (then `sqlite_sequence` keeps the highest number ever
/// given), and the keyword cannot be added by ALTER — so `contexts` is rebuilt from its own stored `CREATE TABLE`
/// text (every column added since v1 in place and order, `SELECT *` readers unchanged) with the keyword added;
/// copying the rows sets the sequence to the highest number there. Foreign keys go off outside the transaction
/// (as v51: `DROP TABLE` would fire the 24 CASCADE children), `legacy_alter_table` on for the rename (the
/// triggers of other tables that update `contexts` would otherwise fail the schema check while it is missing);
/// its own indexes and triggers are recreated from their stored text. Chosen over numbers handed out by the code
/// (one insert path today, but every future one would have to know it) and over a high-water table (a second
/// truth beside SQLite's own). Saved chats and runs that kept a collection since deleted or replaced under its
/// number (the creation time no longer matches) keep it as gone: its number becomes 0, which is never given.
pub(super) fn migrate_v89_to_v90_context_ids(conn: &mut Connection) -> Result<()> {
    conn.pragma_update(None, "foreign_keys", false)?;
    conn.pragma_update(None, "legacy_alter_table", true)?;
    let result = (|| -> Result<()> {
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        if done_elsewhere(&tx, 90)? {
            return Ok(());
        }
        let sql: String = tx.query_row("SELECT sql FROM sqlite_master WHERE type='table' AND name='contexts'", [], |r| r.get(0))?;
        if !sql.contains("AUTOINCREMENT") {
            let rebuilt = sql
                .replacen("CREATE TABLE contexts", "CREATE TABLE contexts_v90", 1)
                .replacen("INTEGER PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT", 1);
            if !rebuilt.starts_with("CREATE TABLE contexts_v90") || !rebuilt.contains("AUTOINCREMENT") {
                return Err(CoreError::InvalidState(format!("schema_v90: unexpected contexts table: {sql}")));
            }
            let own: Vec<String> = tx
                .prepare("SELECT sql FROM sqlite_master WHERE tbl_name='contexts' AND type IN ('index','trigger') AND sql IS NOT NULL")?
                .query_map([], |r| r.get(0))?
                .collect::<rusqlite::Result<_>>()?;
            tx.execute_batch(&rebuilt)?;
            tx.execute_batch(
                "INSERT INTO contexts_v90 SELECT * FROM contexts;
                 DROP TABLE contexts;
                 ALTER TABLE contexts_v90 RENAME TO contexts;",
            )?;
            for s in &own {
                tx.execute_batch(s)?;
            }
        }
        forget_replaced_collections(&tx)?;
        let violations: i64 = tx.query_row("SELECT COUNT(*) FROM pragma_foreign_key_check", [], |r| r.get(0))?;
        if violations != 0 {
            return Err(CoreError::InvalidState(format!("schema_v90 rebuild left {violations} foreign-key violations")));
        }
        tx.pragma_update(None, "user_version", 90i64)?;
        tx.commit()?;
        Ok(())
    })();
    conn.pragma_update(None, "legacy_alter_table", false)?;
    conn.pragma_update(None, "foreign_keys", true)?;
    result
}

/// The kept choices (`chat_sessions`/`grid_run_meta.scope_json`, schema_v89) of this device's collections whose
/// number names no collection with the kept creation time any more: number 0 (gone for good), so the restored
/// choice does not need the creation time from v90 on. Unreadable JSON stays as it is.
fn forget_replaced_collections(tx: &rusqlite::Transaction) -> Result<()> {
    for (table, key) in [("chat_sessions", "id"), ("grid_run_meta", "run_id")] {
        let rows: Vec<(rusqlite::types::Value, String)> = tx
            .prepare(&format!("SELECT {key}, scope_json FROM {table} WHERE scope_json IS NOT NULL"))?
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        for (k, json) in rows {
            let Ok(mut list) = serde_json::from_str::<Vec<serde_json::Value>>(&json) else { continue };
            let mut changed = false;
            for e in list.iter_mut().filter(|e| e.get("device_id").is_none_or(|d| d.is_null())) {
                let Some(id) = e.get("id").and_then(|v| v.as_i64()) else { continue };
                let made: Option<i64> =
                    tx.query_row("SELECT created_at FROM contexts WHERE id = ?1", [id], |r| r.get(0)).optional()?;
                if id != 0 && (made.is_none() || made != e.get("created_at").and_then(|v| v.as_i64())) {
                    e["id"] = 0.into();
                    changed = true;
                }
            }
            if changed {
                tx.execute(&format!("UPDATE {table} SET scope_json = ?2 WHERE {key} = ?1"), params![k, serde_json::to_string(&list)?])?;
            }
        }
    }
    Ok(())
}

/// schema_v91: every existing place (`source_files`, `hashed_files` is new and empty) gets the root it lies under
/// (`source_roots.rs::root_for`; component-wise on canonical paths, so not in SQL). One query per collection with roots.
pub(super) fn migrate_v90_to_v91_root_ids(tx: &rusqlite::Transaction) -> Result<()> {
    let contexts: Vec<i64> = {
        let mut stmt = tx.prepare("SELECT DISTINCT context_id FROM source_roots")?;
        let rows = stmt.query_map([], |r| r.get(0))?;
        rows.collect::<rusqlite::Result<_>>()?
    };
    for id in contexts {
        super::source_roots::assign_root_ids_in(tx, id)?;
    }
    Ok(())
}
