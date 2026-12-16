//! Embedded SQLite persistence layer for the Matrix Rust Core.
//!
//! The engine is pure Rust and Tauri-free: the caller supplies the database
//! file path (on iOS, the app-data dir resolved by the Tauri bridge). Vectors
//! are stored as raw f32 BLOBs and scanned with pure-Rust cosine — no
//! `sqlite-vec` / HNSW C-extensions, so the crate links statically for
//! `aarch64-apple-ios`.
//!
//! Schema evolution: the `schema_vN.sql` files are listed in `MIGRATIONS` and
//! run in order, one transaction each, gated by `PRAGMA user_version`. A new
//! migration is a new file with the next number; old files are never edited.
//! `migrate()` calls a Rust hook (`migration_hooks.rs`) for targets plain SQL cannot handle: v9
//! (structural profiles -> `structural_patterns` rows), v50 (promote the legacy
//! `reranker_model_dir` setting) and v51/v52 (table rebuilds that widen a
//! `kind` CHECK, which SQLite cannot ALTER; `schema_v51.sql`/`schema_v52.sql`
//! are deliberate no-ops); v75 fills sender, date and folder of existing documents
//! (`doc_meta.rs`); v90 rebuilds `contexts` so a collection's number is never given again; v91 links each place
//! to its root by path (`source_roots.rs::root_for`); v92 adds the timestamp proofs (`evidence*.rs`, never removed by a
//! cascade from documents or collections); v94 links a proof to every document of its file (`evidence_documents`).
//! Repository methods live in the sibling files as `impl Database` blocks; all row types live in `models.rs`.

use std::path::Path;

use rusqlite::Connection;

pub mod models;
mod scored;
// Tables read and written, for the measuring build of the state tests (beobachten.rs).
mod beobachten;

pub mod chat_sessions;
mod saved_scope;
pub mod chunks;
pub mod chunk_refs;
pub mod chunk_kinds;
mod chunk_duplicates;
mod chunk_pages;
#[cfg(test)]
mod chunk_duplicates_tests;
pub mod collection_summary;
mod contexts;
mod provisional;
pub mod embeddings;
mod paragraph_vectors;
#[cfg(test)]
mod paragraph_vectors_tests;
mod fts;
mod fts_rank;
mod grid;
mod grid_search_cache;
mod structural_profiles;
mod grid_profiles;
mod reasoning_lists;
mod profiles;
mod registries;
pub mod secret_fields;
mod ref_abbreviations;
mod pools;
pub mod settings;
mod eval;
pub(crate) mod page_images;
mod sheet_models;
mod source_models;
mod source_files;
mod source_roots;
pub use source_roots::{rewrite_prefix, root_for};
mod hashed_files;
mod evidence;
mod evidence_rounds;
mod evidence_cases;
mod evidence_case_items;
mod evidence_transfer;
mod evidence_models;
mod places;
#[cfg(test)]
mod places_tests;
pub mod doc_meta;
mod doc_time;
mod doc_place;
pub mod scene_labels;
mod media;
mod media_models;
mod doc_meta_models;
pub mod page_refresh;
mod grid_run_models;
pub mod sheet_tables;
pub mod sheet_query;
mod transfer;
pub use transfer::TableSchema;
pub mod ontology;
mod savepoint;
pub(crate) mod vector_hold;
mod migration_hooks;
use migration_hooks::{
    migrate_v49_to_v50_reranker, migrate_v50_to_v51_embedding_kind, migrate_v51_to_v52_reranker_kind,
    migrate_v89_to_v90_context_ids, migrate_v8_to_v9_profiles, migrate_v90_to_v91_root_ids,
};

/// A document scope as a set: membership per passage stays cheap however many documents it holds.
pub(crate) fn doc_set(doc_ids: Option<&[i64]>) -> Option<std::collections::HashSet<i64>> {
    doc_ids.map(|d| d.iter().copied().collect())
}

/// Ids as one JSON array, bound to `IN (SELECT value FROM json_each(?))`: one parameter
/// however long the list (a placeholder per id stops at SQLite's 32 766).
pub(crate) fn json_ids(ids: &[i64]) -> String {
    serde_json::to_string(ids).unwrap_or_else(|_| "[]".into())
}

/// Errors surfaced by the persistence layer.
#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimMismatch { expected: usize, got: usize },
    #[error("invalid vector blob length {0} (not a multiple of 4 bytes)")]
    InvalidBlob(usize),
    #[error("embedding error: {0}")]
    Embedding(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("invalid pool membership: {0}")]
    InvalidPoolMembers(String),
    /// A timestamp proof that does not open or read (key version missing, value changed, wrong form).
    #[error("evidence: {0}")]
    Evidence(String),
    #[error("this data folder was written by a newer version of Matrix (database version {found}, this program reads up to {supported}): please update Matrix; nothing was changed")]
    NewerDatabase { found: i64, supported: i64 },
    #[error("invalid state: {0}")]
    InvalidState(String),
    #[error("secrets: {0}")]
    Secrets(#[from] crate::secrets::SecretError),
}

pub type Result<T> = std::result::Result<T, CoreError>;

/// Implements `rusqlite::ToSql` + `FromSql` for unit-only enums, mapping each
/// variant to the exact TEXT value used by the schema's CHECK constraints.
macro_rules! sql_enum {
    ($t:ty { $($variant:path => $s:literal),+ $(,)? }) => {
        impl rusqlite::ToSql for $t {
            fn to_sql(&self) -> rusqlite::Result<rusqlite::types::ToSqlOutput<'_>> {
                let s = match self { $($variant => $s),+ };
                Ok(rusqlite::types::ToSqlOutput::from(s))
            }
        }
        impl rusqlite::types::FromSql for $t {
            fn column_result(
                value: rusqlite::types::ValueRef<'_>,
            ) -> rusqlite::types::FromSqlResult<Self> {
                match value.as_str()? {
                    $($s => Ok($variant),)+
                    other => Err(rusqlite::types::FromSqlError::Other(
                        format!("invalid enum value: {other}").into(),
                    )),
                }
            }
        }
    };
}

use models::*;

sql_enum!(ModelKind { ModelKind::LocalOnnx => "local_onnx", ModelKind::LocalGguf => "local_gguf", ModelKind::RemoteApi => "remote_api" });
sql_enum!(ExecutionProvider {
    ExecutionProvider::Ane => "ane",
    ExecutionProvider::Coreml => "coreml",
    ExecutionProvider::Cpu => "cpu",
});
sql_enum!(ContextStatus {
    ContextStatus::Created => "created",
    ContextStatus::Ingesting => "ingesting",
    ContextStatus::Staged => "staged",
    ContextStatus::Embedded => "embedded",
    ContextStatus::Error => "error",
});
sql_enum!(MatchStrategy {
    MatchStrategy::ExactForward => "exact_forward",
    MatchStrategy::Fuzzy => "fuzzy",
});
sql_enum!(PrechunkStatus {
    PrechunkStatus::Pending => "pending",
    PrechunkStatus::Sent => "sent",
    PrechunkStatus::Done => "done",
    PrechunkStatus::Error => "error",
});
sql_enum!(ChatStatus {
    ChatStatus::Queued => "queued",
    ChatStatus::Retrieving => "retrieving",
    ChatStatus::Llm => "llm",
    ChatStatus::Done => "done",
    ChatStatus::Error => "error",
});
sql_enum!(RowRefType { RowRefType::Chunk => "chunk", RowRefType::GridRow => "grid_row" });
sql_enum!(GridDataFormat { GridDataFormat::Plain => "plain", GridDataFormat::Json => "json" });

/// Ordered migrations; index i brings the schema to version i+1.
const MIGRATIONS: &[&str] = &[
    include_str!("schema_v1.sql"),
    include_str!("schema_v2.sql"),
    include_str!("schema_v3.sql"),
    include_str!("schema_v4.sql"),
    include_str!("schema_v5.sql"),
    include_str!("schema_v6.sql"),
    include_str!("schema_v7.sql"),
    include_str!("schema_v8.sql"),
    include_str!("schema_v9.sql"),
    include_str!("schema_v10.sql"),
    include_str!("schema_v11.sql"),
    include_str!("schema_v12.sql"),
    include_str!("schema_v13.sql"),
    include_str!("schema_v14.sql"),
    include_str!("schema_v15.sql"),
    include_str!("schema_v16.sql"),
    include_str!("schema_v17.sql"),
    include_str!("schema_v18.sql"),
    include_str!("schema_v19.sql"),
    include_str!("schema_v20.sql"),
    include_str!("schema_v21.sql"),
    include_str!("schema_v22.sql"),
    include_str!("schema_v23.sql"),
    include_str!("schema_v24.sql"),
    include_str!("schema_v25.sql"),
    include_str!("schema_v26.sql"),
    include_str!("schema_v27.sql"),
    include_str!("schema_v28.sql"),
    include_str!("schema_v29.sql"),
    include_str!("schema_v30.sql"),
    include_str!("schema_v31.sql"),
    include_str!("schema_v32.sql"),
    include_str!("schema_v33.sql"),
    include_str!("schema_v34.sql"),
    include_str!("schema_v35.sql"),
    include_str!("schema_v36.sql"),
    include_str!("schema_v37.sql"),
    include_str!("schema_v38.sql"),
    include_str!("schema_v39.sql"),
    include_str!("schema_v40.sql"),
    include_str!("schema_v41.sql"),
    include_str!("schema_v42.sql"),
    include_str!("schema_v43.sql"),
    include_str!("schema_v44.sql"),
    include_str!("schema_v45.sql"),
    include_str!("schema_v46.sql"),
    include_str!("schema_v47.sql"),
    include_str!("schema_v48.sql"),
    include_str!("schema_v49.sql"),
    include_str!("schema_v50.sql"),
    include_str!("schema_v51.sql"),
    include_str!("schema_v52.sql"),
    include_str!("schema_v53.sql"),
    include_str!("schema_v54.sql"),
    include_str!("schema_v55.sql"),
    include_str!("schema_v56.sql"),
    include_str!("schema_v57.sql"),
    include_str!("schema_v58.sql"),
    include_str!("schema_v59.sql"),
    include_str!("schema_v60.sql"),
    include_str!("schema_v61.sql"),
    include_str!("schema_v62.sql"),
    include_str!("schema_v63.sql"),
    include_str!("schema_v64.sql"),
    include_str!("schema_v65.sql"),
    include_str!("schema_v66.sql"),
    include_str!("schema_v67.sql"),
    include_str!("schema_v68.sql"),
    include_str!("schema_v69.sql"),
    include_str!("schema_v70.sql"),
    include_str!("schema_v71.sql"),
    include_str!("schema_v72.sql"),
    include_str!("schema_v73.sql"),
    include_str!("schema_v74.sql"),
    include_str!("schema_v75.sql"),
    include_str!("schema_v76.sql"),
    include_str!("schema_v77.sql"),
    include_str!("schema_v78.sql"),
    include_str!("schema_v79.sql"),
    include_str!("schema_v80.sql"),
    include_str!("schema_v81.sql"),
    include_str!("schema_v82.sql"),
    include_str!("schema_v83.sql"),
    include_str!("schema_v84.sql"),
    include_str!("schema_v85.sql"),
    include_str!("schema_v86.sql"),
    include_str!("schema_v87.sql"),
    include_str!("schema_v88.sql"),
    include_str!("schema_v89.sql"),
    include_str!("schema_v90.sql"),
    include_str!("schema_v91.sql"),
    include_str!("schema_v92.sql"),
    include_str!("schema_v93.sql"),
    include_str!("schema_v94.sql"),
    include_str!("schema_v95.sql"),
    include_str!("schema_v96.sql"),
];

/// The embedded database handle. Repository methods are implemented across the
/// sibling modules as `impl Database` blocks.
pub struct Database {
    conn: Connection,
    /// Key for API keys at rest (`secret_fields.rs`); `None` = plaintext as before.
    secret_key: Option<crate::secrets::SecretKey>,
    /// Vectors of the collection searched last (`vector_hold.rs`).
    vectors: vector_hold::VectorHold,
}

impl Database {
    /// Open (or create) the database at `path` and run migrations.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::init(Connection::open(path)?)
    }

    /// Open an in-memory database (used by tests).
    pub fn open_in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(mut conn: Connection) -> Result<Self> {
        // A file of a newer Matrix is refused before anything is written: this program would read and
        // write tables it does not know (an older plugin or app on a newer data folder).
        let found: i64 = conn.pragma_query_value(None, "user_version", |row| row.get(0))?;
        if found > MIGRATIONS.len() as i64 {
            return Err(CoreError::NewerDatabase { found, supported: MIGRATIONS.len() as i64 });
        }
        // Must be set outside a transaction.
        conn.execute_batch(
            "PRAGMA foreign_keys = ON; PRAGMA journal_mode = WAL; PRAGMA synchronous = NORMAL;",
        )?;
        Self::migrate(&mut conn)?;
        // Keyword ranking per collection (`fts_rank.rs`), registered on every connection.
        fts_rank::register(&conn)?;
        let vectors = vector_hold::VectorHold::watching(&conn);
        let db = Self { conn, secret_key: None, vectors };
        // Safety net for physical sheet tables whose registry row is gone (sheet_tables.rs).
        db.drop_orphan_sheet_tables()?;
        // Parked evidence of deleted documents expires (ontology/evidence_parking.rs).
        db.purge_expired_parked_evidence()?;
        // The same content stored twice before schema_v88 becomes one document with all its places (places.rs).
        db.merge_duplicate_files()?;
        Ok(db)
    }

    fn migrate(conn: &mut Connection) -> Result<()> {
        Self::migrate_until(conn, MIGRATIONS.len())
    }

    /// Runs the migrations up to version `last` (tests stop early to seed an older database).
    pub(super) fn migrate_until(conn: &mut Connection, last: usize) -> Result<()> {
        let version_of = |c: &Connection| c.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0));
        for (i, sql) in MIGRATIONS[..last].iter().enumerate() {
            let target = (i + 1) as i64;
            // Read anew for every step: another program on the same file (two stdio programs on one data
            // folder) may have run it meanwhile.
            if version_of(conn)? < target {
                // v51 rebuilds `embedding_models` to widen its `kind` CHECK for
                // `local_gguf`. A table rebuild with FK-referencing children
                // (`contexts`/`embeddings`/`ontology_type_vector_cache`) MUST run
                // with foreign-key enforcement OFF — otherwise `DROP TABLE` fires
                // the children's ON DELETE actions (SET NULL / CASCADE) and
                // silently loses data. `PRAGMA foreign_keys` is a no-op inside a
                // transaction, so this migration manages FK toggling + its own tx
                // outside the generic path below.
                if target == 51 {
                    migrate_v50_to_v51_embedding_kind(conn)?;
                    continue;
                }
                // v52 rebuilds `reranker_models` to widen its `kind` CHECK for
                // `local_gguf`. Unlike v51 this table has no FK-referencing
                // children, so no FK toggling is needed — but the rebuild is kept
                // structurally identical (own tx, verbatim columns/ids,
                // `foreign_key_check` guard, idempotent) for parity.
                if target == 52 {
                    migrate_v51_to_v52_reranker_kind(conn)?;
                    continue;
                }
                // v90 rebuilds `contexts` with AUTOINCREMENT (FK children: same reason as v51).
                if target == 90 {
                    migrate_v89_to_v90_context_ids(conn)?;
                    continue;
                }

                // The write lock first, then the version once more: a step another program finished while
                // this one waited for the lock is not run again on the tables it already changed.
                let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
                if version_of(&tx)? >= target {
                    continue;
                }
                tx.execute_batch(sql)?;

                if target == 9 {
                    migrate_v8_to_v9_profiles(&tx)?;
                }
                if target == 50 {
                    migrate_v49_to_v50_reranker(&tx)?;
                }
                if target == 75 {
                    doc_meta::backfill(&tx)?;
                }
                if target == 91 {
                    migrate_v90_to_v91_root_ids(&tx)?;
                }

                tx.pragma_update(None, "user_version", target)?;
                tx.commit()?;
            }
        }
        Ok(())
    }

    pub fn schema_version(&self) -> Result<i64> {
        Ok(self.conn.pragma_query_value(None, "user_version", |row| row.get(0))?)
    }

    pub fn begin_transaction(&self) -> Result<()> {
        self.conn.execute_batch("BEGIN TRANSACTION").map_err(CoreError::Sqlite)
    }
    
    /// A failed commit (disk full) rolls back: SQLite would keep the transaction open (`savepoint.rs`).
    pub fn commit_transaction(&self) -> Result<()> {
        self.conn.execute_batch("COMMIT").map_err(|e| {
            let _ = self.conn.execute_batch("ROLLBACK");
            CoreError::Sqlite(e)
        })
    }

    pub fn rollback_transaction(&self) -> Result<()> {
        self.conn.execute_batch("ROLLBACK").map_err(CoreError::Sqlite)
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod savepoint_tests;
#[cfg(test)]
mod tests_props;
#[cfg(test)]
mod context_ids_tests;
#[cfg(test)]
mod old_stock_tests;
#[cfg(test)]
mod grid_run_info_tests;
#[cfg(test)]
mod structural_profile_migration_tests;
#[cfg(test)]
mod grid_cell_sources_tests;
#[cfg(test)]
mod grid_search_cache_tests;
#[cfg(test)]
mod fts_tests;
#[cfg(test)]
mod fts_rank_tests;
#[cfg(test)]
mod reranker_tests;
#[cfg(test)]
mod embedding_kind_tests;
#[cfg(test)]
mod graph_vector_migration_tests;
#[cfg(test)]
mod model_paths_tests;
#[cfg(test)]
mod llm_endpoint_tests;
#[cfg(test)]
mod vision_tests;
#[cfg(test)]
mod mmproj_tests;
#[cfg(test)]
mod chunks_index_tests;
#[cfg(test)]
mod document_listing_tests;
#[cfg(test)]
mod sample_key_tests;
#[cfg(test)]
mod vector_hold_tests;
#[cfg(test)]
mod vector_math_tests;
#[cfg(test)]
mod sheet_query_tests;
#[cfg(test)]
mod source_files_tests;
#[cfg(test)]
mod source_roots_tests;
#[cfg(test)]
mod provisional_tests;
#[cfg(test)]
mod page_refresh_tests;
#[cfg(test)]
mod doc_meta_tests;
#[cfg(test)]
mod local_context_migration_tests;
#[cfg(test)]
mod media_migration_tests;
#[cfg(test)]
mod place_scene_tests;
#[cfg(test)]
mod saved_scope_tests;
#[cfg(test)]
mod evidence_tests;
#[cfg(test)]
mod evidence_case_tests;
#[cfg(test)]
mod evidence_paid_tests;
#[cfg(test)]
mod evidence_documents_tests;
#[cfg(test)]
mod evidence_transfer_tests;
