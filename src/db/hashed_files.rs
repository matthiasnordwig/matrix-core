//! CRUD for `hashed_files` (schema_v91): files of a collection's folders that no reader understands, kept with
//! size, time and hash only — so a listing does not hash them again while they are unchanged, and the proofs of
//! part B have their hash. They have no document and no passages: nothing here touches the search. Gone files
//! are only marked (`missing_since`), like `source_files`; a root removed takes its rows along (cascade).

use rusqlite::params;

use super::models::HashedFile;
use super::source_roots::{root_for, root_paths};
use super::{Database, Result};

impl Database {
    /// Store the hash of `f` (again for the same path: the new state, present).
    pub fn record_hashed_file(&self, f: &HashedFile) -> Result<()> {
        let root_id = root_for(&f.path, &root_paths(&self.conn, f.context_id)?);
        self.conn.execute(
            "INSERT INTO hashed_files (context_id, root_id, path, byte_size, mtime_ns, sha256, missing_since)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, NULL)
             ON CONFLICT (context_id, path) DO UPDATE SET root_id = ?2, byte_size = ?4, mtime_ns = ?5, sha256 = ?6,
                 missing_since = NULL",
            params![f.context_id, root_id, f.path, f.byte_size, f.mtime_ns, f.sha256],
        )?;
        Ok(())
    }

    /// The hashed files of `context_id`, by path.
    pub fn hashed_files(&self, context_id: i64) -> Result<Vec<HashedFile>> {
        let mut stmt = self.conn.prepare(
            "SELECT context_id, root_id, path, byte_size, mtime_ns, sha256, missing_since FROM hashed_files
             WHERE context_id = ?1 ORDER BY path",
        )?;
        let rows = stmt.query_map([context_id], |r| {
            Ok(HashedFile {
                context_id: r.get(0)?,
                root_id: r.get(1)?,
                path: r.get(2)?,
                byte_size: r.get(3)?,
                mtime_ns: r.get(4)?,
                sha256: r.get(5)?,
                missing_since: r.get(6)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// The hashed files at `paths` were gone at `at` (an earlier mark is kept). Returns rows newly marked.
    pub fn mark_hashed_missing(&self, context_id: i64, paths: &[String], at: i64) -> Result<usize> {
        let mut n = 0;
        let mut stmt = self.conn.prepare(
            "UPDATE hashed_files SET missing_since = ?3 WHERE context_id = ?1 AND path = ?2 AND missing_since IS NULL",
        )?;
        for p in paths {
            n += stmt.execute(params![context_id, p, at])?;
        }
        Ok(n)
    }

    /// A hashed file is there again unchanged: clear its mark, store the stat.
    pub fn set_hashed_present(&self, context_id: i64, path: &str, byte_size: i64, mtime_ns: i64) -> Result<usize> {
        Ok(self.conn.execute(
            "UPDATE hashed_files SET byte_size = ?3, mtime_ns = ?4, missing_since = NULL WHERE context_id = ?1 AND path = ?2",
            params![context_id, path, byte_size, mtime_ns],
        )?)
    }

    /// The file at `path` became readable (a newer reader) or its row is no longer wanted: forget it.
    pub fn forget_hashed_file(&self, context_id: i64, path: &str) -> Result<usize> {
        Ok(self.conn.execute("DELETE FROM hashed_files WHERE context_id = ?1 AND path = ?2", params![context_id, path])?)
    }
}
