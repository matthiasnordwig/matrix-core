//! CRUD for `source_roots` (schema_v71, v91): the files and folders a collection reads from — those the
//! stand-alone MCP program's `add_files` read (`origin = 'mcp'`) and folders added in the app (`'app'`, read
//! in place, no copy). The walk, the comparison with the disk and the reading live in services
//! (`commands/folders/`, `commands/pipeline/resync*.rs`); here only rows.
//!
//! **Which root a place belongs to** (`source_files.root_id`, `hashed_files.root_id`): decided once when the
//! row is written ([`root_for`]: the deepest root whose path contains it, component-wise on canonical paths —
//! `/a/bc` is not inside `/a/b`; a non-recursive folder holds only its direct files), and again for a whole
//! collection when a root is added or removed ([`Database::assign_root_ids`]). After that the link holds even
//! when the paths change: [`Database::rewrite_root_path`] (an iOS bookmark resolves under another path after a
//! reinstall) rewrites the prefix of the root's own places — `path` is not among the columns of the
//! search-version trigger of v88, so the search memory stays.
//!
//! Removing a root ([`Database::delete_source_root`]) only removes rows: the documents that lose their last place
//! are returned for the caller to delete through the ordinary way (`contexts::delete_document` in services);
//! nothing here touches a file on disk.

use std::path::Path;

use rusqlite::{params, OptionalExtension};

use super::models::{SourceRoot, ROOT_ORIGIN_APP};
use super::{Database, Result};

const ROOT_COLS: &str = "id, context_id, path, is_dir, recursive, checked_at, origin, access, excludes, state, volume, \
     complete_at, stamp_unreadable, cloud_download";

fn row_to_root(r: &rusqlite::Row<'_>) -> rusqlite::Result<SourceRoot> {
    let excludes: String = r.get(8)?;
    Ok(SourceRoot {
        id: r.get(0)?,
        context_id: r.get(1)?,
        path: r.get(2)?,
        is_dir: r.get(3)?,
        recursive: r.get(4)?,
        checked_at: r.get(5)?,
        origin: r.get(6)?,
        access: r.get(7)?,
        // A list nobody can read excludes nothing it did not before: the walk's fixed rules still hold.
        excludes: serde_json::from_str(&excludes).unwrap_or_default(),
        state: r.get(9)?,
        volume: r.get(10)?,
        complete_at: r.get(11)?,
        stamp_unreadable: r.get(12)?,
        cloud_download: r.get(13)?,
    })
}

/// The root of `roots` that holds `path` (see module comment), `None` = none. Pure; shared by the writers and
/// the v91 migration.
pub fn root_for(path: &str, roots: &[(i64, String, bool, bool)]) -> Option<i64> {
    let p = Path::new(path);
    roots
        .iter()
        .filter(|(_, root, is_dir, recursive)| {
            let r = Path::new(root);
            match (is_dir, recursive) {
                (false, _) => p == r,
                (true, true) => p.starts_with(r),
                (true, false) => p.parent() == Some(r),
            }
        })
        .max_by_key(|(_, root, _, _)| Path::new(root).components().count())
        .map(|(id, ..)| *id)
}

/// `(id, path, is_dir, recursive)` of the roots of `context_id` — what [`root_for`] needs.
pub(crate) fn root_paths(conn: &rusqlite::Connection, context_id: i64) -> rusqlite::Result<Vec<(i64, String, bool, bool)>> {
    let mut stmt = conn.prepare_cached("SELECT id, path, is_dir, recursive FROM source_roots WHERE context_id = ?1")?;
    let rows = stmt.query_map([context_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?;
    rows.collect()
}

/// Sets `root_id` of every place of `context_id` (`source_files` and `hashed_files`) from the paths. Used by the
/// v91 migration and whenever a root is added or removed.
pub(crate) fn assign_root_ids_in(conn: &rusqlite::Connection, context_id: i64) -> rusqlite::Result<usize> {
    let roots = root_paths(conn, context_id)?;
    let mut changed = 0;
    for table in ["source_files", "hashed_files"] {
        let rows: Vec<(i64, String, Option<i64>)> = {
            let mut stmt = conn.prepare(&format!("SELECT id, path, root_id FROM {table} WHERE context_id = ?1"))?;
            let rows = stmt.query_map([context_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
            rows.collect::<rusqlite::Result<_>>()?
        };
        let mut set = conn.prepare(&format!("UPDATE {table} SET root_id = ?2 WHERE id = ?1"))?;
        for (id, path, old) in rows {
            let new = root_for(&path, &roots);
            if new != old {
                changed += set.execute(params![id, new])?;
            }
        }
    }
    Ok(changed)
}

/// `path` with the prefix `from` replaced by `to`, component-wise; `None` when `path` is not below `from`.
pub fn rewrite_prefix(path: &str, from: &str, to: &str) -> Option<String> {
    let rest = Path::new(path).strip_prefix(from).ok()?;
    if rest.as_os_str().is_empty() {
        return Some(to.to_string());
    }
    // The place keeps its own separators after the root: a joined path would put `\` into `/` paths on Windows.
    match path.strip_prefix(from.trim_end_matches(['/', '\\'])) {
        Some(tail) if tail.starts_with(['/', '\\']) => Some(format!("{}{tail}", to.trim_end_matches(['/', '\\']))),
        _ => Some(Path::new(to).join(rest).display().to_string()),
    }
}

/// The last name of a root's path, with either separator (`C:\Docs` on Windows, `/old/Docs` elsewhere).
fn last_name(path: &str) -> &str {
    path.trim_end_matches(['/', '\\']).rsplit(['/', '\\']).next().unwrap_or("")
}

/// A root's pattern after the root was renamed from `old` to `new`: a pattern with `/` that starts with the root's own
/// name (every skip pattern, `skip_pattern` in services, and a user's `Docs/Archive`) follows the new name; the rest
/// stays as it is. Names compare case-insensitively, like the patterns match (`excludes.rs`).
pub fn renamed_pattern(pattern: &str, old: &str, new: &str) -> String {
    match pattern.split_once('/') {
        Some((head, rest)) if !old.is_empty() && head.to_lowercase() == old.to_lowercase() => format!("{new}/{rest}"),
        _ => pattern.to_string(),
    }
}

impl Database {
    /// Remember a file or folder `add_files` of the stand-alone program read for `context_id`. Again for the
    /// same path: `recursive` only widens (a recursive add stays recursive).
    pub fn record_source_root(&self, context_id: i64, path: &str, is_dir: bool, recursive: bool) -> Result<()> {
        self.conn.execute(
            "INSERT INTO source_roots (context_id, path, is_dir, recursive) VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT (context_id, path) DO UPDATE SET
                 recursive = MAX(recursive, excluded.recursive), is_dir = excluded.is_dir",
            params![context_id, path, is_dir, recursive],
        )?;
        assign_root_ids_in(&self.conn, context_id)?;
        Ok(())
    }

    /// A folder added in the app (`origin = 'app'`, recursive): its bookmark, the walk's patterns and the drive it
    /// lies on. Refused when the collection has it already. Returns the new root's id.
    pub fn add_app_root(&self, context_id: i64, path: &str, access: Option<&[u8]>, excludes: &[String], volume: Option<&str>) -> Result<i64> {
        let excludes = serde_json::to_string(excludes)?;
        self.conn.execute(
            "INSERT INTO source_roots (context_id, path, is_dir, recursive, origin, access, excludes, volume)
             VALUES (?1, ?2, 1, 1, ?3, ?4, ?5, ?6)",
            params![context_id, path, ROOT_ORIGIN_APP, access, excludes, volume],
        )?;
        let id = self.conn.last_insert_rowid();
        assign_root_ids_in(&self.conn, context_id)?;
        Ok(id)
    }

    /// The files and folders of `context_id`, by path.
    pub fn source_roots(&self, context_id: i64) -> Result<Vec<SourceRoot>> {
        let mut stmt = self.conn.prepare(&format!("SELECT {ROOT_COLS} FROM source_roots WHERE context_id = ?1 ORDER BY path"))?;
        let rows = stmt.query_map([context_id], row_to_root)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// One root by id.
    pub fn source_root(&self, id: i64) -> Result<Option<SourceRoot>> {
        Ok(self.conn.query_row(&format!("SELECT {ROOT_COLS} FROM source_roots WHERE id = ?1"), [id], row_to_root).optional()?)
    }

    /// The roots the places of `document_id` lie under (a reader opens them before the file), by id.
    pub fn source_roots_of_document(&self, document_id: i64) -> Result<Vec<SourceRoot>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {ROOT_COLS} FROM source_roots WHERE id IN (SELECT root_id FROM source_files WHERE document_id = ?1)
             ORDER BY id"
        ))?;
        let rows = stmt.query_map([document_id], row_to_root)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Every root of `origin` (`'app'`: the folders the app follows), by context and path.
    pub fn source_roots_of_origin(&self, origin: &str) -> Result<Vec<SourceRoot>> {
        let mut stmt =
            self.conn.prepare(&format!("SELECT {ROOT_COLS} FROM source_roots WHERE origin = ?1 ORDER BY context_id, path"))?;
        let rows = stmt.query_map([origin], row_to_root)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Contexts with at least one recorded file or folder, by id.
    pub fn contexts_with_source_roots(&self) -> Result<Vec<i64>> {
        let mut stmt = self.conn.prepare("SELECT DISTINCT context_id FROM source_roots ORDER BY context_id")?;
        let rows = stmt.query_map([], |r| r.get(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Note the time of a comparison with the disk on every root of `context_id`.
    pub fn set_source_roots_checked(&self, context_id: i64, at: i64) -> Result<()> {
        self.conn.execute("UPDATE source_roots SET checked_at = ?2 WHERE context_id = ?1", params![context_id, at])?;
        Ok(())
    }

    /// Note the time of a comparison with the disk on one root.
    pub fn set_source_root_checked(&self, id: i64, at: i64) -> Result<()> {
        self.conn.execute("UPDATE source_roots SET checked_at = ?2 WHERE id = ?1", params![id, at])?;
        Ok(())
    }

    /// Set `state` (`ROOT_STATE_*`); returns whether the root exists.
    pub fn set_source_root_state(&self, id: i64, state: &str) -> Result<bool> {
        Ok(self.conn.execute("UPDATE source_roots SET state = ?2 WHERE id = ?1", params![id, state])? > 0)
    }

    /// The patterns the walk leaves out.
    pub fn set_source_root_excludes(&self, id: i64, excludes: &[String]) -> Result<bool> {
        let json = serde_json::to_string(excludes)?;
        Ok(self.conn.execute("UPDATE source_roots SET excludes = ?2 WHERE id = ?1", params![id, json])? > 0)
    }

    /// A renewed bookmark (the old one was stale but still valid).
    pub fn set_source_root_access(&self, id: i64, access: Option<&[u8]>) -> Result<bool> {
        Ok(self.conn.execute("UPDATE source_roots SET access = ?2 WHERE id = ?1", params![id, access])? > 0)
    }

    /// The drive the root lies on (`volume`, as at adding): set again when the folder was chosen anew elsewhere.
    pub fn set_source_root_volume(&self, id: i64, volume: Option<&str>) -> Result<bool> {
        Ok(self.conn.execute("UPDATE source_roots SET volume = ?2 WHERE id = ?1", params![id, volume])? > 0)
    }

    /// Every file of the root was read at `at`.
    pub fn set_source_root_complete(&self, id: i64, at: Option<i64>) -> Result<bool> {
        Ok(self.conn.execute("UPDATE source_roots SET complete_at = ?2 WHERE id = ?1", params![id, at])? > 0)
    }

    /// Hash the files no reader understands (`stamp_unreadable`) and download cloud placeholders (`cloud_download`).
    pub fn set_source_root_switches(&self, id: i64, stamp_unreadable: bool, cloud_download: bool) -> Result<bool> {
        Ok(self.conn.execute(
            "UPDATE source_roots SET stamp_unreadable = ?2, cloud_download = ?3 WHERE id = ?1",
            params![id, stamp_unreadable, cloud_download],
        )? > 0)
    }

    /// The root now lies at `to` (a bookmark resolved elsewhere, or chosen again): its path and the paths of its own
    /// places move with it in one savepoint; `root_id` stays. A new last name takes the root's patterns along
    /// ([`renamed_pattern`]), so a file deleted in Matrix stays skipped. Returns the places moved.
    pub fn rewrite_root_path(&self, id: i64, to: &str) -> Result<usize> {
        let Some(root) = self.source_root(id)? else { return Ok(0) };
        if root.path == to {
            return Ok(0);
        }
        self.in_savepoint("rewrite_root_path", || -> Result<usize> {
            self.conn.execute("UPDATE source_roots SET path = ?2 WHERE id = ?1", params![id, to])?;
            let (old, new) = (last_name(&root.path), last_name(to));
            if old != new {
                let excludes: Vec<String> = root.excludes.iter().map(|p| renamed_pattern(p, old, new)).collect();
                if excludes != root.excludes {
                    self.set_source_root_excludes(id, &excludes)?;
                }
            }
            let mut moved = 0;
            for table in ["source_files", "hashed_files"] {
                let rows: Vec<(i64, String)> = {
                    let mut stmt = self.conn.prepare(&format!("SELECT id, path FROM {table} WHERE root_id = ?1"))?;
                    let rows = stmt.query_map([id], |r| Ok((r.get(0)?, r.get(1)?)))?;
                    rows.collect::<rusqlite::Result<_>>()?
                };
                let mut set = self.conn.prepare(&format!("UPDATE {table} SET path = ?2 WHERE id = ?1"))?;
                for (row, path) in rows {
                    if let Some(new) = rewrite_prefix(&path, &root.path, to) {
                        moved += set.execute(params![row, new])?;
                    }
                }
            }
            Ok(moved)
        })
    }

    /// What the root `id` holds, counted in SQL: places present, places marked missing, files only hashed (present).
    pub fn root_counts(&self, id: i64) -> Result<(usize, usize, usize)> {
        let (present, missing): (i64, i64) = self.conn.query_row(
            "SELECT COUNT(*) FILTER (WHERE missing_since IS NULL), COUNT(*) FILTER (WHERE missing_since IS NOT NULL)
               FROM source_files WHERE root_id = ?1",
            [id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let hashed: i64 =
            self.conn.query_row("SELECT COUNT(*) FROM hashed_files WHERE root_id = ?1 AND missing_since IS NULL", [id], |r| r.get(0))?;
        Ok((present as usize, missing as usize, hashed as usize))
    }

    /// Documents of the root `id` that have no place outside it (what removing the root takes out of Matrix), by id.
    pub fn documents_only_in_root(&self, id: i64) -> Result<Vec<i64>> {
        let mut stmt = self.conn.prepare(
            "SELECT DISTINCT s.document_id FROM source_files s WHERE s.root_id = ?1
               AND NOT EXISTS (SELECT 1 FROM source_files t WHERE t.document_id = s.document_id
                                  AND (t.root_id IS NOT ?1))
             ORDER BY s.document_id",
        )?;
        let rows = stmt.query_map([id], |r| r.get(0))?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Remove the root `id`: its places in documents that have others go, its hashed files go (cascade); the
    /// remaining places of the collection are assigned again (a wider root may hold them). Documents are not
    /// touched — the caller deletes [`Database::documents_only_in_root`] first. Returns whether it existed.
    pub fn delete_source_root(&self, id: i64) -> Result<bool> {
        let Some(root) = self.source_root(id)? else { return Ok(false) };
        self.in_savepoint("delete_source_root", || -> Result<bool> {
            self.conn.execute("DELETE FROM source_files WHERE root_id = ?1", [id])?;
            self.conn.execute("DELETE FROM source_roots WHERE id = ?1", [id])?;
            assign_root_ids_in(&self.conn, root.context_id)?;
            Ok(true)
        })
    }

    /// Assign `root_id` of every place of `context_id` again (see module comment). Returns rows changed.
    pub fn assign_root_ids(&self, context_id: i64) -> Result<usize> {
        Ok(assign_root_ids_in(&self.conn, context_id)?)
    }
}
