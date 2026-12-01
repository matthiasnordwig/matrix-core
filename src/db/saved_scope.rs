//! The collections a chat or a table run searched, kept with it (schema_v89: `chat_sessions.scope_json`,
//! `grid_run_meta.scope_json`, a JSON list of [`SavedScopeEntry`]). `None` = nothing kept: a chat or run
//! from before v89, or one that never searched a collection — the caller then leaves the current choice
//! as it is. Which entries a choice becomes and what they name today decides services
//! `commands/saved_scope.rs`; this file only stores and reads them.

use rusqlite::{params, OptionalExtension};

use super::models::SavedScopeEntry;
use super::{Database, Result};

fn parse(json: Option<String>) -> Result<Option<Vec<SavedScopeEntry>>> {
    Ok(match json {
        Some(j) => Some(serde_json::from_str(&j)?),
        None => None,
    })
}

impl Database {
    /// Keeps what chat `session_id` searched (replaces what it kept before).
    pub fn set_chat_scope(&self, session_id: i64, entries: &[SavedScopeEntry]) -> Result<()> {
        let json = serde_json::to_string(entries)?;
        self.conn.execute("UPDATE chat_sessions SET scope_json = ?2 WHERE id = ?1", params![session_id, json])?;
        Ok(())
    }

    /// What chat `session_id` searched last; `None` when it kept nothing (or does not exist).
    pub fn chat_scope(&self, session_id: i64) -> Result<Option<Vec<SavedScopeEntry>>> {
        let json = self
            .conn
            .query_row("SELECT scope_json FROM chat_sessions WHERE id = ?1", [session_id], |r| r.get::<_, Option<String>>(0))
            .optional()?
            .flatten();
        parse(json)
    }

    /// Keeps the sources of run `run_id`. Call after `upsert_grid_run_meta` (no meta row: a no-op).
    pub fn set_grid_run_scope(&self, run_id: &str, entries: &[SavedScopeEntry]) -> Result<()> {
        let json = serde_json::to_string(entries)?;
        self.conn.execute("UPDATE grid_run_meta SET scope_json = ?2 WHERE run_id = ?1", params![run_id, json])?;
        Ok(())
    }

    /// The sources run `run_id` searched; `None` for a run that kept none (from before v89, or no meta).
    pub fn grid_run_scope(&self, run_id: &str) -> Result<Option<Vec<SavedScopeEntry>>> {
        let json = self
            .conn
            .query_row("SELECT scope_json FROM grid_run_meta WHERE run_id = ?1", [run_id], |r| r.get::<_, Option<String>>(0))
            .optional()?
            .flatten();
        parse(json)
    }
}
