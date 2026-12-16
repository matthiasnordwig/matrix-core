//! Grid surface: the async matrix-chat results (`grid_chat_results`). Chat is not history-aware, so a cell upsert
//! overwrites the row's prior result for the same run.
//!
//! `grid_run_meta` stores, once per run, the system prompt and the grid
//! profile's `json_schema` (instead of duplicating them in every row's
//! `prompt_snapshot`). `json_schema` semantics: a real schema string = JSON
//! profile, NULL = plain-text profile (never explodes), `''` = legacy run
//! (pre-schema_v41, mode unknown, so history loading falls back to lenient
//! shape-based explosion). Since schema_v66 it also records how the run was
//! started (`GridRunInfo`: model, agentic budget, template, context mode),
//! which `list_grid_runs` joins into every history entry, and since schema_v81
//! the sources the run could not search (`NotSearchable`, JSON array); since schema_v83 a key
//! over its start settings (`settings_key`, services `grid_run_settings.rs`: changed settings = new run).

use rusqlite::{params, OptionalExtension, Row};

use super::models::*;
use super::{Database, Result};

/// The schema_v66 start-settings columns of `grid_run_meta` (NULL when the run
/// has no meta row or predates v66).
fn row_to_run_info(row: &Row<'_>) -> rusqlite::Result<GridRunInfo> {
    Ok(GridRunInfo {
        llm_endpoint_id: row.get("llm_endpoint_id")?,
        pool_id: row.get("pool_id")?,
        model_label: row.get("model_label")?,
        tool_call_budget: row.get("tool_call_budget")?,
        template_name: row.get("template_name")?,
        context_mode: row.get("context_mode")?,
    })
}

/// The schema_v81 list of unsearched sources (NULL = none, or a run from before v81).
fn not_searched_from(row: &Row<'_>, col: &str) -> rusqlite::Result<Vec<NotSearchable>> {
    let Some(json) = row.get::<_, Option<String>>(col)? else { return Ok(Vec::new()) };
    serde_json::from_str(&json)
        .map_err(|e| rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(e)))
}

fn row_to_chat_result(row: &Row<'_>) -> rusqlite::Result<GridChatResult> {
    Ok(GridChatResult {
        id: row.get("id")?,
        run_id: row.get("run_id")?,
        row_uid: row.get("row_uid")?,
        row_ref_type: row.get("row_ref_type")?,
        row_ref_id: row.get("row_ref_id")?,
        prompt: row.get("prompt")?,
        columns_context: row.get("columns_context")?,
        retrieved_refs: row.get("retrieved_refs")?,
        response: row.get("response")?,
        status: row.get("status")?,
        error: row.get("error")?,
        prompt_snapshot: row.get("prompt_snapshot")?,
        row_source_text: row.get("row_source_text")?,
        cell_sources: row.get("cell_sources")?,
        updated_at: row.get("updated_at")?,
    })
}

impl Database {
    // --- chat results ------------------------------------------------------

    /// Insert or overwrite the chat cell for `(run_id, row)`.
    pub fn upsert_grid_chat_result(&self, r: &GridChatUpsert) -> Result<GridChatResult> {
        self.conn.execute(
            "INSERT INTO grid_chat_results
                (run_id, row_uid, row_ref_type, row_ref_id, prompt, columns_context,
                 retrieved_refs, response, status, error, prompt_snapshot, row_source_text, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, unixepoch())
             ON CONFLICT(run_id, row_uid) DO UPDATE SET
                row_ref_type = excluded.row_ref_type,
                row_ref_id = excluded.row_ref_id,
                prompt = excluded.prompt,
                columns_context = excluded.columns_context,
                retrieved_refs = excluded.retrieved_refs,
                response = excluded.response,
                status = excluded.status,
                error = excluded.error,
                prompt_snapshot = excluded.prompt_snapshot,
                row_source_text = excluded.row_source_text,
                cell_sources = NULL,
                updated_at = unixepoch()",
            params![
                r.run_id,
                r.row_uid,
                r.row_ref_type,
                r.row_ref_id,
                r.prompt,
                r.columns_context,
                r.retrieved_refs,
                r.response,
                r.status,
                r.error,
                r.prompt_snapshot,
                r.row_source_text,
            ],
        )?;
        Ok(self
            .conn
            .query_row(
                "SELECT * FROM grid_chat_results
                 WHERE run_id = ?1 AND row_uid = ?2",
                params![r.run_id, r.row_uid],
                row_to_chat_result,
            )?)
    }

    /// The answer (or error) of a row the run listed at its start (`queued`, `grid_run_info::mark_queued` in the app):
    /// written only while that row is still there. Deleting a collection takes the run's rows of its passages out
    /// (`delete_context`); an answer arriving later must not bring such a row back — it would name a passage that is
    /// gone, under a number SQLite gives again. False: the row was gone, nothing written.
    pub fn store_grid_row_result(&self, r: &GridChatUpsert) -> Result<bool> {
        let n = self.conn.execute(
            "UPDATE grid_chat_results SET
                row_ref_type = ?3, row_ref_id = ?4, prompt = ?5, columns_context = ?6, retrieved_refs = ?7,
                response = ?8, status = ?9, error = ?10, prompt_snapshot = ?11, row_source_text = ?12,
                cell_sources = NULL, updated_at = unixepoch()
             WHERE run_id = ?1 AND row_uid = ?2",
            params![
                r.run_id,
                r.row_uid,
                r.row_ref_type,
                r.row_ref_id,
                r.prompt,
                r.columns_context,
                r.retrieved_refs,
                r.response,
                r.status,
                r.error,
                r.prompt_snapshot,
                r.row_source_text,
            ],
        )?;
        Ok(n > 0)
    }

    /// Stores where the answer cells of `(run_id, row_uid)` came from (schema_v76); the next upsert of the row clears it.
    pub fn set_grid_cell_sources(&self, run_id: &str, row_uid: &str, cell_sources: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE grid_chat_results SET cell_sources = ?3 WHERE run_id = ?1 AND row_uid = ?2",
            params![run_id, row_uid, cell_sources],
        )?;
        Ok(())
    }

    /// Ends the rows of `run_id` that never reached a final status (`queued`, `retrieving`, `llm`) as
    /// errors with `message` — the run they belonged to is gone (process ended mid-run). Rows already
    /// done or failed stay as they are. Returns the number of rows changed.
    pub fn interrupt_open_grid_rows(&self, run_id: &str, message: &str) -> Result<usize> {
        Ok(self.conn.execute(
            "UPDATE grid_chat_results SET status = 'error', error = ?2, updated_at = unixepoch()
             WHERE run_id = ?1 AND status IN ('queued', 'retrieving', 'llm')",
            params![run_id, message],
        )?)
    }

    /// All chat cells for a run in the table's order: by passage number, and rows numbered downwards — a file's rows
    /// (-1, -2, …) and a paired device's passages (virtual ids, more negative further on) — by their distance from 0.
    pub fn list_grid_chat_results(&self, run_id: &str) -> Result<Vec<GridChatResult>> {
        let mut stmt = self.conn.prepare(
            "SELECT * FROM grid_chat_results WHERE run_id = ?1 ORDER BY abs(row_ref_id), row_ref_id",
        )?;
        let rows = stmt.query_map([run_id], row_to_chat_result)?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    pub fn count_grid_chat_results(&self, run_id: &str) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT COUNT(*) FROM grid_chat_results WHERE run_id = ?1",
            [run_id],
            |row| row.get(0),
        )?)
    }

    /// History entries, newest first (last change; `updated_at` counts whole seconds, so within one second the run
    /// whose rows came in later), each with the start settings from
    /// `grid_run_meta` (all `None` for runs without meta or from before v66).
    pub fn list_grid_runs(&self) -> Result<Vec<GridRun>> {
        let mut stmt = self.conn.prepare(
            "SELECT r.run_id, r.prompt, r.updated_at, m.llm_endpoint_id, m.pool_id, m.model_label,
                    m.tool_call_budget, m.template_name, m.context_mode
             FROM (SELECT run_id, MIN(prompt) AS prompt, MAX(updated_at) AS updated_at, MAX(rowid) AS started
                   FROM grid_chat_results GROUP BY run_id) r
             LEFT JOIN grid_run_meta m ON m.run_id = r.run_id
             ORDER BY r.updated_at DESC, r.started DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(GridRun {
                run_id: row.get("run_id")?,
                prompt: row.get("prompt")?,
                updated_at: row.get("updated_at")?,
                info: row_to_run_info(row)?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<Vec<_>>>()?)
    }

    /// Deletes `run_id`'s `grid_chat_results` rows whose `row_uid` is NOT in
    /// `keep_uids`. Used when overwriting a history-loaded run (`boundRunId` in
    /// GridTab.tsx): a re-run only re-sends the rows still present in the grid,
    /// so any row the user deleted locally before re-running would otherwise
    /// survive in the DB under the same `run_id` and reappear as an orphan on
    /// the next history load (see ISSUES.md "Grid-Run-Overwrite..."). Returns
    /// the number of deleted rows. Empty `keep_uids` prunes the whole run's
    /// results (but not `grid_run_meta` — mirrors `delete_grid_chat_run` only
    /// dropping meta when the run itself is deleted, not on a partial prune).
    pub fn prune_grid_run(&self, run_id: &str, keep_uids: &[String]) -> Result<usize> {
        if keep_uids.is_empty() {
            return Ok(self.conn.execute(
                "DELETE FROM grid_chat_results WHERE run_id = ?1",
                [run_id],
            )?);
        }
        let placeholders = std::iter::repeat_n("?", keep_uids.len())
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "DELETE FROM grid_chat_results WHERE run_id = ? AND row_uid NOT IN ({placeholders})"
        );
        let mut params_vec: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(1 + keep_uids.len());
        params_vec.push(&run_id);
        for uid in keep_uids {
            params_vec.push(uid);
        }
        Ok(self.conn.execute(&sql, params_vec.as_slice())?)
    }

    pub fn delete_grid_chat_run(&self, run_id: &str) -> Result<bool> {
        // Also drop the run's metadata row (system prompt) so deleting a run
        // leaves no orphan in `grid_run_meta`.
        self.conn.execute("DELETE FROM grid_run_meta WHERE run_id = ?1", [run_id])?;
        Ok(self.conn.execute(
            "DELETE FROM grid_chat_results WHERE run_id = ?1",
            [run_id],
        )? > 0)
    }

    // --- run metadata (AP7: system prompt stored once per run instead of
    // duplicated inside every row's `prompt_snapshot`) -----------------------

    pub fn upsert_grid_run_meta(&self, run_id: &str, system_prompt: &str, json_schema: Option<&str>) -> Result<()> {
        self.conn.execute(
            "INSERT INTO grid_run_meta (run_id, system_prompt, json_schema) VALUES (?1, ?2, ?3)
             ON CONFLICT(run_id) DO UPDATE SET
                system_prompt = excluded.system_prompt,
                json_schema = excluded.json_schema",
            params![run_id, system_prompt, json_schema],
        )?;
        Ok(())
    }

    pub fn grid_run_system_prompt(&self, run_id: &str) -> Result<Option<String>> {
        Ok(self.grid_run_meta(run_id)?.map(|m| m.system_prompt))
    }

    /// The run's stored system prompt + grid-profile JSON schema (the
    /// `{mode,fields}` string, `None` for plain-text profiles). Used by history
    /// loading to gate row explosion on the run's own mode. `None` for runs
    /// created before `grid_run_meta` existed.
    pub fn grid_run_meta(&self, run_id: &str) -> Result<Option<GridRunMeta>> {
        Ok(self
            .conn
            .query_row(
                "SELECT system_prompt, json_schema, llm_endpoint_id, pool_id, model_label,
                        tool_call_budget, template_name, context_mode, sources_not_searched
                 FROM grid_run_meta WHERE run_id = ?1",
                [run_id],
                |row| {
                    Ok(GridRunMeta {
                        system_prompt: row.get("system_prompt")?,
                        json_schema: row.get("json_schema")?,
                        info: row_to_run_info(row)?,
                        sources_not_searched: not_searched_from(row, "sources_not_searched")?,
                    })
                },
            )
            .optional()?)
    }

    /// Records the sources the run could not search (empty: all searchable). Call after
    /// `upsert_grid_run_meta`; a re-run under the same `run_id` overwrites the list.
    pub fn set_grid_run_not_searched(&self, run_id: &str, sources: &[NotSearchable]) -> Result<()> {
        let json = if sources.is_empty() { None } else { Some(serde_json::to_string(sources)?) };
        self.conn.execute(
            "UPDATE grid_run_meta SET sources_not_searched = ?2 WHERE run_id = ?1",
            params![run_id, json],
        )?;
        Ok(())
    }

    /// Whether a run with this id exists (stored rows or metadata).
    pub fn grid_run_exists(&self, run_id: &str) -> Result<bool> {
        Ok(self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM grid_run_meta WHERE run_id = ?1)
                 OR EXISTS(SELECT 1 FROM grid_chat_results WHERE run_id = ?1)",
            [run_id],
            |r| r.get(0),
        )?)
    }

    /// The run's settings key (schema_v83); `None` without meta row or for a run from before v83.
    pub fn grid_run_settings_key(&self, run_id: &str) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_row("SELECT settings_key FROM grid_run_meta WHERE run_id = ?1", [run_id], |r| r.get(0))
            .optional()?
            .flatten())
    }

    /// Stores the run's settings key. Call after `upsert_grid_run_meta` (no meta row: a no-op).
    pub fn set_grid_run_settings_key(&self, run_id: &str, key: &str) -> Result<()> {
        self.conn.execute("UPDATE grid_run_meta SET settings_key = ?2 WHERE run_id = ?1", params![run_id, key])?;
        Ok(())
    }

    /// Records how the run was started (model, agentic budget, template,
    /// context mode). Call after `upsert_grid_run_meta`; a re-run under the
    /// same `run_id` overwrites the previous values.
    pub fn set_grid_run_info(&self, run_id: &str, info: &GridRunInfo) -> Result<()> {
        self.conn.execute(
            "UPDATE grid_run_meta SET llm_endpoint_id = ?2, pool_id = ?3, model_label = ?4,
                    tool_call_budget = ?5, template_name = ?6, context_mode = ?7
             WHERE run_id = ?1",
            params![
                run_id,
                info.llm_endpoint_id,
                info.pool_id,
                info.model_label,
                info.tool_call_budget,
                info.template_name,
                info.context_mode
            ],
        )?;
        Ok(())
    }
}
