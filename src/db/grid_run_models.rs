//! Row types of a grid run's history entry (`grid_chat_results` grouped by
//! run, plus its once-per-run `grid_run_meta` row) and a collection's stamp in the
//! key of the Tables search memory (`grid_search_cache.rs`). Split from `models.rs`
//! (which re-exports them) to keep that file under its size cap.

use serde::{Deserialize, Serialize};

/// How a run was started (schema_v66): model selection, agentic budget,
/// template, context mode. Every field is `None` for runs created before v66;
/// serialized flat into `GridRun`/`GridRunMeta`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GridRunInfo {
    #[serde(default)]
    pub llm_endpoint_id: Option<i64>,
    #[serde(default)]
    pub pool_id: Option<i64>,
    /// Endpoint/pool name at run time — survives deleting the endpoint.
    #[serde(default)]
    pub model_label: Option<String>,
    /// 0 = classic retrieval, > 0 = agentic tool loop with this budget.
    #[serde(default)]
    pub tool_call_budget: Option<i64>,
    #[serde(default)]
    pub template_name: Option<String>,
    #[serde(default)]
    pub context_mode: Option<String>,
}

/// One history entry: a run's first prompt, last update and start settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridRun {
    pub run_id: String,
    pub prompt: String,
    pub updated_at: i64,
    #[serde(flatten)]
    pub info: GridRunInfo,
}

/// Per-run metadata stored once (not per row): the system prompt and the
/// grid-profile JSON schema the run was created with (`{mode,fields}` string,
/// `None` for plain-text profiles). Lets history loading gate row explosion on
/// the run's own mode instead of the currently selected profile; `info` lets
/// it restore the model selection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GridRunMeta {
    pub system_prompt: String,
    pub json_schema: Option<String>,
    #[serde(flatten)]
    pub info: GridRunInfo,
    /// Sources the run could not search (schema_v81); empty for runs from before v81.
    #[serde(default)]
    pub sources_not_searched: Vec<NotSearchable>,
}

/// A collection a search cannot find everything in, and why: `partly_indexed` (a job runs for it and part of it
/// has vectors: searched, `percent` done), `indexing` (a job runs, nothing has vectors yet), `no_documents` (nothing
/// added yet), `not_indexed` (split but not embedded, no search model bound, indexing failed or the search model
/// changed). Decided by services `commands/source_readiness.rs`; a grid run keeps its list
/// (`grid_run_meta.sources_not_searched`; lists from before `partly_indexed` name such a source `indexing`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotSearchable {
    pub id: i64,
    pub name: String,
    pub reason: String,
    /// `partly_indexed`: how far its run is (0..100), when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub percent: Option<u8>,
}

/// A collection's part of the key of the Tables search memory (schema_v80): its id,
/// `contexts.search_version` and embedding model (`grid_search_cache.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SearchStamp {
    pub context_id: i64,
    pub search_version: i64,
    pub embedding_model_id: Option<i64>,
}
