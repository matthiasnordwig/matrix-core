//! Row types of the disk sources of a collection (schema_v71/v91, `source_files.rs`, `source_roots.rs`,
//! `hashed_files.rs`): which files and folders a collection reads from (the stand-alone MCP program's
//! `add_files` or a folder added in the app), and what each file looked like then. Re-exported from
//! `models.rs` (a file of its own only because `models.rs` sits at its line cap).

use serde::{Deserialize, Serialize};

/// A file or folder a collection reads from (canonical path; on Windows network drives as UNC).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRoot {
    #[serde(default)]
    pub id: i64,
    pub context_id: i64,
    pub path: String,
    pub is_dir: bool,
    pub recursive: bool,
    /// Last comparison with the disk (unix seconds); `None` = never.
    pub checked_at: Option<i64>,
    /// [`ROOT_ORIGIN_MCP`] or [`ROOT_ORIGIN_APP`].
    #[serde(default)]
    pub origin: String,
    /// Bookmark with the sandbox right (Apple); never serialised (it leaves the device in no answer).
    #[serde(skip)]
    pub access: Option<Vec<u8>>,
    /// Patterns the walk leaves out (services `commands/folders/excludes.rs`).
    #[serde(default)]
    pub excludes: Vec<String>,
    /// One of the `ROOT_STATE_*` values.
    #[serde(default)]
    pub state: String,
    /// The drive it lay on when added; `None` = unknown.
    #[serde(default)]
    pub volume: Option<String>,
    /// Last time every file of it was read (unix seconds).
    #[serde(default)]
    pub complete_at: Option<i64>,
    /// Files no reader understands still get their hash (`hashed_files`).
    #[serde(default)]
    pub stamp_unreadable: bool,
    /// Cloud placeholders are downloaded to be read (off: they stay "in the cloud").
    #[serde(default)]
    pub cloud_download: bool,
}

/// The column defaults of schema_v91: a stand-alone program's root, active, hashing files no reader understands.
impl Default for SourceRoot {
    fn default() -> Self {
        SourceRoot {
            id: 0,
            context_id: 0,
            path: String::new(),
            is_dir: true,
            recursive: true,
            checked_at: None,
            origin: ROOT_ORIGIN_MCP.into(),
            access: None,
            excludes: Vec::new(),
            state: ROOT_STATE_ACTIVE.into(),
            volume: None,
            complete_at: None,
            stamp_unreadable: true,
            cloud_download: false,
        }
    }
}

pub const ROOT_ORIGIN_MCP: &str = "mcp";
pub const ROOT_ORIGIN_APP: &str = "app";
pub const ROOT_STATE_ACTIVE: &str = "active";
pub const ROOT_STATE_PAUSED: &str = "paused";
pub const ROOT_STATE_OFFLINE: &str = "offline";
pub const ROOT_STATE_NO_ACCESS: &str = "no_access";

/// A file of a folder without a document (no reader for its format): only its hash is kept (schema_v91).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HashedFile {
    pub context_id: i64,
    pub root_id: Option<i64>,
    pub path: String,
    pub byte_size: i64,
    pub mtime_ns: i64,
    pub sha256: String,
    pub missing_since: Option<i64>,
}

/// The file a document was read from, as it was when read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceFile {
    pub document_id: i64,
    pub context_id: i64,
    /// Canonical path.
    pub path: String,
    pub byte_size: i64,
    /// Modification time in nanoseconds since the Unix epoch.
    pub mtime_ns: i64,
    /// SHA-256 of the file's bytes, lower-case hex.
    pub sha256: String,
    /// Unix seconds of the check that first found the file gone; `None` = present.
    pub missing_since: Option<i64>,
}
