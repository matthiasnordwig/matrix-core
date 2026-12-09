//! Row types of the timestamp proofs (schema_v92/v93, `evidence.rs`, `evidence_rounds.rs`, `evidence_cases.rs`).
//! Encrypted columns appear here opened; the database layer seals and opens them with the caller's
//! [`crate::evidence::keys::EvidenceKeys`].

use std::collections::BTreeMap;

use crate::evidence::fields::Row;

/// Why a file version was stamped (`evidence.why`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceWhy {
    /// Already in Matrix when stamping was switched on.
    Existing,
    New,
    Changed,
    /// Taken in Matrix (camera, recording).
    Capture,
}

impl EvidenceWhy {
    pub fn as_str(self) -> &'static str {
        match self {
            EvidenceWhy::Existing => "existing",
            EvidenceWhy::New => "new",
            EvidenceWhy::Changed => "changed",
            EvidenceWhy::Capture => "capture",
        }
    }
}

/// A file version to stamp.
#[derive(Debug, Clone)]
pub struct NewEvidence {
    pub row: Row,
    pub document_id: Option<i64>,
    pub context_id: Option<i64>,
    pub root_id: Option<i64>,
    pub why: EvidenceWhy,
    /// Device time in ms (a statement; the date comes from the block).
    pub seen_at: i64,
}

/// The open columns of an `evidence` row.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct EvidenceInfo {
    pub id: i64,
    pub sha256: String,
    pub byte_size: i64,
    pub device_id: String,
    pub document_id: Option<i64>,
    pub context_id: Option<i64>,
    pub superseded_by: Option<i64>,
    pub why: String,
    pub seen_at: i64,
    /// open | sent | stamped
    pub state: String,
}

/// A round to record: its root, the calendars' answers and each row's path to the root.
#[derive(Debug, Clone)]
pub struct NewRound {
    pub root: [u8; 32],
    pub sent_at: i64,
    /// Calendar address → its timestamp from the root (`ots::Timestamp::to_bytes`).
    pub calendars: BTreeMap<String, Vec<u8>>,
    /// Evidence id → path from the row's root to the round's root (`ots::encode_ops`).
    pub paths: Vec<(i64, Vec<u8>)>,
}

/// A stored round, calendars opened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StampRound {
    pub id: i64,
    pub root: [u8; 32],
    pub leaves: i64,
    pub sent_at: i64,
    pub calendars: BTreeMap<String, Vec<u8>>,
    /// pending | confirming | complete | failed
    pub state: String,
    /// The blocks its calendars confirmed in (`stamp_round_blocks`), lowest first.
    pub blocks: Vec<RoundBlock>,
    pub confirmed_by: i64,
    pub checked_at: Option<i64>,
    pub tries: i64,
}

/// The open columns of a round (what `evidence_status` may read without a key).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoundInfo {
    pub id: i64,
    pub sent_at: i64,
    pub state: String,
    pub blocks: Vec<RoundBlock>,
    pub confirmed_by: i64,
}

/// A block a round's calendar confirmed in: header and, once there, the 11 following headers (open, public data).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoundBlock {
    pub height: u32,
    pub header: Vec<u8>,
    pub follow: Option<Vec<u8>>,
}

/// Counts for the status line and `evidence_status`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct EvidenceCounts {
    pub open: i64,
    pub sent: i64,
    pub stamped: i64,
    /// Rounds still waiting for a calendar or the following blocks.
    pub rounds_waiting: i64,
    /// When the oldest of them was sent (unix seconds): how long our own rounds take to confirm (release check R9).
    pub oldest_waiting_at: Option<i64>,
    /// Rounds given up (no calendar confirmed within 14 days); their rows went back to open.
    pub rounds_failed: i64,
}

/// The paid fields of a case (`evidence_cases`), the purchase ledger's row: its purchases each on their own (v96).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CasePaidRow {
    pub uuid: String,
    pub purchases: Vec<CasePurchaseRow>,
    pub refunded_transactions: Vec<String>,
}

/// One purchase of a case (`evidence_cases.purchases`, JSON).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CasePurchaseRow {
    /// single | subscription | device; `None` = refunded (the receipt stays).
    pub kind: Option<String>,
    pub transaction_id: String,
    /// The receipt (Apple's signed JWS).
    pub receipt: String,
    /// Signed purchase date (ms).
    pub paid_at: Option<i64>,
    /// SHA-256 of the files this purchase paid.
    #[serde(default)]
    pub items: Vec<String>,
}

impl CasePaidRow {
    /// `evidence_cases.paid`, the summary for lists: a single or a device purchase still paying first (it goes with
    /// the case), else a subscription, else none.
    pub fn summary(&self) -> Option<&str> {
        let paying = |k: &str| self.purchases.iter().any(|p| p.kind.as_deref() == Some(k));
        ["single", "device", "subscription"].into_iter().find(|k| paying(k))
    }
}

/// A file with a hash and no proof yet (`Database::evidence_candidates`): a place of a document or a hashed file
/// without reader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvidenceCandidate {
    pub document_id: Option<i64>,
    pub context_id: i64,
    pub root_id: Option<i64>,
    pub path: String,
    pub sha256: String,
    pub byte_size: i64,
}

/// A row no document links to (`Database::unlinked_evidence`): its document was deleted, e.g. with the leftovers of a
/// folder update that was cut off; the path is opened from its record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnlinkedEvidence {
    pub id: i64,
    pub sha256: String,
    pub path: String,
}

/// A case with its title opened (`evidence_cases`, `evidence_case_items.rs`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct CaseRow {
    pub id: i64,
    pub uuid: String,
    pub title: String,
    pub created_at: i64,
    /// NULL | single | subscription | device
    pub paid: Option<String>,
    /// Folder of the report last written, its time (ms) and language.
    pub report_path: Option<String>,
    pub report_at: Option<i64>,
    pub report_lang: Option<String>,
    /// Number of items.
    pub items: i64,
}

/// The author's note of a case (schema_v93), opened: free text, empty = none; `at` its last change (ms).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct CaseNote {
    pub text: String,
    pub at: Option<i64>,
}

/// One item of a case; `shown` opened (JSON written by services `evidence/cases.rs`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaseItem {
    pub position: i64,
    pub evidence_id: Option<i64>,
    pub remote_device: Option<String>,
    pub remote_evidence: Option<i64>,
    pub shown: String,
    /// Only the checksum, without the file (data of other people, plan §7).
    pub hash_only: bool,
}

/// A round as received: its root, size, when it was sent and the calendars’ answers (blocks follow with `update_round`).
#[derive(Debug, Clone)]
pub struct ReceivedRound {
    pub root: [u8; 32],
    pub leaves: i64,
    pub sent_at: i64,
    pub calendars: BTreeMap<String, Vec<u8>>,
}

/// A row as received, after its proof checked.
#[derive(Debug, Clone)]
pub struct ReceivedEvidence<'a> {
    pub row: &'a Row,
    pub document_id: Option<i64>,
    pub context_id: Option<i64>,
    /// existing | new | changed | capture (checked by the caller)
    pub why: &'a str,
    pub seen_at: i64,
    /// A row known here is linked to `document_id` as well (a collection's bundle: the same file in that collection);
    /// otherwise only while no document links it (a restored backup finds its document by the checksum alone, which
    /// may be a copy at another path).
    pub link_known: bool,
}
