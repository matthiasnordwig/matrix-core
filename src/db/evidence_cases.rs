//! CRUD for `evidence_cases` (schema_v92) as far as the purchase ledger needs it (`handbuch/kauf.md`): a case by its
//! UUID with its paid fields, all cases, saving the paid fields; the author's note (schema_v93). Title and note are
//! sealed with the fixed evidence key; the paid fields stay open (the receipt is Apple's signed JWS, checked again
//! wherever it is used). Items, reports, listing: `evidence_case_items.rs`.

use rusqlite::{params, OptionalExtension};

use super::evidence::err;
use super::models::{CaseNote, CasePaidRow};
use super::{Database, Result};
use crate::evidence::keys::EvidenceKeys;

const PAID_COLUMNS: &str = "uuid, paid, transaction_id, receipt, paid_at, paid_items, refunded_transactions";

fn paid_row(r: &rusqlite::Row) -> rusqlite::Result<(CasePaidRow, Option<String>, String)> {
    Ok((
        CasePaidRow {
            uuid: r.get(0)?,
            paid: r.get(1)?,
            transaction_id: r.get(2)?,
            receipt: r.get(3)?,
            paid_at_ms: r.get(4)?,
            paid_items: Vec::new(),
            refunded_transactions: Vec::new(),
        },
        r.get(5)?,
        r.get(6)?,
    ))
}

fn with_lists((mut c, items, refunded): (CasePaidRow, Option<String>, String)) -> Result<CasePaidRow> {
    c.paid_items = match items {
        Some(t) => serde_json::from_str(&t)?,
        None => Vec::new(),
    };
    c.refunded_transactions = serde_json::from_str(&refunded)?;
    Ok(c)
}

impl Database {
    /// Creates a case (`title` sealed); its id.
    pub fn create_evidence_case(&self, keys: &EvidenceKeys, uuid: &str, title: &str, created_at: i64) -> Result<i64> {
        self.in_savepoint("create_case", || {
            self.conn.execute(
                "INSERT INTO evidence_cases (uuid, title_enc, created_at, key_gen) VALUES (?1, '', ?2, ?3)",
                params![uuid, created_at, keys.current()],
            )?;
            let id = self.conn.last_insert_rowid();
            let (version, enc) = keys.seal("evidence_cases", "title_enc", id, title);
            self.conn.execute("UPDATE evidence_cases SET title_enc = ?1, key_gen = ?2 WHERE id = ?3", params![enc, version, id])?;
            Ok(id)
        })
    }

    /// The paid fields of the case `uuid`.
    pub fn case_paid(&self, uuid: &str) -> Result<Option<CasePaidRow>> {
        let raw = self
            .conn
            .query_row(&format!("SELECT {PAID_COLUMNS} FROM evidence_cases WHERE uuid = ?1"), [uuid], paid_row)
            .optional()?;
        raw.map(with_lists).transpose()
    }

    /// The paid fields of every case, oldest first.
    pub fn cases_paid(&self) -> Result<Vec<CasePaidRow>> {
        let mut stmt = self.conn.prepare(&format!("SELECT {PAID_COLUMNS} FROM evidence_cases ORDER BY id"))?;
        let raw = stmt.query_map([], paid_row)?.collect::<rusqlite::Result<Vec<_>>>()?;
        raw.into_iter().map(with_lists).collect()
    }

    /// Saves the paid fields of an existing case; `false` if there is none with this UUID (the ledger binds only to
    /// cases on this device). `refunded_transactions` only grows: entries stored before are kept.
    pub fn save_case_paid(&self, c: &CasePaidRow) -> Result<bool> {
        self.in_savepoint("save_case_paid", || {
            let Some(before) = self.case_paid(&c.uuid)? else { return Ok(false) };
            let mut refunded = before.refunded_transactions;
            for t in &c.refunded_transactions {
                if !refunded.contains(t) {
                    refunded.push(t.clone());
                }
            }
            self.conn.execute(
                "UPDATE evidence_cases SET paid = ?1, transaction_id = ?2, receipt = ?3, paid_at = ?4, paid_items = ?5,
                     refunded_transactions = ?6 WHERE uuid = ?7",
                params![
                    c.paid,
                    c.transaction_id,
                    c.receipt,
                    c.paid_at_ms,
                    serde_json::to_string(&c.paid_items)?,
                    serde_json::to_string(&refunded)?,
                    c.uuid
                ],
            )?;
            Ok(true)
        })
    }

    /// The author's note of case `uuid` (empty without one); `None` if there is no such case.
    pub fn case_note(&self, keys: &EvidenceKeys, uuid: &str) -> Result<Option<CaseNote>> {
        let raw: Option<(i64, Option<String>, Option<i64>)> = self
            .conn
            .query_row("SELECT id, note_enc, note_at FROM evidence_cases WHERE uuid = ?1", [uuid], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .optional()?;
        let Some((id, enc, at)) = raw else { return Ok(None) };
        let Some(stored) = enc else { return Ok(Some(CaseNote::default())) };
        let (version, value) = stored.split_once(':').ok_or_else(|| err("case note without key version"))?;
        let version = version.parse().map_err(|_| err("case note without key version"))?;
        let text = keys.open(version, "evidence_cases", "note_enc", id, value).map_err(err)?;
        Ok(Some(CaseNote { text, at }))
    }

    /// Sets the note of case `uuid`, changed at `at` (ms); an empty `text` removes it (and its time). `false` if
    /// there is no such case.
    pub fn set_case_note(&self, keys: &EvidenceKeys, uuid: &str, text: &str, at: i64) -> Result<bool> {
        let Some(id) = self.case_id(uuid)? else { return Ok(false) };
        let (enc, at) = if text.is_empty() {
            (None, None)
        } else {
            let (version, enc) = keys.seal("evidence_cases", "note_enc", id, text);
            (Some(format!("{version}:{enc}")), Some(at))
        };
        self.conn.execute("UPDATE evidence_cases SET note_enc = ?1, note_at = ?2 WHERE id = ?3", params![enc, at, id])?;
        Ok(true)
    }

}
