//! Cases and their items beyond the purchase ledger (schema_v92, plan 5.11/5.12): list, rename and delete cases, the
//! items of a case in their order, the report last written, the cases that show a proof (deleting a proof is refused
//! while one does) and the other stamped versions of a file (plan E14). Titles and what an item shows (`shown_enc`:
//! name, checksum, disclosed field groups as JSON, written by services `evidence/cases.rs`) are sealed with the fixed
//! evidence key; the associated data of an item names case and position, so a value copied to another item does not
//! open.
//!
//! Invariants: a file (hash, device, path) is in a case at most once, whichever of its proofs; positions only grow (a removed item leaves a gap, order stays);
//! deleting a case removes its items (cascade), never a proof.

use rusqlite::{params, OptionalExtension};

use super::evidence::{err, info, INFO_COLUMNS};
use super::models::{CaseItem, CaseRow, EvidenceInfo};
use super::{Database, Result};
use crate::evidence::keys::EvidenceKeys;

const CASE_COLUMNS: &str = "c.id, c.uuid, c.title_enc, c.key_gen, c.created_at, c.paid, c.report_path, c.report_at, c.report_lang,
    (SELECT COUNT(*) FROM evidence_case_items i WHERE i.case_id = c.id)";

type RawCase = (CaseRow, String, u32);

fn raw_case(r: &rusqlite::Row) -> rusqlite::Result<RawCase> {
    Ok((
        CaseRow {
            id: r.get(0)?,
            uuid: r.get(1)?,
            title: String::new(),
            created_at: r.get(4)?,
            paid: r.get(5)?,
            report_path: r.get(6)?,
            report_at: r.get(7)?,
            report_lang: r.get(8)?,
            items: r.get(9)?,
        },
        r.get(2)?,
        r.get(3)?,
    ))
}

fn open_case(keys: &EvidenceKeys, (mut c, enc, version): RawCase) -> Result<CaseRow> {
    c.title = keys.open(version, "evidence_cases", "title_enc", c.id, &enc).map_err(err)?;
    Ok(c)
}

/// The id in an item's associated data: case and position.
fn item_aad_id(case_id: i64, position: i64) -> i64 {
    case_id.wrapping_mul(1 << 32).wrapping_add(position)
}

impl Database {
    /// Every case, newest first, titles opened.
    pub fn evidence_cases(&self, keys: &EvidenceKeys) -> Result<Vec<CaseRow>> {
        let mut stmt = self.conn.prepare(&format!("SELECT {CASE_COLUMNS} FROM evidence_cases c ORDER BY c.id DESC"))?;
        let raw = stmt.query_map([], raw_case)?.collect::<rusqlite::Result<Vec<_>>>()?;
        raw.into_iter().map(|r| open_case(keys, r)).collect()
    }

    /// The case `uuid`, title opened.
    pub fn evidence_case(&self, keys: &EvidenceKeys, uuid: &str) -> Result<Option<CaseRow>> {
        let raw = self
            .conn
            .query_row(&format!("SELECT {CASE_COLUMNS} FROM evidence_cases c WHERE c.uuid = ?1"), [uuid], raw_case)
            .optional()?;
        raw.map(|r| open_case(keys, r)).transpose()
    }

    /// New title of case `uuid`; `false` if there is none.
    pub fn rename_evidence_case(&self, keys: &EvidenceKeys, uuid: &str, title: &str) -> Result<bool> {
        let Some(id) = self.case_id(uuid)? else { return Ok(false) };
        let (version, enc) = keys.seal("evidence_cases", "title_enc", id, title);
        self.conn.execute("UPDATE evidence_cases SET title_enc = ?1, key_gen = ?2 WHERE id = ?3", params![enc, version, id])?;
        Ok(true)
    }

    /// Deletes case `uuid` and its items (never a proof); `false` if there is none.
    pub fn delete_evidence_case(&self, uuid: &str) -> Result<bool> {
        Ok(self.conn.execute("DELETE FROM evidence_cases WHERE uuid = ?1", [uuid])? == 1)
    }

    /// The id of case `uuid`.
    pub fn case_id(&self, uuid: &str) -> Result<Option<i64>> {
        Ok(self.conn.query_row("SELECT id FROM evidence_cases WHERE uuid = ?1", [uuid], |r| r.get(0)).optional()?)
    }

    /// Records the report last written for case `uuid` (folder, time in ms, language).
    pub fn set_case_report(&self, uuid: &str, path: &str, at: i64, lang: &str) -> Result<bool> {
        Ok(self.conn.execute(
            "UPDATE evidence_cases SET report_path = ?1, report_at = ?2, report_lang = ?3 WHERE uuid = ?4",
            params![path, at, lang, uuid],
        )? == 1)
    }

    /// The items of case `case_id` in their order, `shown` opened.
    pub fn case_items(&self, keys: &EvidenceKeys, case_id: i64) -> Result<Vec<CaseItem>> {
        let mut stmt = self.conn.prepare(
            "SELECT position, evidence_id, remote_device, remote_evidence, shown_enc, hash_only, (SELECT key_gen FROM evidence_cases WHERE id = ?1)
             FROM evidence_case_items WHERE case_id = ?1 ORDER BY position",
        )?;
        let raw = stmt
            .query_map([case_id], |r| {
                Ok((
                    CaseItem {
                        position: r.get(0)?,
                        evidence_id: r.get(1)?,
                        remote_device: r.get(2)?,
                        remote_evidence: r.get(3)?,
                        shown: String::new(),
                        hash_only: r.get::<_, i64>(5)? != 0,
                    },
                    r.get::<_, String>(4)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        raw.into_iter()
            .map(|(mut item, enc)| {
                let (version, value) = split_version(&enc)?;
                item.shown = keys
                    .open(version, "evidence_case_items", "shown_enc", item_aad_id(case_id, item.position), value)
                    .map_err(err)?;
                Ok(item)
            })
            .collect()
    }

    /// Adds proof `evidence_id` to case `case_id` at the end; `None` when the case shows its file already
    /// ([`Self::case_item_showing_file`]).
    pub fn add_case_item(&self, keys: &EvidenceKeys, case_id: i64, evidence_id: i64, shown: &str, hash_only: bool) -> Result<Option<i64>> {
        self.in_savepoint("add_case_item", || {
            if self.case_item_showing_file(keys, case_id, evidence_id)?.is_some() {
                return Ok(None);
            }
            let position: i64 = self.conn.query_row(
                "SELECT COALESCE(MAX(position) + 1, 0) FROM evidence_case_items WHERE case_id = ?1",
                [case_id],
                |r| r.get(0),
            )?;
            self.conn.execute(
                "INSERT INTO evidence_case_items (case_id, evidence_id, shown_enc, hash_only, position) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![case_id, evidence_id, sealed(keys, case_id, position, shown), hash_only as i64, position],
            )?;
            Ok(Some(position))
        })
    }

    /// The position of the item of case `case_id` that shows the file of proof `evidence_id` already: that proof, or one
    /// of the same file — same hash, device and path (the path is sealed) — noted at another time, e.g. a copy in another
    /// collection noted a pass later (`enqueue`), or the file added again after its document was deleted.
    pub fn case_item_showing_file(&self, keys: &EvidenceKeys, case_id: i64, evidence_id: i64) -> Result<Option<i64>> {
        let same: Vec<(i64, i64)> = {
            let mut stmt = self.conn.prepare(
                "SELECT i.position, e.id FROM evidence_case_items i JOIN evidence e ON e.id = i.evidence_id JOIN evidence x ON x.id = ?2
                  WHERE i.case_id = ?1 AND e.sha256 = x.sha256 AND e.device_id = x.device_id ORDER BY i.position",
            )?;
            let rows = stmt.query_map(params![case_id, evidence_id], |r| Ok((r.get(0)?, r.get(1)?)))?;
            rows.collect::<rusqlite::Result<_>>()?
        };
        if let Some((position, _)) = same.iter().find(|(_, id)| *id == evidence_id) {
            return Ok(Some(*position));
        }
        if same.is_empty() {
            return Ok(None);
        }
        let path = self.evidence_row(keys, evidence_id)?.record.path;
        for (position, id) in same {
            if self.evidence_row(keys, id)?.record.path == path {
                return Ok(Some(position));
            }
        }
        Ok(None)
    }

    /// The file of the item at `position` is back in Matrix as `document`: its own row (the item's proof, with its
    /// earlier time) is linked to it, so the report finds the original again. Only when the item is of this device,
    /// its row has no document any more, `document` links row `evidence_id`, and that row is the same file (device,
    /// path, bytes: the item is the one [`Self::case_item_showing_file`] names). The item keeps its row, `shown` and
    /// options. `false` otherwise.
    pub fn reattach_case_item(&self, keys: &EvidenceKeys, case_id: i64, position: i64, evidence_id: i64, document: i64) -> Result<bool> {
        self.in_savepoint("reattach_case_item", || {
            let item: Option<Option<i64>> = self
                .conn
                .query_row("SELECT evidence_id FROM evidence_case_items WHERE case_id = ?1 AND position = ?2", params![case_id, position], |r| r.get(0))
                .optional()?;
            let Some(Some(own)) = item else { return Ok(false) };
            let (linked, own_linked): (bool, bool) = self.conn.query_row(
                "SELECT EXISTS (SELECT 1 FROM evidence_documents WHERE evidence_id = ?1 AND document_id = ?2),
                        EXISTS (SELECT 1 FROM evidence_documents WHERE evidence_id = ?3)",
                params![evidence_id, document, own],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?;
            if !linked || own_linked || self.case_item_showing_file(keys, case_id, evidence_id)? != Some(position) {
                return Ok(false);
            }
            self.conn.execute("INSERT INTO evidence_documents (evidence_id, document_id) VALUES (?1, ?2)", params![own, document])?;
            self.conn.execute(
                "UPDATE evidence SET context_id = COALESCE(context_id, (SELECT context_id FROM documents WHERE id = ?1)) WHERE id = ?2",
                params![document, own],
            )?;
            Ok(true)
        })
    }

    /// Adds proof `remote_evidence` of the paired device `remote_device` to case `case_id` at the end (plan 5.15: an
    /// item of another device, fetched for the report); `None` when the case shows it already. The proof stays on that
    /// device; `shown` is what this device was told about it and checks again when it fetches.
    pub fn add_remote_case_item(&self, keys: &EvidenceKeys, case_id: i64, remote_device: &str, remote_evidence: i64, shown: &str) -> Result<Option<i64>> {
        self.in_savepoint("add_remote_case_item", || {
            let known: bool = self.conn.query_row(
                "SELECT EXISTS (SELECT 1 FROM evidence_case_items WHERE case_id = ?1 AND remote_device = ?2 AND remote_evidence = ?3)",
                params![case_id, remote_device, remote_evidence],
                |r| r.get(0),
            )?;
            if known {
                return Ok(None);
            }
            let position: i64 = self.conn.query_row(
                "SELECT COALESCE(MAX(position) + 1, 0) FROM evidence_case_items WHERE case_id = ?1",
                [case_id],
                |r| r.get(0),
            )?;
            self.conn.execute(
                "INSERT INTO evidence_case_items (case_id, remote_device, remote_evidence, shown_enc, hash_only, position) VALUES (?1, ?2, ?3, ?4, 0, ?5)",
                params![case_id, remote_device, remote_evidence, sealed(keys, case_id, position, shown), position],
            )?;
            Ok(Some(position))
        })
    }

    /// New `shown` and `hash_only` of an item; `false` if there is none at `position`.
    pub fn update_case_item(&self, keys: &EvidenceKeys, case_id: i64, position: i64, shown: &str, hash_only: bool) -> Result<bool> {
        Ok(self.conn.execute(
            "UPDATE evidence_case_items SET shown_enc = ?1, hash_only = ?2 WHERE case_id = ?3 AND position = ?4",
            params![sealed(keys, case_id, position, shown), hash_only as i64, case_id, position],
        )? == 1)
    }

    /// Removes the item at `position` (the proof stays).
    pub fn remove_case_item(&self, case_id: i64, position: i64) -> Result<bool> {
        Ok(self.conn.execute("DELETE FROM evidence_case_items WHERE case_id = ?1 AND position = ?2", params![case_id, position])? == 1)
    }

    /// Titles of the cases that show proof `evidence_id` (why deleting it is refused).
    pub fn cases_with_evidence(&self, keys: &EvidenceKeys, evidence_id: i64) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {CASE_COLUMNS} FROM evidence_cases c
             WHERE EXISTS (SELECT 1 FROM evidence_case_items i WHERE i.case_id = c.id AND i.evidence_id = ?1) ORDER BY c.id"
        ))?;
        let raw = stmt.query_map([evidence_id], raw_case)?.collect::<rusqlite::Result<Vec<_>>>()?;
        raw.into_iter().map(|r| open_case(keys, r).map(|c| c.title)).collect()
    }

    /// The other versions of the file of proof `id` along its version chain (`superseded_by`, both ways), oldest
    /// first, without `id` itself (plan E14: the report names the other stamped versions).
    pub fn evidence_versions(&self, id: i64) -> Result<Vec<EvidenceInfo>> {
        let mut stmt = self.conn.prepare(&format!(
            "WITH RECURSIVE later(id) AS (SELECT superseded_by FROM evidence WHERE id = ?1 AND superseded_by IS NOT NULL
                 UNION SELECT e.superseded_by FROM evidence e JOIN later l ON e.id = l.id WHERE e.superseded_by IS NOT NULL),
             earlier(id) AS (SELECT id FROM evidence WHERE superseded_by = ?1
                 UNION SELECT e.id FROM evidence e JOIN earlier p ON e.superseded_by = p.id)
             SELECT {INFO_COLUMNS} FROM evidence e WHERE e.id IN (SELECT id FROM later UNION SELECT id FROM earlier) AND e.id <> ?1 ORDER BY e.id"
        ))?;
        let rows = stmt.query_map([id], info)?.collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }
}

/// An item's `shown_enc`: the key version, a colon, the sealed value (items carry no `key_gen` column of their own).
pub(super) fn sealed(keys: &EvidenceKeys, case_id: i64, position: i64, shown: &str) -> String {
    let (version, enc) = keys.seal("evidence_case_items", "shown_enc", item_aad_id(case_id, position), shown);
    format!("{version}:{enc}")
}

fn split_version(stored: &str) -> Result<(u32, &str)> {
    let (v, rest) = stored.split_once(':').ok_or_else(|| err("case item without key version"))?;
    Ok((v.parse().map_err(|_| err("case item without key version"))?, rest))
}
