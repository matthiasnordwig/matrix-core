//! CRUD for `stamp_rounds` and `evidence_proofs` (schema_v92): a round is recorded in one step after the calendars
//! answered (a crash before leaves its rows open, which does no harm, plan 5.8); its state moves on as calendars are
//! upgraded and blocks checked (`complete` marks its rows stamped). The calendars' answers and each row's path are
//! sealed with the fixed evidence key; block headers stay open (they are public and checked again on every read).

use std::collections::BTreeMap;

use rusqlite::{params, OptionalExtension};

use super::evidence::err;
use super::models::{NewRound, RoundInfo, StampRound};
use super::{CoreError, Database, Result};
use crate::evidence::fields::hex;
use crate::evidence::keys::EvidenceKeys;

const ROUND_COLUMNS: &str = "id, root, leaves, sent_at, calendars_enc, state, block_height, block_header, follow_headers,
    confirmed_by, checked_at, tries, key_gen";

fn calendars_text(c: &BTreeMap<String, Vec<u8>>) -> String {
    let m: BTreeMap<&str, String> = c.iter().map(|(k, v)| (k.as_str(), hex(v))).collect();
    serde_json::to_string(&m).expect("map of strings")
}

fn read_calendars(text: &str) -> Result<BTreeMap<String, Vec<u8>>> {
    let m: BTreeMap<String, String> = serde_json::from_str(text)?;
    m.into_iter()
        .map(|(k, v)| {
            let bytes = (0..v.len() / 2)
                .map(|i| v.get(2 * i..2 * i + 2).and_then(|h| u8::from_str_radix(h, 16).ok()))
                .collect::<Option<Vec<u8>>>()
                .filter(|_| v.len() % 2 == 0)
                .ok_or_else(|| err("calendar answer is no hex"))?;
            Ok((k, bytes))
        })
        .collect()
}

impl Database {
    /// Records a round the calendars answered: the round with their answers, each row's path, the rows `sent`
    /// (rows already sent stay so: a second round after 48 h). One savepoint.
    pub fn record_round(&self, keys: &EvidenceKeys, r: &NewRound) -> Result<i64> {
        self.in_savepoint("record_round", || {
            self.conn.execute(
                "INSERT INTO stamp_rounds (root, leaves, sent_at, calendars_enc, state, key_gen) VALUES (?1, ?2, ?3, '', 'pending', ?4)",
                params![r.root.as_slice(), r.paths.len() as i64, r.sent_at, keys.current()],
            )?;
            let id = self.conn.last_insert_rowid();
            let (version, cal) = keys.seal("stamp_rounds", "calendars_enc", id, &calendars_text(&r.calendars));
            self.conn.execute("UPDATE stamp_rounds SET calendars_enc = ?1, key_gen = ?2 WHERE id = ?3", params![cal, version, id])?;
            for (evidence_id, path) in &r.paths {
                // the proof's id in the associated data: round and row (the composite key)
                let (version, enc) = keys.seal("evidence_proofs", "proof_enc", proof_aad_id(*evidence_id, id), &hex(path));
                self.conn.execute(
                    "INSERT INTO evidence_proofs (evidence_id, round_id, proof_enc, key_gen) VALUES (?1, ?2, ?3, ?4)",
                    params![evidence_id, id, enc, version],
                )?;
                self.conn.execute("UPDATE evidence SET state = 'sent' WHERE id = ?1 AND state = 'open'", [evidence_id])?;
            }
            Ok(id)
        })
    }

    /// Rounds still waiting for a calendar or blocks, oldest first.
    pub fn rounds_waiting(&self, keys: &EvidenceKeys) -> Result<Vec<StampRound>> {
        self.rounds_where(keys, "state IN ('pending', 'confirming')")
    }

    /// Rounds to ask the calendars again: waiting ones, and complete ones with fewer than two confirming calendars
    /// sent at or after `since` (unix s; plan 5.9: upgrading goes on until two calendars confirmed, for 14 days).
    pub fn rounds_to_upgrade(&self, keys: &EvidenceKeys, since: i64) -> Result<Vec<StampRound>> {
        self.rounds_where(
            keys,
            &format!("state IN ('pending', 'confirming') OR (state = 'complete' AND confirmed_by < 2 AND sent_at >= {since})"),
        )
    }

    /// One round, calendars opened.
    pub fn stamp_round(&self, keys: &EvidenceKeys, id: i64) -> Result<StampRound> {
        self.rounds_where(keys, &format!("id = {id}"))?
            .pop()
            .ok_or_else(|| CoreError::NotFound(format!("stamp round {id}")))
    }

    fn rounds_where(&self, keys: &EvidenceKeys, cond: &str) -> Result<Vec<StampRound>> {
        let mut stmt = self.conn.prepare(&format!("SELECT {ROUND_COLUMNS} FROM stamp_rounds WHERE {cond} ORDER BY id"))?;
        let raw = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, Vec<u8>>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, i64>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, Option<u32>>(6)?,
                    r.get::<_, Option<Vec<u8>>>(7)?,
                    r.get::<_, Option<Vec<u8>>>(8)?,
                    r.get::<_, i64>(9)?,
                    r.get::<_, Option<i64>>(10)?,
                    r.get::<_, i64>(11)?,
                    r.get::<_, u32>(12)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        raw.into_iter()
            .map(|(id, root, leaves, sent_at, cal, state, block_height, block_header, follow_headers, confirmed_by, checked_at, tries, version)| {
                let text = keys.open(version, "stamp_rounds", "calendars_enc", id, &cal).map_err(err)?;
                Ok(StampRound {
                    id,
                    root: root.as_slice().try_into().map_err(|_| err("round root is not 32 bytes"))?,
                    leaves,
                    sent_at,
                    calendars: read_calendars(&text)?,
                    state,
                    block_height,
                    block_header,
                    follow_headers,
                    confirmed_by,
                    checked_at,
                    tries,
                })
            })
            .collect()
    }

    /// Writes a round's progress back (calendars after an upgrade, block, state). `complete` marks its rows stamped.
    pub fn update_round(&self, keys: &EvidenceKeys, r: &StampRound) -> Result<()> {
        self.in_savepoint("update_round", || {
            let (version, cal) = keys.seal("stamp_rounds", "calendars_enc", r.id, &calendars_text(&r.calendars));
            self.conn.execute(
                "UPDATE stamp_rounds SET calendars_enc = ?1, key_gen = ?2, state = ?3, block_height = ?4, block_header = ?5,
                     follow_headers = ?6, confirmed_by = ?7, checked_at = ?8, tries = ?9 WHERE id = ?10",
                params![cal, version, r.state, r.block_height, r.block_header, r.follow_headers, r.confirmed_by, r.checked_at, r.tries, r.id],
            )?;
            if r.state == "complete" {
                self.conn.execute(
                    "UPDATE evidence SET state = 'stamped'
                     WHERE state <> 'stamped' AND id IN (SELECT evidence_id FROM evidence_proofs WHERE round_id = ?1)",
                    [r.id],
                )?;
            }
            Ok(())
        })
    }

    /// The rounds a row is in, each with the row's path to the round's root (opened).
    pub fn proofs_of(&self, keys: &EvidenceKeys, evidence_id: i64) -> Result<Vec<(StampRound, Vec<u8>)>> {
        let mut stmt = self.conn.prepare("SELECT round_id, proof_enc, key_gen FROM evidence_proofs WHERE evidence_id = ?1 ORDER BY round_id")?;
        let rows = stmt
            .query_map([evidence_id], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?, r.get::<_, u32>(2)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows.into_iter()
            .map(|(round_id, enc, version)| {
                let text = keys.open(version, "evidence_proofs", "proof_enc", proof_aad_id(evidence_id, round_id), &enc).map_err(err)?;
                let path = (0..text.len() / 2)
                    .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).ok())
                    .collect::<Option<Vec<u8>>>()
                    .ok_or_else(|| err("stored path is no hex"))?;
                Ok((self.stamp_round(keys, round_id)?, path))
            })
            .collect()
    }

    /// Rows sent once, whose only round is still waiting for a calendar after `before` (unix s): they go into the
    /// next round as well (plan 5.9, 48 h).
    pub fn evidence_for_second_round(&self, before: i64) -> Result<Vec<i64>> {
        let mut stmt = self.conn.prepare(
            "SELECT e.id FROM evidence e JOIN evidence_proofs p ON p.evidence_id = e.id JOIN stamp_rounds s ON s.id = p.round_id
             WHERE e.state = 'sent' GROUP BY e.id
             HAVING COUNT(*) = 1 AND MAX(s.sent_at) < ?1 AND MAX(s.state) = 'pending' ORDER BY e.id",
        )?;
        let ids = stmt.query_map([before], |r| r.get(0))?.collect::<rusqlite::Result<Vec<i64>>>()?;
        Ok(ids)
    }

    /// Open columns of the rounds a row is in (status without a key: `evidence_status` of the stand-alone program).
    pub fn round_infos_of(&self, evidence_id: i64) -> Result<Vec<RoundInfo>> {
        let mut stmt = self.conn.prepare(
            "SELECT s.id, s.sent_at, s.state, s.block_height, s.block_header, s.follow_headers, s.confirmed_by
             FROM stamp_rounds s JOIN evidence_proofs p ON p.round_id = s.id WHERE p.evidence_id = ?1 ORDER BY s.id",
        )?;
        let rows = stmt
            .query_map([evidence_id], |r| {
                Ok(RoundInfo {
                    id: r.get(0)?,
                    sent_at: r.get(1)?,
                    state: r.get(2)?,
                    block_height: r.get(3)?,
                    block_header: r.get(4)?,
                    follow_headers: r.get(5)?,
                    confirmed_by: r.get(6)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Whether a round with this root exists (a received round is matched by its root, plan 5.16).
    pub fn round_by_root(&self, root: &[u8; 32]) -> Result<Option<i64>> {
        Ok(self.conn.query_row("SELECT id FROM stamp_rounds WHERE root = ?1", [root.as_slice()], |r| r.get(0)).optional()?)
    }

    /// Ids of stamped rows, for the silent self-check.
    pub fn stamped_evidence(&self) -> Result<Vec<i64>> {
        let mut stmt = self.conn.prepare("SELECT id FROM evidence WHERE state = 'stamped' ORDER BY id")?;
        let ids = stmt.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<Vec<i64>>>()?;
        Ok(ids)
    }
}

/// The row id in a proof's associated data: both keys, so a path copied to another row or round does not open.
fn proof_aad_id(evidence_id: i64, round_id: i64) -> i64 {
    evidence_id.wrapping_mul(1 << 32).wrapping_add(round_id)
}
