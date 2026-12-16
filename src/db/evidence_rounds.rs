//! CRUD for `stamp_rounds`, `stamp_round_blocks`, `evidence_proofs` and the pass's lease (schema_v92): a round is
//! recorded in one step after the calendars answered (a crash before leaves its rows open, which does no harm, plan
//! 5.8); its state moves on as calendars are upgraded and blocks checked (`complete` marks its rows stamped, `failed`
//! opens rows in no other live round). Each calendar may confirm in its own block, all are kept. The calendars'
//! answers and each row's path are sealed with the fixed evidence key; block headers stay open (they are public and
//! checked again on every read).

use std::collections::BTreeMap;

use rusqlite::{params, OptionalExtension};

use super::evidence::err;
use super::models::{NewRound, RoundBlock, RoundInfo, StampRound};
use super::{CoreError, Database, Result};
use crate::evidence::fields::{hex, unhex_bytes};
use crate::evidence::keys::EvidenceKeys;

const ROUND_COLUMNS: &str = "id, root, leaves, sent_at, calendars_enc, state, confirmed_by, checked_at, tries, key_gen";

fn calendars_text(c: &BTreeMap<String, Vec<u8>>) -> String {
    let m: BTreeMap<&str, String> = c.iter().map(|(k, v)| (k.as_str(), hex(v))).collect();
    serde_json::to_string(&m).expect("map of strings")
}

fn read_calendars(text: &str) -> Result<BTreeMap<String, Vec<u8>>> {
    let m: BTreeMap<String, String> = serde_json::from_str(text)?;
    m.into_iter()
        .map(|(k, v)| {
            let bytes = unhex_bytes(&v).ok_or_else(|| err("calendar answer is no hex"))?;
            Ok((k, bytes))
        })
        .collect()
}

impl Database {
    /// Records a round the calendars answered: the round with their answers, each row's path, the rows `sent`
    /// (rows already sent stay so: a second round after 48 h; a row gone meanwhile is skipped). One savepoint.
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
                // a row dropped while the calendars answered (its collection taken off stamping) has no proof to keep
                let there = self.conn.query_row("SELECT 1 FROM evidence WHERE id = ?1", [evidence_id], |_| Ok(())).optional()?.is_some();
                if !there {
                    continue;
                }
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
                    r.get::<_, i64>(6)?,
                    r.get::<_, Option<i64>>(7)?,
                    r.get::<_, i64>(8)?,
                    r.get::<_, u32>(9)?,
                ))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        raw.into_iter()
            .map(|(id, root, leaves, sent_at, cal, state, confirmed_by, checked_at, tries, version)| {
                let text = keys.open(version, "stamp_rounds", "calendars_enc", id, &cal).map_err(err)?;
                Ok(StampRound {
                    id,
                    root: root.as_slice().try_into().map_err(|_| err("round root is not 32 bytes"))?,
                    leaves,
                    sent_at,
                    calendars: read_calendars(&text)?,
                    state,
                    blocks: self.round_blocks(id)?,
                    confirmed_by,
                    checked_at,
                    tries,
                })
            })
            .collect()
    }

    fn round_blocks(&self, round_id: i64) -> Result<Vec<RoundBlock>> {
        let mut stmt = self.conn.prepare("SELECT height, header, follow_headers FROM stamp_round_blocks WHERE round_id = ?1 ORDER BY height")?;
        let rows = stmt
            .query_map([round_id], |r| Ok(RoundBlock { height: r.get(0)?, header: r.get(1)?, follow: r.get(2)? }))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// The blocks of the rounds sent at or after `since` (unix s), with the round's id and sending time, by round: what
    /// earlier rounds learned (how long the calendars took; a block one round checked fully, another round reuses).
    pub fn round_blocks_since(&self, since: i64) -> Result<Vec<(i64, i64, RoundBlock)>> {
        let mut stmt = self.conn.prepare(
            "SELECT r.id, r.sent_at, b.height, b.header, b.follow_headers FROM stamp_round_blocks b
             JOIN stamp_rounds r ON r.id = b.round_id WHERE r.sent_at >= ?1 ORDER BY r.id, b.height",
        )?;
        let rows = stmt
            .query_map([since], |r| {
                Ok((r.get(0)?, r.get(1)?, RoundBlock { height: r.get(2)?, header: r.get(3)?, follow: r.get(4)? }))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Writes a round's progress back (calendars after an upgrade, blocks, state, also after a failed attempt).
    /// `complete` marks its rows stamped; `failed` opens again the rows that are in no other round still waiting or
    /// done, so no row stays `sent` for ever (they go into the next round).
    pub fn update_round(&self, keys: &EvidenceKeys, r: &StampRound) -> Result<()> {
        self.in_savepoint("update_round", || {
            let (version, cal) = keys.seal("stamp_rounds", "calendars_enc", r.id, &calendars_text(&r.calendars));
            self.conn.execute(
                "UPDATE stamp_rounds SET calendars_enc = ?1, key_gen = ?2, state = ?3, confirmed_by = ?4, checked_at = ?5, tries = ?6
                 WHERE id = ?7",
                params![cal, version, r.state, r.confirmed_by, r.checked_at, r.tries, r.id],
            )?;
            for b in &r.blocks {
                self.conn.execute(
                    "INSERT INTO stamp_round_blocks (round_id, height, header, follow_headers) VALUES (?1, ?2, ?3, ?4)
                     ON CONFLICT (round_id, height) DO UPDATE SET header = excluded.header,
                         follow_headers = COALESCE(excluded.follow_headers, stamp_round_blocks.follow_headers)",
                    params![r.id, b.height, b.header, b.follow],
                )?;
            }
            match r.state.as_str() {
                "complete" => {
                    self.conn.execute(
                        "UPDATE evidence SET state = 'stamped'
                         WHERE state <> 'stamped' AND id IN (SELECT evidence_id FROM evidence_proofs WHERE round_id = ?1)",
                        [r.id],
                    )?;
                }
                "failed" => {
                    self.conn.execute(
                        "UPDATE evidence SET state = 'open'
                         WHERE state = 'sent' AND id IN (SELECT evidence_id FROM evidence_proofs WHERE round_id = ?1)
                           AND NOT EXISTS (SELECT 1 FROM evidence_proofs p JOIN stamp_rounds s ON s.id = p.round_id
                                           WHERE p.evidence_id = evidence.id AND s.state <> 'failed')",
                        [r.id],
                    )?;
                }
                _ => {}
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
                let path = unhex_bytes(&text).ok_or_else(|| err("stored path is no hex"))?;
                Ok((self.stamp_round(keys, round_id)?, path))
            })
            .collect()
    }

    /// Rows sent once, whose only round still waits (for a calendar or the following blocks) after `before` (unix
    /// s): they go into the next round as well (plan 5.9, 48 h). Rows whose rounds all failed are open again
    /// ([`Database::update_round`]).
    pub fn evidence_for_second_round(&self, before: i64) -> Result<Vec<i64>> {
        let mut stmt = self.conn.prepare(
            "SELECT e.id FROM evidence e JOIN evidence_proofs p ON p.evidence_id = e.id JOIN stamp_rounds s ON s.id = p.round_id
             WHERE e.state = 'sent' GROUP BY e.id
             HAVING COUNT(*) = 1 AND MAX(s.sent_at) < ?1 AND MAX(s.state) IN ('pending', 'confirming') ORDER BY e.id",
        )?;
        let ids = stmt.query_map([before], |r| r.get(0))?.collect::<rusqlite::Result<Vec<i64>>>()?;
        Ok(ids)
    }

    /// Open columns of the rounds a row is in (status without a key: `evidence_status` of the stand-alone program).
    pub fn round_infos_of(&self, evidence_id: i64) -> Result<Vec<RoundInfo>> {
        let mut stmt = self.conn.prepare(
            "SELECT s.id, s.sent_at, s.state, s.confirmed_by
             FROM stamp_rounds s JOIN evidence_proofs p ON p.round_id = s.id WHERE p.evidence_id = ?1 ORDER BY s.id",
        )?;
        let rows = stmt
            .query_map([evidence_id], |r| Ok((r.get::<_, i64>(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        rows.into_iter()
            .map(|(id, sent_at, state, confirmed_by)| Ok(RoundInfo { id, sent_at, state, blocks: self.round_blocks(id)?, confirmed_by }))
            .collect()
    }

    /// Takes or renews the lease on the proofs' pass for `holder` until `now + ttl` (ms); `false` = another
    /// running program has it and it has not expired (two programs on one data folder, plan 5.8).
    pub fn try_evidence_lease(&self, holder: &str, now: i64, ttl: i64) -> Result<bool> {
        let n = self.conn.execute(
            "INSERT INTO evidence_lease (id, holder, expires_at) VALUES (1, ?1, ?2)
             ON CONFLICT (id) DO UPDATE SET holder = excluded.holder, expires_at = excluded.expires_at
             WHERE evidence_lease.holder = excluded.holder OR evidence_lease.expires_at < ?3",
            params![holder, now + ttl, now],
        )?;
        Ok(n > 0)
    }

    /// Who holds an unexpired lease on the proofs' pass at `now` (ms): the caller takes over one of a program that no
    /// longer runs (app `lease_holder.rs`).
    pub fn evidence_lease_holder(&self, now: i64) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_row("SELECT holder FROM evidence_lease WHERE id = 1 AND expires_at >= ?1", [now], |r| r.get(0))
            .optional()?)
    }

    /// Gives the lease back at the end of a pass (only `holder`'s): another program, or this one restarted, may work at
    /// once instead of waiting until it expires; only a program that died mid-pass leaves it to run out.
    pub fn release_evidence_lease(&self, holder: &str) -> Result<()> {
        self.conn.execute("DELETE FROM evidence_lease WHERE id = 1 AND holder = ?1", [holder])?;
        Ok(())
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
pub(super) fn proof_aad_id(evidence_id: i64, round_id: i64) -> i64 {
    evidence_id.wrapping_mul(1 << 32).wrapping_add(round_id)
}
