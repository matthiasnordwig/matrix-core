//! The one date function of the proofs (`handbuch/nachweise.md` „Datum“, plan §7 „Datum im Bericht“): status words,
//! report, MCP and help all take the day from [`proof_day`], never from device time, calendar time or a column.
//!
//! The day is the calendar day of the **later** of two instants — the confirming block's time and the median of the
//! times of the 11 **following** blocks — in the chosen time zone. Reason: Bitcoin bounds a block's time from below
//! only by the median of the 11 blocks before it, so a block may carry a time before it was made; the median of the
//! following blocks lies, with an honest majority of miners, never before it was made. Input is a [`CheckedBlock`],
//! which exists only with 11 checked following headers (`block.rs`): before that there is no date ("pending").
//! Time zones from the bundled tz database (`jiff-tzdb`), so one proof gives the same day on every device.

use jiff::civil::Date;
use jiff::tz::TimeZone;
use jiff::Timestamp;

use super::block::{CheckedBlock, FOLLOW};

/// The date of a proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofDay {
    /// The day in [`ProofDay::zone`].
    pub day: Date,
    pub height: u32,
    /// The confirming block's own time (shown in UTC next to the day).
    pub block_time: Timestamp,
    /// The time zone of `day` (IANA name as given).
    pub zone: String,
}

impl ProofDay {
    /// The report's sentence: "existed no later than 2026-12-08 (Bitcoin block 979300)".
    pub fn statement(&self) -> String {
        format!("existed no later than {} (Bitcoin block {})", self.day, self.height)
    }

    /// The block time in UTC, to the minute: "2026-12-08 13:45 UTC".
    pub fn block_time_utc(&self) -> String {
        self.block_time.strftime("%Y-%m-%d %H:%M UTC").to_string()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DateError {
    #[error("unknown time zone {0}")]
    UnknownZone(String),
}

/// The day of `block`'s proof in time zone `zone` (IANA name such as "Europe/Berlin", or "UTC").
pub fn proof_day(block: &CheckedBlock, zone: &str) -> Result<ProofDay, DateError> {
    let tz = time_zone(zone).ok_or_else(|| DateError::UnknownZone(zone.to_string()))?;
    let times: Vec<u32> = block.follow().iter().map(|h| h.time()).collect();
    let instant = proof_instant(block.header().time(), &times).expect("a checked block has 11 following blocks");
    Ok(ProofDay {
        day: Timestamp::from_second(instant).expect("u32 seconds are in range").to_zoned(tz).date(),
        height: block.height(),
        block_time: Timestamp::from_second(i64::from(block.header().time())).expect("u32 seconds are in range"),
        zone: zone.to_string(),
    })
}

/// The instant the day is taken from: max(block time, median of the 11 following block times); `None` unless
/// exactly 11 are given.
pub(crate) fn proof_instant(block_time: u32, follow_times: &[u32]) -> Option<i64> {
    if follow_times.len() != FOLLOW {
        return None;
    }
    let mut sorted = follow_times.to_vec();
    sorted.sort_unstable();
    Some(i64::from(block_time.max(sorted[FOLLOW / 2])))
}

/// Zone `name` from the bundled tz database.
pub fn time_zone(name: &str) -> Option<TimeZone> {
    let (canonical, data) = jiff_tzdb::get(name)?;
    TimeZone::tzif(canonical, data).ok()
}
