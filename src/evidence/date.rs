//! The one date function of the proofs (`handbuch/nachweise.md` „Datum“, plan §7 „Datum im Bericht“): status words,
//! report, MCP and help all take the time from [`proof_time`], never from device time, calendar time or a column.
//!
//! The time is the **later** of two instants — the confirming block's time and the median of the times of the 11
//! **following** blocks — **rounded up to the full minute**, as date and time of day in the chosen time zone. Reason
//! for the later: Bitcoin bounds a block's time from below only by the median of the 11 blocks before it, so a block
//! may carry a time before it was made; the median of the following blocks lies, with an honest majority of miners,
//! never before it was made. Rounded up, never down: „no later than“ must not name a minute before the instant (the
//! day can then move to the next one at 23:59:xx, never to an earlier one). Input is a [`CheckedBlock`], which exists
//! only with 11 checked following headers (`block.rs`): before that there is no date ("pending"). The block's own time
//! is kept apart, in UTC.
//!
//! How the zone is written: its IANA name and the offset from UTC at that instant, „2026-12-08 14:37 Europe/Berlin
//! (UTC+01:00, …)“. The name says where the reader's clock was (and is what the user chose); the offset lets anyone
//! convert to UTC without a tz database and settles the doubled hour when summer time ends (02:30 occurs twice, the
//! offset tells which). Abbreviations such as CET or IST are left out: they are ambiguous (IST is Indian, Irish and
//! Israeli time) and not defined for every zone. For UTC itself only „UTC“.
//! Time zones from the bundled tz database (`jiff-tzdb`), so one proof gives the same time on every device.

use jiff::civil::Date;
use jiff::tz::TimeZone;
use jiff::{Timestamp, Zoned};

use super::block::{CheckedBlock, FOLLOW};

/// The time of a proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofTime {
    /// The instant, rounded up to the minute, in [`ProofTime::zone`].
    pub at: Zoned,
    pub height: u32,
    /// The confirming block's own time (shown in UTC next to the proof time).
    pub block_time: Timestamp,
    /// The time zone of `at` (IANA name as given).
    pub zone: String,
}

impl ProofTime {
    /// The calendar day of [`ProofTime::at`] in its zone.
    pub fn day(&self) -> Date {
        self.at.date()
    }

    /// Date and time of day in the zone: "2026-12-08 14:37".
    pub fn local(&self) -> String {
        self.at.strftime("%Y-%m-%d %H:%M").to_string()
    }

    /// The offset from UTC at that instant: "UTC+01:00", "UTC-03:30", "UTC+05:45".
    pub fn offset(&self) -> String {
        let s = self.at.offset().seconds();
        let sign = if s < 0 { '-' } else { '+' };
        let s = s.unsigned_abs();
        format!("UTC{sign}{:02}:{:02}", s / 3600, s / 60 % 60)
    }

    /// The report's sentence: "existed no later than 2026-12-08 14:37 Europe/Berlin (UTC+01:00, Bitcoin block
    /// 979300)"; in UTC "existed no later than 2026-12-08 13:37 UTC (Bitcoin block 979300)".
    pub fn statement(&self) -> String {
        if self.zone == "UTC" {
            format!("existed no later than {} UTC (Bitcoin block {})", self.local(), self.height)
        } else {
            format!("existed no later than {} {} ({}, Bitcoin block {})", self.local(), self.zone, self.offset(), self.height)
        }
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

/// The time of `block`'s proof in time zone `zone` (IANA name such as "Europe/Berlin", or "UTC").
pub fn proof_time(block: &CheckedBlock, zone: &str) -> Result<ProofTime, DateError> {
    let tz = time_zone(zone).ok_or_else(|| DateError::UnknownZone(zone.to_string()))?;
    let times: Vec<u32> = block.follow().iter().map(|h| h.time()).collect();
    let instant = proof_instant(block.header().time(), &times).expect("a checked block has 11 following blocks");
    Ok(ProofTime {
        at: Timestamp::from_second(round_up_to_minute(instant)).expect("u32 seconds are in range").to_zoned(tz),
        height: block.height(),
        block_time: Timestamp::from_second(i64::from(block.header().time())).expect("u32 seconds are in range"),
        zone: zone.to_string(),
    })
}

/// `seconds` rounded up to the next full minute (unchanged when already full).
pub(crate) fn round_up_to_minute(seconds: i64) -> i64 {
    (seconds + 59).div_euclid(60) * 60
}

/// The instant the time is taken from: max(block time, median of the 11 following block times); `None` unless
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
