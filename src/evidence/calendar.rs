//! Reader of the calendars' answers (`handbuch/nachweise.md` „Kalender“, plan §5.8/§5.9, protocol as measured in
//! AP0/R3). The network part (`net.rs`, services) hands over the HTTP status and the body; nothing here follows an
//! address: the calendar address inside a pending attestation is data, never contacted (§5.8 "Antworten misstrauen").
//!
//! - `POST /digest` (body: the round's 32-byte root) → 200 with the operations from the root to the calendar's
//!   commitment and a pending attestation (191–220 bytes, 10–12 operations measured).
//! - `GET /timestamp/<commitment hex>` → 200 with the operations on to a Bitcoin block; **404** (text such as
//!   "waiting for 6 confirmations" or "Pending confirmation in Bitcoin blockchain") means still open, no error.
//!
//! An answer is read strictly (`ots.rs`, limits [`ots::CALENDAR`]: 10 000 bytes, 256 operations); anything else is
//! rejected and the round waits for the other calendars.

use super::ots::{self, OtsError, Timestamp};

/// What a calendar's answer means for a round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CalendarAnswer {
    /// Operations from the sent message (root or commitment) on, with their attestations.
    Stamp(Timestamp),
    /// The calendar has not got its Bitcoin confirmation yet (404): ask again later.
    Open,
    /// Another HTTP status: no answer this time.
    Refused { status: u16 },
    /// 200, but not a proof Matrix accepts.
    Invalid(OtsError),
}

/// Reads the answer (`status`, `body`) to a request for `msg` (the round's root, or a pending commitment).
pub fn read_answer(status: u16, body: &[u8], msg: &[u8]) -> CalendarAnswer {
    match status {
        200 => match Timestamp::read(body, msg, ots::CALENDAR) {
            Ok(t) => CalendarAnswer::Stamp(t),
            Err(e) => CalendarAnswer::Invalid(e),
        },
        404 => CalendarAnswer::Open,
        status => CalendarAnswer::Refused { status },
    }
}
