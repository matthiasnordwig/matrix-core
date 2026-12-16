//! Tests of `evidence/` (plan §9 „Richtigkeit von Datum und Prüfung“): one file per part, the doubles in
//! `attrappe.rs`, real data in `fixtures/` (origin named in the test that reads it).

pub(crate) mod attrappe;
mod baum_tests;
mod block_date_tests;
mod gegenprobe_tests;
mod ots_tests;
mod r3_bestaetigt_tests;
mod stored_tests;
