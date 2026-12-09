//! Tests for `evidence.rs`, `evidence_rounds.rs`, `evidence_cases.rs`, `evidence_case_items.rs` (schema_v92/v93): the migration from v91 keeps every
//! table and adds the five; a proof outlives its document and collection (never a cascade from elsewhere); what is
//! stored reads back exactly (property, also the leaves), sealed values open only in their own row and column and with
//! their key version; one open version per file; a round marks its rows sent, `complete` stamped; the 48-h second
//! round picks only rows whose one round still waits; a file read again (`replace_document_by`) keeps its proofs, and only rows of its content now stand for it and it gets a row of its own also when the bytes have one elsewhere (property over changes, A → B → A, the same content elsewhere); deleting a proof is refused while a case shows it; case items keep
//! their order and open only in place (the same file once, a file back, the note: `evidence_case_tests.rs`), versions follow the chain both ways; the ledger's refunded transactions only grow.

use std::collections::BTreeMap;

use proptest::prelude::*;
use rusqlite::Connection;

use crate::db::models::*;
use crate::db::Database;
use crate::evidence::keys::{EvidenceKeys, KeyError};
use crate::evidence::tests::attrappe::{self, Rng};

pub(super) fn keys() -> EvidenceKeys {
    EvidenceKeys::new([(1, &[7u8; 32][..])]).unwrap()
}

pub(super) fn context(db: &Database, name: &str) -> i64 {
    db.create_context(&NewContext { name: name.into(), chunking_strategy: "structural".into(), ..Default::default() })
        .unwrap()
        .id
}

pub(super) fn document(db: &Database, ctx: i64, name: &str) -> i64 {
    db.create_document(&NewDocument {
        context_id: ctx,
        name: name.into(),
        zip_entry: None,
        byte_size: None,
        page_count: None,
        content_hash: None,
        extracted_text: Some(format!("text of {name}")),
    })
    .unwrap()
    .id
}

pub(super) fn new(rng: &mut Rng, doc: Option<i64>, ctx: Option<i64>) -> NewEvidence {
    NewEvidence { row: attrappe::row(rng), document_id: doc, context_id: ctx, root_id: None, why: EvidenceWhy::New, seen_at: 5 }
}

fn round(root: u8, paths: Vec<(i64, Vec<u8>)>, sent_at: i64) -> NewRound {
    let mut calendars = BTreeMap::new();
    calendars.insert("https://alice.example".to_string(), vec![0xf0, 1, 9, 0]);
    NewRound { root: [root; 32], sent_at, calendars, paths }
}

#[test]
fn migration_from_v91_adds_the_tables() {
    let mut conn = Connection::open_in_memory().unwrap();
    Database::migrate_until(&mut conn, 91).unwrap();
    conn.execute("INSERT INTO contexts (name, chunking_strategy) VALUES ('a', 'structural')", []).unwrap();
    drop(conn);
    let db = Database::open_in_memory().unwrap();
    for t in ["evidence", "stamp_rounds", "evidence_proofs", "evidence_cases", "evidence_case_items"] {
        let n: i64 = db.conn.query_row("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1", [t], |r| r.get(0)).unwrap();
        assert_eq!(n, 1, "{t}");
    }
    let mut conn = Connection::open_in_memory().unwrap();
    Database::migrate_until(&mut conn, 91).unwrap();
    conn.execute("INSERT INTO contexts (name, chunking_strategy) VALUES ('a', 'structural')", []).unwrap();
    Database::migrate_until(&mut conn, 92).unwrap();
    let n: i64 = conn.query_row("SELECT COUNT(*) FROM contexts", [], |r| r.get(0)).unwrap();
    assert_eq!(n, 1);
}

#[test]
fn proofs_outlive_document_and_collection() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let ctx = context(&db, "c");
    let doc = document(&db, ctx, "a.txt");
    let mut rng = Rng(1);
    let id = db.add_evidence(&k, &new(&mut rng, Some(doc), Some(ctx))).unwrap().unwrap();
    db.record_round(&k, &round(1, vec![(id, vec![0x08])], 10)).unwrap();
    db.delete_document(doc).unwrap();
    let info = db.evidence_info(id).unwrap().unwrap();
    assert_eq!((info.document_id, info.state.as_str()), (None, "sent"));
    db.delete_context(ctx).unwrap();
    assert!(db.evidence_info(id).unwrap().is_some());
    assert_eq!(db.proofs_of(&k, id).unwrap().len(), 1);
}

/// A row dropped while the round asked the calendars (its collection unticked, `drop_open_evidence_of`): the round
/// is recorded for the other rows all the same, not thrown away on the missing row.
#[test]
fn a_round_skips_a_row_dropped_while_the_calendars_answered() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let ctx = context(&db, "c");
    let (gone, kept) = (document(&db, ctx, "a.txt"), document(&db, ctx, "b.txt"));
    let mut rng = Rng(21);
    let gone_row = db.add_evidence(&k, &new(&mut rng, Some(gone), Some(ctx))).unwrap().unwrap();
    let kept_row = db.add_evidence(&k, &new(&mut rng, Some(kept), Some(ctx))).unwrap().unwrap();
    assert_eq!(db.drop_open_evidence_of(&[ctx], &[kept]).unwrap(), 1);
    db.record_round(&k, &round(3, vec![(gone_row, vec![0x08]), (kept_row, vec![0x08])], 10)).unwrap();
    assert!(db.evidence_info(gone_row).unwrap().is_none());
    assert_eq!(db.evidence_info(kept_row).unwrap().unwrap().state, "sent");
    assert_eq!(db.proofs_of(&k, kept_row).unwrap().len(), 1);
}

#[test]
fn sealed_values_open_only_in_place_and_with_their_version() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(2);
    let a = db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap();
    let b = db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap();
    // a's record copied into b's row does not open
    db.conn.execute("UPDATE evidence SET meta_enc = (SELECT meta_enc FROM evidence WHERE id = ?1) WHERE id = ?2", [a, b]).unwrap();
    assert!(matches!(db.evidence_row(&k, b), Err(crate::db::CoreError::Evidence(_))));
    // a build without the version: named, not guessed
    let other = EvidenceKeys::new([(2, &[9u8; 32][..])]).unwrap();
    assert!(db.evidence_row(&other, a).unwrap_err().to_string().contains(&KeyError::UnknownVersion(1).to_string()));
    // a newer version seals new values; the old ones still open
    let both = EvidenceKeys::new([(1, &[7u8; 32][..]), (2, &[9u8; 32][..])]).unwrap();
    let c = db.add_evidence(&both, &new(&mut rng, None, None)).unwrap().unwrap();
    let gens: Vec<u32> = [a, c].iter().map(|id| db.conn.query_row("SELECT key_gen FROM evidence WHERE id = ?1", [id], |r| r.get(0)).unwrap()).collect();
    assert_eq!(gens, vec![1, 2]);
    assert!(db.evidence_row(&both, a).is_ok() && db.evidence_row(&both, c).is_ok());
    assert_eq!(EvidenceKeys::new([(1, &[1u8; 31][..])]).unwrap_err(), KeyError::Short(1));
    assert_eq!(EvidenceKeys::new([(1, &[1u8; 32][..]), (1, &[2u8; 32][..])]).unwrap_err(), KeyError::Duplicate(1));
    assert_eq!(EvidenceKeys::new(std::iter::empty()).unwrap_err(), KeyError::NoKey);
}

#[test]
fn one_open_version_per_file_and_older_ones_point_to_the_new() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let ctx = context(&db, "c");
    let doc = document(&db, ctx, "a.txt");
    let mut rng = Rng(3);
    let first = db.add_evidence(&k, &new(&mut rng, Some(doc), Some(ctx))).unwrap().unwrap();
    let second = db.add_evidence(&k, &new(&mut rng, Some(doc), Some(ctx))).unwrap().unwrap();
    assert!(db.evidence_info(first).unwrap().is_none(), "the open version was replaced");
    db.record_round(&k, &round(1, vec![(second, vec![])], 10)).unwrap();
    let third = db.add_evidence(&k, &new(&mut rng, Some(doc), Some(ctx))).unwrap().unwrap();
    assert_eq!(db.evidence_info(second).unwrap().unwrap().superseded_by, Some(third));
    assert_eq!(db.evidence_of_document(doc).unwrap().iter().map(|e| e.id).collect::<Vec<_>>(), vec![third, second]);
    // the same version again is no new row
    let mut again = new(&mut Rng(3), Some(doc), Some(ctx));
    again.row = db.evidence_row(&k, third).unwrap();
    assert_eq!(db.add_evidence(&k, &again).unwrap(), None);
}

#[test]
fn rounds_move_rows_from_open_to_stamped() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(4);
    let ids: Vec<i64> = (0..3).map(|_| db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap()).collect();
    assert_eq!(db.open_evidence(10).unwrap(), ids);
    let r = db.record_round(&k, &round(2, ids[..2].iter().map(|i| (*i, vec![0x08, 0x08])).collect(), 100)).unwrap();
    assert_eq!(db.open_evidence(10).unwrap(), vec![ids[2]]);
    assert_eq!(db.evidence_counts().unwrap(), EvidenceCounts { open: 1, sent: 2, stamped: 0, rounds_waiting: 1, oldest_waiting_at: Some(100), rounds_failed: 0 });
    let mut s = db.stamp_round(&k, r).unwrap();
    assert_eq!(db.round_by_root(&[2; 32]).unwrap(), Some(r));
    s.state = "complete".into();
    s.blocks = vec![
        RoundBlock { height: 900_000, header: vec![1; 80], follow: Some(vec![2; 880]) },
        RoundBlock { height: 900_003, header: vec![3; 80], follow: None },
    ];
    s.calendars.insert("https://bob.example".into(), vec![1, 2, 3]);
    db.update_round(&k, &s).unwrap();
    assert_eq!(db.stamp_round(&k, r).unwrap(), s);
    assert_eq!(db.stamped_evidence().unwrap(), ids[..2].to_vec());
    assert_eq!(db.evidence_counts().unwrap().oldest_waiting_at, None, "nothing waits any more");
    assert_eq!(db.proofs_of(&k, ids[0]).unwrap()[0].1, vec![0x08, 0x08]);
    assert_eq!(db.round_infos_of(ids[1]).unwrap()[0].blocks, s.blocks, "two calendars, each in its own block");
    // followers that arrive later fill the block in; a write without them keeps them
    s.blocks[1].follow = Some(vec![4; 880]);
    db.update_round(&k, &s).unwrap();
    s.blocks[0].follow = None;
    db.update_round(&k, &s).unwrap();
    let kept = db.stamp_round(&k, r).unwrap().blocks;
    assert_eq!((kept[0].follow.as_deref(), kept[1].follow.as_deref()), (Some(&[2u8; 880][..]), Some(&[4u8; 880][..])));
    // the blocks of the rounds sent since a time, with round and sending time; an older round is left out
    let other = db.record_round(&k, &round(3, vec![], 50)).unwrap();
    let mut o = db.stamp_round(&k, other).unwrap();
    o.blocks = vec![RoundBlock { height: 899_990, header: vec![5; 80], follow: None }];
    db.update_round(&k, &o).unwrap();
    let since = db.round_blocks_since(100).unwrap();
    assert_eq!(since, kept.iter().map(|b| (r, 100, b.clone())).collect::<Vec<_>>());
    assert_eq!(db.round_blocks_since(0).unwrap().len(), 3);
}

#[test]
fn second_round_takes_rows_whose_only_round_still_waits() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(5);
    let ids: Vec<i64> = (0..4).map(|_| db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap()).collect();
    let old = db.record_round(&k, &round(1, vec![(ids[0], vec![]), (ids[1], vec![])], 100)).unwrap();
    db.record_round(&k, &round(2, vec![(ids[2], vec![])], 500)).unwrap();
    let mut confirming = db.stamp_round(&k, old).unwrap();
    assert_eq!(db.evidence_for_second_round(200).unwrap(), vec![ids[0], ids[1]]);
    // a row already in a second round is not taken again
    db.record_round(&k, &round(3, vec![(ids[1], vec![])], 300)).unwrap();
    assert_eq!(db.evidence_for_second_round(200).unwrap(), vec![ids[0]]);
    // a round whose block is known but not yet its followers still waits: its rows go on as well
    confirming.state = "confirming".into();
    db.update_round(&k, &confirming).unwrap();
    assert_eq!(db.evidence_for_second_round(200).unwrap(), vec![ids[0]]);
    // complete: done
    confirming.state = "complete".into();
    db.update_round(&k, &confirming).unwrap();
    assert!(db.evidence_for_second_round(200).unwrap().is_empty());
}

#[test]
fn a_failed_round_opens_rows_in_no_other_live_round() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(8);
    let ids: Vec<i64> = (0..3).map(|_| db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap()).collect();
    let first = db.record_round(&k, &round(1, ids.iter().map(|i| (*i, vec![])).collect(), 100)).unwrap();
    // ids[2] is also in a second round that still waits
    db.record_round(&k, &round(2, vec![(ids[2], vec![])], 300)).unwrap();
    let mut f = db.stamp_round(&k, first).unwrap();
    f.state = "failed".into();
    db.update_round(&k, &f).unwrap();
    assert_eq!(db.open_evidence(10).unwrap(), vec![ids[0], ids[1]], "open again, into the next round");
    assert_eq!(db.evidence_info(ids[2]).unwrap().unwrap().state, "sent");
}

#[test]
fn rows_noted_after_a_point_count_once_they_went_out() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(9);
    assert_eq!(db.last_evidence_id().unwrap(), 0);
    let before = db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap();
    assert_eq!(db.last_evidence_id().unwrap(), before);
    let later: Vec<i64> = (0..2).map(|_| db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap()).collect();
    assert_eq!(db.evidence_out_after(before).unwrap(), 0, "open rows do not count");
    db.record_round(&k, &round(3, vec![(before, vec![]), (later[0], vec![])], 100)).unwrap();
    assert_eq!(db.evidence_out_after(before).unwrap(), 1, "only the later row that went out");
}

#[test]
fn one_program_holds_the_lease() {
    let db = Database::open_in_memory().unwrap();
    assert!(db.try_evidence_lease("a", 1_000, 60_000).unwrap());
    assert!(!db.try_evidence_lease("b", 2_000, 60_000).unwrap(), "a holds it");
    assert!(db.try_evidence_lease("a", 30_000, 60_000).unwrap(), "renewed by its holder");
    assert!(!db.try_evidence_lease("b", 89_999, 60_000).unwrap());
    assert!(db.try_evidence_lease("b", 90_001, 60_000).unwrap(), "expired: b takes it");
    db.release_evidence_lease("a").unwrap();
    assert!(!db.try_evidence_lease("a", 90_002, 60_000).unwrap(), "only its holder gives it back");
    db.release_evidence_lease("b").unwrap();
    assert!(db.try_evidence_lease("a", 90_003, 60_000).unwrap(), "given back: taken at once");
}

#[test]
fn delete_is_refused_while_a_case_shows_the_proof() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(6);
    let a = db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap();
    let b = db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap();
    let c = db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap();
    db.conn.execute("UPDATE evidence SET superseded_by = ?1 WHERE id = ?2", [b, a]).unwrap();
    db.conn.execute("UPDATE evidence SET superseded_by = ?1 WHERE id = ?2", [c, b]).unwrap();
    let case = db.create_evidence_case(&k, "u-1", "Case", 1).unwrap();
    db.conn
        .execute("INSERT INTO evidence_case_items (case_id, evidence_id, shown_enc, position) VALUES (?1, ?2, 'x', 0)", [case, c])
        .unwrap();
    assert!(!db.delete_evidence(c).unwrap());
    assert!(db.delete_evidence(b).unwrap());
    assert_eq!(db.evidence_info(a).unwrap().unwrap().superseded_by, Some(c), "chain relinked");
}

#[test]
fn ledger_fields_round_trip_and_refunds_only_grow() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    db.create_evidence_case(&k, "u-1", "Case", 1).unwrap();
    let buy = |kind: Option<&str>, t: &str, items: &[&str]| CasePurchaseRow {
        kind: kind.map(String::from),
        transaction_id: t.into(),
        receipt: format!("jws-{t}"),
        paid_at: Some(42),
        items: items.iter().map(|s| s.to_string()).collect(),
    };
    let mut c = CasePaidRow {
        uuid: "u-1".into(),
        purchases: vec![buy(Some("subscription"), "t0", &["aa"]), buy(Some("single"), "t1", &["aa", "bb"])],
        refunded_transactions: vec!["t9".into()],
    };
    assert!(db.save_case_paid(&c).unwrap());
    assert_eq!(db.case_paid("u-1").unwrap().unwrap(), c);
    assert_eq!(db.evidence_cases(&k).unwrap()[0].paid.as_deref(), Some("single"), "summary: the single goes with the case");
    c.refunded_transactions = vec!["t1".into()];
    c.purchases[1].kind = None;
    db.save_case_paid(&c).unwrap();
    let back = db.case_paid("u-1").unwrap().unwrap();
    assert_eq!(back.refunded_transactions, vec!["t9".to_string(), "t1".to_string()]);
    assert_eq!(back.purchases, c.purchases, "the refunded purchase stays, the subscription's too");
    assert_eq!(db.evidence_cases(&k).unwrap()[0].paid.as_deref(), Some("subscription"));
    assert!(!db.save_case_paid(&CasePaidRow { uuid: "nope".into(), ..Default::default() }).unwrap());
    assert_eq!(db.cases_paid().unwrap().len(), 1);
}

#[test]
fn candidates_are_files_with_a_hash_and_no_proof() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let ctx = context(&db, "c");
    let doc = document(&db, ctx, "old.txt");
    for (p, h) in [("/a/x.bin", "aa"), ("/a/y.bin", "bb"), ("/a/z.bin", "aa")] {
        db.record_hashed_file(&HashedFile { context_id: ctx, root_id: None, path: p.into(), byte_size: 3, mtime_ns: 1, sha256: h.into(), missing_since: None })
            .unwrap();
    }
    let c = db.evidence_candidates(10, &[], &[]).unwrap();
    assert_eq!(c.iter().map(|c| c.path.as_str()).collect::<Vec<_>>(), vec!["/a/x.bin", "/a/y.bin", "/a/z.bin"]);
    assert_eq!(db.documents_without_place_or_evidence(10).unwrap(), vec![(doc, ctx)]);
    let mut e = new(&mut Rng(7), Some(doc), Some(ctx));
    e.row.record.sha256 = [0xaa; 32];
    db.add_evidence(&k, &e).unwrap();
    db.conn.execute("UPDATE evidence SET sha256 = 'aa'", []).unwrap();
    // content with a proof is no candidate at a place without reader
    assert_eq!(db.evidence_candidates(10, &[], &[]).unwrap().iter().map(|c| c.path.as_str()).collect::<Vec<_>>(), vec!["/a/y.bin"]);
    assert!(db.documents_without_place_or_evidence(10).unwrap().is_empty());
    // a document whose bytes were stamped elsewhere gets its own row (its case shows its own path); once it has one,
    // it is no candidate any more
    let other = document(&db, context(&db, "c2"), "copy.txt");
    place(&db, other, db.document(other).unwrap().unwrap().context_id, "/b/copy.txt", 0xaa, false);
    db.conn.execute("UPDATE source_files SET sha256 = 'aa' WHERE document_id = ?1", [other]).unwrap();
    let c = db.evidence_candidates(10, &[], &[]).unwrap();
    assert_eq!(c.iter().map(|c| (c.path.as_str(), c.document_id)).collect::<Vec<_>>(), vec![("/b/copy.txt", Some(other)), ("/a/y.bin", None)]);
    let mut e = new(&mut Rng(8), Some(other), Some(db.document(other).unwrap().unwrap().context_id));
    e.row.record.sha256 = [0xaa; 32];
    db.add_evidence(&k, &e).unwrap();
    db.conn.execute("UPDATE evidence SET sha256 = 'aa'", []).unwrap();
    assert_eq!(db.evidence_candidates(10, &[], &[]).unwrap().iter().map(|c| c.path.as_str()).collect::<Vec<_>>(), vec!["/a/y.bin"]);
}

/// A collection whose files are not stamped by themselves gives no candidates (files without reader neither), except
/// a document asked for by itself; the other collections are untouched.
#[test]
fn candidates_leave_out_skipped_collections_but_take_asked_documents() {
    let db = Database::open_in_memory().unwrap();
    let (a, b) = (context(&db, "a"), context(&db, "b"));
    let (da, da2, db_) = (document(&db, a, "a.txt"), document(&db, a, "a2.txt"), document(&db, b, "b.txt"));
    place(&db, da, a, "/a/a.txt", 1, false);
    place(&db, da2, a, "/a/a2.txt", 2, false);
    place(&db, db_, b, "/b/b.txt", 3, false);
    db.record_hashed_file(&HashedFile { context_id: a, root_id: None, path: "/a/x.bin".into(), byte_size: 3, mtime_ns: 1, sha256: "ee".into(), missing_since: None })
        .unwrap();
    let docs = |skip: &[i64], take: &[i64]| db.evidence_candidates(10, skip, take).unwrap().into_iter().map(|c| c.document_id).collect::<Vec<_>>();
    assert_eq!(docs(&[], &[]), vec![Some(da), Some(da2), Some(db_), None]);
    assert_eq!(docs(&[a], &[]), vec![Some(db_)]);
    assert_eq!(docs(&[a], &[da2]), vec![Some(da2), Some(db_)]);
    assert_eq!(docs(&[a, b], &[da, db_]), vec![Some(da), Some(db_)]);
}

/// Open rows of collections taken off stamping are dropped (their files become candidates again once asked for), but
/// not a row a case shows, one also linked to a document of another collection, one of a document asked for, nor a
/// row that already went out.
#[test]
fn open_rows_of_collections_off_stamping_are_dropped_unless_still_needed() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let (a, b) = (context(&db, "a"), context(&db, "b"));
    let docs: Vec<i64> = (0..4).map(|i| document(&db, a, &format!("a{i}.txt"))).collect();
    let other = document(&db, b, "b.txt");
    for (i, d) in docs.iter().enumerate() {
        place(&db, *d, a, &format!("/a/{i}.txt"), i as u8 + 1, false);
    }
    place(&db, other, b, "/b/b.txt", 9, false);
    mark(&db, &k, &mut Rng(11));
    let row = |d: i64| db.evidence_of_document(d).unwrap()[0].id;
    // docs[1]: also in collection b (linked); docs[2]: shown by a case; docs[3]: sent already
    db.conn.execute("INSERT INTO evidence_documents (evidence_id, document_id) VALUES (?1, ?2)", [row(docs[1]), other]).unwrap();
    let case = db.create_evidence_case(&k, "u1", "c", 0).unwrap();
    db.add_case_item(&k, case, row(docs[2]), "{}", false).unwrap();
    db.conn.execute("UPDATE evidence SET state = 'sent' WHERE id = ?1", [row(docs[3])]).unwrap();
    let kept_row = row(docs[0]);
    assert_eq!(db.drop_open_evidence_of(&[a], &[docs[0]]).unwrap(), 0, "asked for: kept");
    assert_eq!(db.drop_open_evidence_of(&[a], &[]).unwrap(), 1);
    assert!(db.evidence_of_document(docs[0]).unwrap().is_empty() && db.evidence_info(kept_row).unwrap().is_none());
    for d in &docs[1..] {
        assert!(!db.evidence_of_document(*d).unwrap().is_empty(), "document {d} keeps its row");
    }
    assert_eq!(db.evidence_candidates(10, &[a], &[]).unwrap().len(), 0, "dropped, it waits for being asked");
    assert_eq!(db.evidence_candidates(10, &[], &[]).unwrap().iter().map(|c| c.document_id).collect::<Vec<_>>(), vec![Some(docs[0])]);
}

proptest! {
    #![proptest_config(crate::props::config())]

    /// Whatever is stored reads back as the same row, with the same leaves, whatever the record holds.
    #[test]
    fn stored_rows_read_back_with_the_same_leaves(seed: u64, n in 1usize..8) {
        let db = Database::open_in_memory().unwrap();
        let k = keys();
        let mut rng = Rng(seed);
        for _ in 0..n {
            let e = new(&mut rng, None, None);
            let Some(id) = db.add_evidence(&k, &e).unwrap() else { continue };
            let back = db.evidence_row(&k, id).unwrap();
            prop_assert_eq!(&back, &e.row);
            prop_assert_eq!(back.root().unwrap(), e.row.root().unwrap());
        }
    }
}

#[test]
fn counts_name_the_oldest_waiting_round_and_the_failed_ones() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(9);
    let ids: Vec<i64> = (0..3).map(|_| db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap()).collect();
    let rounds: Vec<i64> =
        ids.iter().zip([300, 100, 200]).map(|(i, at)| db.record_round(&k, &round(*i as u8, vec![(*i, vec![])], at)).unwrap()).collect();
    let mut gave_up = db.stamp_round(&k, rounds[1]).unwrap();
    gave_up.state = "failed".into();
    db.update_round(&k, &gave_up).unwrap();
    let c = db.evidence_counts().unwrap();
    assert_eq!((c.rounds_waiting, c.oldest_waiting_at, c.rounds_failed), (2, Some(200), 1), "the failed round no longer waits");
}

#[test]
fn case_items_keep_order_open_in_place_and_name_the_case() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(9);
    let a = db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap();
    let b = db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap();
    let case = db.create_evidence_case(&k, "u-2", "Water damage", 3).unwrap();
    assert_eq!(db.add_case_item(&k, case, a, "{\"name\":\"a\"}", false).unwrap(), Some(0));
    assert_eq!(db.add_case_item(&k, case, b, "{\"name\":\"b\"}", true).unwrap(), Some(1));
    assert_eq!(db.add_case_item(&k, case, a, "{}", false).unwrap(), None, "a proof is in a case once");
    let items = db.case_items(&k, case).unwrap();
    assert_eq!(items.iter().map(|i| (i.evidence_id, i.shown.as_str(), i.hash_only)).collect::<Vec<_>>(),
        vec![(Some(a), "{\"name\":\"a\"}", false), (Some(b), "{\"name\":\"b\"}", true)]);
    // a sealed value moved to another position does not open
    db.conn.execute("UPDATE evidence_case_items SET shown_enc = (SELECT shown_enc FROM evidence_case_items WHERE position = 0) WHERE position = 1", []).unwrap();
    assert!(db.case_items(&k, case).is_err());
    db.update_case_item(&k, case, 1, "{\"name\":\"b2\"}", false).unwrap();
    assert_eq!(db.case_items(&k, case).unwrap()[1].shown, "{\"name\":\"b2\"}");
    assert_eq!(db.cases_with_evidence(&k, a).unwrap(), vec!["Water damage".to_string()]);
    assert!(!db.delete_evidence(a).unwrap(), "refused while the case shows it");
    assert!(db.remove_case_item(case, 0).unwrap());
    assert_eq!(db.add_case_item(&k, case, a, "{}", false).unwrap(), Some(2), "positions only grow");
    let c = db.evidence_case(&k, "u-2").unwrap().unwrap();
    assert_eq!((c.title.as_str(), c.items), ("Water damage", 2));
    assert!(db.rename_evidence_case(&k, "u-2", "Flood").unwrap());
    assert!(db.set_case_report("u-2", "/r/u-2", 7, "de").unwrap());
    let c = &db.evidence_cases(&k).unwrap()[0];
    assert_eq!((c.title.as_str(), c.report_lang.as_deref()), ("Flood", Some("de")));
    assert!(db.delete_evidence_case("u-2").unwrap());
    assert!(db.evidence_info(a).unwrap().is_some(), "deleting a case never deletes a proof");
    assert!(db.delete_evidence(a).unwrap());
}

#[test]
fn an_item_of_another_device_is_in_a_case_once_and_keeps_its_order() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(7);
    let a = db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap();
    let case = db.create_evidence_case(&k, "u-3", "Remote", 1).unwrap();
    assert_eq!(db.add_case_item(&k, case, a, "{\"name\":\"here\"}", false).unwrap(), Some(0));
    assert_eq!(db.add_remote_case_item(&k, case, "dev-b", 41, "{\"name\":\"there\"}").unwrap(), Some(1));
    assert_eq!(db.add_remote_case_item(&k, case, "dev-b", 41, "{}").unwrap(), None, "the same proof of that device once");
    assert_eq!(db.add_remote_case_item(&k, case, "dev-c", 41, "{\"name\":\"other\"}").unwrap(), Some(2), "another device's proof 41 is another one");
    let items = db.case_items(&k, case).unwrap();
    assert_eq!(items.iter().map(|i| (i.evidence_id, i.remote_device.as_deref(), i.remote_evidence)).collect::<Vec<_>>(),
        vec![(Some(a), None, None), (None, Some("dev-b"), Some(41)), (None, Some("dev-c"), Some(41))]);
    assert_eq!(items[1].shown, "{\"name\":\"there\"}");
}

#[test]
fn versions_follow_the_chain_both_ways() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(10);
    let ids: Vec<i64> = (0..4).map(|_| db.add_evidence(&k, &new(&mut rng, None, None)).unwrap().unwrap()).collect();
    for w in ids[..3].windows(2) {
        db.conn.execute("UPDATE evidence SET superseded_by = ?1 WHERE id = ?2", [w[1], w[0]]).unwrap();
    }
    let of = |id| db.evidence_versions(id).unwrap().into_iter().map(|e| e.id).collect::<Vec<_>>();
    assert_eq!(of(ids[1]), vec![ids[0], ids[2]]);
    assert_eq!(of(ids[0]), vec![ids[1], ids[2]]);
    assert!(of(ids[3]).is_empty(), "another file");
}

#[test]
fn a_file_read_again_keeps_its_proofs_and_shows_the_change() {
    // Found in AP8 on Windows: a changed file in a folder became a new document and its sent proof lost the document.
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let ctx = context(&db, "c");
    let mut rng = Rng(11);
    for marked_before in [true, false] {
        let old = document(&db, ctx, "a.txt");
        let sent = db.add_evidence(&k, &new(&mut rng, Some(old), Some(ctx))).unwrap().unwrap();
        db.record_round(&k, &round(if marked_before { 2 } else { 3 }, vec![(sent, vec![])], 10)).unwrap();
        let open = db.add_evidence(&k, &new(&mut rng, Some(old), Some(ctx))).unwrap().unwrap();
        let fresh = document(&db, ctx, "a.txt");
        let newer = marked_before.then(|| db.add_evidence(&k, &new(&mut rng, Some(fresh), Some(ctx))).unwrap().unwrap());
        db.replace_document_by(old, fresh).unwrap();
        let newer = newer.unwrap_or_else(|| db.add_evidence(&k, &new(&mut rng, Some(fresh), Some(ctx))).unwrap().unwrap());
        let rows = db.evidence_of_document(fresh).unwrap();
        assert_eq!(rows.iter().map(|e| e.id).collect::<Vec<_>>(), vec![newer, sent], "marked before: {marked_before}");
        assert_eq!(db.evidence_info(sent).unwrap().unwrap().superseded_by, Some(newer));
        assert!(db.evidence_info(open).unwrap().is_none(), "the old open version went");
    }
}

#[test]
fn a_third_version_replaces_the_open_second_one_the_sent_first_points_to() {
    // Found in AP8: the open second version could not go while the sent first pointed to it (foreign key).
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let ctx = context(&db, "c");
    let doc = document(&db, ctx, "a.txt");
    let mut rng = Rng(12);
    let first = db.add_evidence(&k, &new(&mut rng, Some(doc), Some(ctx))).unwrap().unwrap();
    db.record_round(&k, &round(4, vec![(first, vec![])], 10)).unwrap();
    let second = db.add_evidence(&k, &new(&mut rng, Some(doc), Some(ctx))).unwrap().unwrap();
    let third = db.add_evidence(&k, &new(&mut rng, Some(doc), Some(ctx))).unwrap().unwrap();
    assert!(db.evidence_info(second).unwrap().is_none());
    assert_eq!(db.evidence_info(first).unwrap().unwrap().superseded_by, Some(third));
}

/// Content `c` as the file hash in a record and as the hex the places carry.
fn content(c: u8) -> ([u8; 32], String) {
    ([c; 32], format!("{c:02x}").repeat(32))
}

pub(super) fn place(db: &Database, doc: i64, ctx: i64, path: &str, c: u8, pending: bool) {
    let f = SourceFile { document_id: doc, context_id: ctx, path: path.into(), byte_size: 3, mtime_ns: 1, sha256: content(c).1, missing_since: None };
    db.record_source_file(&f, pending).unwrap();
}

/// Marks every candidate as the background does (`enqueue`): one row per content without a proof.
fn mark(db: &Database, k: &EvidenceKeys, rng: &mut Rng) {
    for c in db.evidence_candidates(100, &[], &[]).unwrap() {
        let mut e = new(rng, c.document_id, Some(c.context_id));
        e.row.record.sha256 = content(u8::from_str_radix(&c.sha256[..2], 16).unwrap()).0;
        db.add_evidence(k, &e).unwrap();
    }
}

proptest! {
    #![proptest_config(crate::props::config())]

    /// Fable on AP8: a file read again took its old proofs along, and status and case showed the proof of the old
    /// content as that of the file now — for good when the new content already had a row (the same file in another
    /// collection, or a change back A → B → A). Over any order of changes, stamps and a copy elsewhere: the rows of
    /// the current content are the file's own with its hash; an older content or a copy elsewhere is never among them.
    #[test]
    fn only_rows_of_the_content_now_stand_for_a_file(
        changes in prop::collection::vec((0u8..3, any::<bool>()), 1..7),
        elsewhere in prop::option::of(0u8..3),
        seed: u64,
    ) {
        let db = Database::open_in_memory().unwrap();
        let k = keys();
        let mut rng = Rng(seed);
        let c1 = context(&db, "c1");
        if let Some(c) = elsewhere {
            let c2 = context(&db, "c2");
            let other = document(&db, c2, "copy.txt");
            place(&db, other, c2, "/b/copy.txt", c, false);
            mark(&db, &k, &mut rng);
        }
        let mut doc: Option<i64> = None;
        for (c, stamp) in changes {
            let fresh = document(&db, c1, "a.txt");
            place(&db, fresh, c1, "/a/a.txt", c, doc.is_some());
            if let Some(old) = doc {
                db.replace_document_by(old, fresh).unwrap();
            }
            doc = Some(fresh);
            mark(&db, &k, &mut rng);
            if stamp {
                db.conn.execute("UPDATE evidence SET state = 'stamped' WHERE state = 'open'", []).unwrap();
            }
            let now = db.evidence_of_current(fresh).unwrap();
            let sha = content(c).1;
            prop_assert!(!now.is_empty(), "the file has a row of its own, even when its bytes have one elsewhere");
            prop_assert!(now.iter().all(|r| r.sha256 == sha && r.document_id == Some(fresh)), "only its own rows of the content now: {:?}", now);
        }
    }
}

#[test]
fn migration_to_v93_keeps_the_cases() {
    let mut conn = Connection::open_in_memory().unwrap();
    Database::migrate_until(&mut conn, 92).unwrap();
    conn.execute("INSERT INTO evidence_cases (uuid, title_enc, created_at, key_gen) VALUES ('u', 'x', 1, 1)", []).unwrap();
    Database::migrate_until(&mut conn, 93).unwrap();
    let (n, note): (i64, Option<String>) = conn.query_row("SELECT COUNT(*), MAX(note_enc) FROM evidence_cases", [], |r| Ok((r.get(0)?, r.get(1)?))).unwrap();
    assert_eq!((n, note), (1, None));
}

#[test]
fn migration_to_v96_moves_the_one_receipt_into_the_purchase_list() {
    let mut conn = Connection::open_in_memory().unwrap();
    Database::migrate_until(&mut conn, 95).unwrap();
    conn.execute_batch(
        "INSERT INTO evidence_cases (uuid, title_enc, created_at, key_gen, paid, transaction_id, receipt, paid_at, paid_items)
           VALUES ('paid', 'x', 1, 1, 'single', 't1', 'jws1', 7, '[\"aa\",\"bb\"]');
         INSERT INTO evidence_cases (uuid, title_enc, created_at, key_gen, transaction_id, receipt, paid_at, refunded_transactions)
           VALUES ('refunded', 'x', 1, 1, 't2', 'jws2', 8, '[\"t2\"]');
         INSERT INTO evidence_cases (uuid, title_enc, created_at, key_gen, paid, transaction_id, receipt, paid_items)
           VALUES ('broken', 'x', 1, 1, 'single', 't3', 'jws3', 'no list');
         INSERT INTO evidence_cases (uuid, title_enc, created_at, key_gen) VALUES ('none', 'x', 1, 1);",
    )
    .unwrap();
    Database::migrate_until(&mut conn, 96).unwrap();
    let db = Database::init(conn).unwrap();
    let p = |u: &str| db.case_paid(u).unwrap().unwrap();
    let row = |kind: Option<&str>, t: &str, jws: &str, at: i64, items: &[&str]| CasePurchaseRow {
        kind: kind.map(String::from),
        transaction_id: t.into(),
        receipt: jws.into(),
        paid_at: Some(at),
        items: items.iter().map(|s| s.to_string()).collect(),
    };
    assert_eq!(p("paid").purchases, vec![row(Some("single"), "t1", "jws1", 7, &["aa", "bb"])]);
    assert_eq!(p("refunded").purchases, vec![row(None, "t2", "jws2", 8, &[])]);
    assert_eq!(p("refunded").refunded_transactions, vec!["t2".to_string()]);
    assert!(p("none").purchases.is_empty());
    let broken = &p("broken").purchases[0];
    assert_eq!((broken.kind.as_deref(), broken.paid_at, broken.items.len()), (Some("single"), None, 0), "the receipt stays, the list empty");
}
