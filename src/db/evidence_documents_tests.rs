//! Tests for one proof per file over several collections (`evidence_documents`, schema_v94): the migration links every
//! row to the document of its old column and drops the column; the same file (bytes, path, device, place, rest; only
//! the time noted aside) in several collections is one row each document links to, also when added later or after its
//! document was deleted; a copy elsewhere (other path, device or metadata) gets its own; a row goes only with „Delete
//! proof“ or, open, with its last link (property over any order of additions, changes, deletions, rounds and cases);
//! carrying a collection names its own document; a bundle links a received row to each document it arrives for, a
//! restored backup leaves the links as they are (its document is found by the checksum alone); a row a case shows
//! stays when its document's content changes before it went out; a file read by a folder update still running is a
//! candidate at once, one replacing a document at the same path only once the update confirmed it. `ingested_at_of` names only
//! documents still there.

use std::collections::{BTreeMap, BTreeSet};

use proptest::prelude::*;
use rusqlite::Connection;

use crate::db::evidence_tests::{context, document, keys, place};
use crate::db::models::*;
use crate::db::Database;
use crate::evidence::fields::{Record, Row};
use crate::evidence::keys::EvidenceKeys;
use crate::evidence::tests::attrappe::{self, Rng};

/// File `f` of a small fixed set around one base record: 0 the base; 1 the same bytes at another path; 2 on another
/// device; 3 with another time taken (other metadata); 4 other bytes. `seen` is the time it is noted; the device's
/// stated name changes with it (not part of the file).
fn file(base: &Record, f: u8, seen: i64) -> Record {
    let mut r = base.clone();
    match f {
        1 => r.path = format!("{}/copy", base.path),
        2 => r.device.device_id = format!("{}-2", base.device.device_id),
        3 => r.rest.taken_at = Some(base.rest.taken_at.unwrap_or(0).wrapping_add(1)),
        4 => r.sha256[0] ^= 1,
        _ => {}
    }
    r.rest.seen_at = seen;
    r.device.name = Some(format!("name {seen}"));
    r
}

fn noted(rng: &mut Rng, record: Record, doc: i64, ctx: i64) -> NewEvidence {
    let row = Row { record, nonces: attrappe::row(rng).nonces };
    let seen_at = row.record.rest.seen_at;
    NewEvidence { row, document_id: Some(doc), context_id: Some(ctx), root_id: None, why: EvidenceWhy::New, seen_at }
}

fn sent(db: &Database, k: &EvidenceKeys, ids: &[i64], root: u8) {
    let mut calendars = BTreeMap::new();
    calendars.insert("https://alice.example".to_string(), vec![0xf0, 1, 9, 0]);
    let paths = ids.iter().map(|id| (*id, vec![])).collect();
    db.record_round(k, &NewRound { root: [root; 32], sent_at: 10, calendars, paths }).unwrap();
}

fn rows_of(db: &Database, doc: i64) -> Vec<i64> {
    db.evidence_of_document(doc).unwrap().into_iter().map(|e| e.id).collect()
}

#[test]
fn migration_to_v94_links_every_row_to_its_document() {
    let mut conn = Connection::open_in_memory().unwrap();
    conn.execute_batch("PRAGMA foreign_keys = ON;").unwrap();
    Database::migrate_until(&mut conn, 93).unwrap();
    conn.execute_batch(
        "INSERT INTO contexts (id, name, chunking_strategy) VALUES (1, 'a', 'structural'), (2, 'b', 'structural');
         INSERT INTO documents (id, context_id, name) VALUES (10, 1, 'x.pdf'), (11, 2, 'x.pdf');
         INSERT INTO evidence (id, sha256, byte_size, meta_sha256, meta_enc, nonces_enc, device_id, document_id, context_id, why, seen_at, state, key_gen)
         VALUES (1, 'aa', 1, 'm1', '', '', 'd', 10, 1, 'new', 1, 'stamped', 1),
                (2, 'aa', 1, 'm2', '', '', 'd', 11, 2, 'new', 2, 'sent', 1),
                (3, 'bb', 1, 'm3', '', '', 'd', NULL, 1, 'new', 3, 'stamped', 1);",
    )
    .unwrap();
    Database::migrate_until(&mut conn, 94).unwrap();
    let links: Vec<(i64, i64)> = conn
        .prepare("SELECT evidence_id, document_id FROM evidence_documents ORDER BY evidence_id")
        .unwrap()
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(links, vec![(1, 10), (2, 11)], "each row keeps its document, earlier duplicates stay two rows");
    let column: i64 = conn.query_row("SELECT COUNT(*) FROM pragma_table_info('evidence') WHERE name = 'document_id'", [], |r| r.get(0)).unwrap();
    assert_eq!(column, 0, "one place for the documents of a row");
    let rows: i64 = conn.query_row("SELECT COUNT(*) FROM evidence", [], |r| r.get(0)).unwrap();
    assert_eq!(rows, 3);
    let db = Database::init(conn).unwrap();
    assert_eq!(db.evidence_info(1).unwrap().unwrap().document_id, Some(10));
    db.delete_document(10).unwrap();
    let info = db.evidence_info(1).unwrap().expect("a proof outlives its document");
    assert_eq!((info.document_id, info.state.as_str()), (None, "stamped"));
}

#[test]
fn the_same_file_in_two_collections_is_one_row_and_a_copy_elsewhere_its_own() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(31);
    let base = attrappe::record(&mut rng);
    let (c1, c2, c3) = (context(&db, "c1"), context(&db, "c2"), context(&db, "c3"));
    let (a, b) = (document(&db, c1, "x.pdf"), document(&db, c2, "x.pdf"));
    // one pass: both collections note the same record
    let first = db.add_evidence(&k, &noted(&mut rng, file(&base, 0, 100), a, c1)).unwrap().unwrap();
    assert_eq!(db.add_evidence(&k, &noted(&mut rng, file(&base, 0, 100), b, c2)).unwrap(), None);
    assert_eq!((rows_of(&db, a), rows_of(&db, b)), (vec![first], vec![first]));
    sent(&db, &k, &[first], 1);
    // a week later the same file goes into a third collection: it takes the proof already sent
    let c = document(&db, c3, "x.pdf");
    assert_eq!(db.add_evidence(&k, &noted(&mut rng, file(&base, 0, 900), c, c3)).unwrap(), None);
    assert_eq!(rows_of(&db, c), vec![first]);
    assert_eq!(db.evidence_documents_of(first).unwrap(), vec![a, b, c]);
    // copies elsewhere: other path, other device, other metadata — each its own row
    for f in 1..=3 {
        let d = document(&db, c3, "copy.pdf");
        let id = db.add_evidence(&k, &noted(&mut rng, file(&base, f, 900), d, c3)).unwrap().expect("a copy elsewhere is another file");
        assert_ne!(id, first);
        assert_eq!(rows_of(&db, d), vec![id]);
    }
    // carrying a collection names the row's document in it
    let carried = |ctx| db.evidence_to_carry(Some(ctx)).unwrap().into_iter().map(|e| (e.id, e.document_id)).collect::<Vec<_>>();
    assert_eq!(carried(c2), vec![(first, Some(b))]);
    assert_eq!(carried(c1), vec![(first, Some(a))]);
    // the document deleted and the file read again: its proof comes back
    db.delete_document(a).unwrap();
    assert_eq!(db.evidence_documents_of(first).unwrap(), vec![b, c]);
    let again = document(&db, c1, "x.pdf");
    assert_eq!(db.add_evidence(&k, &noted(&mut rng, file(&base, 0, 2000), again, c1)).unwrap(), None);
    assert_eq!(rows_of(&db, again), vec![first]);
    // a file read anew (`replace_document_by`) takes over the old document's links, the others keep theirs
    let fresh = document(&db, c2, "x.pdf");
    db.replace_document_by(b, fresh).unwrap();
    assert_eq!(db.evidence_documents_of(first).unwrap(), vec![c, again, fresh]);
}

#[test]
fn a_document_linked_to_a_row_is_no_candidate_and_one_without_is() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(32);
    let base = attrappe::record(&mut rng);
    let sha = crate::evidence::fields::hex(&base.sha256);
    let (c1, c2) = (context(&db, "c1"), context(&db, "c2"));
    let (a, b) = (document(&db, c1, "x.pdf"), document(&db, c2, "x.pdf"));
    for (d, ctx) in [(a, c1), (b, c2)] {
        let f = SourceFile { document_id: d, context_id: ctx, path: base.path.clone(), byte_size: 3, mtime_ns: 1, sha256: sha.clone(), missing_since: None };
        db.record_source_file(&f, false).unwrap();
    }
    let docs = |db: &Database| db.evidence_candidates(10, &[], &[]).unwrap().into_iter().map(|c| c.document_id).collect::<Vec<_>>();
    assert_eq!(docs(&db), vec![Some(a), Some(b)]);
    db.add_evidence(&k, &noted(&mut rng, file(&base, 0, 1), a, c1)).unwrap().unwrap();
    assert_eq!(docs(&db), vec![Some(b)], "the bytes have a row, but b links none: a candidate");
    assert_eq!(db.add_evidence(&k, &noted(&mut rng, file(&base, 0, 2), b, c2)).unwrap(), None);
    assert!(docs(&db).is_empty());
    assert!(db.documents_without_place_or_evidence(10).unwrap().is_empty());
}

#[test]
fn a_bundle_links_a_known_row_to_each_document_it_arrives_for() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(33);
    let (c1, c2) = (context(&db, "c"), context(&db, "d"));
    let (a, b) = (document(&db, c1, "x.pdf"), document(&db, c2, "x.pdf"));
    let row = attrappe::row(&mut rng);
    let received = |doc, ctx| ReceivedEvidence { row: &row, document_id: Some(doc), context_id: Some(ctx), why: "new", seen_at: 1, link_known: true };
    let (id, new) = db.receive_evidence(&k, &received(a, c1)).unwrap();
    assert!(new);
    // the same bundle into a second collection: the same row, linked there too
    assert_eq!(db.receive_evidence(&k, &received(b, c2)).unwrap(), (id, false));
    assert_eq!(db.evidence_documents_of(id).unwrap(), vec![a, b]);
    db.receive_evidence(&k, &received(a, c1)).unwrap();
    assert_eq!(db.evidence_documents_of(id).unwrap(), vec![a, b], "taking it again changes nothing");
}

/// Fable: a restored backup finds the document by the checksum alone, the first with these bytes at any path. The
/// copy's row must not go to the other document (it would show the copy's later date and path there).
#[test]
fn a_restored_backup_leaves_the_links_as_they_are() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(35);
    let base = attrappe::record(&mut rng);
    let ctx = context(&db, "c");
    let place = |name: &str, path: &str| {
        let d = document(&db, ctx, name);
        let sha = crate::evidence::fields::hex(&base.sha256);
        let f = SourceFile { document_id: d, context_id: ctx, path: path.into(), byte_size: 3, mtime_ns: 1, sha256: sha, missing_since: None };
        db.record_source_file(&f, false).unwrap();
        d
    };
    let (five, nine) = (place("f.pdf", "/a/f.pdf"), place("f.pdf", "/b/f.pdf"));
    let at = |path: &str, seen| {
        let mut r = file(&base, 0, seen);
        r.path = path.into();
        r
    };
    let r1 = db.add_evidence(&k, &noted(&mut rng, at("/a/f.pdf", 1), five, ctx)).unwrap().unwrap();
    let r2 = db.add_evidence(&k, &noted(&mut rng, at("/b/f.pdf", 2), nine, ctx)).unwrap().unwrap();
    sent(&db, &k, &[r1, r2], 1);
    // restore: each row, its document found by the checksum (as `backup.rs` does)
    for id in [r1, r2] {
        let row = db.evidence_row(&k, id).unwrap();
        let (doc, c) = db.document_by_file_sha(&crate::evidence::fields::hex(&row.record.sha256)).unwrap().unwrap();
        assert_eq!(doc, five, "the first document with these bytes");
        let got = db.receive_evidence(&k, &ReceivedEvidence { row: &row, document_id: Some(doc), context_id: Some(c), why: "new", seen_at: 1, link_known: false });
        assert_eq!(got.unwrap(), (id, false));
    }
    assert_eq!((db.evidence_documents_of(r1).unwrap(), db.evidence_documents_of(r2).unwrap()), (vec![five], vec![nine]));
}

#[test]
fn an_open_row_a_case_shows_stays_when_the_content_changes() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(34);
    let base = attrappe::record(&mut rng);
    let ctx = context(&db, "c");
    let d = document(&db, ctx, "x.pdf");
    let first = db.add_evidence(&k, &noted(&mut rng, file(&base, 0, 1), d, ctx)).unwrap().unwrap();
    let case = db.create_evidence_case(&k, "u-1", "Case", 1).unwrap();
    db.add_case_item(&k, case, first, "{}", false).unwrap();
    let second = db.add_evidence(&k, &noted(&mut rng, file(&base, 4, 2), d, ctx)).unwrap().unwrap();
    let kept = db.evidence_info(first).unwrap().expect("the case's row stays");
    assert_eq!((kept.state.as_str(), kept.superseded_by), ("open", Some(second)));
    assert_eq!(rows_of(&db, d).len(), 2, "both versions belong to the document");
    assert!(db.open_evidence(10).unwrap().contains(&first), "stamped like any other");
}

/// One step of the property: an action on the documents of three collections.
#[derive(Debug, Clone)]
enum Step {
    /// A new document in collection `ctx` holding file `f`.
    Add { f: u8, ctx: usize },
    /// Document `doc` (index among those made) read again with file `f`.
    Change { doc: usize, f: u8 },
    DeleteDocument { doc: usize },
    /// „Delete proof“ of document `doc` (refused while a case shows one of its rows).
    DeleteProof { doc: usize },
    /// A round takes every open row.
    Send,
    /// The row of document `doc`'s content now into the case.
    Case { doc: usize },
}

fn step() -> impl Strategy<Value = Step> {
    prop_oneof![
        3 => (0u8..5, 0usize..3).prop_map(|(f, ctx)| Step::Add { f, ctx }),
        2 => (0usize..8, 0u8..5).prop_map(|(doc, f)| Step::Change { doc, f }),
        1 => (0usize..8).prop_map(|doc| Step::DeleteDocument { doc }),
        1 => (0usize..8).prop_map(|doc| Step::DeleteProof { doc }),
        1 => Just(Step::Send),
        1 => (0usize..8).prop_map(|doc| Step::Case { doc }),
    ]
}

/// Document `i` (among those made, round robin) unless deleted.
fn live(docs: &[(i64, i64, Option<u8>)], i: usize) -> Option<(i64, i64, Option<u8>)> {
    docs.get(i % docs.len().max(1)).copied().filter(|d| d.2.is_some())
}

/// Every row with its state and the documents linking it.
fn snapshot(db: &Database) -> BTreeMap<i64, (String, BTreeSet<i64>)> {
    let mut out: BTreeMap<i64, (String, BTreeSet<i64>)> = BTreeMap::new();
    let mut stmt = db.conn.prepare("SELECT id, state FROM evidence").unwrap();
    for (id, state) in stmt.query_map([], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?))).unwrap().map(Result::unwrap) {
        out.insert(id, (state, db.evidence_documents_of(id).unwrap().into_iter().collect()));
    }
    out
}

proptest! {
    #![proptest_config(crate::props::config())]

    /// One row per file, every collection points to it, deleted only with the last link: over any order of
    /// additions to three collections, changes, deleted documents, „Delete proof“, rounds and cases — no two rows are
    /// the same file; a document links at most one row of its content now, of exactly its file, and one right after
    /// it was noted; versions never run in a circle; a row vanishes only by „Delete proof“ of a document linking it or, still open, when the document
    /// it last belonged to changed; a row in a case never vanishes; every link names a row and a document.
    #[test]
    fn one_row_per_file_each_collection_links_it_deleted_with_the_last_link(
        steps in prop::collection::vec(step(), 1..24),
        seed: u64,
    ) {
        let db = Database::open_in_memory().unwrap();
        let k = keys();
        let mut rng = Rng(seed);
        let base = attrappe::record(&mut rng);
        let ctxs = [context(&db, "c0"), context(&db, "c1"), context(&db, "c2")];
        let case = db.create_evidence_case(&k, "u-1", "Case", 1).unwrap();
        // documents made, with their file now (`None` once deleted)
        let mut docs: Vec<(i64, i64, Option<u8>)> = Vec::new();
        // every file a document held (the same bytes at another path keep the earlier row: one row per content)
        let mut held: BTreeMap<i64, BTreeSet<u8>> = BTreeMap::new();
        for (n, s) in steps.into_iter().enumerate() {
            let seen = 1000 + n as i64;
            // the rows the case shows (it takes the same file once: a second row of it may not go in)
            let in_case: BTreeSet<i64> = db.conn.prepare("SELECT evidence_id FROM evidence_case_items").unwrap()
                .query_map([], |r| r.get(0)).unwrap().map(Result::unwrap).collect();
            let before = snapshot(&db);
            let mut noted_now: Option<(i64, u8)> = None;
            match s.clone() {
                Step::Add { f, ctx } => {
                    let d = document(&db, ctxs[ctx], "x.pdf");
                    db.add_evidence(&k, &noted(&mut rng, file(&base, f, seen), d, ctxs[ctx])).unwrap();
                    docs.push((d, ctxs[ctx], Some(f)));
                    held.entry(d).or_default().insert(f);
                    noted_now = Some((d, f));
                }
                Step::Change { doc, f } => {
                    if let Some((d, ctx, _)) = live(&docs, doc) {
                        db.add_evidence(&k, &noted(&mut rng, file(&base, f, seen), d, ctx)).unwrap();
                        let i = doc % docs.len();
                        docs[i].2 = Some(f);
                        held.entry(d).or_default().insert(f);
                        noted_now = Some((d, f));
                    }
                }
                Step::DeleteDocument { doc } => {
                    if let Some((d, _, _)) = live(&docs, doc) {
                        db.delete_document(d).unwrap();
                        let i = doc % docs.len();
                        docs[i].2 = None;
                    }
                }
                Step::DeleteProof { doc } => {
                    if let Some((d, _, _)) = live(&docs, doc) {
                        let rows = rows_of(&db, d);
                        if !rows.iter().any(|r| in_case.contains(r)) {
                            for r in rows {
                                prop_assert!(db.delete_evidence(r).unwrap());
                            }
                        }
                    }
                }
                Step::Send => {
                    let open = db.open_evidence(100).unwrap();
                    if !open.is_empty() {
                        sent(&db, &k, &open, n as u8);
                    }
                }
                Step::Case { doc } => {
                    if let Some((d, _, Some(f))) = live(&docs, doc) {
                        let sha = crate::evidence::fields::hex(&file(&base, f, 0).sha256);
                        if let Some(r) = db.evidence_of_document(d).unwrap().into_iter().find(|r| r.sha256 == sha) {
                            db.add_case_item(&k, case, r.id, "{}", false).unwrap();
                        }
                    }
                }
            }
            let after = snapshot(&db);
            let records: Vec<(i64, Record)> = after.keys().map(|id| (*id, db.evidence_row(&k, *id).unwrap().record)).collect();
            for (i, (x, a)) in records.iter().enumerate() {
                for (y, b) in &records[i + 1..] {
                    prop_assert!(!a.same_file(b), "rows {} and {} are the same file ({:?})", x, y, s);
                }
            }
            for &(d, _, f) in &docs {
                let Some(f) = f else { continue };
                let want = file(&base, f, 0);
                let sha = crate::evidence::fields::hex(&want.sha256);
                let now: Vec<Record> = db.evidence_of_document(d).unwrap().into_iter().filter(|r| r.sha256 == sha)
                    .map(|r| db.evidence_row(&k, r.id).unwrap().record).collect();
                let own = now.iter().filter(|r| r.same_file(&want)).count();
                prop_assert!(own <= 1, "document {} links {} rows of its file", d, own);
                for r in &now {
                    prop_assert!(held[&d].iter().any(|g| r.same_file(&file(&base, *g, 0))), "document {} links the row of a copy elsewhere", d);
                }
                if noted_now == Some((d, f)) {
                    prop_assert_eq!(own, 1, "just noted, document {} has its row", d);
                }
            }
            for (id, (state, links)) in &before {
                if after.contains_key(id) {
                    continue;
                }
                prop_assert!(!in_case.contains(id), "row {} of a case went ({:?})", id, s);
                let allowed = match &s {
                    Step::DeleteProof { doc } => links.contains(&docs[doc % docs.len()].0),
                    Step::Change { doc, .. } => state == "open" && links.iter().all(|l| *l == docs[doc % docs.len()].0),
                    _ => false,
                };
                prop_assert!(allowed, "row {} ({}, linked {:?}) went with {:?}", id, state, links, s);
            }
            let next: BTreeMap<i64, Option<i64>> = db.conn.prepare("SELECT id, superseded_by FROM evidence").unwrap()
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?))).unwrap().map(Result::unwrap).collect();
            for start in next.keys() {
                let (mut at, mut seen) = (Some(*start), BTreeSet::new());
                while let Some(id) = at {
                    prop_assert!(seen.insert(id), "the versions of row {} run in a circle ({:?})", start, s);
                    at = next.get(&id).copied().flatten();
                }
            }
            let dangling: i64 = db.conn.query_row(
                "SELECT COUNT(*) FROM evidence_documents l WHERE NOT EXISTS (SELECT 1 FROM evidence e WHERE e.id = l.evidence_id)
                    OR NOT EXISTS (SELECT 1 FROM documents d WHERE d.id = l.document_id)", [], |r| r.get(0)).unwrap();
            prop_assert_eq!(dangling, 0);
        }
    }
}

/// A file read by a folder update that is still running (its place `pending` until the whole job ends, hours for a
/// large folder) is a candidate as soon as it is read: its bytes were hashed while reading, so the stamp need not wait
/// for the job (reported on the PC 2026-12-09: 1 252 files read, none noted for hours, and an interrupted job started
/// over). A file read again in place of an older document at the same path still waits for the job, which hands the
/// old proofs over and marks it `changed`.
#[test]
fn a_file_being_read_is_a_candidate_unless_it_replaces_one() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db, "c");
    let (old, fresh, again) = (document(&db, ctx, "old.txt"), document(&db, ctx, "new.txt"), document(&db, ctx, "old2.txt"));
    let (entry1, entry2) = (document(&db, ctx, "z/1.txt"), document(&db, ctx, "z/2.txt"));
    place(&db, old, ctx, "/a/old.txt", 1, false);
    place(&db, fresh, ctx, "/a/new.txt", 2, true);
    place(&db, again, ctx, "/a/old.txt", 3, true);
    // a new zip: its documents share the path and wait for nothing but each other
    place(&db, entry1, ctx, "/a/z.zip", 4, true);
    place(&db, entry2, ctx, "/a/z.zip", 5, true);
    let docs = |db: &Database| db.evidence_candidates(10, &[], &[]).unwrap().into_iter().map(|c| c.document_id).collect::<Vec<_>>();
    assert_eq!(docs(&db), vec![Some(old), Some(fresh), Some(entry1), Some(entry2)], "new files at once, the replacing version not yet");
    db.confirm_pending_sources(ctx, &[again]).unwrap();
    assert_eq!(docs(&db), vec![Some(old), Some(fresh), Some(again), Some(entry1), Some(entry2)], "the replacing version once the job confirmed it");
}

/// `ingested_at_of` names the documents that are still there with their read time, a deleted one not at all.
#[test]
fn ingested_at_of_names_only_documents_still_there() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db, "Shelf");
    let (a, b) = (document(&db, ctx, "a.md"), document(&db, ctx, "b.md"));
    let at_a = db.document(a).unwrap().unwrap().ingested_at;
    db.delete_document(b).unwrap();
    assert_eq!(db.ingested_at_of(&[b, a, 999]).unwrap(), vec![(a, at_a)]);
    assert_eq!(db.ingested_at_of(&[]).unwrap(), vec![]);
}
