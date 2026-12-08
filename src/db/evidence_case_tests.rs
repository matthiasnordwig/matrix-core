//! Tests for the items and the note of a case (`evidence_case_items.rs`, `evidence_cases.rs`, v93): a case takes the
//! same file (bytes, path, device) once, also from a copy noted a pass later; the file back after its document was
//! deleted gives the item's own row the new document — only the same file, only for an item whose document is gone —
//! and the item keeps its row and earlier proof; the note is sealed in its case and empty removes it.

use crate::db::evidence_tests::{context, document, keys, new};
use crate::db::models::*;
use crate::db::Database;
use crate::evidence::tests::attrappe::Rng;

#[test]
fn a_case_takes_the_same_file_once_also_from_a_copy_noted_later() {
    // Fable on AP8: the same file in two collections gets a row per document, in two passes (other `seen_at`, so other
    // `meta_sha256`); both in one case gave two items with the same name, hash and path. The same file is the same
    // hash, path and device; another path or device is another file.
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(21);
    let first = new(&mut rng, None, None);
    let add = |seen_at: u64, path: Option<&str>, device: Option<&str>| {
        let mut e = first.clone();
        e.row.record.rest.seen_at = seen_at as i64;
        if let Some(p) = path {
            e.row.record.path = p.into();
        }
        if let Some(d) = device {
            e.row.record.device.device_id = d.into();
        }
        db.add_evidence(&k, &e).unwrap().unwrap()
    };
    let a = db.add_evidence(&k, &first).unwrap().unwrap();
    let (copy, elsewhere, other_device) = (add(1, None, None), add(2, Some("/other/place.pdf"), None), add(3, None, Some("dev-2")));
    let case = db.create_evidence_case(&k, "u-9", "Copies", 3).unwrap();
    assert_eq!(db.add_case_item(&k, case, a, "{}", false).unwrap(), Some(0));
    assert_eq!(db.add_case_item(&k, case, copy, "{}", false).unwrap(), None, "the same file, noted a pass later");
    assert_eq!(db.add_case_item(&k, case, elsewhere, "{}", false).unwrap(), Some(1), "same bytes at another path");
    assert_eq!(db.add_case_item(&k, case, other_device, "{}", false).unwrap(), Some(2), "same bytes on another device");
}

#[test]
fn the_file_again_gives_the_item_its_document_back_and_the_item_keeps_its_proof() {
    // AP8: a case showed a file through the row of a document deleted since; the same file added again was refused as
    // „already in this case“. Fable on AP9: replacing checked only the checksum (a copy at another path, an item whose
    // document is still there) and moved the item to the later row (a later proof time). Now only the same file
    // (device, path, bytes) gives the item's own row its new document; the item keeps its row and earlier proof.
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    let mut rng = Rng(23);
    let ctx = context(&db, "c");
    let (d1, d2, d3, d4) = (document(&db, ctx, "a.pdf"), document(&db, ctx, "a.pdf"), document(&db, ctx, "copy.pdf"), document(&db, ctx, "b.pdf"));
    let first = new(&mut rng, Some(d1), Some(ctx));
    let mut again = NewEvidence { document_id: Some(d2), ..first.clone() };
    // the same bytes, path and device with other metadata (read again by a newer reader): not the same record, so a
    // row of its own (the same record would share row `a`, `evidence_documents_tests.rs`)
    again.row.record.rest.seen_at += 1;
    again.row.record.rest.taken_at = Some(again.row.record.rest.taken_at.unwrap_or(0) + 1);
    let mut elsewhere = NewEvidence { document_id: Some(d3), ..first.clone() };
    elsewhere.row.record.path = "/other/place.pdf".into();
    let a = db.add_evidence(&k, &first).unwrap().unwrap();
    let b = db.add_evidence(&k, &new(&mut rng, Some(d4), Some(ctx))).unwrap().unwrap();
    let (again, elsewhere) = (db.add_evidence(&k, &again).unwrap().unwrap(), db.add_evidence(&k, &elsewhere).unwrap().unwrap());
    let case = db.create_evidence_case(&k, "u-10", "Again", 1).unwrap();
    assert_eq!(db.add_case_item(&k, case, b, "{\"name\":\"b\"}", false).unwrap(), Some(0));
    assert_eq!(db.add_case_item(&k, case, a, "{\"name\":\"a\"}", true).unwrap(), Some(1));
    assert_eq!(db.case_item_showing_file(&k, case, again).unwrap(), Some(1), "the same file through another row");
    assert!(!db.reattach_case_item(&k, case, 1, again, d2).unwrap(), "the item's document is still there");
    db.delete_document(d1).unwrap();
    assert_eq!(db.evidence_info(a).unwrap().unwrap().document_id, None);
    assert!(!db.reattach_case_item(&k, case, 0, again, d2).unwrap(), "item 0 is another file");
    assert!(!db.reattach_case_item(&k, case, 1, elsewhere, d3).unwrap(), "the same bytes at another path");
    assert!(!db.reattach_case_item(&k, case, 7, again, d2).unwrap(), "no item there");
    assert!(!db.reattach_case_item(&k, case, 1, again, d4).unwrap(), "d4 does not link that row");
    assert!(db.reattach_case_item(&k, case, 1, again, d2).unwrap());
    let items = db.case_items(&k, case).unwrap();
    assert_eq!(items.iter().map(|i| (i.position, i.evidence_id, i.shown.as_str(), i.hash_only)).collect::<Vec<_>>(),
        vec![(0, Some(b), "{\"name\":\"b\"}", false), (1, Some(a), "{\"name\":\"a\"}", true)], "its row, its proof, its options");
    assert_eq!(db.evidence_info(a).unwrap().unwrap().document_id, Some(d2), "the file is back");
    assert!(!db.reattach_case_item(&k, case, 1, again, d2).unwrap(), "once");
    // an item of another device has no row here
    assert_eq!(db.add_remote_case_item(&k, case, "dev-b", 5, "{}").unwrap(), Some(2));
    assert!(!db.reattach_case_item(&k, case, 2, again, d2).unwrap());
}

#[test]
fn the_note_is_sealed_in_its_case_and_empty_removes_it() {
    let db = Database::open_in_memory().unwrap();
    let k = keys();
    db.create_evidence_case(&k, "u-11", "Note", 1).unwrap();
    db.create_evidence_case(&k, "u-12", "Other", 1).unwrap();
    assert_eq!(db.case_note(&k, "u-11").unwrap(), Some(CaseNote::default()));
    assert_eq!(db.case_note(&k, "nope").unwrap(), None);
    assert!(!db.set_case_note(&k, "nope", "x", 1).unwrap());
    assert!(db.set_case_note(&k, "u-11", "Zeuge: Nachbar, 14 Uhr\nzweite Zeile", 1_765_000_000_000).unwrap());
    assert_eq!(db.case_note(&k, "u-11").unwrap().unwrap(), CaseNote { text: "Zeuge: Nachbar, 14 Uhr\nzweite Zeile".into(), at: Some(1_765_000_000_000) });
    let stored: String = db.conn.query_row("SELECT note_enc FROM evidence_cases WHERE uuid = 'u-11'", [], |r| r.get(0)).unwrap();
    assert!(!stored.contains("Zeuge") && stored.starts_with("1:"), "sealed, with its key version");
    // moved to another case it does not open
    db.conn.execute("UPDATE evidence_cases SET note_enc = (SELECT note_enc FROM evidence_cases WHERE uuid = 'u-11') WHERE uuid = 'u-12'", []).unwrap();
    assert!(db.case_note(&k, "u-12").is_err());
    assert!(db.set_case_note(&k, "u-11", "", 2).unwrap());
    assert_eq!(db.case_note(&k, "u-11").unwrap(), Some(CaseNote::default()), "empty = no note, no time");
}
