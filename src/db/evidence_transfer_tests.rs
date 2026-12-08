//! Tests for `evidence_transfer.rs`: carried rows are only sent or stamped ones of the collection (or all, also of a
//! deleted collection); a received round is matched by its root, a received row by file and record, so carrying twice
//! changes nothing; a received row keeps the stamping device, is never open, and its proof and sealed values read back
//! under the new ids. Places in a folder are told apart from kept copies; a document is found by its file hash.

use std::collections::BTreeMap;

use proptest::prelude::*;

use crate::db::models::*;
use crate::db::Database;
use crate::evidence::keys::EvidenceKeys;
use crate::evidence::tests::attrappe::{self, Rng};

fn keys() -> EvidenceKeys {
    EvidenceKeys::new([(1, &[7u8; 32][..])]).unwrap()
}

fn context(db: &Database) -> i64 {
    let n: i64 = db.conn.query_row("SELECT COUNT(*) FROM contexts", [], |r| r.get(0)).unwrap();
    db.create_context(&NewContext { name: format!("c{n}"), chunking_strategy: "structural".into(), ..Default::default() }).unwrap().id
}

fn received(root: u8) -> ReceivedRound {
    let mut calendars = BTreeMap::new();
    calendars.insert("https://alice.example".to_string(), vec![0xf0, 1, root, 0]);
    ReceivedRound { root: [root; 32], leaves: 3, sent_at: 100, calendars }
}

#[test]
fn only_sent_and_stamped_rows_of_the_collection_are_carried() {
    let (db, k) = (Database::open_in_memory().unwrap(), keys());
    let (a, b) = (context(&db), context(&db));
    let mut rng = Rng(3);
    let mut add = |ctx: i64| {
        let e = NewEvidence { row: attrappe::row(&mut rng), document_id: None, context_id: Some(ctx), root_id: None, why: EvidenceWhy::New, seen_at: 1 };
        db.add_evidence(&k, &e).unwrap().unwrap()
    };
    let (open_a, sent_a, sent_b) = (add(a), add(a), add(b));
    db.record_round(&k, &NewRound { root: [1; 32], sent_at: 1, calendars: received(1).calendars, paths: vec![(sent_a, vec![]), (sent_b, vec![])] }).unwrap();
    let ids = |c| db.evidence_to_carry(c).unwrap().into_iter().map(|i| i.id).collect::<Vec<_>>();
    assert_eq!(ids(Some(a)), vec![sent_a], "the open row has no proof yet");
    assert_eq!(ids(None), vec![sent_a, sent_b]);
    db.delete_context(b).unwrap();
    assert_eq!(ids(None), vec![sent_a, sent_b], "a deleted collection's proofs stay in the backup");
    let _ = open_a;
}

#[test]
fn a_round_is_matched_by_its_root() {
    let (db, k) = (Database::open_in_memory().unwrap(), keys());
    let (id, new) = db.receive_round(&k, &received(9)).unwrap();
    assert!(new);
    assert_eq!(db.receive_round(&k, &received(9)).unwrap(), (id, false));
    let r = db.stamp_round(&k, id).unwrap();
    assert_eq!((r.state.as_str(), r.leaves, r.calendars.clone()), ("pending", 3, received(9).calendars));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Any row received twice is one row; it keeps the stamping device, is `sent`, its record and path read back.
    #[test]
    fn a_received_row_reads_back_and_is_one_row(seed in any::<u64>(), path in proptest::collection::vec(any::<u8>(), 0..40)) {
        let (db, k) = (Database::open_in_memory().unwrap(), keys());
        let row = attrappe::row(&mut Rng(seed));
        let ctx = context(&db);
        let e = ReceivedEvidence { row: &row, document_id: None, context_id: Some(ctx), why: "existing", seen_at: 7, link_known: false };
        let (id, new) = db.receive_evidence(&k, &e).unwrap();
        prop_assert!(new);
        prop_assert_eq!(db.receive_evidence(&k, &e).unwrap(), (id, false));
        let (round, _) = db.receive_round(&k, &received(4)).unwrap();
        prop_assert!(db.receive_proof(&k, id, round, &path).unwrap());
        prop_assert!(!db.receive_proof(&k, id, round, &path).unwrap());
        let info = db.evidence_info(id).unwrap().unwrap();
        prop_assert_eq!(info.state.as_str(), "sent");
        prop_assert_eq!(&info.device_id, &row.record.device.device_id);
        prop_assert_eq!(db.evidence_row(&k, id).unwrap(), row);
        let proofs = db.proofs_of(&k, id).unwrap();
        prop_assert_eq!(proofs.len(), 1);
        prop_assert_eq!(&proofs[0].1, &path);
    }
}

#[test]
fn a_known_row_only_gets_a_document_it_lacked() {
    let (db, k) = (Database::open_in_memory().unwrap(), keys());
    let ctx = context(&db);
    let doc = db
        .create_document(&NewDocument { context_id: ctx, name: "d".into(), zip_entry: None, byte_size: None, page_count: None, content_hash: None, extracted_text: None })
        .unwrap()
        .id;
    let row = attrappe::row(&mut Rng(5));
    let (id, _) = db.receive_evidence(&k, &ReceivedEvidence { row: &row, document_id: None, context_id: None, why: "new", seen_at: 1, link_known: false }).unwrap();
    db.receive_evidence(&k, &ReceivedEvidence { row: &row, document_id: Some(doc), context_id: Some(ctx), why: "new", seen_at: 1, link_known: false }).unwrap();
    let info = db.evidence_info(id).unwrap().unwrap();
    assert_eq!((info.document_id, info.context_id), (Some(doc), Some(ctx)));
}

#[test]
fn folder_files_and_documents_by_hash() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db);
    let doc = |name: &str| {
        db.create_document(&NewDocument { context_id: ctx, name: name.into(), zip_entry: None, byte_size: None, page_count: None, content_hash: None, extracted_text: None })
            .unwrap()
            .id
    };
    let (in_folder, upload) = (doc("a"), doc("b"));
    db.record_source_root(ctx, "/f", true, true).unwrap();
    let place = |d: i64, path: &str, sha: &str| {
        let f = SourceFile { document_id: d, context_id: ctx, path: path.into(), byte_size: 1, mtime_ns: 1, sha256: sha.into(), missing_since: None };
        db.record_source_file(&f, false).unwrap();
    };
    place(in_folder, "/f/a.pdf", "aa");
    place(upload, "/data/originals/b.pdf", "bb");
    assert_eq!(db.folder_file_paths(ctx).unwrap(), ["/f/a.pdf".to_string()].into_iter().collect());
    assert_eq!(db.document_by_file_sha("bb").unwrap(), Some((upload, ctx)));
    assert_eq!(db.document_by_file_sha("cc").unwrap(), None);
}
