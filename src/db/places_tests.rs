//! Tests for `places.rs` and schema_v88: a document with several places is missing only when all are; places
//! are added, listed and removed one by one; the migration keeps every row and the open folds documents stored
//! twice (same content, one-document files) into the oldest, leaving archives with several entries alone.

use rusqlite::{params, Connection};

use super::Database;
use crate::db::models::*;

fn context(db: &Database) -> i64 {
    db.create_context(&NewContext { name: "P".into(), chunking_strategy: "structural".into(), ..Default::default() })
        .unwrap()
        .id
}

fn document(db: &Database, ctx: i64, name: &str, text: &str) -> i64 {
    entry(db, ctx, name, None, text)
}

/// A document under the title `name` read from `file` (its file or archive entry; `zip_entry`).
fn entry(db: &Database, ctx: i64, name: &str, file: Option<&str>, text: &str) -> i64 {
    let doc = db
        .create_document(&NewDocument {
            context_id: ctx,
            name: name.into(),
            zip_entry: file.map(str::to_string),
            byte_size: None,
            page_count: None,
            content_hash: None,
            extracted_text: Some(text.into()),
        })
        .unwrap()
        .id;
    db.create_chunk(&NewChunk {
        context_id: ctx,
        document_id: doc,
        chunk_index: 0,
        char_start: 0,
        char_end: text.len() as i64,
        text: text.into(),
        signature: None,
        is_omitted: false,
        metadata: "{}".into(),
    })
    .unwrap();
    doc
}

fn place(doc: i64, ctx: i64, path: &str, sha: &str) -> SourceFile {
    SourceFile { document_id: doc, context_id: ctx, path: path.into(), byte_size: 5, mtime_ns: 1, sha256: sha.into(), missing_since: None }
}

fn found(db: &Database, ctx: i64, word: &str) -> usize {
    db.keyword_search_context(ctx, word, 10, None).unwrap().len()
}

#[test]
fn a_document_is_missing_only_when_every_place_is() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db);
    let doc = document(&db, ctx, "Vertrag", "Kündigungsfrist drei Monate");
    db.add_place(&place(doc, ctx, "/a/Vertrag.pdf", "h1")).unwrap();
    db.add_place(&place(doc, ctx, "/b/Vertrag.pdf", "h1")).unwrap();
    assert_eq!(db.documents_with_content(ctx, "h1", &[]).unwrap(), vec![doc]);

    db.mark_sources_missing(ctx, &["/a/Vertrag.pdf".into()], 100).unwrap();
    assert_eq!(found(&db, ctx, "Kündigungsfrist"), 1, "one place left, still found");
    assert!(db.missing_document_ids(ctx).unwrap().is_empty());
    assert!(db.missing_source_documents(&[ctx]).unwrap().is_empty());

    db.mark_sources_missing(ctx, &["/b/Vertrag.pdf".into()], 200).unwrap();
    assert_eq!(found(&db, ctx, "Kündigungsfrist"), 0, "every place gone");
    assert!(db.missing_document_ids(ctx).unwrap().contains(&doc));
    assert_eq!(db.missing_source_documents(&[ctx]).unwrap().len(), 2, "both gone places listed");

    db.set_source_present(ctx, "/b/Vertrag.pdf", 5, 1).unwrap();
    assert_eq!(found(&db, ctx, "Kündigungsfrist"), 1, "back at one place");
}

#[test]
fn places_are_listed_in_order_and_removed_one_by_one() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db);
    let doc = document(&db, ctx, "Vorlage", "Vorlage Text");
    for p in ["/x/Vorlage.docx", "/y/Vorlage.docx", "/z/Vorlage.docx"] {
        db.add_place(&place(doc, ctx, p, "h2")).unwrap();
    }
    db.add_place(&place(doc, ctx, "/y/Vorlage.docx", "h2")).unwrap(); // the same path again stays one row
    let paths: Vec<String> = db.places_of(&[doc]).unwrap()[&doc].iter().map(|(p, _)| p.clone()).collect();
    assert_eq!(paths, ["/x/Vorlage.docx", "/y/Vorlage.docx", "/z/Vorlage.docx"]);
    assert_eq!(db.remove_place(ctx, doc, "/x/Vorlage.docx").unwrap(), 2);
    assert_eq!(db.remove_place(ctx, doc, "/y/Vorlage.docx").unwrap(), 1);
    assert!(db.document(doc).unwrap().is_some(), "removing a place never deletes the document");
}

#[test]
fn pending_rows_count_only_for_the_job_that_wrote_them() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db);
    let doc = document(&db, ctx, "Neu", "neu");
    db.record_source_file(&place(doc, ctx, "/n/Neu.pdf", "h3"), true).unwrap();
    assert!(db.documents_with_content(ctx, "h3", &[]).unwrap().is_empty());
    assert_eq!(db.documents_with_content(ctx, "h3", &[doc]).unwrap(), vec![doc], "a job sees its own new version");
}

/// A connection migrated through v87.
fn migrate_to_87() -> Connection {
    super::vision_tests::migrate_to(87)
}

fn old_doc(conn: &Connection, ctx: i64, name: &str, text: &str) -> i64 {
    conn.execute("INSERT INTO documents (context_id, name, extracted_text) VALUES (?1, ?2, ?3)", params![ctx, name, text])
        .unwrap();
    let doc = conn.last_insert_rowid();
    conn.execute(
        "INSERT INTO chunks (context_id, document_id, chunk_index, char_start, char_end, text, metadata)
         VALUES (?1, ?2, 0, 0, ?3, ?4, '{}')",
        params![ctx, doc, text.len() as i64, text],
    )
    .unwrap();
    doc
}

fn old_row(conn: &Connection, doc: i64, ctx: i64, path: &str, sha: &str, missing: Option<i64>) {
    conn.execute(
        "INSERT INTO source_files (document_id, context_id, path, byte_size, mtime_ns, sha256, missing_since)
         VALUES (?1, ?2, ?3, 5, 1, ?4, ?5)",
        params![doc, ctx, path, sha, missing],
    )
    .unwrap();
}

#[test]
fn the_migration_keeps_every_row_and_the_open_folds_files_stored_twice() {
    let conn = migrate_to_87();
    conn.execute("INSERT INTO contexts (name, chunking_strategy) VALUES ('C', 'structural')", []).unwrap();
    let ctx = conn.last_insert_rowid();
    // The same contract uploaded twice (two kept copies), and a copy in a shared folder that is gone by now.
    let first = old_doc(&conn, ctx, "Vertrag.pdf", "Kündigungsfrist drei Monate");
    let second = old_doc(&conn, ctx, "Vertrag (1).pdf", "Kündigungsfrist drei Monate");
    let third = old_doc(&conn, ctx, "Vertrag Kopie.pdf", "Kündigungsfrist drei Monate");
    old_row(&conn, first, ctx, "/data/originals/1/a/Vertrag.pdf", "same", None);
    old_row(&conn, second, ctx, "/data/originals/1/b/Vertrag (1).pdf", "same", None);
    old_row(&conn, third, ctx, "/share/Vertrag Kopie.pdf", "same", Some(50));
    // The same archive twice: two entries per path, left as they are.
    let zip = [old_doc(&conn, ctx, "a.txt", "alpha"), old_doc(&conn, ctx, "b.txt", "beta")];
    let zip2 = [old_doc(&conn, ctx, "a.txt", "alpha"), old_doc(&conn, ctx, "b.txt", "beta")];
    for d in zip {
        old_row(&conn, d, ctx, "/share/x.zip", "zip", None);
    }
    for d in zip2 {
        old_row(&conn, d, ctx, "/share/x2.zip", "zip", None);
    }

    let db = Database::init(conn).unwrap();
    assert_eq!(db.schema_version().unwrap(), super::MIGRATIONS.len() as i64);
    assert!(db.document(second).unwrap().is_none() && db.document(third).unwrap().is_none(), "folded into the first");
    let places = &db.places_of(&[first]).unwrap()[&first];
    assert_eq!(places.len(), 3, "{places:?}");
    assert!(places.iter().any(|(p, gone)| p == "/share/Vertrag Kopie.pdf" && *gone), "the gone place stays marked");
    assert_eq!(found(&db, ctx, "Kündigungsfrist"), 1, "one document, found once");
    for d in zip.iter().chain(&zip2) {
        assert!(db.document(*d).unwrap().is_some(), "archive entries are not paired");
    }
    // Opening again finds nothing more to fold.
    assert_eq!(db.merge_duplicate_files().unwrap(), 0);
}

/// Regression (Abnahme 0.2.14): an archive (or a mail with attachments) gives several documents from one file; an
/// export → import used to give each of them its own copy of that file — same content, one document per path. The
/// next open took them for one file stored twice and deleted all entries but the first ("Waste collection" gone).
/// Entries of one file are never folded, whatever their names; a single file stored twice still is.
#[test]
fn entries_of_one_archive_or_mail_with_a_copy_each_are_never_folded() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db);
    let garden = entry(&db, ctx, "Garden care", Some("garden.docx"), "Rasen mähen im Mai");
    let waste = entry(&db, ctx, "Waste collection", Some("waste.html"), "Biotonne dienstags");
    db.add_place(&place(garden, ctx, "/data/originals/7/a/house-notes.zip", "zip")).unwrap();
    db.add_place(&place(waste, ctx, "/data/originals/7/b/house-notes.zip", "zip")).unwrap();
    // A mail and its attachments, each with its own copy of the mail; two attachments share a name.
    let mail = entry(&db, ctx, "Angebot", Some("offer.eml"), "Anbei das Angebot");
    let scan1 = entry(&db, ctx, "scan", Some("offer.eml › scan.pdf"), "");
    let scan2 = entry(&db, ctx, "scan", Some("offer.eml › scan.pdf"), "");
    for (doc, dir) in [(mail, "c"), (scan1, "d"), (scan2, "e")] {
        db.add_place(&place(doc, ctx, &format!("/data/originals/7/{dir}/offer.eml"), "mail")).unwrap();
    }
    // Extensionless entries keep their name as title (no `zip_entry`): still entries of the archive.
    let license = entry(&db, ctx, "LICENSE", None, "MIT");
    let readme = entry(&db, ctx, "README", None, "Read me");
    db.add_place(&place(license, ctx, "/data/originals/7/f/tool.zip", "tool")).unwrap();
    db.add_place(&place(readme, ctx, "/data/originals/7/g/tool.zip", "tool")).unwrap();
    // The same single file twice, under another name the second time: folded into the first.
    let report = entry(&db, ctx, "Jahresbericht", Some("report.pdf"), "Umsatz stieg");
    let copy = entry(&db, ctx, "Jahresbericht", Some("report copy.pdf"), "Umsatz stieg");
    db.add_place(&place(report, ctx, "/share/report.pdf", "pdf")).unwrap();
    db.add_place(&place(copy, ctx, "/share/old/report copy.pdf", "pdf")).unwrap();

    assert_eq!(db.merge_duplicate_files().unwrap(), 1, "only the single file stored twice");
    for d in [garden, waste, mail, scan1, scan2, license, readme, report] {
        assert!(db.document(d).unwrap().is_some(), "document {d} kept");
    }
    assert!(db.document(copy).unwrap().is_none(), "the copy folded into the first");
    assert_eq!(db.places_of(&[report]).unwrap()[&report].len(), 2);
    assert_eq!(found(&db, ctx, "Biotonne"), 1);
    assert_eq!(db.merge_duplicate_files().unwrap(), 0);
}

/// Regression: a scan stored without text by an older version and added again later, once it could be read, were
/// folded into the older one — the open kept the empty document and deleted the only one with passages.
/// The fold keeps the document with the most passages (the oldest among equals).
#[test]
fn the_fold_keeps_the_document_that_has_the_passages() {
    let conn = migrate_to_87();
    conn.execute("INSERT INTO contexts (name, chunking_strategy) VALUES ('C', 'structural')", []).unwrap();
    let ctx = conn.last_insert_rowid();
    conn.execute("INSERT INTO documents (context_id, name, extracted_text) VALUES (?1, 'Scan.pdf', '')", [ctx]).unwrap();
    let empty = conn.last_insert_rowid();
    let read = old_doc(&conn, ctx, "Scan.pdf", "Mietvertrag Kaution zwei Monatsmieten");
    old_row(&conn, empty, ctx, "/data/originals/1/a/Scan.pdf", "scan", None);
    old_row(&conn, read, ctx, "/data/originals/1/b/Scan.pdf", "scan", None);

    let db = Database::init(conn).unwrap();
    assert_eq!(found(&db, ctx, "Kaution"), 1, "the passages of the readable copy are still there");
    assert!(db.document(read).unwrap().is_some() && db.document(empty).unwrap().is_none());
    assert_eq!(db.places_of(&[read]).unwrap()[&read].len(), 2, "both places on the kept document");
    assert_eq!(db.merge_duplicate_files().unwrap(), 0);
}

/// Regression: a document read again from the same file (an older PDF updated, `replace_document_by`) lost every
/// other place it had — a copy in a shared folder was no longer named, although the new version is that same content.
/// Places with the new version's content move to it; a place with other content goes with the old version.
#[test]
fn a_document_read_again_keeps_its_other_places_of_the_same_content() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db);
    let old = document(&db, ctx, "Vertrag.pdf", "Kaution zwei Monatsmieten");
    db.add_place(&place(old, ctx, "/data/originals/1/a/Vertrag.pdf", "same")).unwrap();
    db.add_place(&place(old, ctx, "/share/Vertrag.pdf", "same")).unwrap();
    db.add_place(&place(old, ctx, "/share/alt/Vertrag.pdf", "earlier")).unwrap();
    let new = document(&db, ctx, "Vertrag.pdf", "Kaution zwei Monatsmieten");
    db.record_source_file(&place(new, ctx, "/data/originals/1/b/Vertrag.pdf", "same"), true).unwrap();

    db.replace_document_by(old, new).unwrap();
    let places: Vec<String> = db.places_of(&[new]).unwrap().remove(&new).unwrap().into_iter().map(|(p, _)| p).collect();
    assert!(places.contains(&"/share/Vertrag.pdf".to_string()), "{places:?}");
    assert_eq!(places.len(), 3, "both earlier places of this content and the new one: {places:?}");
}
