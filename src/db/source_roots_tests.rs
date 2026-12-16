//! Tests for `source_roots.rs` and `hashed_files.rs` (schema_v91): a place belongs to the deepest root holding
//! it (component-wise), the migration links existing places, rewriting a root's path keeps every link and moves
//! only its own places, removing a root names the documents that lose their last place and leaves the others,
//! hashed files are marked, never deleted by a listing; a root's counts are its own places only.

use proptest::prelude::*;

use super::source_roots::{renamed_pattern, rewrite_prefix, root_for};
use crate::db::models::*;
use crate::db::Database;

fn context(db: &Database, name: &str) -> i64 {
    db.create_context(&NewContext { name: name.into(), chunking_strategy: "structural".into(), ..Default::default() })
        .unwrap()
        .id
}

fn document(db: &Database, ctx: i64, name: &str) -> i64 {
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

fn place(db: &Database, doc: i64, ctx: i64, path: &str) {
    let f = SourceFile {
        document_id: doc,
        context_id: ctx,
        path: path.into(),
        byte_size: 1,
        mtime_ns: 1,
        sha256: format!("h-{path}"),
        missing_since: None,
    };
    db.record_source_file(&f, false).unwrap();
}

fn root_id_of(db: &Database, path: &str) -> Option<i64> {
    db.conn.query_row("SELECT root_id FROM source_files WHERE path = ?1", [path], |r| r.get(0)).unwrap()
}

#[test]
fn a_place_belongs_to_the_deepest_root_component_wise() {
    let roots = vec![(1, "/a".to_string(), true, true), (2, "/a/b".to_string(), true, true), (3, "/a/f.pdf".to_string(), false, false), (4, "/n".to_string(), true, false)];
    assert_eq!(root_for("/a/b/c.pdf", &roots), Some(2));
    assert_eq!(root_for("/a/bc/c.pdf", &roots), Some(1), "/a/bc is not inside /a/b");
    assert_eq!(root_for("/a/f.pdf", &roots), Some(3));
    assert_eq!(root_for("/n/x.pdf", &roots), Some(4));
    assert_eq!(root_for("/n/sub/x.pdf", &roots), None, "a non-recursive folder holds only its direct files");
    assert_eq!(root_for("/elsewhere.pdf", &roots), None);
}

#[test]
fn the_v91_migration_links_existing_places_to_their_roots() {
    let mut conn = super::vision_tests::migrate_to(90);
    conn.execute_batch(
        "INSERT INTO contexts (id, name, chunking_strategy) VALUES (1, 'c', 'structural');
         INSERT INTO documents (id, context_id, name) VALUES (1, 1, 'a'), (2, 1, 'b'), (3, 1, 'k');
         INSERT INTO source_roots (id, context_id, path, is_dir, recursive) VALUES (7, 1, '/data/a', 1, 1);
         INSERT INTO source_files (document_id, context_id, path, byte_size, mtime_ns, sha256)
           VALUES (1, 1, '/data/a/x.pdf', 1, 1, 'h1'), (2, 1, '/data/a/s/y.pdf', 1, 1, 'h2'),
                  (3, 1, '/app/originals/1/k.pdf', 1, 1, 'h3');",
    )
    .unwrap();
    Database::migrate_until(&mut conn, 91).unwrap();
    let ids: Vec<Option<i64>> = conn
        .prepare("SELECT root_id FROM source_files ORDER BY document_id")
        .unwrap()
        .query_map([], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(ids, vec![Some(7), Some(7), None], "a kept upload copy lies under no root");
    let (origin, state, excludes): (String, String, String) =
        conn.query_row("SELECT origin, state, excludes FROM source_roots WHERE id = 7", [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).unwrap();
    assert_eq!((origin.as_str(), state.as_str(), excludes.as_str()), ("mcp", "active", "[]"), "existing rows are the stand-alone program's");
}

#[test]
fn a_root_added_later_takes_its_places_and_removing_it_gives_them_back() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db, "A");
    db.record_source_root(ctx, "/d", true, true).unwrap();
    let (a, b) = (document(&db, ctx, "a"), document(&db, ctx, "b"));
    place(&db, a, ctx, "/d/sub/a.pdf");
    place(&db, b, ctx, "/d/b.pdf");
    let outer = db.source_roots(ctx).unwrap()[0].id;
    assert_eq!(root_id_of(&db, "/d/sub/a.pdf"), Some(outer));
    let inner = db.add_app_root(ctx, "/d/sub", None, &["*.tmp".into()], Some("smb:srv/share")).unwrap();
    assert_eq!(root_id_of(&db, "/d/sub/a.pdf"), Some(inner), "the deeper root takes it");
    let r = db.source_root(inner).unwrap().unwrap();
    assert_eq!((r.origin.as_str(), r.state.as_str(), r.excludes.clone(), r.volume.as_deref()), ("app", "active", vec!["*.tmp".to_string()], Some("smb:srv/share")));
    assert_eq!(db.documents_only_in_root(inner).unwrap(), vec![a]);
    assert!(db.delete_source_root(inner).unwrap());
    assert!(db.source_root(inner).unwrap().is_none());
    assert!(root_id_of_opt(&db, "/d/sub/a.pdf").is_none(), "the place in the removed root goes; the caller deletes its document");
    assert_eq!(root_id_of(&db, "/d/b.pdf"), Some(outer), "places of other roots stay");
}

fn root_id_of_opt(db: &Database, path: &str) -> Option<Option<i64>> {
    use rusqlite::OptionalExtension;
    db.conn.query_row("SELECT root_id FROM source_files WHERE path = ?1", [path], |r| r.get(0)).optional().unwrap()
}

#[test]
fn a_document_with_a_place_elsewhere_is_not_named_for_removal() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db, "A");
    let r1 = db.add_app_root(ctx, "/one", None, &[], None).unwrap();
    db.add_app_root(ctx, "/two", None, &[], None).unwrap();
    let doc = document(&db, ctx, "same");
    place(&db, doc, ctx, "/one/same.pdf");
    place(&db, doc, ctx, "/two/same.pdf");
    let upload = document(&db, ctx, "up");
    place(&db, upload, ctx, "/one/up.pdf");
    place(&db, upload, ctx, "/data/originals/up.pdf");
    assert!(db.documents_only_in_root(r1).unwrap().is_empty(), "both have a place outside the root");
}

#[test]
fn a_roots_counts_are_its_own_places_only() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db, "A");
    let r = db.add_app_root(ctx, "/f", None, &[], None).unwrap();
    db.add_app_root(ctx, "/g", None, &[], None).unwrap();
    for (name, path) in [("a", "/f/a.pdf"), ("b", "/f/b.pdf"), ("c", "/g/c.pdf")] {
        let doc = document(&db, ctx, name);
        place(&db, doc, ctx, path);
    }
    db.mark_sources_missing(ctx, &["/f/b.pdf".into()], 5).unwrap();
    for p in ["/f/x.bin", "/f/y.bin", "/g/z.bin"] {
        db.record_hashed_file(&HashedFile { context_id: ctx, root_id: None, path: p.into(), byte_size: 1, mtime_ns: 1, sha256: "h".into(), missing_since: None }).unwrap();
    }
    db.mark_hashed_missing(ctx, &["/f/y.bin".into()], 5).unwrap();
    assert_eq!(db.root_counts(r).unwrap(), (1, 1, 1));
}

#[test]
fn rewriting_a_roots_path_moves_only_its_places_and_its_drive_is_set_anew() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db, "A");
    let r = db.add_app_root(ctx, "/old/Docs", None, &[], None).unwrap();
    let (a, b) = (document(&db, ctx, "a"), document(&db, ctx, "b"));
    place(&db, a, ctx, "/old/Docs/x/a.pdf");
    place(&db, b, ctx, "/old/Docsy/b.pdf");
    db.record_hashed_file(&HashedFile { context_id: ctx, root_id: None, path: "/old/Docs/raw.bin".into(), byte_size: 1, mtime_ns: 1, sha256: "h".into(), missing_since: None }).unwrap();
    let version = |db: &Database| db.conn.query_row("SELECT search_version FROM contexts WHERE id = ?1", [ctx], |r| r.get::<_, i64>(0)).unwrap();
    let before = version(&db);
    assert_eq!(db.rewrite_root_path(r, "/new/Docs").unwrap(), 2);
    assert_eq!(root_id_of(&db, "/new/Docs/x/a.pdf"), Some(r));
    assert!(root_id_of_opt(&db, "/old/Docsy/b.pdf").is_some(), "/old/Docsy is not below /old/Docs");
    assert_eq!(db.hashed_files(ctx).unwrap()[0].path, "/new/Docs/raw.bin");
    assert_eq!(db.source_root(r).unwrap().unwrap().path, "/new/Docs");
    assert_eq!(version(&db), before, "moving paths changes no search result");
    assert!(db.set_source_root_volume(r, Some("smb:srv/share")).unwrap());
    assert_eq!(db.source_root(r).unwrap().unwrap().volume.as_deref(), Some("smb:srv/share"));
    assert!(db.set_source_root_volume(r, None).unwrap());
    assert_eq!(db.source_root(r).unwrap().unwrap().volume, None);
}

#[test]
fn a_renamed_root_takes_its_own_patterns_along_and_a_moved_one_keeps_them() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db, "A");
    let mine = ["*.tmp", "Docs/a/x.md", "docs/Archive", "Other/Docs/y.md", "Docsy/z.md"].map(String::from);
    let r = db.add_app_root(ctx, "/old/Docs", None, &mine, None).unwrap();
    db.rewrite_root_path(r, "/new/Docs").unwrap();
    assert_eq!(db.source_root(r).unwrap().unwrap().excludes, mine, "moved under the same name: nothing to follow");
    db.rewrite_root_path(r, "/new/Docs 2024/").unwrap();
    let want = ["*.tmp", "Docs 2024/a/x.md", "Docs 2024/Archive", "Other/Docs/y.md", "Docsy/z.md"].map(String::from);
    assert_eq!(db.source_root(r).unwrap().unwrap().excludes, want);
    let w = db.add_app_root(ctx, r"C:\Users\a\Akten", None, &["Akten/b.pdf".to_string()], None).unwrap();
    db.rewrite_root_path(w, r"D:\Akten alt").unwrap();
    assert_eq!(db.source_root(w).unwrap().unwrap().excludes, ["Akten alt/b.pdf"], "Windows separators");
}

proptest! {
    /// A pattern changes only by its first name and only when that is the root's old one; without `/` never.
    #[test]
    fn renamed_patterns_change_only_the_roots_own_name(head in "[A-Za-z ]{1,6}", rest in "[a-z/.]{0,8}", old in "[A-Za-z]{1,4}", new in "[A-Za-z ]{1,6}") {
        let p = format!("{head}/{rest}");
        let out = renamed_pattern(&p, &old, &new);
        if head.to_lowercase() == old.to_lowercase() {
            prop_assert_eq!(out, format!("{new}/{rest}"));
        } else {
            prop_assert_eq!(out, p);
        }
        prop_assert_eq!(renamed_pattern(&head, &old, &new), head.clone());
    }
}

#[test]
fn hashed_files_are_marked_missing_and_come_back() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db, "A");
    let r = db.add_app_root(ctx, "/f", None, &[], None).unwrap();
    let f = HashedFile { context_id: ctx, root_id: None, path: "/f/a.xyz".into(), byte_size: 3, mtime_ns: 9, sha256: "h".into(), missing_since: None };
    db.record_hashed_file(&f).unwrap();
    assert_eq!(db.hashed_files(ctx).unwrap()[0].root_id, Some(r));
    assert_eq!(db.mark_hashed_missing(ctx, &["/f/a.xyz".into()], 5).unwrap(), 1);
    assert_eq!(db.mark_hashed_missing(ctx, &["/f/a.xyz".into()], 6).unwrap(), 0, "an earlier mark is kept");
    assert_eq!(db.hashed_files(ctx).unwrap()[0].missing_since, Some(5));
    db.set_hashed_present(ctx, "/f/a.xyz", 3, 9).unwrap();
    assert_eq!(db.hashed_files(ctx).unwrap()[0].missing_since, None);
    db.delete_source_root(r).unwrap();
    assert!(db.hashed_files(ctx).unwrap().is_empty(), "the root takes its hashed files along");
}

#[test]
fn root_state_switches_and_access_are_stored() {
    let db = Database::open_in_memory().unwrap();
    let ctx = context(&db, "A");
    let r = db.add_app_root(ctx, "/f", Some(b"bm"), &[], None).unwrap();
    assert!(db.set_source_root_state(r, ROOT_STATE_PAUSED).unwrap());
    db.set_source_root_switches(r, false, true).unwrap();
    db.set_source_root_complete(r, Some(77)).unwrap();
    db.set_source_root_access(r, Some(b"bm2")).unwrap();
    let got = db.source_root(r).unwrap().unwrap();
    assert_eq!((got.state.as_str(), got.stamp_unreadable, got.cloud_download, got.complete_at), (ROOT_STATE_PAUSED, false, true, Some(77)));
    assert_eq!(got.access.as_deref(), Some(&b"bm2"[..]));
    assert_eq!(db.source_roots_of_origin(ROOT_ORIGIN_APP).unwrap().len(), 1);
    assert!(db.add_app_root(ctx, "/f", None, &[], None).is_err(), "the same folder twice in one collection is refused");
    let other = context(&db, "B");
    assert!(db.add_app_root(other, "/f", None, &[], None).is_ok(), "another collection may follow the same folder");
}

fn segment() -> impl Strategy<Value = String> {
    prop::sample::select(vec!["a", "b", "ab", "x", "Docs", "Doc"]).prop_map(str::to_string)
}

fn rel_path() -> impl Strategy<Value = Vec<String>> {
    prop::collection::vec(segment(), 1..4)
}

proptest! {
    /// Rewriting the prefix of every root (all moved to another place, as a reinstall on iOS does) never changes
    /// which root a place belongs to.
    #[test]
    fn rewriting_prefixes_never_changes_the_assignment(roots in prop::collection::vec((rel_path(), any::<bool>()), 1..4), files in prop::collection::vec(rel_path(), 1..8)) {
        let join = |base: &str, parts: &[String]| format!("{base}/{}", parts.join("/"));
        let before: Vec<(i64, String, bool, bool)> = roots.iter().enumerate().map(|(i, (p, rec))| (i as i64, join("/old", p), true, *rec)).collect();
        let after: Vec<(i64, String, bool, bool)> = before.iter().map(|(i, p, d, r)| (*i, rewrite_prefix(p, "/old", "/moved/here").unwrap(), *d, *r)).collect();
        for f in &files {
            let old = join("/old", f);
            let new = rewrite_prefix(&old, "/old", "/moved/here").unwrap();
            prop_assert_eq!(root_for(&old, &before), root_for(&new, &after));
        }
    }
}

#[test]
fn a_moved_place_keeps_its_separators() {
    assert_eq!(rewrite_prefix("/old/Docs/x/a.pdf", "/old/Docs", "/new/Docs").as_deref(), Some("/new/Docs/x/a.pdf"));
    assert_eq!(rewrite_prefix("/old/Docs/x/a.pdf", "/old/Docs/", "/new/Docs/").as_deref(), Some("/new/Docs/x/a.pdf"));
    assert_eq!(rewrite_prefix("/a.pdf", "/", "/v").as_deref(), Some("/v/a.pdf"));
    assert_eq!(rewrite_prefix("/old/Docs", "/old/Docs", "/new").as_deref(), Some("/new"));
    assert_eq!(rewrite_prefix("/old/Docsy/b.pdf", "/old/Docs", "/new"), None);
    #[cfg(windows)]
    assert_eq!(rewrite_prefix(r"C:\Docs\x\a.pdf", r"C:\Docs", r"\\srv\share\Docs").as_deref(), Some(r"\\srv\share\Docs\x\a.pdf"));
}
