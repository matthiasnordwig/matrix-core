//! Tests of `matrix_bm25` (`fts_rank.rs`): with one collection it gives `bm25()`'s values, and passages of another
//! collection never move its values (the built-in `bm25()` counted them, so they did).

use super::fts::{escape_fts_phrase, escape_fts_query};
use super::fts_rank::varint;
use super::fts_tests::{add_chunk, seed_ctx};
use super::Database;
use proptest::prelude::*;

const WORDS: [&str; 8] = ["risiko", "bank", "daten", "schutz", "meldung", "frist", "bußgeld", "Behörde"];

/// `(chunk id, bm25, matrix_bm25)` of every passage of `ctx` matching `expr`, by id.
fn scores(db: &Database, ctx: i64, expr: &str) -> Vec<(i64, f64, f64)> {
    let mut st = db
        .conn
        .prepare(
            "SELECT c.id, bm25(chunks_fts), matrix_bm25(chunks_fts, c.context_id) FROM chunks_fts \
             JOIN chunks c ON c.id = chunks_fts.rowid WHERE chunks_fts MATCH ?1 AND c.context_id = ?2 ORDER BY c.id",
        )
        .unwrap();
    st.query_map(rusqlite::params![expr, ctx], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

fn text(words: &[usize]) -> String {
    words.iter().map(|&i| WORDS[i]).collect::<Vec<_>>().join(" ")
}

/// Passages (word indices, omitted?) into a collection of their own.
fn fill(db: &Database, passages: &[(Vec<usize>, bool)]) -> i64 {
    let (ctx, doc) = seed_ctx(db);
    for (i, (words, omitted)) in passages.iter().enumerate() {
        let id = add_chunk(db, ctx, doc, i as i64, &text(words));
        if *omitted {
            db.conn.execute("UPDATE chunks SET is_omitted = 1 WHERE id = ?1", [id]).unwrap();
        }
    }
    ctx
}

/// The query as the search builds it: each word a phrase (OR), or the whole as one phrase.
fn expr(query: &[usize], phrase: bool) -> String {
    let raw = text(query);
    if phrase { escape_fts_phrase(&raw) } else { escape_fts_query(&raw) }.unwrap()
}

/// Run `f` on this thread's database with no passages left from an earlier case (migrating a fresh one per case
/// took about 70 ms).
fn with_empty_db<T>(f: impl FnOnce(&Database) -> T) -> T {
    thread_local! {
        static DB: Database = Database::open_in_memory().unwrap();
    }
    DB.with(|db| {
        db.conn.execute("DELETE FROM chunks", []).unwrap();
        f(db)
    })
}

fn passages() -> impl Strategy<Value = Vec<(Vec<usize>, bool)>> {
    prop::collection::vec((prop::collection::vec(0..WORDS.len(), 1..25), prop::bool::weighted(0.15)), 1..20)
}

proptest! {
    #![proptest_config(crate::props::config())]

    /// One collection in the database: the same values as `bm25()` (up to rounding of the C compiler's fused
    /// multiply-add), omitted passages included in the statistics as `bm25()` counts them.
    #[test]
    fn one_collection_gives_bm25(docs in passages(), query in prop::collection::vec(0..WORDS.len(), 1..4), phrase in any::<bool>()) {
        let rows = with_empty_db(|db| {
            let ctx = fill(db, &docs);
            scores(db, ctx, &expr(&query, phrase))
        });
        for (id, builtin, own) in rows {
            prop_assert!((builtin - own).abs() <= 1e-12 * builtin.abs().max(1.0), "passage {id}: bm25 {builtin} vs {own}");
        }
    }

    /// Passages added to another collection leave every value of this one exactly as it was.
    #[test]
    fn another_collection_moves_nothing(docs in passages(), foreign in passages(), query in prop::collection::vec(0..WORDS.len(), 1..4), phrase in any::<bool>()) {
        let own = |s: Vec<(i64, f64, f64)>| s.into_iter().map(|(id, _, v)| (id, v)).collect::<Vec<_>>();
        let (before, after) = with_empty_db(|db| {
            let ctx = fill(db, &docs);
            let e = expr(&query, phrase);
            let before = own(scores(db, ctx, &e));
            fill(db, &foreign);
            (before, own(scores(db, ctx, &e)))
        });
        prop_assert_eq!(before, after);
    }
}

/// The case the metamorphic search tests found: a collection full of one word made that word common for every
/// collection under `bm25()`, so a passage elsewhere fell behind. The search now ranks with `matrix_bm25`.
#[test]
fn a_foreign_collection_no_longer_reorders_the_search() {
    let db = Database::open_in_memory().unwrap();
    let (ctx, doc) = seed_ctx(&db);
    let rare = add_chunk(&db, ctx, doc, 0, "bußgeld bußgeld meldung");
    add_chunk(&db, ctx, doc, 1, "frist meldung meldung meldung behörde");
    for i in 2..12 {
        add_chunk(&db, ctx, doc, i, "risiko bank daten schutz");
    }
    let before = db.keyword_search_context(ctx, "bußgeld meldung", 10, None).unwrap();
    let builtin_before = scores(&db, ctx, &expr(&[6, 4], false));

    let (other, other_doc) = seed_ctx(&db);
    for i in 0..40 {
        add_chunk(&db, other, other_doc, i, "bußgeld bußgeld bußgeld verfahren");
    }
    assert_eq!(db.keyword_search_context(ctx, "bußgeld meldung", 10, None).unwrap(), before);
    assert_eq!(before[0].0, rare);
    let builtin_after = scores(&db, ctx, &expr(&[6, 4], false));
    assert_ne!(
        builtin_before.iter().map(|s| s.1).collect::<Vec<_>>(),
        builtin_after.iter().map(|s| s.1).collect::<Vec<_>>(),
        "the built-in bm25() still moves, or this test no longer shows the old fault"
    );
}

#[test]
fn varints_decode_like_sqlite() {
    assert_eq!(varint(&[0x05]), 5);
    assert_eq!(varint(&[0x81, 0x00]), 128);
    assert_eq!(varint(&[0x82, 0x2c]), 300);
    assert_eq!(varint(&[0x7f, 0xff]), 127, "only the first value counts");
}
