//! `list_chunks_after`: the pages together are the collection's list (`list_chunks`, without left-out passages), in
//! its order, each passage once, for any page size and file choice (property test); a passage added before the key
//! does not come again.

use proptest::prelude::*;

use crate::db::models::*;
use crate::db::Database;

fn doc(db: &Database, ctx: i64, name: &str) -> i64 {
    db.create_document(&NewDocument { context_id: ctx, name: name.into(), zip_entry: None, byte_size: None, page_count: None, content_hash: None, extracted_text: None }).unwrap().id
}

fn chunk(db: &Database, ctx: i64, doc: i64, idx: i64, omitted: bool) -> i64 {
    let text = format!("d{doc} c{idx}");
    db.create_chunk(&NewChunk { context_id: ctx, document_id: doc, chunk_index: idx, char_start: 0, char_end: 1, text, signature: None, is_omitted: omitted, metadata: "{}".into() }).unwrap().id
}

fn other_collection(db: &Database) -> i64 {
    db.create_context(&NewContext {
        name: "Other".into(), description: None, chunking_profile_id: None, embedding_model_id: None, embedding_dim: None, llm_id: None,
        fallback_llm_id: None, ontology_profile_id: None, ontology_pool_id: None, ontology_extract_llm_id: None,
        ontology_extract_pool_id: None, ontology_extract_reasoning_effort: None, extract_title_llm: false, image_llm_id: None,
        chunking_strategy: "Semantic".into(), structural_profile_id: None,
    }).unwrap().id
}

/// Every page from the start, joined.
fn all_pages(db: &Database, ctx: i64, docs: Option<&[i64]>, limit: usize) -> Vec<i64> {
    let (mut out, mut after) = (Vec::new(), None);
    loop {
        let page = db.list_chunks_after(ctx, after, docs, limit).unwrap();
        assert!(page.len() <= limit);
        let Some(last) = page.last() else { break };
        after = Some((last.document_id, last.chunk_index));
        out.extend(page.iter().map(|c| c.id));
        assert!(out.len() < 10_000, "pages never end");
    }
    out
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]
    #[test]
    fn the_pages_together_are_the_list(sizes in proptest::collection::vec((0usize..7, any::<u8>()), 1..5), limit in 1usize..6, pick in any::<u8>()) {
        let db = Database::open_in_memory().unwrap();
        let (ctx, _) = crate::db::chunks::chunks_tests::seed(&db);
        let other = other_collection(&db); // a second collection stays out
        let o = doc(&db, other, "o.pdf");
        chunk(&db, other, o, 0, false);
        let mut docs = Vec::new();
        for (i, (n, omit)) in sizes.iter().enumerate() {
            let d = doc(&db, ctx, &format!("{i}.pdf"));
            docs.push(d);
            // Indexes out of order: the order is the list's, not the insertion's.
            for k in (0..*n as i64).rev() {
                chunk(&db, ctx, d, k * 2, (omit >> (k % 8)) & 1 == 1);
            }
        }
        let list: Vec<i64> = db.list_chunks(ctx, false).unwrap().iter().map(|c| c.id).collect();
        prop_assert_eq!(all_pages(&db, ctx, None, limit), list.clone());
        let chosen: Vec<i64> = docs.iter().enumerate().filter(|(i, _)| (pick >> (i % 8)) & 1 == 1).map(|(_, d)| *d).collect();
        let narrowed: Vec<i64> = db.list_chunks(ctx, false).unwrap().iter().filter(|c| chosen.contains(&c.document_id)).map(|c| c.id).collect();
        prop_assert_eq!(all_pages(&db, ctx, Some(&chosen), limit), narrowed);
    }
}

#[test]
fn a_passage_added_before_the_key_does_not_come_again() {
    let db = Database::open_in_memory().unwrap();
    let (ctx, d) = crate::db::chunks::chunks_tests::seed(&db);
    let first = chunk(&db, ctx, d, 2, false);
    let second = chunk(&db, ctx, d, 4, false);
    let page = db.list_chunks_after(ctx, None, None, 1).unwrap();
    assert_eq!(page.iter().map(|c| c.id).collect::<Vec<_>>(), vec![first]);
    chunk(&db, ctx, d, 1, false); // before the key: belongs to the first page, which is gone
    let next = db.list_chunks_after(ctx, Some((d, 2)), None, 10).unwrap();
    assert_eq!(next.iter().map(|c| c.id).collect::<Vec<_>>(), vec![second]);
    assert!(db.list_chunks_after(ctx, None, Some(&[]), 10).unwrap().is_empty(), "no file chosen: nothing");
}
