//! FTS5 keyword search over `chunks(text)` (schema_v48).
//!
//! `keyword_search_context` returns BM25-ranked (chunk_id, 1-based rank) hits
//! scoped to one context, scored by `matrix_bm25` (`fts_rank.rs`: `bm25()` with passage count, word rarity and mean
//! length taken from that context only, so other collections never move its ranking); equal BM25 share a rank (`provenance::shared_ranks`). The user query is escaped defensively: FTS5 has its
//! own query grammar (`AND`/`OR`/`NEAR`/`*`/`§`/`.`/quotes all carry meaning),
//! so raw regulatory identifiers like "AT 4.3.2", "§ 25a KWG" or "Art. 28"
//! would otherwise be parsed as operators or raise a syntax error. We split the
//! raw query on whitespace and wrap **each term** as a double-quoted FTS5
//! string (doubling any embedded quote), then `OR`-join the quoted terms
//! (BM25 bag-of-words: any term may match, ranking rewards the rarer/identifier
//! terms). This treats every term as a literal phrase — robust, not a query
//! language. (Implicit AND was tried first and measured to regress hybrid eval;
//! see the `escape_fts_query` body / RETRIEVAL_QUALITY_PLAN AP1.)
//!
//! Index: external-content FTS5 table `chunks_fts` over `chunks(text)`
//! (tokenizer `unicode61 remove_diacritics 2`), kept in sync by
//! INSERT/UPDATE/DELETE triggers and backfilled in `schema_v48.sql`. The
//! triggers index *every* chunk including omitted ones, so each query here must
//! filter `is_omitted = 0` itself.

use crate::{Database, Result};

/// What separates the terms of a query: whitespace, and NUL — FTS5 reads its query as a C string, so a
/// NUL inside a quoted term ended the query there ("unterminated string").
fn is_term_gap(c: char) -> bool {
    c.is_whitespace() || c == '\0'
}

/// Turn an arbitrary user query into a safe FTS5 MATCH expression. Returns
/// `None` when the query has no usable tokens (empty / whitespace only), in
/// which case the caller should short-circuit to an empty result.
pub(crate) fn escape_fts_query(raw: &str) -> Option<String> {
    let mut quoted: Vec<String> = Vec::new();
    for term in raw.split(is_term_gap) {
        // Drop terms that carry no alphanumeric content (e.g. a lone "§"),
        // which would otherwise become an empty "" phrase.
        if !term.chars().any(|c| c.is_alphanumeric()) {
            continue;
        }
        // Double embedded quotes so the term stays a single FTS5 string.
        let escaped = term.replace('"', "\"\"");
        quoted.push(format!("\"{escaped}\""));
    }
    if quoted.is_empty() {
        None
    } else {
        // `OR`-join the quoted phrases: BM25 bag-of-words retrieval (any term may
        // match, ranking rewards chunks carrying the rarer/identifier terms).
        // Implicit AND (space-join) was measured to REGRESS hybrid eval on
        // natural-language questions (it returns near-empty for some contexts and
        // noise for others — MRR 0.776→0.563); OR is the standard keyword-retrieval
        // semantics and is what RRF fusion expects. See RETRIEVAL_QUALITY_PLAN AP1.
        Some(quoted.join(" OR "))
    }
}

impl Database {
    /// BM25 keyword search over a context's **non-omitted** chunks. Returns up
    /// to `n` `(chunk_id, rank)` pairs, best match first, `rank` 1-based.
    ///
    /// `is_omitted = 0` mirrors the vector path (omitted chunks are never
    /// embedded, so vector search can't return them) and every other
    /// retrieval-facing query — without it, omitted rows (the FTS triggers index
    /// *all* chunks) could leak into hybrid results and be handed to the LLM.
    ///
    /// `doc_ids = Some(&[…])` restricts to those documents (the file-level scope,
    /// AP8) — the same filter that the vector path applies, so both lists are
    /// scoped identically **before** the caller's RRF fusion. An empty slice
    /// means "no documents in scope" → empty result.
    pub fn keyword_search_context(
        &self,
        context_id: i64,
        query: &str,
        n: usize,
        doc_ids: Option<&[i64]>,
    ) -> Result<Vec<(i64, usize)>> {
        if matches!(doc_ids, Some(d) if d.is_empty()) {
            return Ok(Vec::new());
        }
        let Some(match_expr) = escape_fts_query(query) else {
            return Ok(Vec::new());
        };
        fts_match_scoped(&self.conn, &match_expr, context_id, n, doc_ids)
    }

    /// Exact-phrase FTS5 search over a context's **non-omitted** chunks (AP8,
    /// the `lookup_exact` tool). Unlike `keyword_search_context` (which OR-fuses
    /// the terms bag-of-words style), this quotes the WHOLE query as a single
    /// FTS5 phrase so the terms must appear adjacent, in order — precisely what
    /// the model needs when following a cited norm ("Art. 33", "2016/679") whose
    /// exact string vector search blurs. Returns up to `n` `(chunk_id, rank)`
    /// pairs, best match first. `None` phrase (no usable tokens) → empty result.
    /// Same `doc_ids` file scope and `is_omitted = 0` guard as the keyword path.
    pub fn phrase_search_context(
        &self,
        context_id: i64,
        phrase: &str,
        n: usize,
        doc_ids: Option<&[i64]>,
    ) -> Result<Vec<(i64, usize)>> {
        if matches!(doc_ids, Some(d) if d.is_empty()) {
            return Ok(Vec::new());
        }
        let Some(match_expr) = escape_fts_phrase(phrase) else {
            return Ok(Vec::new());
        };
        fts_match_scoped(&self.conn, &match_expr, context_id, n, doc_ids)
    }
}

/// Run a prepared FTS5 MATCH (either the OR-fused keyword expr or a quoted
/// phrase) scoped to one context, non-omitted, best-first, optionally restricted
/// to a document set (one JSON parameter, `json_ids`). Uses **anonymous** `?` placeholders throughout (mixing
/// `?N` with a bare `?` collapses SQLite's parameter numbering and undercounts
/// the binds), bound in textual order.
fn fts_match_scoped(
    conn: &rusqlite::Connection,
    match_expr: &str,
    context_id: i64,
    n: usize,
    doc_ids: Option<&[i64]>,
) -> Result<Vec<(i64, usize)>> {
    let mut sql = String::from(
        "SELECT c.id, matrix_bm25(chunks_fts, c.context_id) AS score \
           FROM chunks_fts \
           JOIN chunks c ON c.id = chunks_fts.rowid \
          WHERE chunks_fts MATCH ? AND c.context_id = ? AND c.is_omitted = 0",
    );
    // Documents whose file is gone from disk are left out (`source_files.rs`).
    sql.push_str(&format!(" AND {}", super::source_files::FILE_PRESENT_SQL));
    if doc_ids.is_some() {
        sql.push_str(" AND c.document_id IN (SELECT value FROM json_each(?))");
    }
    sql.push_str(" ORDER BY score LIMIT ?");
    let mut stmt = conn.prepare(&sql)?;
    let n_i64 = n as i64;
    let mut binds: Vec<&dyn rusqlite::ToSql> = Vec::new();
    binds.push(&match_expr);
    binds.push(&context_id);
    // The doc-id list comes BEFORE the LIMIT bind, matching its textual position.
    let allowed = doc_ids.map(super::json_ids);
    if let Some(list) = &allowed {
        binds.push(list);
    }
    binds.push(&n_i64);
    let rows = stmt.query_map(rusqlite::params_from_iter(binds), |row| Ok((row.get::<_, i64>(0)?, row.get::<_, f64>(1)? as f32)))?;
    let rows: Vec<(i64, f32)> = rows.collect::<std::result::Result<_, _>>()?;
    // Equal BM25 share one rank, so a tie never depends on the order the passages were stored in.
    let scores: Vec<f32> = rows.iter().map(|r| r.1).collect();
    let ranks = crate::embedding::provenance::shared_ranks(&scores);
    Ok(rows.into_iter().zip(ranks).map(|((id, _), r)| (id, r as usize)).collect())
}

/// Quote the ENTIRE query as one FTS5 phrase (terms must be adjacent/in order),
/// as opposed to `escape_fts_query`'s per-term OR fusion. Collapses internal
/// whitespace to single spaces and doubles embedded quotes. Returns `None` when
/// the query has no alphanumeric content (a lone "§" → an empty `""` phrase,
/// which FTS5 treats as match-all).
pub(crate) fn escape_fts_phrase(raw: &str) -> Option<String> {
    if !raw.chars().any(|c| c.is_alphanumeric()) {
        return None;
    }
    // Rebuild from whitespace-split tokens so tabs/newlines/runs collapse to one
    // space inside the phrase; double any embedded quote to keep it one string.
    let joined = raw.split(is_term_gap).filter(|t| !t.is_empty()).collect::<Vec<_>>().join(" ");
    let escaped = joined.replace('"', "\"\"");
    Some(format!("\"{escaped}\""))
}

#[cfg(test)]
mod tests {
    use super::escape_fts_query;

    #[test]
    fn escapes_identifiers_and_quotes() {
        assert_eq!(escape_fts_query("AT 4.3.2").unwrap(), "\"AT\" OR \"4.3.2\"");
        assert_eq!(escape_fts_query("§ 25a KWG").unwrap(), "\"25a\" OR \"KWG\"");
        assert_eq!(escape_fts_query("Art. 28").unwrap(), "\"Art.\" OR \"28\"");
        assert_eq!(
            escape_fts_query("a \"weird\" one").unwrap(),
            "\"a\" OR \"\"\"weird\"\"\" OR \"one\""
        );
    }

    #[test]
    fn empty_or_symbol_only_is_none() {
        assert!(escape_fts_query("").is_none());
        assert!(escape_fts_query("   ").is_none());
        assert!(escape_fts_query("§ — ()").is_none());
    }
}
