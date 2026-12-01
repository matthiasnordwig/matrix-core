//! `matrix_bm25(chunks_fts, context_id)`: FTS5's `bm25()` with its statistics taken from one collection only.
//!
//! The keyword index `chunks_fts` is one table for the whole database, and the built-in `bm25()` counts passages,
//! word rarity (IDF) and mean length over every collection in it, so new documents in one collection moved the
//! ranking in another. This is a port of `fts5Bm25Function` from SQLite's `fts5_aux.c` (same k1 = 1.2, b = 0.75,
//! the same IDF floor of 1e-6, one column with weight 1), registered on each connection through `fts5_api`
//! ([`register`]). Only the statistics differ: the number of passages, their tokens and the passages matching each
//! phrase count just the passages of `context_id` — all of them that are indexed, omitted ones included, the same
//! way `bm25()` counts every indexed row. With a single collection in the database it returns `bm25()`'s values
//! (test `fts_rank_tests.rs`).
//!
//! Statistics are gathered once per query and kept as FTS5 aux data: one read of the collection's per-passage token
//! counts (`chunks_fts_docsize`, a varint per row) and, per phrase, FTS5's own phrase query (`xQueryPhrase`, as in
//! `bm25()`) counting only rows of the collection.

use std::os::raw::{c_int, c_void};
use std::ptr;

use rusqlite::{ffi, Connection};

/// BM25 constants of `fts5_aux.c`.
const K1: f64 = 1.2;
const B: f64 = 0.75;

/// What a query needs once: mean passage length and the IDF of every phrase, both over one collection.
struct Stats {
    avgdl: f64,
    idf: Vec<f64>,
}

/// Register `matrix_bm25` on this connection (once per connection, `Database::init`).
pub(crate) fn register(conn: &Connection) -> rusqlite::Result<()> {
    // SAFETY: the handle belongs to `conn` and outlives the call; `fts5_api` is valid for the connection's life.
    unsafe {
        let api = fts5_api(conn.handle())?;
        let create = (*api).xCreateFunction.ok_or_else(|| failure(ffi::SQLITE_ERROR, "fts5_api without xCreateFunction"))?;
        let rc = create(api, c"matrix_bm25".as_ptr(), ptr::null_mut(), Some(matrix_bm25), None);
        if rc != ffi::SQLITE_OK {
            return Err(failure(rc, "registering matrix_bm25"));
        }
    }
    Ok(())
}

/// FTS5's extension interface of this connection (`SELECT fts5(?)` with a pointer bound, as SQLite documents it).
unsafe fn fts5_api(db: *mut ffi::sqlite3) -> rusqlite::Result<*mut ffi::fts5_api> {
    let mut api: *mut ffi::fts5_api = ptr::null_mut();
    let mut stmt: *mut ffi::sqlite3_stmt = ptr::null_mut();
    // SAFETY: plain C API use on a valid handle; the statement is finalized on every path.
    unsafe {
        let rc = ffi::sqlite3_prepare_v2(db, c"SELECT fts5(?1)".as_ptr(), -1, &mut stmt, ptr::null_mut());
        if rc != ffi::SQLITE_OK {
            return Err(failure(rc, "SQLite without FTS5"));
        }
        ffi::sqlite3_bind_pointer(stmt, 1, (&mut api as *mut *mut ffi::fts5_api).cast(), c"fts5_api_ptr".as_ptr(), None);
        ffi::sqlite3_step(stmt);
        ffi::sqlite3_finalize(stmt);
    }
    if api.is_null() {
        return Err(failure(ffi::SQLITE_ERROR, "SQLite without FTS5"));
    }
    Ok(api)
}

fn failure(rc: c_int, msg: &str) -> rusqlite::Error {
    rusqlite::Error::SqliteFailure(ffi::Error::new(rc), Some(msg.into()))
}

/// The FTS5 auxiliary function. Errors (and a panic, which must not cross into C) become an SQL error.
unsafe extern "C" fn matrix_bm25(
    api: *const ffi::Fts5ExtensionApi,
    fts: *mut ffi::Fts5Context,
    ctx: *mut ffi::sqlite3_context,
    n_val: c_int,
    ap_val: *mut *mut ffi::sqlite3_value,
) {
    // SAFETY: FTS5 hands valid pointers for the duration of this call.
    let result = std::panic::catch_unwind(|| unsafe { score(&*api, fts, ctx, n_val, ap_val) });
    // SAFETY: `ctx` is the result context of this call.
    unsafe {
        match result {
            Ok(Ok(s)) => ffi::sqlite3_result_double(ctx, s),
            Ok(Err(rc)) => ffi::sqlite3_result_error_code(ctx, rc),
            Err(_) => ffi::sqlite3_result_error(ctx, c"matrix_bm25 panicked".as_ptr(), -1),
        }
    }
}

/// Score of the current row, like `fts5Bm25Function` (negative: smaller is better, as `bm25()`).
unsafe fn score(
    api: &ffi::Fts5ExtensionApi,
    fts: *mut ffi::Fts5Context,
    ctx: *mut ffi::sqlite3_context,
    n_val: c_int,
    ap_val: *mut *mut ffi::sqlite3_value,
) -> Result<f64, c_int> {
    // SAFETY: all calls go through the extension API FTS5 handed for this row.
    unsafe {
        let mut stats = api.xGetAuxdata.ok_or(ffi::SQLITE_MISUSE)?(fts, 0) as *const Stats;
        if stats.is_null() {
            if n_val < 1 {
                return Err(ffi::SQLITE_MISUSE);
            }
            let context_id = ffi::sqlite3_value_int64(*ap_val);
            let fresh = Box::into_raw(Box::new(collect(api, fts, ctx, context_id)?));
            // On failure FTS5 itself calls the destructor on `fresh`.
            let rc = api.xSetAuxdata.ok_or(ffi::SQLITE_MISUSE)?(fts, fresh.cast(), Some(drop_stats));
            if rc != ffi::SQLITE_OK {
                return Err(rc);
            }
            stats = fresh;
        }
        let stats = &*stats;

        // Phrase frequencies in this row (one column, weight 1).
        let mut freq = vec![0.0f64; stats.idf.len()];
        let mut n_inst: c_int = 0;
        check(api.xInstCount.ok_or(ffi::SQLITE_MISUSE)?(fts, &mut n_inst))?;
        for i in 0..n_inst {
            let (mut ip, mut ic, mut io) = (0, 0, 0);
            check(api.xInst.ok_or(ffi::SQLITE_MISUSE)?(fts, i, &mut ip, &mut ic, &mut io))?;
            if let Some(f) = freq.get_mut(ip as usize) {
                *f += 1.0;
            }
        }
        let mut n_tok: c_int = 0;
        check(api.xColumnSize.ok_or(ffi::SQLITE_MISUSE)?(fts, -1, &mut n_tok))?;
        let d = n_tok as f64;

        let mut score = 0.0;
        for (idf, f) in stats.idf.iter().zip(&freq) {
            score += idf * ((f * (K1 + 1.0)) / (f + K1 * (1.0 - B + B * d / stats.avgdl)));
        }
        Ok(-score)
    }
}

fn check(rc: c_int) -> Result<(), c_int> {
    if rc == ffi::SQLITE_OK { Ok(()) } else { Err(rc) }
}

unsafe extern "C" fn drop_stats(p: *mut c_void) {
    // SAFETY: `p` came from `Box::into_raw` in `score`.
    drop(unsafe { Box::from_raw(p.cast::<Stats>()) });
}

/// Rows of the collection while a phrase query runs, and how many of them matched.
struct PhraseCount<'a> {
    rows: &'a [i64],
    hits: i64,
}

unsafe extern "C" fn count_in_collection(api: *const ffi::Fts5ExtensionApi, fts: *mut ffi::Fts5Context, user: *mut c_void) -> c_int {
    // SAFETY: `user` is the `PhraseCount` of `collect`, alive for the whole `xQueryPhrase` call.
    unsafe {
        let acc = &mut *user.cast::<PhraseCount>();
        let Some(rowid) = (*api).xRowid else { return ffi::SQLITE_MISUSE };
        if acc.rows.binary_search(&rowid(fts)).is_ok() {
            acc.hits += 1;
        }
    }
    ffi::SQLITE_OK
}

/// Mean length and IDF per phrase over the passages of `context_id`, as `fts5Bm25GetData` computes them over the table.
unsafe fn collect(api: &ffi::Fts5ExtensionApi, fts: *mut ffi::Fts5Context, ctx: *mut ffi::sqlite3_context, context_id: i64) -> Result<Stats, c_int> {
    // SAFETY: the connection of the running query; `from_handle` never closes it.
    let (rows, tokens) = unsafe {
        let conn = Connection::from_handle(ffi::sqlite3_context_db_handle(ctx)).map_err(|_| ffi::SQLITE_ERROR)?;
        collection_sizes(&conn, context_id).map_err(|_| ffi::SQLITE_ERROR)?
    };
    let n_row = rows.len() as i64;
    let avgdl = if n_row > 0 { tokens as f64 / n_row as f64 } else { 1.0 };
    // SAFETY: extension API of the running query.
    let n_phrase = unsafe { api.xPhraseCount.ok_or(ffi::SQLITE_MISUSE)?(fts) };
    let query = api.xQueryPhrase.ok_or(ffi::SQLITE_MISUSE)?;
    let mut idf = Vec::with_capacity(n_phrase.max(0) as usize);
    for i in 0..n_phrase {
        let mut acc = PhraseCount { rows: &rows, hits: 0 };
        // SAFETY: `acc` outlives the call; the callback only reads the row id.
        check(unsafe { query(fts, i, (&mut acc as *mut PhraseCount).cast(), Some(count_in_collection)) })?;
        let x = (((n_row - acc.hits) as f64) + 0.5) / (acc.hits as f64 + 0.5);
        let v = x.ln();
        idf.push(if v <= 0.0 { 1e-6 } else { v });
    }
    Ok(Stats { avgdl, idf })
}

/// Sorted row ids of the collection's indexed passages and their tokens in total (FTS5's per-row sizes).
fn collection_sizes(conn: &Connection, context_id: i64) -> rusqlite::Result<(Vec<i64>, i64)> {
    let mut stmt = conn.prepare(
        "SELECT d.id, d.sz FROM chunks_fts_docsize d JOIN chunks c ON c.id = d.id WHERE c.context_id = ?1 ORDER BY d.id",
    )?;
    let mut rows = Vec::new();
    let mut tokens = 0i64;
    let mut q = stmt.query([context_id])?;
    while let Some(r) = q.next()? {
        rows.push(r.get::<_, i64>(0)?);
        let sz: Vec<u8> = r.get(1)?;
        tokens += varint(&sz);
    }
    Ok((rows, tokens))
}

/// First value of an SQLite varint (big-endian groups of 7 bits, high bit = more follows, the 9th byte whole).
pub(crate) fn varint(b: &[u8]) -> i64 {
    let mut v: u64 = 0;
    for (i, &byte) in b.iter().enumerate().take(9) {
        if i == 8 {
            return ((v << 8) | byte as u64) as i64;
        }
        v = (v << 7) | (byte & 0x7f) as u64;
        if byte & 0x80 == 0 {
            break;
        }
    }
    v as i64
}
