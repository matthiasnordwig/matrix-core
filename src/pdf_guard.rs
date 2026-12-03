//! The one panic guard around `pdf_oxide`. The library panics on some damaged PDFs instead of returning an
//! error (fuzz finding: slicing a string inside a multi-byte character, "byte index is not a char boundary").
//! Every call into it on the ingest path goes through [`guarded`]: the layout chunker
//! (`chunking/structural.rs`) and the page images (`embedding/page_render.rs`). A panic then counts like the
//! library's own error for that call (an unreadable page is skipped, an unopenable file fails), so one broken
//! page never ends the ingest job. Test: `chunking/structural_tests.rs`.

/// Run `f`, turning a panic inside pdf_oxide into `None`.
pub(crate) fn guarded<T>(f: impl FnOnce() -> Option<T>) -> Option<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).ok().flatten()
}
