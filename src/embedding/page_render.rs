//! PDF side of the image search (feature `pdf-render`, pdf_oxide + tiny-skia,
//! pure Rust): which pages of a PDF are graphics pages, and their JPEG renders.
//!
//! Per page: 40-dpi raw RGBA render + `extract_chars`/`extract_paths`/
//! `extract_images` → `page_select::page_stats` → the graphics-page rule; a
//! graphics page is then rendered again at [`IMAGE_DPI`] as JPEG
//! ([`JPEG_QUALITY`]). [`PageRenderer::render_page_images`] walks the pages in
//! order and hands each page image on as soon as it is rendered (the caller
//! stores it before the next one exists; also pages it names, e.g. scans the
//! rule misses). A page that fails (render error, even a panic inside
//! the PDF library) is skipped — one broken page never fails the whole PDF.
//! No render takes more than 1/32 of the device's memory: a page too large for that
//! ([`max_render_pixels`]) is rendered at a lower resolution ([`dpi_within`]).
//! [`PageRenderer`] renders single pages on demand at any resolution (OCR of
//! scanned pages in the app's ingest).
//! `examples/page_stats.rs` prints the same measurements as a table.
//! Whether the system has any font at all ([`system_fonts_present`]) decides
//! `PageInput::glyphs_as_boxes` (page_select.rs, item 1).

use pdf_oxide::elements::PathOperation;
use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;

use super::page_select::{page_stats, BoxPt, PageInput, PageStats, PathInfo, PathOp};
use crate::pdf_guard::guarded;
use crate::{CoreError, Result};

/// Resolution of the classification render.
pub const SELECT_DPI: u32 = 40;
/// Resolution of the stored page image (the vision encoder downsizes to its
/// token budget anyway; 100 dpi keeps org-chart labels legible).
pub const IMAGE_DPI: u32 = 100;
pub const JPEG_QUALITY: u8 = 80;

/// One page image as stored in `page_images`.
#[derive(Debug, Clone)]
pub struct RenderedPage {
    /// 1-based page number.
    pub page: usize,
    pub width: u32,
    pub height: u32,
    pub jpeg: Vec<u8>,
}

fn to_box(r: &pdf_oxide::geometry::Rect) -> BoxPt {
    BoxPt { x: r.x, y: r.y, width: r.width, height: r.height }
}

/// Whether the system has any font for text a PDF does not embed. pdf_oxide reads
/// the same system fonts (`fontdb::Database::load_system_fonts`); without one it
/// draws such glyphs as filled boxes. Looked up once per process.
fn system_fonts_present() -> bool {
    static PRESENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PRESENT.get_or_init(|| {
        let mut db = fontdb::Database::new();
        db.load_system_fonts();
        !db.is_empty()
    })
}

/// Bytes one rendered pixel costs at the peak: the RGBA canvas, its copy for the encoder or the raw
/// output, and up to two more canvases the renderer keeps for transparency and print colours.
const PEAK_BYTES_PER_PIXEL: u64 = 16;
/// Share of the device's memory one page render may take at its peak (1/32).
const MEMORY_SHARE: u64 = 32;
/// Pixel limit where the device's memory cannot be read: an A0 sheet at [`IMAGE_DPI`] (15.5 Mpx) still fits.
const FALLBACK_MAX_PIXELS: u64 = 16_000_000;

/// The most pixels one page render may have on a device with `memory` bytes (4 GB → 8.4 Mpx, A2 at
/// 150 dpi; 24 GB → 50 Mpx, A0 at 150 dpi). An A4 page at 150 dpi has 2.2 Mpx.
fn max_pixels_for(memory: Option<u64>) -> u64 {
    memory.map_or(FALLBACK_MAX_PIXELS, |m| m / (PEAK_BYTES_PER_PIXEL * MEMORY_SHARE))
}

/// [`max_pixels_for`] this device; looked up once per process.
pub fn max_render_pixels() -> u64 {
    static MAX: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| max_pixels_for(crate::device_memory::device_memory_bytes()))
}

/// Pixels of a `w_pt`×`h_pt` points page at `dpi`, rounded up per side like the renderer does.
fn pixels_at(w_pt: f32, h_pt: f32, dpi: u32) -> u64 {
    let side = |pt: f32| (pt as f64 * dpi as f64 / 72.0).ceil() as u64;
    side(w_pt).saturating_mul(side(h_pt))
}

/// The highest resolution up to `dpi` at which a `w_pt`×`h_pt` points page stays within `max_pixels`.
/// A page of usual size keeps `dpi`; a huge one (PDF allows 14,400 pt per side and files claim more)
/// is rendered coarser instead of taking gigabytes. `None` when the size is not a positive number or
/// the page does not fit even at 1 dpi.
pub fn dpi_within(w_pt: f32, h_pt: f32, dpi: u32, max_pixels: u64) -> Option<u32> {
    if !(w_pt.is_finite() && h_pt.is_finite() && w_pt > 0.0 && h_pt > 0.0) {
        return None;
    }
    if pixels_at(w_pt, h_pt, dpi) <= max_pixels {
        return Some(dpi);
    }
    let fit = (72.0 * (max_pixels as f64 / (w_pt as f64 * h_pt as f64)).sqrt()).floor();
    let mut d = (fit as u32).min(dpi);
    while d > 0 && pixels_at(w_pt, h_pt, d) > max_pixels {
        d -= 1;
    }
    (d > 0).then_some(d)
}

/// Width and height of the 0-based page `idx` in points, as the renderer sizes its canvas.
fn page_size_pt(doc: &PdfDocument, idx: usize) -> Option<(f32, f32)> {
    let b = doc.get_page_info(idx).ok()?.media_box;
    Some((b.width, b.height))
}

/// `dpi` lowered so far that page `idx` stays within `max_pixels` ([`dpi_within`]).
fn page_dpi(doc: &PdfDocument, idx: usize, dpi: u32, max_pixels: u64) -> Option<u32> {
    let (w, h) = page_size_pt(doc, idx)?;
    dpi_within(w, h, dpi, max_pixels)
}

/// Measurements of one page (0-based `idx`); `None` if it cannot be rendered.
pub fn measure_page(doc: &PdfDocument, idx: usize) -> Option<PageStats> {
    guarded(|| {
        let (pw, ph) = page_size_pt(doc, idx)?;
        let dpi = dpi_within(pw, ph, SELECT_DPI, max_render_pixels())?;
        let img = render_page(doc, idx, &RenderOptions::with_dpi(dpi).as_raw()).ok()?;
        let (w, h) = (img.width as usize, img.height as usize);
        let chars: Vec<BoxPt> = doc.extract_chars(idx).unwrap_or_default().iter().map(|c| to_box(&c.bbox)).collect();
        let paths: Vec<PathInfo> = doc
            .extract_paths(idx)
            .unwrap_or_default()
            .iter()
            .map(|p| PathInfo {
                bbox: to_box(&p.bbox),
                ops: p
                    .operations
                    .iter()
                    .map(|o| match *o {
                        PathOperation::MoveTo(x, y) => PathOp::MoveTo(x, y),
                        PathOperation::LineTo(x, y) => PathOp::LineTo(x, y),
                        PathOperation::CurveTo(..) => PathOp::CurveTo,
                        _ => PathOp::Other,
                    })
                    .collect(),
                dark_fill: p.fill_color.as_ref().is_some_and(|f| f.r.min(f.g).min(f.b) < 0.9),
            })
            .collect();
        let images: Vec<BoxPt> =
            doc.extract_images(idx).unwrap_or_default().iter().filter_map(|im| im.bbox().map(to_box)).collect();
        Some(page_stats(&PageInput {
            rgba: &img.data,
            width: w,
            height: h,
            page_w: pw,
            page_h: ph,
            chars: &chars,
            paths: &paths,
            images: &images,
            glyphs_as_boxes: !system_fonts_present(),
        }))
    })
}

/// JPEG render of one page (0-based `idx`) at [`IMAGE_DPI`] (coarser for a huge page, [`dpi_within`]).
fn render_page_jpeg(doc: &PdfDocument, idx: usize) -> Option<RenderedPage> {
    render_jpeg_within(doc, idx, IMAGE_DPI, JPEG_QUALITY, max_render_pixels())
}

/// JPEG of the 0-based page `idx` at `dpi`, lowered so the image stays within `max_pixels`.
fn render_jpeg_within(doc: &PdfDocument, idx: usize, dpi: u32, quality: u8, max_pixels: u64) -> Option<RenderedPage> {
    guarded(|| {
        let dpi = page_dpi(doc, idx, dpi, max_pixels)?;
        let img = render_page(doc, idx, &RenderOptions::with_dpi(dpi).as_jpeg(quality)).ok()?;
        Some(RenderedPage { page: idx + 1, width: img.width, height: img.height, jpeg: img.data })
    })
}

/// An opened PDF whose single pages are rendered on demand (OCR of scanned
/// pages, a page stored outside the graphics rule). Not `Send`-bound by
/// contract: keep it on the thread that opened it.
pub struct PageRenderer {
    doc: PdfDocument,
}

impl PageRenderer {
    /// Open `pdf`; fails when it cannot be parsed (a panic inside the PDF library included).
    pub fn open(pdf: &[u8]) -> Result<Self> {
        Self::open_owned(pdf.to_vec())
    }

    /// [`Self::open`] for bytes the caller hands over (no further copy of a large PDF).
    pub fn open_owned(pdf: Vec<u8>) -> Result<Self> {
        let doc = guarded(|| Some(PdfDocument::from_bytes(pdf)))
            .ok_or_else(|| CoreError::Embedding("PDF parser panicked".into()))?
            .map_err(|e| CoreError::Embedding(format!("open PDF: {e}")))?;
        Ok(Self { doc })
    }

    /// The page count pdf_oxide sees (0 when it cannot tell).
    pub fn page_count(&self) -> usize {
        guarded(|| self.doc.page_count().ok()).unwrap_or(0)
    }

    /// The page images to store, one at a time in page order: every graphics page plus the 1-based
    /// `also` pages (scanned pages, stored even when the graphics rule misses them), each as a JPEG
    /// at [`IMAGE_DPI`]. Each page goes to `each` as soon as it is rendered, so only one page image
    /// exists here at a time; `each` returning `false` stops before the next page. `go_on` is asked
    /// before every page, also one that is not rendered (a text page): `false` ends the walk there, so
    /// a stop does not wait for the next graphics page. A page that cannot be measured or rendered is
    /// skipped.
    pub fn render_page_images(&self, also: &[usize], mut go_on: impl FnMut() -> bool, mut each: impl FnMut(RenderedPage) -> bool) {
        for idx in 0..self.page_count() {
            if !go_on() {
                return;
            }
            let wanted = also.contains(&(idx + 1)) || measure_page(&self.doc, idx).is_some_and(|s| s.is_graphics_page());
            let page = if wanted { render_page_jpeg(&self.doc, idx) } else { None };
            if page.is_some_and(|p| !each(p)) {
                return;
            }
        }
    }

    /// JPEG of the 1-based `page` at `dpi` (coarser for a huge page, [`dpi_within`]); `None` when
    /// that page cannot be rendered.
    pub fn render_jpeg(&self, page: usize, dpi: u32, quality: u8) -> Option<RenderedPage> {
        render_jpeg_within(&self.doc, page.checked_sub(1)?, dpi, quality, max_render_pixels())
    }
}

#[cfg(test)]
mod tests {
    /// A PDF with one page per entry: its MediaBox `[x0 y0 x1 y1]` and its content stream ("" = blank).
    fn pdf_with_pages(pages: &[([u32; 4], &str)]) -> Vec<u8> {
        let kids: Vec<String> = (0..pages.len()).map(|i| format!("{} 0 R", 3 + 2 * i)).collect();
        let mut objs = vec![
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            format!("<< /Type /Pages /Kids [{}] /Count {} >>", kids.join(" "), pages.len()),
        ];
        for (i, ([x0, y0, x1, y1], content)) in pages.iter().enumerate() {
            objs.push(format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [{x0} {y0} {x1} {y1}] /Contents {} 0 R /Resources << >> >>",
                4 + 2 * i
            ));
            objs.push(format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len() + 1));
        }
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objs.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
        for o in offsets {
            pdf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", objs.len() + 1).as_bytes(),
        );
        pdf
    }

    /// One empty page of `w`×`h` points whose MediaBox starts at (`x0`, `y0`).
    fn blank_pdf(x0: u32, y0: u32, w: u32, h: u32) -> Vec<u8> {
        pdf_with_pages(&[([x0, y0, x0 + w, y0 + h], "")])
    }

    const A4: [u32; 4] = [0, 0, 595, 842];
    /// A page that is mostly a dark filled area: the graphics rule selects it.
    const CHART: &str = "0 0 0 rg 50 50 400 600 re f";
    /// A page without a size: it cannot be rendered.
    const BROKEN: [u32; 4] = [0, 0, 0, 0];

    /// Page numbers `render_page_images` hands on for `also`, stopping after `stop_after` pages.
    fn handed_on(pdf: &[u8], also: &[usize], stop_after: usize) -> Vec<usize> {
        let r = super::PageRenderer::open(pdf).unwrap();
        let mut got = Vec::new();
        r.render_page_images(also, || true, |p| {
            assert!(p.jpeg.starts_with(&[0xFF, 0xD8]) && p.width > 0 && p.height > 0, "page {} is a JPEG", p.page);
            got.push(p.page);
            got.len() < stop_after
        });
        got
    }

    /// Graphics pages come by the rule, named (scanned) pages also when the rule misses them, all in
    /// page order whatever order they are named in; a page that cannot be rendered is skipped.
    #[test]
    fn page_images_come_in_page_order_with_the_named_pages_and_without_broken_ones() {
        let pdf = pdf_with_pages(&[(A4, ""), (A4, CHART), (BROKEN, ""), (A4, ""), (A4, CHART), (A4, "")]);
        assert_eq!(handed_on(&pdf, &[], usize::MAX), vec![2, 5], "graphics rule only");
        assert_eq!(handed_on(&pdf, &[6, 3, 1, 2], usize::MAX), vec![1, 2, 5, 6], "scans 1 and 6 added, broken 3 skipped");
        assert_eq!(handed_on(&pdf, &[0, 99], usize::MAX), vec![2, 5], "numbers outside the document are ignored");
    }

    /// The receiver says stop: no further page is rendered or handed on.
    #[test]
    fn page_images_stop_when_the_receiver_says_so() {
        let pdf = pdf_with_pages(&[(A4, ""), (A4, CHART), (A4, ""), (A4, CHART)]);
        let all = [1, 2, 3, 4];
        assert_eq!(handed_on(&pdf, &all, 1), vec![1]);
        assert_eq!(handed_on(&pdf, &all, 3), vec![1, 2, 3]);
        assert_eq!(handed_on(&pdf, &all, usize::MAX), vec![1, 2, 3, 4]);
    }

    /// A stop while many text pages follow (none of them rendered): the renderer ends at once, before the next
    /// graphics page; it asks before every page, not only when it hands one on.
    #[test]
    fn a_stop_ends_the_walk_also_over_pages_that_are_not_rendered() {
        let mut pages = vec![(A4, CHART)];
        pages.extend(std::iter::repeat_n((A4, ""), 200));
        pages.push((A4, CHART));
        let pdf = pdf_with_pages(&pages);
        let r = super::PageRenderer::open(&pdf).unwrap();
        let (mut got, mut asked) = (Vec::new(), 0usize);
        let stopped = std::cell::Cell::new(false);
        r.render_page_images(&[], || { asked += 1; !stopped.get() }, |p| {
            got.push(p.page);
            stopped.set(true); // the stop comes while page 1 is stored
            true
        });
        assert_eq!(got, vec![1], "no page after the stop");
        assert!(asked <= 2, "asked {asked} times: the walk went on over the text pages");
    }

    /// A page of the largest size PDF allows (14,400 pt per side, 20,000 × 20,000 px = 1.6 GB at
    /// 100 dpi) comes out within the pixel limit, and as large as the limit allows.
    #[test]
    fn a_huge_page_is_rendered_within_the_pixel_limit() {
        let r = super::PageRenderer::open(&blank_pdf(0, 0, 14_400, 14_400)).unwrap();
        let img = super::render_jpeg_within(&r.doc, 0, 100, 80, 250_000).unwrap();
        assert_eq!((img.width, img.height), (400, 400));
        // The stats render (40 dpi → 64 Mpx) takes the same route.
        assert_eq!(super::page_dpi(&r.doc, 0, super::SELECT_DPI, 1_000_000), Some(5));
        // A usual page is untouched at the limit of the smallest device.
        let a4 = super::PageRenderer::open(&blank_pdf(0, 0, 595, 842)).unwrap();
        let img = super::render_jpeg_within(&a4.doc, 0, 150, 80, super::max_pixels_for(Some(2 << 30))).unwrap();
        assert_eq!((img.width, img.height), (1240, 1755));
    }

    /// The page size is the extent of the MediaBox, not its upper right corner.
    #[test]
    fn page_size_ignores_the_origin_of_the_media_box() {
        let r = super::PageRenderer::open(&blank_pdf(1000, 2000, 612, 792)).unwrap();
        assert_eq!(super::page_size_pt(&r.doc, 0), Some((612.0, 792.0)));
    }

    #[test]
    fn the_pixel_limit_follows_the_device_memory() {
        assert_eq!(super::max_pixels_for(None), 16_000_000);
        assert_eq!(super::max_pixels_for(Some(4 << 30)), 8_388_608);
        assert!(super::max_pixels_for(Some(24 << 30)) >= super::pixels_at(2384.0, 3370.0, 150), "A0 at 150 dpi");
        assert!(super::max_render_pixels() > 0);
    }

    proptest::proptest! {
        /// Whatever the page size: the result never exceeds the limit or the wanted resolution, and
        /// it is the highest resolution that fits.
        #[test]
        fn dpi_within_is_the_highest_resolution_that_fits(
            w in 1.0f32..200_000.0, h in 1.0f32..200_000.0, dpi in 1u32..600, max in 1u64..200_000_000,
        ) {
            match super::dpi_within(w, h, dpi, max) {
                Some(d) => {
                    proptest::prop_assert!(d >= 1 && d <= dpi);
                    proptest::prop_assert!(super::pixels_at(w, h, d) <= max);
                    proptest::prop_assert!(d == dpi || super::pixels_at(w, h, d + 1) > max);
                }
                None => proptest::prop_assert!(super::pixels_at(w, h, 1) > max),
            }
        }

        /// Paper up to A2 keeps its resolution at up to 150 dpi on every device from 4 GB.
        #[test]
        fn usual_pages_keep_their_resolution(w in 100.0f32..1191.0, h in 100.0f32..1684.0, dpi in 1u32..=150, gb in 4u64..256) {
            proptest::prop_assert_eq!(super::dpi_within(w, h, dpi, super::max_pixels_for(Some(gb << 30))), Some(dpi));
        }
    }

    #[test]
    fn a_page_without_a_size_is_not_rendered() {
        for (w, h) in [(0.0, 100.0), (100.0, -1.0), (f32::NAN, 100.0), (f32::INFINITY, 100.0)] {
            assert_eq!(super::dpi_within(w, h, 100, 1_000_000), None);
        }
        assert_eq!(super::dpi_within(1e6, 1e6, 100, 100), None);
    }

    /// The calibrated rule on the KfW report excerpt (`eval_runs/retrieval/images/ap0/README.md`).
    /// Needs the sample PDF next to the repos: `cargo test --features
    /// pdf-render --lib page_render -- --ignored`.
    #[test]
    #[ignore]
    fn kfw_excerpt_selects_the_calibrated_pages() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../Beipspieldokumente/KfW-Finanzbericht-2025-Auszug.pdf");
        let Ok(bytes) = std::fs::read(path) else {
            eprintln!("skipped: {path} not found");
            return;
        };
        let expected = vec![1, 2, 3, 4, 6, 9, 13, 15, 17, 19, 21, 22, 23, 25, 27, 32, 39, 40, 41];
        let mut pages = Vec::new();
        super::PageRenderer::open_owned(bytes).unwrap().render_page_images(&[], || true, |p| {
            pages.push(p);
            true
        });
        assert_eq!(pages.iter().map(|p| p.page).collect::<Vec<_>>(), expected);
        assert!(pages.iter().all(|p| p.jpeg.starts_with(&[0xFF, 0xD8]) && p.width > 500 && p.height > 500));
    }
}
