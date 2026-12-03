//! Structural chunking for PDFs (LLM-free): `chunk_pdf_structurally` reads the
//! characters with `pdf_oxide` (incl. x/y position and font size), joins them
//! into lines in their own reading direction (`pdf_lines.rs`, also for text
//! printed sideways) and cuts by
//! the administrable regex roles of a `StructuralProfile` (headings,
//! definitions, ignore patterns). Heuristics that get it close to LLM quality:
//! - line-gap detection: enumerations are recognised by conspicuous vertical
//!   gaps (`y_gap > font_size * 1.5`);
//! - forward merge: a short heading (buffer `< min_chunk_chars`) flows into the
//!   following paragraph instead of standing alone (a heading followed by
//!   another heading, "Artikel 13" + its title line, is still flushed and glued
//!   to the previous chunk: carrying it forward measured worse on the search
//!   bench, `handbuch/core.md`);
//! - running lines (the same text on at least a quarter of the pages, e.g. the
//!   language code "DE" of an Official Journal page) and layout lines (wide
//!   gaps, e.g. "27.12.2022    Official Journal …    L 333/80") are never
//!   headings, so they do not become `section`/`title`; they stay in the text;
//! - backward merge: too-short leftovers (`< min_chunk_chars`, e.g. a cut after
//!   a definition at a sentence end) are glued to the previous chunk;
//! - `max_chunk_chars` is only an emergency brake for very long unstructured
//!   blocks.
//!
//! A page pdf_oxide cannot read (error or panic, `pdf_guard.rs`) has no lines; the other pages are chunked. Two
//! pages in a row that pdf_oxide cannot find end the reading (a `/Count` above the real pages costs a whole-file
//! scan per missing page otherwise). Each page is read once.
//! Each line passes `text_repair::repair_mojibake` (PDFs whose character map
//! encodes UTF-8 read as Windows-1252) before it is classified.
//! Offsets are byte offsets into the repaired text (see `chunking/CLAUDE.md`).
//! Every chunk records the page of its lines (`pages::ChunkPages`): `page` is
//! the start page, `page_breaks` the page changes inside the chunk text.
//! Build-up pages of a slide (`slide_steps.rs`) keep only the fullest page's
//! lines; the unit records its page range before them.

use pdf_oxide::PdfDocument;
use regex::RegexBuilder;
use std::collections::{HashMap, HashSet};

use super::pages::ChunkPages;
use super::pdf_lines::{page_lines, Glyph};
use super::slide_steps;
use super::sentences::split_sentences;
use super::text_repair::repair_mojibake;
use crate::pdf_guard::guarded;
use crate::db::models::{NewChunk, StructuralProfile};

/// Module labels of BaFin circulars (MaRisk: "AT 4.3", "BTO 1.2", "BTR 3"): major headings like
/// an article, so a numbered paragraph below one keeps it ("BTO 1.2 3").
const MODULE_LABELS: [&str; 4] = ["at", "bt", "bto", "btr"];

/// Largest chunk (characters) without a structural profile; also the size scanned pages are
/// cut to (services OCR chunks).
pub const DEFAULT_MAX_CHUNK_CHARS: usize = 1500;

/// Missing pages in a row (pdf_oxide finds no page object for the index) that end the reading: the page tree
/// promised more pages than the file has (see the page loop).
const MISSING_PAGES_END: usize = 2;

#[derive(Debug, Clone)]
struct CompiledPattern {
    role: String,
    regex: regex::Regex,
    priority: i64,
}

#[derive(Debug, Clone)]
struct ClassifiedLine {
    text: String,
    /// Line frame from `pdf_lines::page_lines`: rotation and position across the lines.
    quarter: u8,
    across: i32,
    page_idx: usize,
    max_font_size: f32,
    matched_role: Option<String>,
    extracted_abschnitt: Option<String>,
    extracted_titel: Option<String>,
    is_mostly_bold: bool,
}

pub fn chunk_pdf_structurally(
    bytes: &[u8],
    context_id: i64,
    document_id: i64,
    profile: Option<StructuralProfile>,
) -> Result<Vec<NewChunk>, String> {
    let doc = guarded(|| Some(PdfDocument::from_bytes(bytes.to_vec())))
        .ok_or("the PDF library failed on this file")?
        .map_err(|e| e.to_string())?;
    
    let (min_chunk_chars, max_chunk_chars, compiled_patterns) = if let Some(p) = profile {
        let mut comps = Vec::new();
        for pat in p.patterns {
            let mut builder = RegexBuilder::new(&pat.regex);
            builder.case_insensitive(pat.flags.contains('i'));
            builder.multi_line(pat.flags.contains('m'));
            if let Ok(re) = builder.build() {
                comps.push(CompiledPattern {
                    role: pat.role,
                    regex: re,
                    priority: pat.priority,
                });
            }
        }
        comps.sort_by_key(|c| std::cmp::Reverse(c.priority));
        (p.min_chunk_chars as usize, p.max_chunk_chars as usize, comps)
    } else {
        let mut comps = vec![CompiledPattern {
            role: "ignore".to_string(),
            regex: RegexBuilder::new(r"(?:Seite|Page|Bundesgesetzblatt|Amtsblatt|BAnz)").case_insensitive(true).build().unwrap(),
            priority: 200,
        }];
        comps.push(CompiledPattern {
            role: "heading_l1".to_string(),
            // A number (or a Roman numeral after a space) must follow the word: "at the request" or
            // "At least" at a line start is no heading. AT/BT/BTO/BTR: the modules of BaFin circulars
            // (MaRisk "BTO 1.2 Anforderungen …").
            regex: RegexBuilder::new(r"^((?:Artikel|Article|Art\.|§|AT|BTO|BTR|BT|Kapitel|Abschnitt|TITEL|TITLE|CHAPTER)(?:\s*\d[\d.]*[a-z]?|\s+[IVXLC]+)\b)\s*(.*)").case_insensitive(true).build().unwrap(),
            priority: 100,
        });
        // Numbered section "2.1 Scope": number = section, rest = title.
        comps.push(CompiledPattern {
            role: "heading_l1".to_string(),
            regex: RegexBuilder::new(r"^(\d+(?:\.\d+)*\.?)\s+([A-Za-zÄÖÜäöüß].{0,79})$").case_insensitive(true).build().unwrap(),
            priority: 110,
        });
        // List item "(a) …": a sub-section of the current one, keeps the title.
        comps.push(CompiledPattern {
            role: "heading_l1".to_string(),
            regex: RegexBuilder::new(r"^(\([a-zA-Z0-9]\))\s+[A-Za-zÄÖÜäöüß].{0,79}$").case_insensitive(true).build().unwrap(),
            priority: 110,
        });
        comps.push(CompiledPattern {
            role: "definition".to_string(),
            regex: RegexBuilder::new(r"\b(?:means|shall mean|bezeichnet|gilt als|im Sinne)").case_insensitive(true).build().unwrap(),
            priority: 50,
        });
        (200, DEFAULT_MAX_CHUNK_CHARS, comps)
    };

    let mut all_chunks = Vec::new();
    let mut chunk_index = 0;
    
    let mut current_abschnitt: Option<String> = None;
    let mut primary_abschnitt: Option<String> = None; // For major headings like '§ 1'
    let mut current_titel: Option<String> = None;
    
    let mut current_chunk_text = String::new();
    let mut current_pages = ChunkPages::default();
    // Pages of each chunk in `all_chunks`, stamped into its metadata at the end
    // (a backward merge still extends the last one).
    let mut all_pages: Vec<ChunkPages> = Vec::new();
    let mut current_chunk_char_start: usize = 0;
    let mut total_chars_processed = 0;

    let mut flush_chunk = |text: &mut String, abschnitt: &Option<String>, titel: &Option<String>, pages: &ChunkPages, char_start: usize| {
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            if trimmed.len() < min_chunk_chars && !all_chunks.is_empty() {
                // Backward Merge
                let last_chunk: &mut NewChunk = all_chunks.last_mut().unwrap();
                // `trimmed` starts where `text` does (lines are trimmed), behind the added '\n'.
                all_pages.last_mut().unwrap().append(pages, last_chunk.text.len() + 1);
                last_chunk.text.push('\n');
                last_chunk.text.push_str(trimmed);
                last_chunk.char_end += (1 + trimmed.len()) as i64;
                text.clear();
                return;
            }
            let sig_text: String = trimmed.chars().take(80).collect();
            let mut meta_map = serde_json::Map::new();
            if let Some(a) = abschnitt {
                meta_map.insert("section".to_string(), serde_json::Value::String(a.clone()));
            } else {
                meta_map.insert("section".to_string(), serde_json::Value::String("".to_string()));
            }
            if let Some(t) = titel {
                meta_map.insert("title".to_string(), serde_json::Value::String(t.clone()));
            } else {
                meta_map.insert("title".to_string(), serde_json::Value::String("".to_string()));
            }
            let metadata = serde_json::Value::Object(meta_map).to_string();

            all_chunks.push(NewChunk {
                context_id,
                document_id,
                chunk_index,
                char_start: char_start as i64,
                char_end: (char_start + text.len()) as i64,
                text: text.clone(),
                signature: Some(sig_text),
                is_omitted: false,
                metadata,
            });
            all_pages.push(pages.clone());
            chunk_index += 1;
            text.clear();
        }
    };

    let mut page_count = guarded(|| doc.page_count().ok()).unwrap_or(0);
    let mut classified_lines = Vec::new();

    let mut global_char_count = 0;
    let mut global_font_size_sum = 0.0;
    let mut missing_in_a_row = 0;
    // One pass, each page read once (the baseline size is only needed after it).
    for page_idx in 0..page_count {
        // A page the library cannot find costs a scan of the whole file (pdf_oxide's fallback for a broken page
        // tree, not cached). A `/Count` above the real pages (fuzz finding: 1 page, `/Count` 4–7, 2–7 s for 735 KB)
        // would make that once per missing page, growing with count × file size; a run of missing pages ends the
        // tree, so reading stops there. A single missing page in between is skipped as before.
        if guarded(|| doc.get_page(page_idx).ok()).is_none() {
            missing_in_a_row += 1;
            if missing_in_a_row == MISSING_PAGES_END {
                page_count = page_idx + 1 - missing_in_a_row;
                break;
            }
            continue;
        }
        missing_in_a_row = 0;
        // A page the library cannot read (error or panic) has no characters, as before for an error.
        let chars = guarded(|| doc.extract_chars(page_idx).ok()).unwrap_or_default();
        global_char_count += chars.len();
        for c in &chars {
            global_font_size_sum += c.font_size; // char by char, as before: the same baseline to the last bit
        }
        if chars.is_empty() { continue; }

        let glyphs: Vec<Glyph> = chars.iter().map(Glyph::from_text_char).collect();
        for line in page_lines(&glyphs) {
            let mut line_text = String::new();
            let mut bold_chars = 0;
            let mut max_font_size = 0.0_f32;
            let mut prev_end: Option<f32> = None;

            for ch in &line.glyphs {
                if prev_end.is_some_and(|end| ch.along - end > ch.font_size * 3.0) {
                    line_text.push_str("    ");
                }
                line_text.push(ch.ch);
                if ch.bold {
                    bold_chars += 1;
                }
                if ch.font_size > max_font_size {
                    max_font_size = ch.font_size;
                }
                prev_end = Some(ch.end);
            }

            let is_mostly_bold = bold_chars > line.glyphs.len() / 2;
            let line_text = repair_mojibake(&line_text);
            let line_text_trimmed = line_text.trim();
            if line_text_trimmed.is_empty() {
                continue;
            }

            if line_text_trimmed.contains("...") && line_text_trimmed.chars().last().unwrap().is_numeric() {
                continue; 
            }

            let mut matched_role = None;
            let mut extracted_abschnitt = None;
            let mut extracted_titel = None;
            
            for pat in &compiled_patterns {
                if let Some(caps) = pat.regex.captures(line_text_trimmed) {
                    matched_role = Some(pat.role.clone());
                    
                    if pat.role.starts_with("heading") {
                        if caps.len() >= 3 {
                            extracted_abschnitt = caps.get(1).map(|m| m.as_str().trim().to_string());
                            extracted_titel = caps.get(2).map(|m| m.as_str().trim().to_string());
                        } else if caps.len() == 2 {
                            extracted_abschnitt = caps.get(1).map(|m| m.as_str().trim().to_string());
                        } else {
                            extracted_titel = Some(line_text_trimmed.to_string());
                        }
                    }
                    break;
                }
            }
            if matched_role.as_deref() == Some("ignore") {
                continue;
            }

            classified_lines.push(ClassifiedLine {
                text: line_text_trimmed.to_string(),
                quarter: line.quarter,
                across: line.across,
                page_idx,
                max_font_size,
                matched_role,
                extracted_abschnitt,
                extracted_titel,
                is_mostly_bold,
            });
        }
    }
    
    let baseline_font_size = if global_char_count > 0 {
        global_font_size_sum / (global_char_count as f32)
    } else {
        12.0
    };

    // Build-up pages of a slide (`slide_steps.rs`): only the kept page's lines stay; its first line
    // records the run's first page before its own (`pages.rs`), so the unit names its page range.
    let mut page_texts = vec![String::new(); page_count];
    for l in &classified_lines {
        if let Some(t) = page_texts.get_mut(l.page_idx) {
            t.push_str(&l.text);
            t.push('\n');
        }
    }
    let runs = slide_steps::step_runs(&page_texts);
    let left_out = |p: usize| runs.iter().any(|r| r.first <= p && p <= r.last && p != r.kept);
    classified_lines.retain(|l| !left_out(l.page_idx));
    let unit_start: HashMap<usize, usize> = runs.iter().map(|r| (r.kept, r.first)).collect();

    // Running lines: the same text on at least a quarter of the pages (at least 3).
    let mut pages_of: HashMap<&str, HashSet<usize>> = HashMap::new();
    for l in &classified_lines {
        pages_of.entry(l.text.as_str()).or_default().insert(l.page_idx);
    }
    let running_min = (page_count / 4).max(3);
    let running: HashSet<&str> = pages_of.into_iter().filter(|(_, p)| p.len() >= running_min).map(|(t, _)| t).collect();

    let mut prev_line: Option<(usize, u8, i32)> = None;

    for line in classified_lines.iter() {
        let line_text_trimmed = line.text.trim();
        
        let first_of_page = prev_line.is_none_or(|(page, _, _)| page != line.page_idx);
        let is_new_paragraph = match prev_line {
            Some((page, quarter, across)) if page == line.page_idx && quarter == line.quarter => {
                // abs_diff: `across` saturates at the i32 range for absurd coordinates (fuzz finding 689d53c083)
                line.across.abs_diff(across) as f32 / 10.0 > line.max_font_size * 1.5
            }
            // Start of document, a new page or a change of text direction is always a potential new paragraph.
            _ => true,
        };
        prev_line = Some((line.page_idx, line.quarter, line.across));

        let mut matched_role = line.matched_role.clone();
        let mut extracted_abschnitt = line.extracted_abschnitt.clone();
        let mut extracted_titel = line.extracted_titel.clone();

        let never_heading = running.contains(line.text.as_str()) || line_text_trimmed.contains("    ");
        if never_heading && matched_role.as_deref().is_some_and(|r| r.starts_with("heading")) {
            (matched_role, extracted_abschnitt, extracted_titel) = (None, None, None);
        }
        if matched_role.is_none() && !never_heading && is_new_paragraph && line_text_trimmed.len() < 80 {
            let ends_with_punctuation = line_text_trimmed.ends_with('.') 
                || line_text_trimmed.ends_with(',') 
                || line_text_trimmed.ends_with(':') 
                || line_text_trimmed.ends_with(';');
            
            if !ends_with_punctuation && (line.max_font_size > baseline_font_size * 1.1 || line.is_mostly_bold) {
                matched_role = Some("heading_l1".to_string());
                extracted_titel = Some(line_text_trimmed.to_string());
            }
        }

        let role = matched_role.as_deref();
        let is_heading = role.is_some_and(|r| r.starts_with("heading"));
        let is_definition = role == Some("definition");
        
        let starts_with_number = line_text_trimmed.chars().next().is_some_and(|c| c.is_ascii_digit());
        let is_list_item = is_new_paragraph && starts_with_number;
        
        let mut force_flush = false;
        
        if is_heading {
            if !current_chunk_text.trim().is_empty() {
                force_flush = true;
            }
        } else if is_definition || is_list_item {
            if current_chunk_text.len() >= min_chunk_chars {
                force_flush = true;
            }
        } else if is_new_paragraph && current_chunk_text.len() >= max_chunk_chars {
            force_flush = true;
        }

        if force_flush {
            flush_chunk(&mut current_chunk_text, &current_abschnitt, &current_titel, &current_pages, current_chunk_char_start);
            current_pages = ChunkPages::default();
            current_chunk_char_start = total_chars_processed;
        }
        
        if is_heading {
            if let Some(ref a) = extracted_abschnitt {
                // A major heading (article, chapter, module of a circular) opens a section; a bare
                // number or "(a)" below it becomes "<major> <number>".
                let lower = a.to_lowercase();
                let label: String = lower.chars().take_while(|c| c.is_alphabetic()).collect();
                let is_major = ["art", "§", "kapitel", "abschnitt", "titel", "title", "chapter"].iter().any(|k| lower.contains(k))
                    || MODULE_LABELS.contains(&label.as_str());
                if is_major {
                    primary_abschnitt = Some(a.clone());
                    current_abschnitt = Some(a.clone());
                } else {
                    if let Some(ref p) = primary_abschnitt {
                        current_abschnitt = Some(format!("{} {}", p, a));
                    } else {
                        current_abschnitt = Some(a.clone());
                    }
                }
            }
            if let Some(ref t) = extracted_titel {
                current_titel = Some(t.clone());
            } else if extracted_abschnitt.is_none() {
                current_titel = Some(line_text_trimmed.to_string());
            }
        }

        if current_chunk_text.is_empty() {
            current_pages = ChunkPages::default();
            current_chunk_char_start = total_chars_processed;
        }
        if let Some(first) = unit_start.get(&line.page_idx).filter(|_| first_of_page) {
            current_pages.line(current_chunk_text.len(), *first as i64 + 1);
        }
        current_pages.line(current_chunk_text.len(), line.page_idx as i64 + 1);
        
        current_chunk_text.push_str(line_text_trimmed);
        current_chunk_text.push('\n');
        
        total_chars_processed += line_text_trimmed.len() + 1;
        
        if current_chunk_text.len() > max_chunk_chars * 2 {
            let sentences = split_sentences(&current_chunk_text);
            if sentences.len() > 1 {
                let mut split_idx = sentences.len() - 1;
                for (j, s) in sentences.iter().enumerate() {
                    if s.byte_end > max_chunk_chars {
                        split_idx = j.max(1);
                        break;
                    }
                }
                
                let cut = sentences[split_idx].byte_end;
                let keep_text = current_chunk_text[..cut].to_string();
                let remainder_text = current_chunk_text[cut..].to_string();
                let trimmed_rest = remainder_text.trim_start();
                let (keep_pages, rest_pages) = current_pages.split_at(cut, remainder_text.len() - trimmed_rest.len());
                
                let mut temp = keep_text;
                flush_chunk(&mut temp, &current_abschnitt, &current_titel, &keep_pages, current_chunk_char_start);
                
                current_chunk_text = trimmed_rest.to_string();
                current_pages = rest_pages;
                current_chunk_char_start = total_chars_processed - current_chunk_text.len();
            }
        }
    }

    flush_chunk(&mut current_chunk_text, &current_abschnitt, &current_titel, &current_pages, current_chunk_char_start);

    // Pages last: a backward merge can still extend a pushed chunk.
    for (chunk, pages) in all_chunks.iter_mut().zip(&all_pages) {
        if let Ok(serde_json::Value::Object(mut meta)) = serde_json::from_str(&chunk.metadata) {
            pages.stamp(&mut meta);
            meta.insert(super::pdf_lines::LINES_KEY.into(), super::pdf_lines::LINES_REV.into());
            chunk.metadata = serde_json::Value::Object(meta).to_string();
        }
    }
    Ok(all_chunks)
}
