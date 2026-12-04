//! Pure-Rust, offline rule-based sentence segmentation with an abbreviation
//! guard. No ML model, no heavy dependencies. Offsets are byte offsets into
//! the original string so callers can slice it directly.
//!
//! Chinese and Japanese sentence ends ("。！？") need no space after them —
//! those scripts put none; the Latin '.', '!', '?' still need one (or the
//! end of the text), so "z.B.dies" or "v1.5" never split.

/// Lowercased abbreviations (without the trailing dot) that must NOT end a
/// sentence. Single letters (initials like "A.") are guarded separately.
pub(super) const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "fig", "no", "vol", "pp",
    "inc", "ltd", "co", "cf", "al", "eq", "sec", "art", "approx", "e.g", "i.e", "jan", "feb",
    "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
];

#[derive(Debug, Clone)]
pub struct Sentence {
    pub index: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub text: String,
}

#[inline]
pub(super) fn is_terminator(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…') || is_wide_terminator(c)
}

/// CJK sentence ends (ideographic full stop, its halfwidth form, fullwidth '!'
/// and '?'): a sentence ends here even without a space after it.
#[inline]
pub(super) fn is_wide_terminator(c: char) -> bool {
    matches!(c, '。' | '｡' | '！' | '？')
}

#[inline]
pub(super) fn is_closing(c: char) -> bool {
    matches!(c, '"' | '\'' | ')' | ']' | '}' | '”' | '’' | '»' | '」' | '』' | '）' | '】' | '》' | '〉')
}

/// True when a '.' sits between two digits (e.g. "v1.5", "3.14").
pub(super) fn is_number_dot(chars: &[(usize, char)], i: usize) -> bool {
    let prev = if i > 0 { chars[i - 1].1 } else { ' ' };
    let next = if i + 1 < chars.len() { chars[i + 1].1 } else { ' ' };
    prev.is_ascii_digit() && next.is_ascii_digit()
}

/// Longest abbreviation, in characters ("approx").
const MAX_ABBREVIATION_CHARS: usize = 6;

/// What the splitter needs to know around each character, computed once per text so that every
/// question below is answered without walking the text again (a long run of letters and dots
/// without a space, or of dots alone, cost quadratic time before).
struct Runs {
    /// Start of the run of letters, digits and dots that ends before index `i` (`i` when there is none).
    token_start: Vec<usize>,
    /// Dots directly before index `i`.
    dots_before: Vec<usize>,
    /// Dots from index `i` on.
    dots_from: Vec<usize>,
    /// Last index of the terminators and closing marks that directly follow index `i` (`i` when none do).
    absorbed_to: Vec<usize>,
    /// Wide terminators before index `i`.
    wide_before: Vec<usize>,
}

impl Runs {
    fn of(chars: &[(usize, char)]) -> Runs {
        let n = chars.len();
        let (mut token_start, mut dots_before, mut wide_before) = (vec![0; n + 1], vec![0; n + 1], vec![0; n + 1]);
        for (k, &(_, c)) in chars.iter().enumerate() {
            let in_token = c.is_alphanumeric() || c == '.';
            token_start[k + 1] = if in_token { token_start[k] } else { k + 1 };
            dots_before[k + 1] = if c == '.' { dots_before[k] + 1 } else { 0 };
            wide_before[k + 1] = wide_before[k] + usize::from(is_wide_terminator(c));
        }
        let (mut dots_from, mut absorbed_to) = (vec![0; n + 1], vec![0; n + 1]);
        for k in (0..n).rev() {
            dots_from[k] = if chars[k].1 == '.' { dots_from[k + 1] + 1 } else { 0 };
            let next_joins = k + 1 < n && (is_terminator(chars[k + 1].1) || is_closing(chars[k + 1].1));
            absorbed_to[k] = if next_joins { absorbed_to[k + 1] } else { k };
        }
        Runs { token_start, dots_before, dots_from, absorbed_to, wide_before }
    }

    /// True when the token preceding the '.' at `i` is a known abbreviation or a single-letter initial.
    /// The token is the run of letters, digits and dots before `i`, without the dots at its ends.
    fn is_abbreviation(&self, chars: &[(usize, char)], i: usize) -> bool {
        let start = self.token_start[i];
        let end = i - self.dots_before[i];
        let start = (start + self.dots_from[start]).min(end);
        // Longer than any abbreviation: neither one of them nor a single letter.
        if end == start || end - start > MAX_ABBREVIATION_CHARS {
            return false;
        }
        let core: String = chars[start..end].iter().map(|c| c.1).collect::<String>().to_lowercase();
        if core.chars().count() == 1 && core.chars().all(|c| c.is_alphabetic()) {
            return true; // initial, e.g. "A."
        }
        ABBREVIATIONS.contains(&core.as_str())
    }
}

/// Split `text` into sentences. Best-effort, deterministic, offline. Linear in the length of `text`.
pub fn split_sentences(text: &str) -> Vec<Sentence> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let runs = Runs::of(&chars);
    let mut sentences = Vec::new();
    let mut sent_start: Option<usize> = None;
    let mut i = 0;

    while i < n {
        let (boff, c) = chars[i];
        if sent_start.is_none() && !c.is_whitespace() {
            sent_start = Some(boff);
        }

        if is_terminator(c) {
            let mut split = true;
            if c == '.' && (is_number_dot(&chars, i) || runs.is_abbreviation(&chars, i)) {
                split = false;
            }
            if split {
                // Absorb consecutive terminators and closing punctuation ("?!", '."').
                let j = runs.absorbed_to[i];
                let last = chars[j];
                let end_byte = last.0 + last.1.len_utf8();
                let wide = runs.wide_before[j + 1] > runs.wide_before[i];
                let at_boundary = j + 1 >= n || chars[j + 1].1.is_whitespace() || wide;
                if at_boundary {
                    if let Some(s) = sent_start {
                        sentences.push(Sentence {
                            index: sentences.len(),
                            byte_start: s,
                            byte_end: end_byte,
                            text: text[s..end_byte].to_string(),
                        });
                    }
                    sent_start = None;
                    i = j + 1;
                    continue;
                }
            }
        }
        i += 1;
    }

    // Trailing text with no terminal punctuation.
    if let Some(s) = sent_start {
        let end = text.trim_end().len();
        if end > s {
            sentences.push(Sentence {
                index: sentences.len(),
                byte_start: s,
                byte_end: end,
                text: text[s..end].to_string(),
            });
        }
    }
    sentences
}
