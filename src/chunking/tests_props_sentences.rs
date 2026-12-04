//! Property and time tests of the linear sentence splitter (`sentences.rs`): it gives exactly the
//! sentences of the splitter it replaced, kept here as the reference, and long runs without a space
//! no longer cost quadratic time. Case count from `crate::props` (`PROPTEST_CASES`).

use proptest::prelude::*;

use super::split_sentences;

/// The splitter as it was before it became linear (it walked back over the token at every '.', and over
/// the following terminators again at every one of them): the reference [`split_sentences`] must agree
/// with on every text.
mod sentences_reference {
    use crate::chunking::sentences::{ABBREVIATIONS, is_closing, is_number_dot, is_terminator, is_wide_terminator};
    use crate::chunking::Sentence;

    /// True when the token preceding a '.' is a known abbreviation or a single-letter initial.
    fn is_abbreviation(chars: &[(usize, char)], i: usize) -> bool {
        let mut token = String::new();
        let mut k = i;
        while k > 0 {
            k -= 1;
            let c = chars[k].1;
            if c.is_alphanumeric() || c == '.' {
                token.push(c);
            } else {
                break;
            }
        }
        let token: String = token.chars().rev().collect::<String>().to_lowercase();
        let core = token.trim_matches('.');
        if core.is_empty() {
            return false;
        }
        if core.chars().count() == 1 && core.chars().all(|c| c.is_alphabetic()) {
            return true; // initial, e.g. "A."
        }
        ABBREVIATIONS.contains(&core)
    }

    /// Split `text` into sentences. Best-effort, deterministic, offline.
    pub fn split(text: &str) -> Vec<Sentence> {
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let n = chars.len();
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
                if c == '.' && (is_number_dot(&chars, i) || is_abbreviation(&chars, i)) {
                    split = false;
                }
                if split {
                    // Absorb consecutive terminators and closing punctuation ("?!", '."').
                    let mut j = i;
                    while j + 1 < n && (is_terminator(chars[j + 1].1) || is_closing(chars[j + 1].1)) {
                        j += 1;
                    }
                    let last = chars[j];
                    let end_byte = last.0 + last.1.len_utf8();
                    let wide = chars[i..=j].iter().any(|&(_, c)| is_wide_terminator(c));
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
}

/// Texts made of what the splitter looks at: dots, other terminators, closing marks, abbreviations,
/// initials, digits, wide terminators, spaces.
fn sentence_soup() -> impl Strategy<Value = String> {
    let piece = prop_oneof![
        Just(".".to_string()), Just("..".to_string()), Just("!".to_string()), Just("?".to_string()), Just("…".to_string()),
        Just("。".to_string()), Just("！".to_string()), Just("\"".to_string()), Just(")".to_string()), Just("»".to_string()),
        Just(" ".to_string()), Just("\n".to_string()), Just("Dr".to_string()), Just("e.g".to_string()), Just("approx".to_string()),
        Just("approxi".to_string()), Just("A".to_string()), Just("İ".to_string()), Just("ß".to_string()), Just("1".to_string()),
        Just("Sept".to_string()), Just("-".to_string()), "[a-zA-Zäé0-9.]{1,9}", ".{0,3}",
    ];
    prop::collection::vec(piece, 0..40).prop_map(|p| p.concat())
}

proptest! {
    #![proptest_config(crate::props::config())]

    /// The linear splitter gives exactly the sentences of the one it replaced.
    #[test]
    fn linear_sentence_splitter_agrees_with_the_one_it_replaced(text in prop_oneof![sentence_soup(), ".{0,200}"]) {
        let key = |v: Vec<super::Sentence>| v.into_iter().map(|s| (s.index, s.byte_start, s.byte_end, s.text)).collect::<Vec<_>>();
        prop_assert_eq!(key(split_sentences(&text)), key(sentences_reference::split(&text)));
    }
}

/// A long line of letters and dots without a space, of dots alone, and of terminators before a letter
/// (each cost quadratic time: 240 KB took 20 s, a megabyte minutes): now a megabyte takes well under a
/// second even in a test build.
#[test]
fn long_runs_without_a_space_are_split_in_linear_time() {
    let started = std::time::Instant::now();
    for unit in ["ab.", ".", "?!\")", "a.b.c.d1.2"] {
        let text = format!("{}x", unit.repeat(1_000_000 / unit.len()));
        let n = split_sentences(&text).len();
        assert!(n >= 1, "{unit:?}");
    }
    assert!(started.elapsed() < std::time::Duration::from_secs(20), "took {:?}", started.elapsed());
}
