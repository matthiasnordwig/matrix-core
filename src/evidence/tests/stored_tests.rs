//! Tests of `stored.rs` and the strict hex reader behind it (`fields::unhex_bytes`): only what `hex` writes is read
//! back, so whatever is accepted is written back unchanged (fuzz target `gespeichert`).

use proptest::prelude::*;

use crate::evidence::fields::{hex, unhex_bytes, NONCE_LEN};
use crate::evidence::stored::{nonces_text, read_nonces, StoredError};

/// Found by the fuzz target `gespeichert`: `AB` and `+f` passed `u8::from_str_radix`, but `nonces_text` writes `ab`.
#[test]
fn nonces_in_upper_case_or_with_a_sign_are_refused() {
    let line = "00".repeat(NONCE_LEN);
    let good = vec![line.as_str(); 5].join("\n");
    assert!(read_nonces(&good).is_ok());
    for bad in [format!("AB{}", &line[2..]), format!("+f{}", &line[2..]), format!("-0{}", &line[2..])] {
        let text = [bad.as_str(), &line, &line, &line, &line].join("\n");
        assert_eq!(read_nonces(&text), Err(StoredError::Form), "{bad}");
    }
}

#[test]
fn hex_with_an_odd_last_digit_or_other_signs_is_no_hex() {
    for bad in ["0", "abc", "AB", "+f", "0x", " 1", "é0"] {
        assert_eq!(unhex_bytes(bad), None, "{bad}");
    }
    assert_eq!(unhex_bytes(""), Some(vec![]));
    assert_eq!(unhex_bytes("00ff7a"), Some(vec![0, 0xff, 0x7a]));
}

proptest! {
    #![proptest_config(crate::props::config())]

    /// Bytes go through `hex` and back unchanged; any accepted text is exactly what `hex` writes for its bytes.
    #[test]
    fn hex_reads_back_and_what_is_accepted_is_written_back(b in proptest::collection::vec(any::<u8>(), 0..40), s in "[0-9a-fA-F+ -]{0,12}") {
        prop_assert_eq!(unhex_bytes(&hex(&b)), Some(b));
        if let Some(back) = unhex_bytes(&s) {
            prop_assert_eq!(hex(&back), s);
        }
    }

    /// Nonces read back from `nonces_text` are the ones written.
    #[test]
    fn nonces_read_back(n in proptest::array::uniform5(proptest::array::uniform16(any::<u8>()))) {
        prop_assert_eq!(read_nonces(&nonces_text(&n)), Ok(n));
    }
}
