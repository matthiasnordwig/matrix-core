//! Tests der ONNX-Eingabegrenze: Sie wirkt ohne Modelldatei, ein kleiner Tokenizer genügt.

use std::collections::HashMap;

use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::Whitespace;
use tokenizers::Tokenizer;

use super::onnx::{cap_input_tokens, input_token_limit};

fn word_tokenizer() -> Tokenizer {
    let vocab: HashMap<String, u32> = [("a".to_string(), 0), ("<unk>".to_string(), 1)].into_iter().collect();
    let model = WordLevel::builder().vocab(vocab).unk_token("<unk>".to_string()).build().unwrap();
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(Whitespace {}));
    tokenizer
}

#[test]
fn long_input_is_cut_to_the_limit() {
    let mut tokenizer = word_tokenizer();
    cap_input_tokens(&mut tokenizer, 2_048).unwrap();
    let encoded = tokenizer.encode("a ".repeat(2_548), false).unwrap();
    assert_eq!(encoded.get_ids().len(), 2_048);
}

#[test]
fn short_input_stays_whole() {
    let mut tokenizer = word_tokenizer();
    cap_input_tokens(&mut tokenizer, 2_048).unwrap();
    let encoded = tokenizer.encode("a a a", false).unwrap();
    assert_eq!(encoded.get_ids().len(), 3);
}

#[test]
fn the_input_limit_follows_the_memory_of_the_device() {
    let gb = |n: u64| Some(n << 30);
    assert_eq!(input_token_limit(gb(6)), 2_048);
    assert_eq!(input_token_limit(gb(8)), 2_048);
    assert_eq!(input_token_limit(gb(12)), 4_096);
    assert_eq!(input_token_limit(gb(16)), 4_096);
    assert_eq!(input_token_limit(gb(24)), 8_192);
    assert_eq!(input_token_limit(None), 4_096);
}


/// ONNX Runtime reads external weights only inside the model's folder (resolved): a link for the weights alone
/// is named, links into one folder (Hugging Face's cache) and a linked folder are not (`weights_linked_outside`;
/// the real model in each layout: `MATRIX_SEARCH_MODEL` in `tests_passage_way.rs` style, checked by hand 2026-12-14).
#[cfg(unix)]
#[test]
fn a_weights_file_linked_out_of_the_model_folder_is_named() {
    use std::os::unix::fs::symlink;
    use super::onnx::weights_linked_outside;
    let root = std::env::temp_dir().join(format!("matrix-weights-link-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (store, alone, cache, linked) = (root.join("store"), root.join("alone"), root.join("cache"), root.join("linked"));
    for d in [&store, &alone, &cache] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(store.join("model.onnx"), b"graph").unwrap();
    std::fs::write(store.join("model.onnx_data"), b"weights").unwrap();
    // The graph here, the weights a link to elsewhere: refused by ORT, named.
    std::fs::write(alone.join("model.onnx"), b"graph").unwrap();
    symlink(store.join("model.onnx_data"), alone.join("model.onnx_data")).unwrap();
    let (file, target) = weights_linked_outside(&alone.join("model.onnx")).expect("the linked weights are named");
    assert_eq!(file, "model.onnx_data");
    assert!(target.ends_with("model.onnx_data") && target.contains("store"), "{target}");
    // Every file a link into one folder (ORT resolves the linked model file and reads beside it).
    symlink(store.join("model.onnx"), cache.join("model.onnx")).unwrap();
    symlink(store.join("model.onnx_data"), cache.join("model.onnx_data")).unwrap();
    assert_eq!(weights_linked_outside(&cache.join("model.onnx")), None);
    // The whole folder a link, and the real folder.
    symlink(&store, &linked).unwrap();
    assert_eq!(weights_linked_outside(&linked.join("model.onnx")), None);
    assert_eq!(weights_linked_outside(&store.join("model.onnx")), None);
    let _ = std::fs::remove_dir_all(&root);
}
