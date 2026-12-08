//! Chat messages → prompt text for the local engines (`gguf.rs` text,
//! `gguf_vlm.rs` picture + instruction): the one place that applies a GGUF
//! model's chat template. Which path a template takes is decided by the pure
//! `chat_text::route_for` — llama.cpp's built-in template list, or the model's
//! own Jinja template with thinking off (Qwen3.5/3.6 and Gemma 4 thinking
//! switch, gpt-oss Harmony with low reasoning effort); a template the built-in
//! list does not know falls back to Jinja too.

use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};

use super::chat_text::{route_for, TemplateRoute};

/// Prompt text for `messages` (`(role, content)` pairs), ending with the
/// assistant turn's opening. A last `assistant` message is a prefill: the prompt
/// ends with its text after that opening, and the answer continues it (the app's
/// forced tool call writes the start of the call this way).
pub fn render(model: &LlamaModel, messages: &[(&str, &str)]) -> Result<String, String> {
    match messages.split_last() {
        Some(((role, prefill), earlier)) if *role == "assistant" => Ok(format!("{}{prefill}", render_turns(model, earlier)?)),
        _ => render_turns(model, messages),
    }
}

fn render_turns(model: &LlamaModel, messages: &[(&str, &str)]) -> Result<String, String> {
    let tmpl = model.chat_template(None).map_err(|e| format!("model has no default chat template or invalid: {e}"))?;
    match route_for(tmpl.to_str().unwrap_or("")) {
        TemplateRoute::Jinja { kwargs } => jinja(model, &tmpl, messages, kwargs),
        TemplateRoute::Builtin => {
            let chat = messages
                .iter()
                .map(|(role, content)| LlamaChatMessage::new(role.to_string(), content.to_string()))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("invalid chat message: {e}"))?;
            match model.apply_chat_template(&tmpl, &chat, true) {
                Ok(prompt) => Ok(prompt),
                // Not in llama.cpp's list (e.g. Gemma 4's new turn tokens).
                Err(_) => jinja(model, &tmpl, messages, None),
            }
        }
    }
}

/// Whether `prompt` already starts with the model's BOS token text (Jinja
/// templates such as Gemma's write `{{ bos_token }}` themselves) — then the
/// tokenizer must not add a second one.
pub fn starts_with_bos(model: &LlamaModel, prompt: &str) -> bool {
    let vocab = model.vocab();
    // A model without a BOS token reports -1; llama.cpp would throw on it.
    if vocab.bos().0 < 0 {
        return false;
    }
    String::from_utf8(vocab.token_to_piece(vocab.bos(), true, None))
        .ok()
        .is_some_and(|bos| !bos.is_empty() && prompt.starts_with(&bos))
}

fn jinja(model: &LlamaModel, tmpl: &LlamaChatTemplate, messages: &[(&str, &str)], kwargs: Option<&str>) -> Result<String, String> {
    let json = serde_json::Value::Array(
        messages.iter().map(|(role, content)| serde_json::json!({ "role": role, "content": content })).collect(),
    )
    .to_string();
    // Thinking off: a thinking block would eat the answer budget and delay the first token.
    model.apply_chat_template_jinja(tmpl, &json, kwargs, false).map_err(|e| format!("failed to apply chat template: {e}"))
}
