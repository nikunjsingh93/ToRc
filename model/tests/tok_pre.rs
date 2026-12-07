//! tok_pre.rs - the pre-tokenizer's special strings, checked against a model file's own vocabulary. Each family's chat
/// format writes its turn tags straight into the prompt and relies on them being one token each (Tokenizer::find), and
/// Tokenizer::defuse breaks them up in user text only when they are control tokens. A file with no vocabulary in it (a
/// drafter) is skipped, so a run without the model files present compares nothing and says so.
use format::meta::{Meta, Value};
use std::path::Path;

/// The model files to check, under the folder given by TORC_MODELS (default: none, so CI skips them). One per
/// pre-tokenizer family that is not the Qwen one, whose ChatML strings every file already carries.
const FILES: [&str; 1] = ["/home/rainer/models/Ling-3.0/Ling-3.0-tiny.torc"];

/// The strings each family's format writes, by pre-tokenizer: turn tags, call tags and argument tags.
const STRINGS: [(&str, &[&str]); 1] = [(
    "bailingmoe2",
    &[
        "<role>",
        "</role>",
        "<|role_end|>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<arg_key>",
        "</arg_key>",
        "<arg_value>",
        "</arg_value>",
        "<think>",
        "</think>",
    ],
)];

/// The file's metadata, or None when the file is not there.
fn meta_of(path: &Path) -> Option<Meta> {
    format::read::Model::open(&path.to_string_lossy()).ok().and_then(|f| Meta::parse(&f.metadata).ok())
}

/// A vocabulary entry's token type as llama.cpp names it, for the error message.
fn kind_name(t: Option<i128>) -> &'static str {
    match t {
        Some(1) => "normal",
        Some(2) => "unknown",
        Some(3) => "control",
        Some(4) => "user-defined",
        Some(5) | Some(6) => "byte",
        _ => "none",
    }
}

/// The tokenizer for the same file, to check the strings against the code that will read them: `find` gives an id only
/// for a string held as one token, which is exactly what the format's writer and the stop list depend on.
fn tokenizer_of(path: &std::path::Path) -> Option<model::tok::Tokenizer> {
    model::tok::Tokenizer::open(&path.to_string_lossy()).ok()
}

#[test]
fn every_families_turn_strings_are_one_token() {
    // the folder the model files sit in: `cargo test -p torc-model --test tok_pre -- <folder>`. The paths below are
    // absolute, so it runs as it is; the argument lets another machine point at its own copies.
    let root = std::env::args().nth(1).unwrap_or_default();
    let mut checked = 0;
    for f in FILES {
        let path = if root.is_empty() { Path::new(f).to_path_buf() } else { Path::new(&root).join(f) };
        let Some(m) = meta_of(&path) else { continue };
        let pre = m.str("tokenizer.ggml.pre").unwrap_or("");
        let Some(&(_, keys)) = STRINGS.iter().find(|(p, _)| *p == pre) else { continue };
        let toks = match m.get("tokenizer.ggml.tokens") {
            Some(Value::Array(_, v)) => v.clone(),
            _ => continue,
        };
        let kind = m.ints("tokenizer.ggml.token_type").unwrap_or_default();
        let tok = tokenizer_of(&path);
        for k in keys {
            // the tokenizer matches a string whole only when its type is unknown, control or user-defined
            let at = toks.iter().position(|t| t == &Value::Str(k.to_string()));
            let ty = at.and_then(|i| kind.get(i)).copied();
            assert!(
                matches!(ty, Some(2) | Some(3) | Some(4)),
                "{} ({pre}): {k} is {} — the format writes it as one token, and defuse only breaks up control tokens",
                path.display(),
                match at {
                    None => "not in the vocabulary".to_string(),
                    Some(i) => format!("token {i} of type {}", kind_name(ty)),
                }
            );
            // the same strings through the tokenizer that will read them (Tokenizer::find, what Engine::open's stop
            // list and call tags are built from)
            if let Some(t) = &tok {
                assert!(
                    t.find(k).is_some(),
                    "{} ({pre}): the tokenizer does not find {k} as one token",
                    path.display()
                );
            }
        }
        checked += 1;
    }
    if checked == 0 {
        eprintln!("tok_pre: no model file with a vocabulary found: compared nothing");
    }
}
