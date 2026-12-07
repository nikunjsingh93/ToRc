//! chat.rs - Inkling 2's chat format, as its chat template writes it, and the reader that splits the reply into
//! reasoning, text and calls.
//!
//! Every message is a role token, a content token and an end: `<|message_user|><|content_text|>...<|end_message|>`.
//! The tools are declared first, as JSON in a system message. A system message `Thinking effort level: N` goes in
//! before the first message that is not a system one (N from 0 to 0.99: the request's reasoning effort, 0.9 when it
//! names none, 0 when it turns thinking off). The model's turn is not opened for it: it writes its own
//! `<|message_model|>` messages (thinking, text, a call addressed to a tool by name) and ends them with
//! `<|content_model_end_sampling|>`.

use crate::api::Chat;
use crate::chat::format::{calls_of, text_of};
use crate::serve::{defused, defused_tools};
use serde_json::Value;

pub const IMAGE: &str = "<|unused_200054|>";
const END: &str = "<|end_message|>";
const THINK: &str = "<|content_thinking|>";
const TEXT: &str = "<|content_text|>";
const CALL: &str = "<|content_invoke_tool_json|>";

/// JSON as the template's tojson(sort_keys=true, separators=(",", ":")) writes it.
fn json_sorted(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut kv: Vec<(&String, &Value)> = m.iter().collect();
            kv.sort_by(|a, b| a.0.cmp(b.0));
            let parts: Vec<String> =
                kv.iter().map(|(k, x)| format!("{}:{}", Value::String((*k).clone()), json_sorted(x))).collect();
            format!("{{{}}}", parts.join(","))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(json_sorted).collect::<Vec<_>>().join(",")),
        _ => v.to_string(),
    }
}

/// The request's thinking effort as the template writes the number.
fn effort_of(c: &Chat) -> &'static str {
    match c.effort.as_deref().map(str::trim) {
        Some("none") => "0",
        Some("minimal") => "0.1",
        Some("low") => "0.2",
        Some("medium") => "0.7",
        Some("high") => "0.9",
        Some("xhigh" | "max") => "0.99",
        _ if c.think == Some(false) => "0",
        _ => "0.9",
    }
}

/// The request's prompt.
pub fn prompt(c: &Chat, tok: &crate::tok::Tokenizer) -> String {
    // what the user, the tools and the tool servers wrote, made safe to put in the prompt
    let d: &dyn Fn(&str) -> std::borrow::Cow<str> = &|t| tok.defuse(t, &[]);
    let (msgs, tools) = (defused(&c.msgs, d), defused_tools(&c.tools, d));
    let mut s = String::new();
    if !tools.is_empty() {
        let specs: Vec<Value> = tools
            .iter()
            .map(|t| {
                let f = if t["function"].is_object() { &t["function"] } else { t };
                serde_json::json!({
                    "description": f["description"].as_str().unwrap_or(""),
                    "name": f["name"],
                    "parameters": if f["parameters"].is_object() { f["parameters"].clone() } else { serde_json::json!({}) },
                    "type": t["type"].as_str().unwrap_or("function"),
                })
            })
            .collect();
        s += &format!("<|message_system|>tool_declare<|content_xml|>{}{END}", json_sorted(&Value::Array(specs)));
    }
    let effort = format!("<|message_system|>{TEXT}Thinking effort level: {}{END}", effort_of(c));
    let mut said = false;
    for m in &msgs {
        let role = m["role"].as_str().unwrap_or("user");
        if !said && role != "system" && role != "developer" {
            s += &effort;
            said = true;
        }
        let content = text_of(m);
        match role {
            "system" | "developer" => s += &format!("<|message_system|>{TEXT}{content}{END}"),
            "assistant" => {
                let calls = calls_of(m);
                let thought = m["reasoning_content"].as_str().unwrap_or("");
                if !thought.is_empty() {
                    s += &format!("<|message_model|>{THINK}{thought}{END}");
                }
                if !content.is_empty() || (calls.is_empty() && thought.is_empty()) {
                    s += &format!("<|message_model|>{TEXT}{content}{END}");
                }
                for (name, args) in &calls {
                    s += &format!(
                        "<|message_model|>{name}{CALL}{{\"name\":{},\"args\":{}}}{END}",
                        Value::String(name.clone()),
                        json_sorted(&Value::Object(args.clone()))
                    );
                }
                s += "<|content_model_end_sampling|>";
            }
            "tool" => {
                // a tool's answer carries the tool's name: its own, or that of the call it answers
                let name = m["name"].as_str().filter(|n| !n.is_empty()).map(str::to_string).or_else(|| {
                    let id = m["tool_call_id"].as_str()?;
                    msgs.iter().flat_map(|p| p["tool_calls"].as_array().into_iter().flatten()).find_map(|tc| {
                        (tc["id"].as_str() == Some(id)).then(|| tc["function"]["name"].as_str().map(str::to_string))?
                    })
                });
                parts(&mut s, m, &format!("<|message_tool|>{}", name.unwrap_or_default()), &content);
            }
            _ => parts(&mut s, m, "<|message_user|>", &content),
        }
    }
    if !said {
        s += &effort;
    }
    s
}

/// The native template puts image and text parts in their own blocks.
fn parts(out: &mut String, message: &Value, header: &str, text: &str) {
    if crate::legacy_vision::enabled()
        && let Some(parts) = message["content"].as_array()
        && parts.iter().any(crate::legacy_vision::is_image_part)
    {
        for part in parts {
            if crate::legacy_vision::is_image_part(part) {
                out.push_str(&format!("{header}<|content_image|>{IMAGE}{END}"));
            } else if let Some(text) = part["text"].as_str() {
                out.push_str(&format!("{header}{TEXT}{text}{END}"));
            }
        }
    } else {
        out.push_str(&format!("{header}{TEXT}{text}{END}"));
    }
}

/// What a reply's block is.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// before a content token: the header's text (a call's function name) is being read
    Header,
    Think,
    Text,
    Call,
}

/// The reader of a reply, a token at a time: it sends the thinking and the text as they come, and collects the calls.
pub struct Blocks {
    kind: Kind,
    /// the header's text (a call's name), and a call's body
    head: String,
    body: String,
    pub calls: Vec<(String, String)>,
}

/// Finds the opening brace of the arguments object without mistaking a string value for a key.
fn args_start(body: &str) -> Option<usize> {
    let mut rest = body.trim_start().strip_prefix('{')?;
    loop {
        let mut key = serde_json::Deserializer::from_str(rest).into_iter::<String>();
        let name = key.next()?.ok()?;
        rest = rest[key.byte_offset()..].trim_start().strip_prefix(':')?.trim_start();
        if name == "args" {
            return rest.starts_with('{').then(|| body.len() - rest.len());
        }
        let mut value = serde_json::Deserializer::from_str(rest).into_iter::<Value>();
        value.next()?.ok()?;
        rest = rest[value.byte_offset()..].trim_start().strip_prefix(',')?;
    }
}

/// Streams the original argument bytes, scanning each byte once after the object starts.
#[derive(Default)]
pub struct CallStream {
    start: Option<usize>,
    end: usize,
    depth: usize,
    quoted: bool,
    escaped: bool,
}

impl CallStream {
    pub fn feed(&mut self, blocks: &Blocks, emit: &mut dyn FnMut(crate::serve::CallPiece) -> bool) -> bool {
        use crate::serve::CallPiece;
        if blocks.kind != Kind::Call {
            return true;
        }
        let index = blocks.calls.len();
        let body = &blocks.body;
        if self.start.is_none() {
            let Some(start) = args_start(body) else { return true };
            let name = blocks.head.trim();
            if name.is_empty() {
                return true;
            }
            self.start = Some(start);
            self.end = start + 1;
            self.depth = 1;
            if !emit(CallPiece::Start { index, name }) || !emit(CallPiece::Args { index, text: "{" }) {
                return false;
            }
        }
        let from = self.end;
        while self.depth > 0 && self.end < body.len() {
            let byte = body.as_bytes()[self.end];
            self.end += 1;
            if self.escaped {
                self.escaped = false;
            } else if self.quoted {
                self.escaped = byte == b'\\';
                self.quoted = byte != b'"';
            } else {
                match byte {
                    b'"' => self.quoted = true,
                    b'{' | b'[' => self.depth += 1,
                    b'}' | b']' => self.depth -= 1,
                    _ => {}
                }
            }
        }
        from == self.end || emit(CallPiece::Args { index, text: &body[from..self.end] })
    }

    /// Validate the wrapper before accepting a call whose argument deltas have already been sent.
    pub fn valid(&self, blocks: &Blocks) -> bool {
        self.start.is_none_or(|start| {
            let raw = serde_json::from_str::<Value>(&blocks.body[start..self.end]).ok();
            let parsed = serde_json::from_str::<Value>(&blocks.body).ok();
            raw.as_ref().is_some_and(Value::is_object) && raw.as_ref() == parsed.as_ref().and_then(|v| v.get("args"))
        })
    }
}

/// The tokens that steer the reader, by id.
#[derive(Clone, Copy)]
pub struct Marks {
    pub model: u32,
    pub think: u32,
    pub text: u32,
    pub call: u32,
    pub end: u32,
}

impl Marks {
    pub fn of(tok: &crate::tok::Tokenizer) -> Option<Marks> {
        Some(Marks {
            model: tok.find("<|message_model|>")?,
            think: tok.find("<|content_thinking|>")?,
            text: tok.find("<|content_text|>")?,
            call: tok.find("<|content_invoke_tool_json|>")?,
            end: tok.find("<|end_message|>")?,
        })
    }
}

impl Default for Blocks {
    fn default() -> Self {
        Self::new()
    }
}

impl Blocks {
    pub fn new() -> Blocks {
        Blocks { kind: Kind::Text, head: String::new(), body: String::new(), calls: Vec::new() }
    }

    /// Whether the reader is inside a thinking block.
    pub fn thinking(&self) -> bool {
        self.kind == Kind::Think
    }

    pub fn calling(&self) -> bool {
        self.kind == Kind::Call
    }

    /// A marker token: true if it was one (the caller then sends nothing for it).
    pub fn mark(&mut self, t: u32, m: &Marks) -> bool {
        if t == m.model {
            self.finish_call();
            self.kind = Kind::Header;
            self.head.clear();
        } else if t == m.think {
            self.kind = Kind::Think;
        } else if t == m.text {
            self.kind = Kind::Text;
        } else if t == m.call {
            self.kind = Kind::Call;
            self.body.clear();
        } else if t == m.end {
            self.finish_call();
            self.kind = Kind::Header;
            self.head.clear();
        } else {
            return false;
        }
        true
    }

    /// The text of an ordinary token: sent as reasoning or text, or kept as a header or a call's body.
    pub fn push(&mut self, piece: &str, emit: &mut dyn FnMut(bool, &str) -> bool) -> bool {
        match self.kind {
            Kind::Header => {
                self.head += piece;
                true
            }
            Kind::Call => {
                self.body += piece;
                true
            }
            Kind::Think => piece.is_empty() || emit(true, piece),
            Kind::Text => piece.is_empty() || emit(false, piece),
        }
    }

    fn finish_call(&mut self) {
        if self.kind == Kind::Call {
            // the body is {"name": ..., "args": {...}}: the arguments are the call's
            let args = match serde_json::from_str::<Value>(&self.body) {
                Ok(v) => v["args"].to_string(),
                Err(_) => "{}".to_string(),
            };
            self.calls.push((self.head.trim().to_string(), args));
            self.body.clear();
        }
    }

    /// The end of the reply: a call cut off by the limit is kept if its body parses.
    pub fn finish(&mut self) {
        self.finish_call();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_arguments_stream_before_the_call_finishes() {
        use crate::serve::CallPiece;
        let marks = Marks { model: 1, think: 2, text: 3, call: 4, end: 5 };
        let mut blocks = Blocks::new();
        let mut stream = CallStream::default();
        blocks.mark(marks.model, &marks);
        blocks.push("write", &mut |_, _| true);
        blocks.mark(marks.call, &marks);
        let mut calls = Vec::new();
        let mut emit = |piece: CallPiece<'_>| {
            calls.push(match piece {
                CallPiece::Start { index: 0, name } => name.to_string(),
                CallPiece::Args { index: 0, text } => text.to_string(),
                _ => panic!("unexpected call index"),
            });
            true
        };
        let parts = [r#"{"name":"write","args":{"text":"here } \"#, r#"" and é","nested":[{"n":1}]}"#, "}"];
        for part in &parts[..2] {
            blocks.push(part, &mut |_, _| true);
            assert!(stream.feed(&blocks, &mut emit));
        }
        assert!(!stream.valid(&blocks));
        blocks.push(parts[2], &mut |_, _| true);
        assert!(stream.feed(&blocks, &mut emit));
        assert!(stream.valid(&blocks));
        assert_eq!(calls[0], "write");
        let args: Value = serde_json::from_str(&calls[1..].concat()).unwrap();
        blocks.mark(marks.end, &marks);
        assert_eq!(args, serde_json::from_str::<Value>(&blocks.calls[0].1).unwrap());
    }
    #[test]
    fn sorted_json_is_compact() {
        let v: Value = serde_json::from_str(r#"{"b": 1, "a": {"d": [1, 2], "c": "x"}}"#).unwrap();
        assert_eq!(json_sorted(&v), r#"{"a":{"c":"x","d":[1,2]},"b":1}"#);
    }

    #[test]
    fn separates_reasoning_and_visible_text() {
        let marks = Marks { model: 1, think: 2, text: 3, call: 4, end: 5 };
        let mut blocks = Blocks::new();
        let mut text = String::new();
        let mut thinking = String::new();
        let mut emit = |reasoning, part: &str| {
            if reasoning {
                thinking.push_str(part);
            } else {
                text.push_str(part);
            }
            true
        };
        for (marker, part) in [(marks.think, "Let me see."), (marks.text, "Paris.")] {
            blocks.mark(marks.model, &marks);
            blocks.mark(marker, &marks);
            assert!(blocks.push(part, &mut emit));
            blocks.mark(marks.end, &marks);
        }
        assert_eq!(thinking, "Let me see.");
        assert_eq!(text, "Paris.");
    }
}
