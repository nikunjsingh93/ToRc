//! chat.rs - Inkling 2's chat format, as its chat template writes it, and the reader that splits a reply into its
//! blocks.
//!
//! Every message is one block per kind of content: a role token (`<|message_user|>`, `<|message_model|>`,
//! `<|message_system|>`, `<|message_tool|>` followed by the tool's name), a content token (`<|content_text|>`,
//! `<|content_thinking|>`, or a function name and `<|content_invoke_tool_json|>` for a call) and `<|end_message|>`. The
//! tools are one system block of JSON, and a system block names the thinking effort (0 to 0.99) before the first
//! message that is not a system one. An assistant turn ends with `<|content_model_end_sampling|>`. There is no
//! generation prompt: the model writes its own `<|message_model|>` headers.

use crate::api::Chat;
use crate::chat::format::text_of;
use crate::serve::{defused, defused_tools};
use serde_json::Value;

/// The thinking effort the template writes for a request: its named level (llama.cpp's effort_map), else 0.9, or 0
/// when the request turns thinking off.
pub fn effort_of(c: &Chat) -> &'static str {
    match c.effort.as_deref() {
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

/// v as compact JSON with every object's keys sorted (the template's tojson(sort_keys=true, separators=(",", ":"))).
fn sorted_json(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let mut keys: Vec<&String> = m.keys().collect();
            keys.sort();
            let kv: Vec<String> = keys
                .iter()
                .map(|k| format!("{}:{}", Value::String((*k).clone()), sorted_json(&m[k.as_str()])))
                .collect();
            format!("{{{}}}", kv.join(","))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(sorted_json).collect::<Vec<_>>().join(",")),
        _ => v.to_string(),
    }
}

/// The request's prompt.
pub fn prompt(c: &Chat, tok: &crate::tok::Tokenizer) -> String {
    // what the user, the tools and the tool servers wrote, made safe to put in the prompt (the markers are all control
    // tokens)
    let d: &dyn Fn(&str) -> std::borrow::Cow<str> = &|t| tok.defuse(t, &[]);
    let (msgs, tools) = (defused(&c.msgs, d), defused_tools(&c.tools, d));
    prompt_of(&msgs, &tools, effort_of(c), images_on())
}

/// What stands for an image in the prompt: the template's own block, its placeholder token replaced by the image's
/// rows before the model reads it (serve.rs).
pub const IMAGE: &str = "<|unused_200054|>";

static IMAGES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the vision tower is loaded (TORC_MMPROJ): only then does an image part get a block in the prompt.
pub fn images_on() -> bool {
    IMAGES.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn set_images(on: bool) {
    IMAGES.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// The messages and tools in Inkling 2's format.
pub fn prompt_of(msgs: &[Value], tools: &[Value], effort: &str, images: bool) -> String {
    let mut s = String::new();
    if !tools.is_empty() {
        let specs: Vec<Value> = tools
            .iter()
            .map(|t| {
                let f = if t["function"].is_object() { &t["function"] } else { t };
                let desc = f["description"].as_str().filter(|d| !d.is_empty()).unwrap_or("");
                let params = if f["parameters"].as_object().is_some_and(|p| !p.is_empty()) {
                    f["parameters"].clone()
                } else {
                    serde_json::json!({})
                };
                let ty = t["type"].as_str().filter(|x| !x.is_empty()).unwrap_or("function");
                serde_json::json!({"description": desc, "name": f["name"], "parameters": params, "type": ty})
            })
            .collect();
        s += &format!(
            "<|message_system|>tool_declare<|content_xml|>{}<|end_message|>",
            sorted_json(&Value::Array(specs))
        );
    }
    let effort_block = format!("<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>");
    let mut effort_done = false;
    for (i, m) in msgs.iter().enumerate() {
        let role = m["role"].as_str().unwrap_or("user");
        let role = match role {
            "system" | "developer" => "system",
            "assistant" | "tool" => role,
            _ => "user",
        };
        if !effort_done && role != "system" {
            s += &effort_block;
            effort_done = true;
        }
        let mut header = match role {
            "assistant" => "<|message_model|>",
            "system" => "<|message_system|>",
            "tool" => "<|message_tool|>",
            _ => "<|message_user|>",
        }
        .to_string();
        if role == "tool" {
            // the tool's name: the message's own, else the call its tool_call_id answers
            let name = m["name"].as_str().filter(|n| !n.is_empty()).map(str::to_string).or_else(|| {
                let id = m["tool_call_id"].as_str()?;
                msgs[..i].iter().rev().find_map(|p| {
                    p["tool_calls"].as_array()?.iter().find(|tc| tc["id"].as_str() == Some(id))?["function"]["name"]
                        .as_str()
                        .map(str::to_string)
                })
            });
            header += name.as_deref().unwrap_or("");
        }
        let calls = m["tool_calls"].as_array().filter(|a| !a.is_empty());
        let reasoning = m["reasoning_content"].as_str().or_else(|| m["reasoning"].as_str()).filter(|r| !r.is_empty());
        if role == "assistant"
            && let Some(r) = reasoning
        {
            s += &format!("{header}<|content_thinking|>{r}<|end_message|>");
        }
        match (&m["content"], role) {
            // a user's or a tool's parts: a block each, text or image, as the template writes them
            (Value::Array(parts), "user" | "tool") => {
                for p in parts {
                    if crate::vision::is_image_part(p) {
                        if images {
                            s += &format!("{header}<|content_image|>{IMAGE}<|end_message|>");
                        }
                    } else if let Some(t) = p["text"].as_str().or(p.as_str()) {
                        s += &format!("{header}<|content_text|>{t}<|end_message|>");
                    }
                }
            }
            _ => {
                let content = text_of(m);
                if !content.is_empty() || !(role == "assistant" && (calls.is_some() || reasoning.is_some())) {
                    s += &format!("{header}<|content_text|>{content}<|end_message|>");
                }
            }
        }
        if role == "assistant" {
            for tc in calls.into_iter().flatten() {
                let f = &tc["function"];
                let name = f["name"].as_str().unwrap_or("");
                // the arguments as an object (a JSON string from the client is parsed), keys sorted at the top level
                let args: serde_json::Map<String, Value> = match &f["arguments"] {
                    Value::Object(o) => o.clone(),
                    Value::String(t) => match serde_json::from_str(t) {
                        Ok(Value::Object(o)) => o,
                        _ => Default::default(),
                    },
                    _ => Default::default(),
                };
                let mut keys: Vec<&String> = args.keys().collect();
                keys.sort();
                let body: Vec<String> =
                    keys.iter().map(|k| format!("{}:{}", Value::String((*k).clone()), args[k.as_str()])).collect();
                s += &format!(
                    "<|message_model|>{name}<|content_invoke_tool_json|>{{\"name\":{},\"args\":{{{}}}}}<|end_message|>",
                    Value::String(name.to_string()),
                    body.join(",")
                );
            }
            s += "<|content_model_end_sampling|>";
        }
    }
    if !effort_done {
        s += &effort_block;
    }
    s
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
    use serde_json::json;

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

    /// The template's output for a conversation with tools, a call and its result, byte for byte (rendered by hand
    /// from the template in the GGUF).
    #[test]
    fn prompt_matches_template() {
        let tools = vec![json!({"type": "function", "function": {"name": "get_weather", "description": "Weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}})];
        let msgs = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "Weather in Paris?"}),
            json!({"role": "assistant", "content": "", "reasoning_content": "Use the tool.", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "Sunny"}),
        ];
        let want = concat!(
            "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Weather\",\"name\":\"get_weather\",",
            "\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"],\"type\":\"object\"},",
            "\"type\":\"function\"}]<|end_message|>",
            "<|message_system|><|content_text|>Be brief.<|end_message|>",
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
            "<|message_user|><|content_text|>Weather in Paris?<|end_message|>",
            "<|message_model|><|content_thinking|>Use the tool.<|end_message|>",
            "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}",
            "<|end_message|><|content_model_end_sampling|>",
            "<|message_tool|>get_weather<|content_text|>Sunny<|end_message|>",
        );
        assert_eq!(prompt_of(&msgs, &tools, "0.9", false), want);
    }

    #[test]
    fn plain_prompt() {
        let msgs = vec![json!({"role": "user", "content": "Hi"})];
        assert_eq!(
            prompt_of(&msgs, &[], "0", false),
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
             <|message_user|><|content_text|>Hi<|end_message|>"
        );
    }

    #[test]
    fn reader_splits_blocks() {
        let m = Marks { model: 1, think: 2, text: 3, call: 4, end: 5 };
        let mut b = Blocks::new();
        let (mut think, mut text) = (String::new(), String::new());
        let mut emit = |r: bool, s: &str| {
            if r {
                think += s
            } else {
                text += s
            };
            true
        };
        for (t, piece) in [
            (1, ""),
            (2, ""),
            (0, "hmm"),
            (5, ""),
            (1, ""),
            (3, ""),
            (0, "Hello"),
            (5, ""),
            (1, ""),
            (0, "f"),
            (4, ""),
            (0, "{\"name\":\"f\",\"args\":{\"a\":1}}"),
            (5, ""),
        ] {
            if !b.mark(t, &m) {
                b.push(piece, &mut emit);
            }
        }
        b.finish();
        assert_eq!((think.as_str(), text.as_str()), ("hmm", "Hello"));
        assert_eq!(b.calls, vec![("f".to_string(), "{\"a\":1}".to_string())]);
    }
}
