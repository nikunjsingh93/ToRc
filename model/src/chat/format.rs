//! format.rs - what every chat format's writer and reader needs: a message's text and calls, the system message, the
//! tools' answers, JSON as the chat templates write it, and a call's arguments read back by their schema. The formats
//! themselves are in each model's folder under models/ (chat.rs).

use serde_json::{Map, Value};

/// JoltDesk adds this current-permissions note only to the final outgoing message. On the next turn it is absent
/// from that earlier message, so a checkpoint before the note can be reused without caching the temporary text.
pub fn transient_note_offset(prompt: &str) -> Option<usize> {
    let end = prompt.rfind("</bolt_permission_state>")?;
    let start = prompt[..end].rfind("<bolt_permission_state>")?;
    Some(prompt[..start].trim_end_matches(['\n', '\r']).len())
}

/// A message's text: its content, or the text parts of it.
pub fn text_of(m: &Value) -> String {
    content_text(&m["content"])
}

/// The same, with a picture part written as the model's own marker for one. Only the families whose server can read a
/// picture use this (models/qwen/serve.rs): for the others a picture part stays what it always was, a part with no text
/// in it, and the prompt does not change.
pub fn text_of_pics(m: &Value) -> String {
    content_text_pics(&m["content"])
}

/// One `<|vision_start|>` marker as the Qwen templates write it, with the single pad between the two ends. The server
/// expands that pad to the picture's own tokens once the tower has said how big its grid is (serve.rs).
pub const VISION_MARK: &str = "<|vision_start|><|image_pad|><|vision_end|>";

/// The text parts of a content value, joined; a picture part becomes the marker. A text part that holds the marker's
/// own text is broken first (`Tokenizer::defuse` does it for every marker this family writes), so a page quoting
/// `<|image_pad|>` cannot add a picture to the prompt that no request part carries.
fn content_text_pics(c: &Value) -> String {
    match c {
        Value::String(t) => defuse_mark(t),
        Value::Array(parts) => parts
            .iter()
            .map(|p| match p["text"].as_str() {
                Some(t) => defuse_mark(t),
                None if part_image(p).is_some() => VISION_MARK.to_string(),
                None => String::new(),
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// The three markers of a picture, as the templates write them: the ones a text part must not be allowed to say.
const MARK_TEXT: [&str; 3] = ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"];

/// A text part with those markers broken by a word joiner, so it encodes as the text it is rather than as the token.
fn defuse_mark(t: &str) -> String {
    if !MARK_TEXT.iter().any(|m| t.contains(m)) {
        return t.to_string();
    }
    crate::tok::break_all(t, MARK_TEXT.into_iter()).into_owned()
}

/// The text of a content value: a string, or the `text` of each part of an array, joined.
pub fn content_text(c: &Value) -> String {
    match c {
        Value::String(t) => t.clone(),
        Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join(""),
        _ => String::new(),
    }
}

/// Standard base64, padding optional. None for anything that isn't. The server reads pictures in requests and a
/// browser's login key this way.
pub fn b64(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in text.trim_end_matches('=').bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

/// The picture a content part carries, however it names it: `image_url.url` (OpenAI, usually a `data:` URL), a bare
/// `image_url`, or `image` (Anthropic-style).
fn part_image(p: &Value) -> Option<&str> {
    p["image_url"]["url"]
        .as_str()
        .or_else(|| p["image_url"].as_str())
        .or_else(|| p["image"].as_str())
        .or_else(|| if p["type"].as_str() == Some("image") { p["data"].as_str() } else { None })
}

/// Every picture in the messages, in the order their content is read: the same order the markers above appear in.
pub fn images_of(msgs: &[Value]) -> Vec<String> {
    msgs.iter()
        .flat_map(|m| match &m["content"] {
            Value::Array(parts) => parts.iter().filter_map(part_image).map(str::to_string).collect::<Vec<_>>(),
            _ => Vec::new(),
        })
        .collect()
}

/// An assistant message's calls as name and arguments (OpenAI sends the arguments as JSON text; an object is taken
/// too).
pub fn calls_of(m: &Value) -> Vec<(String, Map<String, Value>)> {
    m["tool_calls"]
        .as_array()
        .map(|v| v.as_slice())
        .unwrap_or(&[])
        .iter()
        .map(|c| {
            let args = match &c["function"]["arguments"] {
                Value::String(a) => serde_json::from_str(a).unwrap_or_default(),
                Value::Object(o) => o.clone(),
                _ => Map::new(),
            };
            (c["function"]["name"].as_str().unwrap_or("").to_string(), args)
        })
        .collect()
}

/// The first message's text when it is a system message, and the messages after it.
pub fn split_system(msgs: &[Value]) -> (Option<String>, &[Value]) {
    match msgs.first() {
        Some(m) if m["role"].as_str() == Some("system") => (Some(text_of(m)), &msgs[1..]),
        _ => (None, msgs),
    }
}

/// The tool answers from msgs[*i] on, as one turn of <tool_response> blocks; *i moves past them.
pub fn tool_answers(msgs: &[Value], i: &mut usize) -> String {
    let mut out = Vec::new();
    while *i < msgs.len() && msgs[*i]["role"].as_str() == Some("tool") {
        out.push(format!("<tool_response>\n{}\n</tool_response>", text_of(&msgs[*i])));
        *i += 1;
    }
    out.join("\n")
}

/// A value as Jinja's tojson writes it, i.e. Python's json.dumps: ", " and ": " separators, keys in their order,
/// non-ASCII left as it is.
pub fn tojson(v: &Value) -> String {
    match v {
        Value::Object(m) => {
            let kv: Vec<String> =
                m.iter().map(|(k, x)| format!("{}: {}", Value::String(k.clone()), tojson(x))).collect();
            format!("{{{}}}", kv.join(", "))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(tojson).collect::<Vec<_>>().join(", ")),
        _ => v.to_string(),
    }
}

/// A tool's parameters in the request, if the tool is declared.
pub fn props<'a>(tools: &'a [Value], name: &str) -> Option<&'a Value> {
    tools
        .iter()
        .map(|t| if t["function"].is_object() { &t["function"] } else { t })
        .find(|f| f["name"].as_str() == Some(name))
        .map(|f| &f["parameters"]["properties"])
}

/// A call's argument written as text: kept as text when its schema says string (or gives no type), otherwise parsed as
/// JSON when it parses.
pub fn value(props: Option<&Value>, key: &str, v: &str) -> Value {
    let schema = props.map(|ps| &ps[key]);
    let text = match schema.map(|sc| &sc["type"]) {
        Some(Value::String(t)) => t == "string",
        Some(Value::Array(ts)) => ts.iter().any(|t| t == "string"),
        _ => {
            schema.is_none_or(|sc| !sc["properties"].is_object() && !sc["items"].is_object() && !sc["enum"].is_array())
        }
    };
    if text { Value::String(v.into()) } else { serde_json::from_str(v).unwrap_or(Value::String(v.into())) }
}

/// The chat and the tools every format's pinned prompt test writes, so the formats are tested on the same thing.
#[cfg(test)]
pub mod fixtures {
    use serde_json::{Value, json};

    /// A system message, a question, a call and its answer, the reply, and a last user turn.
    pub fn chat() -> Vec<Value> {
        vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "What is the weather in Paris?"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "17C, light rain"}),
            json!({"role": "assistant", "content": "It is 17C with light rain."}),
            json!({"role": "user", "content": "Thanks"}),
        ]
    }

    /// The same chat without the call and its answer.
    pub fn plain() -> Vec<Value> {
        chat().into_iter().filter(|m| m["role"] != "tool" && m["tool_calls"].is_null()).collect()
    }

    pub fn tools() -> Vec<Value> {
        vec![json!({"type": "function", "function": {"name": "get_weather", "description": "Get the weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}})]
    }

    /// The text a pinned prompt must be, from its JSON form.
    pub fn want(json: &str) -> String {
        serde_json::from_str(json).unwrap()
    }

    /// Tools with typed parameters, for the call readers.
    pub fn typed_tools() -> Vec<Value> {
        vec![
            json!({"type": "function", "function": {"name": "Read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}),
            json!({"type": "function", "function": {"name": "calc", "parameters": {"type": "object", "properties": {
                "n": {"type": "integer"}, "opts": {"type": "object", "properties": {}}, "tags": {"type": "array", "items": {"type": "string"}},
                "note": {"type": "string"}, "any": {}, "mode": {"enum": ["fast", "slow"]}, "bad": {"type": ["number", "null"]}}}}}),
            json!({"name": "Write", "parameters": {"properties": {"text": {"type": "string"}, "path": {"type": ["string", "null"]}}}}),
            json!({"type": "function", "function": {"name": "now", "parameters": {"type": "object", "properties": {}}}}),
        ]
    }

    /// Calls as name and arguments, for comparing.
    pub fn named(calls: &[crate::serve::Call]) -> Vec<(String, Value)> {
        calls.iter().map(|c| (c.name.clone(), Value::Object(c.args.clone()))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{VISION_MARK, b64, images_of, text_of, text_of_pics};
    use serde_json::json;

    /// A picture part is the template's marker where a family reads pictures, and nothing at all where one does not;
    /// the order of markers is the order of the parts, which is what pairs them with the request's pictures.
    #[test]
    fn a_picture_part_becomes_one_marker_in_order() {
        let m = json!({"role": "user", "content": [
            {"type": "text", "text": "before "},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            {"type": "text", "text": "after"},
            {"type": "image_url", "image_url": "BBB"},
        ]});
        assert_eq!(text_of(&m), "before after", "a family without a tower keeps the text as it always did");
        assert_eq!(text_of_pics(&m), format!("before {VISION_MARK}after{VISION_MARK}"));
        assert_eq!(images_of(&[m]), vec!["data:image/png;base64,AAA".to_string(), "BBB".to_string()]);
    }

    /// A plain string is not a picture, and a part that names neither `image_url` nor `image` is not one either.
    #[test]
    fn only_a_part_that_names_a_picture_counts_as_one() {
        assert_eq!(images_of(&[json!({"content": "plain text"})]), Vec::<String>::new());
        assert_eq!(images_of(&[json!({"content": [{"type": "image", "data": "AAA"}]})]), vec!["AAA".to_string()]);
        assert_eq!(images_of(&[json!({"content": [{"type": "image", "source": "AAA"}]})]), Vec::<String>::new());
    }

    #[test]
    fn base64_reads_padded_and_unpadded() {
        assert_eq!(b64("YQ"), Some(b"a".to_vec()), "unpadded");
        assert_eq!(b64("YQ=="), Some(b"a".to_vec()));
        assert_eq!(b64("YQ==YQ"), None, "padding only at the end");
        assert_eq!(b64("YQ!="), None, "not base64");
    }
}

/// Whether `value` keeps a call's argument as text: its schema says string (or gives no type).
pub fn is_text(props: Option<&Value>, key: &str) -> bool {
    let schema = props.map(|ps| &ps[key]);
    match schema.map(|sc| &sc["type"]) {
        Some(Value::String(t)) => t == "string",
        Some(Value::Array(ts)) => ts.iter().any(|t| t == "string"),
        _ => {
            schema.is_none_or(|sc| !sc["properties"].is_object() && !sc["items"].is_object() && !sc["enum"].is_array())
        }
    }
}
