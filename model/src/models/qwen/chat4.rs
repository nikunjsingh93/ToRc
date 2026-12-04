//! chat4.rs - Qwen4's chat format (tokenizer pre "qwen4"): ChatML as its own template writes it. A first system turn
//! names the reasoning effort and holds the tools, the caller's system messages follow as turns of their own, every
//! assistant turn keeps its reasoning inside <think></think>, and each tool answer is a "tool" turn. Calls are written
//! in the same XML as Qwen3.5's, so chat.rs reads them back.

use crate::chat::format::{text_of, tojson};
use serde_json::Value;

const TOOLS_HEAD: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";

const TOOLS_TAIL: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n\
</function>\n</tool_call>";

/// The template's effort word for a request: "off" without thinking, "low" and "xhigh" ("max") as named, else "high".
pub fn effort(think: bool, named: Option<&str>) -> &'static str {
    match named {
        _ if !think => "off",
        Some("low") => "low",
        Some("xhigh" | "max") => "xhigh",
        _ => "high",
    }
}

/// What the reply is opened with after the prompt: reasoning opened, or passed empty.
pub fn opener(think: bool) -> &'static str {
    if think { "<think>" } else { "<think></think>" }
}

/// A tool answer's place among the calls of the assistant turn before it; None when it names none of them.
fn place(m: &Value, ids: &[&str]) -> Option<usize> {
    let id = m["tool_call_id"].as_str()?;
    ids.iter().position(|&x| x == id)
}

/// The messages with each run of tool answers in the order of the calls they answer, when every answer in the run names
/// one.
fn ordered(msgs: &[Value]) -> Vec<&Value> {
    let mut out: Vec<&Value> = Vec::with_capacity(msgs.len());
    let mut ids: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < msgs.len() {
        let m = &msgs[i];
        if m["role"].as_str() != Some("tool") {
            if m["role"].as_str() == Some("assistant") {
                ids = m["tool_calls"]
                    .as_array()
                    .map_or(Vec::new(), |c| c.iter().filter_map(|c| c["id"].as_str()).collect());
            }
            out.push(m);
            i += 1;
            continue;
        }
        let end = i + msgs[i..].iter().take_while(|m| m["role"].as_str() == Some("tool")).count();
        let mut run: Vec<&Value> = msgs[i..end].iter().collect();
        if run.iter().all(|m| place(m, &ids).is_some()) {
            run.sort_by_key(|m| place(m, &ids));
        }
        out.extend(run);
        i = end;
    }
    out
}

/// The text of the messages, ending with the assistant's header; the reply's opener (opener) follows it.
pub fn prompt(msgs: &[Value], tools: &[Value], effort: &str) -> String {
    let mut s = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
    if !tools.is_empty() {
        s += "\n\n";
        s += TOOLS_HEAD;
        for t in tools {
            if t["function"].is_object() {
                s += &tojson(t);
            } else {
                s += &format!("{{\"type\": \"function\", \"function\": {}}}", tojson(t));
            }
            s += "\n";
        }
        s += TOOLS_TAIL;
    }
    s += "<|im_end|>\n";
    for m in ordered(msgs) {
        let role = match m["role"].as_str().unwrap_or("user") {
            "developer" => "system",
            r => r,
        };
        let body = text_of(m);
        match role {
            "assistant" => {
                let reasoning = m["reasoning_content"].as_str().or(m["reasoning"].as_str()).unwrap_or("");
                s += &format!("<|im_start|>assistant\n<think>{}</think>{}", reasoning.trim(), body.trim());
                for c in m["tool_calls"].as_array().map(|v| v.as_slice()).unwrap_or(&[]) {
                    s += "<tool_call>\n<function=";
                    s += c["function"]["name"].as_str().unwrap_or("");
                    s += ">\n";
                    // the arguments: a JSON string, as OpenAI sends them, or an object
                    let args = match &c["function"]["arguments"] {
                        Value::String(a) => serde_json::from_str::<Value>(a).unwrap_or(Value::Null),
                        v => v.clone(),
                    };
                    if let Value::Object(o) = args {
                        for (k, v) in o {
                            let v = match v {
                                Value::String(x) => x,
                                v => tojson(&v),
                            };
                            s += &format!("<parameter={k}>\n{v}\n</parameter>\n");
                        }
                    }
                    s += "</function>\n</tool_call>";
                }
                s += "<|im_end|>\n";
            }
            "tool" => s += &format!("<|im_start|>tool\n{body}\n<|im_end|>\n"),
            _ => s += &format!("<|im_start|>{role}\n{body}<|im_end|>\n"),
        }
    }
    s + "<|im_start|>assistant\n"
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::format::fixtures::{chat, plain, tools};

    // the expected texts are what the model's own template renders for these messages
    #[test]
    fn the_prompt_text() {
        assert_eq!(
            prompt(&plain(), &[], "high"),
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nBe brief.<|im_end|>\n\
             <|im_start|>user\nWhat is the weather in Paris?<|im_end|>\n\
             <|im_start|>assistant\n<think></think>It is 17C with light rain.<|im_end|>\n\
             <|im_start|>user\nThanks<|im_end|>\n<|im_start|>assistant\n"
        );
        let want = format!(
            "<|im_start|>system\nReasoning effort is set to off.\n\n{TOOLS_HEAD}{}\n{TOOLS_TAIL}<|im_end|>\n",
            tojson(&tools()[0])
        );
        let got = prompt(&chat(), &tools(), "off");
        assert!(got.starts_with(&want), "{got}");
        assert!(got.contains(
            "<|im_start|>assistant\n<think></think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n\
             </parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n17C, light rain\n<|im_end|>\n"
        ));
    }

    #[test]
    fn effort_words() {
        assert_eq!(effort(false, Some("low")), "off");
        assert_eq!(effort(true, Some("medium")), "high");
        assert_eq!(effort(true, Some("max")), "xhigh");
        assert_eq!(effort(true, None), "high");
    }
}
