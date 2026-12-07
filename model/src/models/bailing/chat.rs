//! chat.rs - Ling 3.0's chat format, from the chat template the model ships with (Bailing V3): "<role>SYSTEM</role>",
//! "<role>HUMAN</role>", "<role>ASSISTANT</role>" and "<role>OBSERVATION</role>" turns, each closed by
//! "<|role_end|>", thinking switched on or off by a line in the system turn, and GLM's tool-call syntax with newlines.

use crate::chat::format::{calls_of, text_of, tojson};
use crate::serve::Call;
use serde_json::Value;

/// The tags a call is written between: tokens in Ling's vocabulary.
pub const CALL_TAGS: (&str, &str) = ("<tool_call>", "</tool_call>");

/// What ends Ling's turn.
pub const TURN_END: &str = "<|role_end|>";

/// What ends a turn, and the end of sequence the file names: both stop a reply.
pub const STOP_TAGS: [&str; 2] = [TURN_END, "<|endoftext|>"];

/// The prompt, as the model's template renders it (transformers' apply_chat_template, add_generation_prompt). The
/// system turn always comes first: the system message, the template's tool section when there are tools, then
/// "detailed thinking on" or "off" (left out when the system message says it itself). Every assistant turn keeps its
/// reasoning (the template's preserved_thinking), written as "\n<think>...</think>" or as an empty "\n<think></think>".
/// The prompt ends with "<role>ASSISTANT</role>": the opener ("\n<think>", or "\n<think></think>" with thinking off)
/// comes from the caller.
pub fn prompt(msgs: &[Value], tools: &[Value], think: bool) -> String {
    let thinking = if think { "detailed thinking on" } else { "detailed thinking off" };
    let first_system = msgs.first().filter(|m| m["role"].as_str() == Some("system")).map(text_of);
    let says_it = first_system
        .as_deref()
        .is_some_and(|t| t.contains("detailed thinking on") || t.contains("detailed thinking off"));
    let mut s = String::from("<role>SYSTEM</role>");
    if !tools.is_empty() {
        if let Some(t) = &first_system {
            s += t;
            s += "\n";
        }
        s += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with \
              function signatures within <tools></tools> XML tags:\n<tools>";
        for t in tools {
            s += "\n";
            s += &tojson(t);
        }
        s += "\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the \
              parameters required by the function, also point it out.\nIf you need to use a function, for each \
              function call, output the function name and arguments within the following XML format:\n\
              <tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n\
              <arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n";
        if !says_it {
            s += thinking;
        }
    } else {
        match &first_system {
            Some(t) if says_it => s += t,
            Some(t) => s += &format!("{t}\n{thinking}"),
            None => s += thinking,
        }
    }
    s += TURN_END;
    for (i, m) in msgs.iter().enumerate() {
        let body = text_of(m);
        match m["role"].as_str().unwrap_or("user") {
            "user" => s += &format!("<role>HUMAN</role>{body}{TURN_END}"),
            "system" if i > 0 => s += &format!("<role>SYSTEM</role>{body}{TURN_END}"),
            "assistant" => {
                // the reasoning: the message's own reasoning_content, else what its content holds before </think>
                let (reasoning, content) = match m["reasoning_content"].as_str().filter(|r| !r.is_empty()) {
                    Some(r) => (r.to_string(), body.clone()),
                    None if body.contains("</think>") => {
                        let before = body.split("</think>").next().unwrap_or("").trim_end_matches('\n');
                        let r = before.rsplit("<think>").next().unwrap_or("").trim_start_matches('\n');
                        let c = body.rsplit("</think>").next().unwrap_or("").trim_start_matches('\n');
                        (r.to_string(), c.to_string())
                    }
                    None => (String::new(), body.clone()),
                };
                s += "<role>ASSISTANT</role>";
                if reasoning.is_empty() {
                    s += &format!("\n<think></think>{content}");
                } else {
                    s += &format!(
                        "\n<think>{}</think>{}",
                        reasoning.trim_matches('\n'),
                        content.trim_start_matches('\n')
                    );
                }
                for (j, (name, args)) in calls_of(m).into_iter().enumerate() {
                    if j > 0 || !content.is_empty() {
                        s += "\n";
                    }
                    s += &format!("<tool_call>{name}\n");
                    for (k, v) in args {
                        let v = match v {
                            Value::String(x) => x,
                            v => tojson(&v),
                        };
                        s += &format!("<arg_key>{k}</arg_key>\n<arg_value>{v}</arg_value>");
                    }
                    s += "\n</tool_call>";
                }
                s += TURN_END;
            }
            "tool" => {
                let prev_tool = i > 0 && msgs[i - 1]["role"].as_str() == Some("tool");
                if !prev_tool {
                    s += "<role>OBSERVATION</role>";
                }
                s += &format!("\n<tool_response>\n{body}\n</tool_response>");
                if msgs.get(i + 1).is_none_or(|n| n["role"].as_str() != Some("tool")) {
                    s += TURN_END;
                }
            }
            _ => {}
        }
    }
    s + "<role>ASSISTANT</role>"
}

/// The calls in a reply: the same syntax as GLM-4.7's (the name, then <arg_key>/<arg_value> pairs), with newlines
/// between them, which GLM's reader passes over.
pub fn read(bodies: &[String], tools: &[Value]) -> Vec<Call> {
    crate::models::glm::chat::read(bodies, tools)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::format::fixtures::{chat, named, plain, tools, typed_tools, want};
    use serde_json::json;

    // The prompt text, pinned byte for byte: what the model's own template gives for these chats (rendered with
    // jinja2 as transformers renders it: trim_blocks, lstrip_blocks, tojson as json.dumps), with the generation
    // prompt and the opener ("\n<think>" or "\n<think></think>") taken off the end.
    #[test]
    fn the_prompt_text() {
        assert_eq!(
            prompt(&plain(), &[], true),
            want(
                r##""<role>SYSTEM</role>Be brief.\ndetailed thinking on<|role_end|><role>HUMAN</role>What is the weather in Paris?<|role_end|><role>ASSISTANT</role>\n<think></think>It is 17C with light rain.<|role_end|><role>HUMAN</role>Thanks<|role_end|><role>ASSISTANT</role>""##
            ),
            "plain, thinking on"
        );
        assert_eq!(
            prompt(&plain(), &[], false),
            want(
                r##""<role>SYSTEM</role>Be brief.\ndetailed thinking off<|role_end|><role>HUMAN</role>What is the weather in Paris?<|role_end|><role>ASSISTANT</role>\n<think></think>It is 17C with light rain.<|role_end|><role>HUMAN</role>Thanks<|role_end|><role>ASSISTANT</role>""##
            ),
            "plain, thinking off"
        );
        assert_eq!(
            prompt(&chat(), &tools(), true),
            want(
                r##""<role>SYSTEM</role>Be brief.\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\nIf you need to use a function, for each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\ndetailed thinking on<|role_end|><role>HUMAN</role>What is the weather in Paris?<|role_end|><role>ASSISTANT</role>\n<think></think><tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call><|role_end|><role>OBSERVATION</role>\n<tool_response>\n17C, light rain\n</tool_response><|role_end|><role>ASSISTANT</role>\n<think></think>It is 17C with light rain.<|role_end|><role>HUMAN</role>Thanks<|role_end|><role>ASSISTANT</role>""##
            ),
            "tools, thinking on"
        );
        let no_system: Vec<Value> = plain().into_iter().filter(|m| m["role"] != "system").collect();
        assert_eq!(
            prompt(&no_system, &[], true),
            want(
                r##""<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>What is the weather in Paris?<|role_end|><role>ASSISTANT</role>\n<think></think>It is 17C with light rain.<|role_end|><role>HUMAN</role>Thanks<|role_end|><role>ASSISTANT</role>""##
            ),
            "no system message"
        );
        let reasoned = vec![
            json!({"role": "user", "content": "Hi"}),
            json!({"role": "assistant", "content": "<think>\nThey greet.\n</think>\n\nHello!"}),
            json!({"role": "user", "content": "Bye"}),
        ];
        assert_eq!(
            prompt(&reasoned, &[], true),
            want(
                r##""<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>Hi<|role_end|><role>ASSISTANT</role>\n<think>They greet.</think>Hello!<|role_end|><role>HUMAN</role>Bye<|role_end|><role>ASSISTANT</role>""##
            ),
            "an earlier turn's reasoning is kept"
        );
    }

    #[test]
    fn calls_are_read() {
        let bodies = vec![
            "get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n".to_string(),
            "calc\n<arg_key>n</arg_key>\n<arg_value>42</arg_value>\n<arg_key>opts</arg_key>\n<arg_value>{\"a\": [1, 2]}</arg_value>\n"
                .to_string(),
            "not a call at all".to_string(),
        ];
        assert_eq!(
            named(&read(&bodies, &typed_tools())),
            vec![
                ("get_weather".to_string(), json!({"city": "Paris"})),
                ("calc".to_string(), json!({"n": 42, "opts": {"a": [1, 2]}})),
            ]
        );
    }
}
