//! serve.rs - Inkling 2 for torc-server (chat/serve.rs), one request at a time. Replies are greedy at temperature 0, or
//! sampled the way the Qwen engine samples. A prompt that extends the last one reads only its new tokens: the model
//! goes back to the longest common prefix, or to the nearest checkpoint of its convolution states before it
//! (Inkling::rewind), and reads on from there.
//!
//! The reply's blocks go to the client as what they are (chat.rs): thinking as reasoning, text as the text, and a call
//! block as a tool call. It ends at <|content_model_end_sampling|>.

use super::chat::{Blocks, Marks, prompt};
use crate::api::Chat;
use crate::serve::{Call, Reply, Serve};
use serde_json::Value;

/// A checkpoint of the convolution states every this many reply tokens, so the next turn can go back into the reply.
const MARK_EVERY: usize = 256;

struct Engine {
    m: crate::models::inkling::inkling::Inkling,
    tok: crate::tok::Tokenizer,
    nv: usize,
    ctx: usize,
    /// the tokens the model has read, in order
    seen: Vec<u32>,
    stops: Vec<u32>,
    marks: Marks,
    name: String,
    /// the prompt is read in blocks of this many tokens (TORC_BLOCK, default 512, at most Inkling's MAX_BLOCK)
    block: usize,
    kept: usize,
    timed: (usize, f64, f64, usize, f64),
    replies: u64,
}

impl Serve for Engine {
    fn effort_levels(&self) -> Vec<&'static str> {
        crate::api::EFFORT_LEVELS.to_vec()
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn count(&self, c: &Chat) -> usize {
        self.tok.encode(&prompt(c, &self.tok), true).map_or(0, |v| v.len())
    }

    fn reply(&mut self, c: &Chat, emit: &mut dyn FnMut(bool, &str) -> bool) -> format::Result<Reply> {
        let ids = self.tok.encode(&prompt(c, &self.tok), true).unwrap_or_default();
        if ids.is_empty() {
            return Err(format::Error("the prompt could not be tokenized".into()));
        }
        if ids.len() >= self.ctx {
            return Err(crate::chat::serve::too_long(ids.len(), self.ctx));
        }
        let max = c.max.min(self.ctx - ids.len());
        let tp = std::time::Instant::now();
        // the longest prefix already read, kept one token short so the last prompt token runs for its logits; the
        // model goes back to it, or to a checkpoint before it
        let common = self.seen.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        let keep = self.m.rewind(common.min(self.m.pos()));
        self.seen.truncate(keep);
        let mut last = vec![0.0f32; self.nv];
        let mut p0 = keep;
        while p0 < ids.len() {
            let p1 = (p0 + self.block).min(ids.len());
            self.m.forward(&ids[p0..p1], &mut last)?;
            self.seen.extend_from_slice(&ids[p0..p1]);
            self.m.mark();
            p0 = p1;
        }
        let read = ids.len() - keep;
        let prompt_s = tp.elapsed().as_secs_f64();
        let tg = std::time::Instant::now();
        let (mut pend, mut n_out, mut n_think) = (Vec::<u8>::new(), 0usize, 0usize);
        let mut finish = "length";
        let mut reader = Blocks::new();
        let mut sp = crate::chat::serve::sampling(c);
        loop {
            let t = sp.pick(&last);
            n_out += 1;
            if self.stops.contains(&t) {
                finish = "stop";
                break;
            }
            n_think += reader.thinking() as usize;
            if !reader.mark(t, &self.marks) {
                pend.extend(self.tok.decode(t));
                // whole UTF-8 characters only; a character split across tokens waits for the next one
                let cut = match std::str::from_utf8(&pend) {
                    Ok(_) => pend.len(),
                    Err(e) if e.error_len().is_none() => e.valid_up_to(),
                    Err(_) => pend.len(),
                };
                let piece = String::from_utf8_lossy(&pend[..cut]).into_owned();
                pend.drain(..cut);
                // the client has gone: the reply ends here
                if !reader.push(&piece, emit) {
                    break;
                }
            }
            if n_out == max || self.m.pos() + 1 >= self.ctx {
                break;
            }
            self.m.forward(&[t], &mut last)?;
            self.seen.push(t);
            if n_out.is_multiple_of(MARK_EVERY) {
                self.m.mark();
            }
        }
        self.m.mark();
        self.kept = keep;
        self.timed = (read, prompt_s, prompt_s, n_out, tg.elapsed().as_secs_f64());
        self.replies += 1;
        reader.finish();
        crate::models::inkling::inkling::report();
        let calls: Vec<Call> = reader
            .calls
            .iter()
            .map(|(name, args)| Call {
                name: name.clone(),
                args: match serde_json::from_str(args) {
                    Ok(Value::Object(m)) => m,
                    _ => Default::default(),
                },
            })
            .collect();
        if !calls.is_empty() && finish == "stop" {
            finish = "tool_calls";
        }
        Ok(Reply { prompt: ids.len(), output: n_out, reasoning: n_think, finish, calls })
    }

    fn kept(&self) -> usize {
        self.kept
    }

    fn timed(&self) -> (usize, f64, f64, usize, f64) {
        self.timed
    }

    fn replies(&self) -> u64 {
        self.replies
    }
}

/// Loads an Inkling 2 file for torc-server: the worker pool is up already, `ctx` is the context length and `name` the
/// name it is served under (the file's own when None).
pub fn open(path: &str, ctx: usize, name: Option<String>) -> Box<dyn Serve> {
    let t0 = std::time::Instant::now();
    let m = crate::models::inkling::inkling::Inkling::load(path, ctx as u32).unwrap_or_else(|e| {
        eprintln!("{path}: {}", e.0);
        std::process::exit(1)
    });
    let tok = crate::tok::Tokenizer::open(path).unwrap_or_else(|e| {
        eprintln!("tokenizer: {}", e.0);
        std::process::exit(1)
    });
    let marks = Marks::of(&tok).unwrap_or_else(|| {
        eprintln!("tokenizer: Inkling 2's block markers are missing");
        std::process::exit(1)
    });
    let nv = m.n_vocab();
    // the end of a turn, and any other role's header (the model's turn is over if it starts one)
    let stops: Vec<u32> = [
        "<|content_model_end_sampling|>",
        "<|message_user|>",
        "<|message_system|>",
        "<|message_tool|>",
        "<|endoftext|>",
    ]
    .iter()
    .filter_map(|s| tok.find(s))
    .collect();
    let name = name.unwrap_or_else(|| {
        std::path::Path::new(path).file_stem().map_or("inkling2".into(), |s| s.to_string_lossy().into_owned())
    });
    let block = crate::switches::num::<usize>("TORC_BLOCK")
        .filter(|&b| b > 0)
        .unwrap_or(512)
        .min(crate::models::inkling::inkling::MAX_BLOCK);
    let mut e = Engine {
        m,
        tok,
        nv,
        ctx,
        seen: Vec::new(),
        stops,
        marks,
        name,
        block,
        kept: 0,
        timed: (0, 0.0, 0.0, 0, 0.0),
        replies: 0,
    };
    // a warm-up turn, so the first request does not pay the first-use costs; then back to the start
    {
        let mut last = vec![0.0f32; nv];
        let _ = e.m.forward(&[0u32; 16], &mut last);
        let _ = e.m.forward(&[0], &mut last);
        e.m.rewind(0);
    }
    eprintln!("torc-server: inkling2, ctx {ctx}, loaded in {:.1} s (stops {:?})", t0.elapsed().as_secs_f64(), e.stops);
    Box::new(e)
}
