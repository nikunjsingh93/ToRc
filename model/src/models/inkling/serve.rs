//! serve.rs - Inkling 2 for torc-server (chat/serve.rs), one request at a time. Replies are greedy at temperature 0, or
//! sampled the way the Qwen engine samples. A prompt that extends the last one reads only its new tokens: the model
//! goes back to the longest common prefix, or to the nearest checkpoint of its convolution states before it
//! (Inkling::rewind), and reads on from there.
//!
//! The reply's blocks go to the client as what they are (chat.rs): thinking as reasoning, text as the text, and a call
//! block as a tool call. It ends at <|content_model_end_sampling|>.
//!
//! With the DSpark drafter (TORC_MTP_FILE, dspark.rs), every token the model reads also feeds the drafter, which
//! guesses up to TORC_MTP (default 7) tokens after each picked one; the model reads the picked token and the guesses in
//! one pass and keeps them up to the first that differs from its own pick at that row (each row picked in order, as
//! without drafts, so greedy replies are the same and sampled ones are drawn the same way). The rows after it are
//! dropped (Inkling::keep).
//!
//! A reasoning budget (the "low" and "medium" effort levels, TORC_THINK_LOW / TORC_THINK_MEDIUM, or one the request
//! names) closes the thinking block with <|end_message|> once it has that many tokens; the model then writes its answer
//! block as usual.

use super::chat::{Blocks, CallStream, Marks, prompt};
use crate::api::Chat;
use crate::serve::{Call, CallPiece, PromptProgress, Reply, Serve};
use serde_json::Value;

/// A checkpoint of the convolution states every this many reply tokens, so the next turn can go back into the reply.
const MARK_EVERY: usize = 256;

/// What the reply loop does with a picked token.
enum Step {
    Go,
    Stop,
    Gone,
}

/// The reply as it is sent: the block reader, the bytes of a character split across tokens, the counts.
struct Out<'a, 'b> {
    reader: Blocks,
    pend: Vec<u8>,
    n_out: usize,
    n_think: usize,
    emit: &'a mut dyn FnMut(bool, &str) -> bool,
    call: Option<(&'b mut dyn FnMut(CallPiece) -> bool, CallStream)>,
    invalid_call: bool,
}

impl Out<'_, '_> {
    /// Sends token t (or ends the reply at a stop token).
    fn push(&mut self, t: u32, e: &Engine) -> Step {
        self.n_out += 1;
        if e.stops.contains(&t) {
            return Step::Stop;
        }
        self.n_think += self.reader.thinking() as usize;
        let m = &e.marks;
        if self.reader.calling()
            && [m.model, m.think, m.text, m.call, m.end].contains(&t)
            && let Some((_, stream)) = &mut self.call
        {
            if !stream.valid(&self.reader) {
                self.invalid_call = true;
                return Step::Gone;
            }
            *stream = CallStream::default();
        }
        if !self.reader.mark(t, &e.marks) {
            self.pend.extend(e.tok.decode(t));
            // whole UTF-8 characters only; a character split across tokens waits for the next one
            let cut = match std::str::from_utf8(&self.pend) {
                Ok(_) => self.pend.len(),
                Err(x) if x.error_len().is_none() => x.valid_up_to(),
                Err(_) => self.pend.len(),
            };
            let piece = String::from_utf8_lossy(&self.pend[..cut]).into_owned();
            self.pend.drain(..cut);
            // the client has gone: the reply ends here
            if !self.reader.push(&piece, self.emit) {
                return Step::Gone;
            }
            if let Some((send, stream)) = &mut self.call
                && !stream.feed(&self.reader, *send)
            {
                return Step::Gone;
            }
        }
        Step::Go
    }
}

struct Engine {
    m: crate::models::inkling::inkling::Inkling,
    /// the vision tower (TORC_MMPROJ)
    tower: Option<super::vision::Tower>,
    /// the DSpark drafter and the most guesses a step (TORC_MTP_FILE, TORC_MTP)
    draft: Option<(crate::models::inkling::dspark::Dspark, usize)>,
    /// drafted and kept guesses, over the server's life (for the log)
    drafted: (usize, usize),
    /// the least likely guess the drafter makes (TORC_MTP_PMIN)
    p_min: f32,
    /// seconds spent drafting and checking, and checks made (for the log)
    spent: (f64, f64, usize),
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
        self.reply_calls(c, emit, &mut |_| true, None)
    }

    fn reply_calls(
        &mut self,
        c: &Chat,
        emit: &mut dyn FnMut(bool, &str) -> bool,
        call: &mut dyn FnMut(CallPiece) -> bool,
        mut progress: Option<&mut PromptProgress<'_>>,
    ) -> format::Result<Reply> {
        let ids = self.tok.encode(&prompt(c, &self.tok), true).unwrap_or_default();
        if ids.is_empty() {
            return Err(format::Error("the prompt could not be tokenized".into()));
        }
        // each image's placeholder becomes its rows (encoded once per distinct image)
        let ids = match (&self.tower, self.tok.find(super::chat::IMAGE)) {
            (Some(t), Some(pad)) if ids.contains(&pad) => {
                let max = crate::vision::max_rows();
                let rows = crate::vision::images_of(&c.msgs)?
                    .iter()
                    .map(|b| t.embed(b, max))
                    .collect::<format::Result<Vec<_>>>()?;
                crate::vision::expand(&ids, pad, &rows)?
            }
            _ => ids,
        };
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
        let targets: Vec<usize> = self.draft.as_ref().map(|d| d.0.targets().to_vec()).unwrap_or_default();
        let mut feats = Vec::new();
        let mut p0 = keep;
        if let Some(report) = &mut progress
            && !report(ids.len(), keep, keep, 0)
        {
            return Err(format::Error("client disconnected during prompt processing".into()));
        }
        while p0 < ids.len() {
            let p1 = (p0 + self.block).min(ids.len());
            self.m.forward_rows(&ids[p0..p1], 1, &targets, &mut feats, &mut last)?;
            if let Some((d, _)) = &mut self.draft {
                d.read(&feats, p1 - p0, p0)?;
            }
            self.seen.extend_from_slice(&ids[p0..p1]);
            self.m.mark();
            p0 = p1;
            if let Some(report) = &mut progress
                && !report(ids.len(), keep, p0, tp.elapsed().as_millis() as u64)
            {
                return Err(format::Error("client disconnected during prompt processing".into()));
            }
        }
        let read = ids.len() - keep;
        let prompt_s = tp.elapsed().as_secs_f64();
        let tg = std::time::Instant::now();
        let mut finish = "length";
        let call =
            (c.stream && crate::switches::on("TORC_INKLING_STREAM_CALLS")).then_some((call, CallStream::default()));
        let mut o =
            Out { reader: Blocks::new(), pend: Vec::new(), n_out: 0, n_think: 0, emit, call, invalid_call: false };
        let mut sp = crate::chat::serve::sampling(c);
        // a token already picked from a checked row, to be sent next
        let mut next: Option<u32> = None;
        // the reasoning budget (low / medium, or one the request names): once the thinking block has had that many
        // tokens, <|end_message|> takes the next token's place and closes it, and the model goes on to its answer
        let budget = c.think_budget;
        let capped = |o: &Out| budget.is_some_and(|b| o.reader.thinking() && o.n_think >= b);
        let mut marked = 0;
        'reply: loop {
            let t = if capped(&o) {
                next = None;
                self.marks.end
            } else {
                next.take().unwrap_or_else(|| sp.pick(&last))
            };
            match o.push(t, self) {
                Step::Go => {}
                Step::Stop => {
                    finish = "stop";
                    break;
                }
                Step::Gone => break,
            }
            let pos = self.m.pos();
            if o.n_out >= max || pos + 1 >= self.ctx {
                break;
            }
            let Some((d, n_mtp)) = &self.draft else {
                self.m.forward(&[t], &mut last)?;
                self.seen.push(t);
                if o.n_out.is_multiple_of(MARK_EVERY) {
                    self.m.mark();
                }
                continue;
            };
            // the drafter's guesses after t, then t and the guesses read together
            let room = (max - o.n_out).min(self.ctx.saturating_sub(pos + 2));
            let td = std::time::Instant::now();
            let guesses = d.draft(&self.m, t, pos, (*n_mtp).min(room), self.p_min)?;
            self.spent.0 += td.elapsed().as_secs_f64();
            let k = guesses.len();
            let mut toks = vec![t];
            toks.extend_from_slice(&guesses);
            let mut rows = vec![0.0f32; (k + 1) * self.nv];
            let tv = std::time::Instant::now();
            self.m.forward_rows(&toks, k + 1, &targets, &mut feats, &mut rows)?;
            self.spent.1 += tv.elapsed().as_secs_f64();
            self.spent.2 += 1;
            // each row picked in order: a guess equal to the pick is kept (and sent), the first that differs ends the
            // run and its row's pick is the next token
            let mut kept_n = 0;
            let mut end: Option<&'static str> = None;
            for i in 0..=k {
                if capped(&o) {
                    // the budget is spent: the rest of the guesses are dropped and the block is closed next
                    next = Some(self.marks.end);
                    break;
                }
                let p = sp.pick(&rows[i * self.nv..(i + 1) * self.nv]);
                if i < k && p == guesses[i] {
                    kept_n += 1;
                    match o.push(p, self) {
                        Step::Go => {}
                        Step::Stop => end = Some("stop"),
                        Step::Gone => end = Some("gone"),
                    }
                    if end.is_some() || o.n_out >= max {
                        break;
                    }
                } else {
                    next = Some(p);
                    break;
                }
            }
            self.drafted.0 += k;
            self.drafted.1 += kept_n;
            // the model and the drafter keep t and the kept guesses
            if kept_n < k {
                self.m.keep(kept_n + 1)?;
            }
            self.seen.extend_from_slice(&toks[..kept_n + 1]);
            let fw = feats.len() / (k + 1);
            if let Some((d, _)) = &mut self.draft {
                d.read(&feats[..(kept_n + 1) * fw], kept_n + 1, pos)?;
            }
            if self.m.pos() / MARK_EVERY > marked {
                marked = self.m.pos() / MARK_EVERY;
                self.m.mark();
            }
            match end {
                Some("stop") => {
                    finish = "stop";
                    break 'reply;
                }
                Some(_) => break 'reply,
                None => {}
            }
            if next.is_none() {
                // every guess kept, or the limit reached among them: the last row's pick comes from its logits
                if o.n_out >= max {
                    break;
                }
                last.copy_from_slice(&rows[kept_n * self.nv..(kept_n + 1) * self.nv]);
            }
        }
        let (n_out, n_think) = (o.n_out, o.n_think);
        let mut reader = o.reader;
        self.m.mark();
        self.kept = keep;
        self.timed = (read, prompt_s, prompt_s, n_out, tg.elapsed().as_secs_f64());
        self.replies += 1;
        if o.invalid_call || o.call.as_ref().is_some_and(|(_, stream)| !stream.valid(&reader)) {
            return Err(format::Error("Inkling generated an incomplete or invalid tool call".into()));
        }
        reader.finish();
        if self.draft.is_some() {
            let (a, b) = self.drafted;
            let (sd, sv, ns) = self.spent;
            eprintln!(
                "torc-server: dspark kept {b} of {a} guesses so far ({:.0}%); {ns} checks, {:.1} ms drafting and {:.1} ms                  checking each",
                100.0 * b as f64 / a.max(1) as f64,
                1e3 * sd / ns.max(1) as f64,
                1e3 * sv / ns.max(1) as f64
            );
        }
        crate::models::inkling::inkling::report();
        #[cfg(feature = "gpu")]
        crate::models::inkling::gpu::report();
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
    // the DSpark drafter, when TORC_MTP_FILE names one (TORC_MTP: the most guesses a step, default 7, 0 off)
    let n_mtp = crate::switches::num::<usize>("TORC_MTP").unwrap_or(7);
    let draft = match crate::switches::get("TORC_MTP_FILE") {
        Some(f) if n_mtp > 0 => match crate::models::inkling::dspark::Dspark::load(&f, ctx) {
            Ok(d) => {
                eprintln!("torc-server: dspark drafter {f}, up to {} guesses a step", n_mtp.min(d.h.block - 1));
                Some((d, n_mtp))
            }
            Err(x) => {
                eprintln!("torc-server: TORC_MTP_FILE {f}: {} (no drafts)", x.0);
                None
            }
        },
        _ => None,
    };
    // images: TORC_MMPROJ names Inkling 2's projector (an inkling2v mmproj GGUF)
    let tower = crate::switches::get("TORC_MMPROJ").and_then(|f| match super::vision::Tower::open(&f) {
        Ok(t) if t.out_dim() == m.h.d => {
            super::chat::set_images(true);
            eprintln!("torc-server: vision tower {f}");
            Some(t)
        }
        Ok(_) => {
            eprintln!("torc-server: TORC_MMPROJ {f}: its rows are not this model's width (no images)");
            None
        }
        Err(x) => {
            eprintln!("torc-server: TORC_MMPROJ {f}: {} (no images)", x.0);
            None
        }
    });
    let mut e = Engine {
        m,
        tower,
        draft,
        drafted: (0, 0),
        p_min: crate::switches::num::<f32>("TORC_MTP_PMIN").unwrap_or(0.85),
        spent: (0.0, 0.0, 0),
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
