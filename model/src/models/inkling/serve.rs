//! serve.rs - Inkling 2 Mini for torc-server (chat/serve.rs), one request at a time. Replies are greedy at
//! temperature 0, or sampled the way the Qwen engine samples (temperature, top_p, top_k, seed, penalties).
//!
//! The prompt is the model's own chat format (chat.rs), and the reply's messages go to the client as what they are:
//! thinking as reasoning, text as the text, a call as a tool call. It ends at <|content_model_end_sampling|>.
//!
//! A prompt that extends the last one reads only its new tokens. The keys and values are kept by position, but the
//! convolutions carry their last inputs along, so going on from a position needs their state as it was there. That
//! state is kept at the end of each prompt read (a mark): a next request that keeps the conversation up to there (the
//! usual case, the reply's reasoning dropped) goes on from the mark; one that differs earlier is read from the
//! nearest mark before, or from the start.

use super::chat::{Blocks, CallStream, Marks, prompt};
use super::inkling::{BLOCK_MAX, Ink};
use crate::api::Chat;
use crate::serve::{Call, CallPiece, Reply, Serve};
use serde_json::Value;

/// The marks kept: the ends of the last prompts read (on two machines, each in a worker mark slot of its own).
const MARKS: usize = 4;
const _: () = assert!(MARKS <= crate::pipe::MARK_SLOTS);
const LOCAL_MARKS: usize = 16;

struct Engine {
    m: Ink,
    tok: crate::tok::Tokenizer,
    tower: Option<(super::vision::Tower, u32)>,
    nv: usize,
    ctx: usize,
    /// the tokens the model has read, in order (its state is the one after them)
    seen: Vec<u32>,
    /// positions the convolution state is kept for, oldest first: (tokens read, state, the pipeline worker's mark
    /// slot holding its half)
    marks: Vec<(usize, Vec<f32>, usize)>,
    /// TORC_PIPE: the later layer passes on a second machine (pipe.rs)
    pipe: Option<super::pipe::Pipe>,
    stops: Vec<u32>,
    name: String,
    /// the prompt is read in blocks of this many tokens (TORC_BLOCK, at most BLOCK_MAX)
    block: usize,
    /// Keep prompt checkpoints on one machine so edits near the end can reuse an earlier block.
    cache_checkpoints: bool,
    kept: usize,
    timed: (usize, f64, f64, usize, f64),
    replies: u64,
    /// chats saved on disk and loaded back (chat/saved.rs), on one machine without the GPU tier
    saved: crate::chat::saved::Saved,
}

/// What saving a chat needs (chat/saved.rs): the model and the marks, since Inkling's state after a prompt is its
/// keys and values plus the convolution state as it was at the prompt's end, which a mark keeps.
struct Keep<'a> {
    m: &'a mut Ink,
    marks: &'a [(usize, Vec<f32>, usize)],
}

impl crate::chat::saved::Positional for Keep<'_> {
    /// Empty when no mark is kept at npos (the ring has gone past it): the chat is then not saved.
    fn state_bytes(&self, npos: usize) -> Vec<u8> {
        match self.marks.iter().find(|mk| mk.0 == npos) {
            Some(mk) => self.m.state_bytes_at(npos, &mk.1),
            None => Vec::new(),
        }
    }
    fn set_state_bytes(&mut self, npos: usize, b: &[u8]) -> format::Result<()> {
        self.m.set_state_bytes_at(npos, b)
    }
    // the saved file's layer count is its state's: one per layer pass, the looped layers' later passes included
    #[allow(clippy::misnamed_getters)]
    fn n_layer(&self) -> usize {
        self.m.h.n_pass
    }
}

impl Engine {
    /// Local marks only contain convolution state. Positional attention rows stay in their existing cache.
    fn mark_local(&mut self, pos: usize) {
        if self.marks.last().is_some_and(|mark| mark.0 == pos) {
            return;
        }
        if self.marks.len() >= LOCAL_MARKS {
            self.marks.remove(0);
        }
        self.marks.push((pos, self.m.conv_state(), 0));
    }

    /// The model's state made the one after ids[..p] for the largest p it can be (at most `keep`, which ids and the
    /// tokens read share): where it stands, a mark, or the start. Returns p.
    fn rewind(&mut self, keep: usize) -> format::Result<usize> {
        if keep == self.seen.len() {
            return Ok(keep);
        }
        self.marks.retain(|(p, _, _)| *p <= keep);
        match self.marks.last() {
            Some((p, state, slot)) => {
                self.m.set_conv_state(state)?;
                if let Some(pp) = self.pipe.as_mut() {
                    pp.load(*slot)?;
                }
                Ok(*p)
            }
            None => Ok(0),
        }
    }

    /// After an error on the link to the pipeline worker: a new connection (the worker's states start from zero),
    /// this machine's state from zero and no marks kept, then `toks` read again from position 0 with the last one's
    /// logits into `last`. Up to 3 tries; on one machine nothing is retried (its errors are not the link's). The
    /// bits do not depend on the blocks a sequence is read in, so the state is the one the error interrupted.
    fn recover(&mut self, toks: &[u32], last: &mut [f32], e: format::Error) -> format::Result<()> {
        if self.pipe.is_none() || toks.is_empty() {
            return Err(e);
        }
        let mut err = e;
        for tries in 1..=3 {
            eprintln!(
                "torc-server: {}; reconnecting, the {} tokens so far read again (try {tries} of 3)",
                err.0,
                toks.len()
            );
            self.marks.clear();
            self.m.reset();
            if let Some(pp) = self.pipe.as_mut() {
                pp.forget_pending();
            }
            let r = crate::pipe::reconnect().and_then(|_| {
                let mut p0 = 0;
                while p0 < toks.len() {
                    let p1 = (p0 + self.block).min(toks.len());
                    let b = toks[p0..p1].to_vec();
                    self.fwd(&b, p0 as u32, if p1 == toks.len() { Some(&mut *last) } else { None })?;
                    p0 = p1;
                }
                Ok(())
            });
            match r {
                Ok(()) => return Ok(()),
                Err(e2) => err = e2,
            }
        }
        Err(err)
    }

    /// A block through the model (both machines when piped), with the last row's logits into `last` when given; a
    /// piped block without them does not wait for the worker.
    fn fwd(&mut self, toks: &[u32], pos: u32, last: Option<&mut [f32]>) -> format::Result<()> {
        // a mark whose window the sliding-window passes' ring is about to overwrite can't be gone back to any more
        // (on two machines the worker's ring is the same length, so the same marks go there too)
        let upto = pos as usize + toks.len() - 1;
        let m = &self.m;
        self.marks.retain(|(p, _, _)| !m.ring_lost(*p, upto));
        match (self.pipe.as_mut(), last) {
            (Some(pp), l) => pp.forward(&mut self.m, toks, pos, l),
            (None, Some(l)) => self.m.forward(toks, pos, l, false),
            (None, None) => {
                let mut scratch = vec![0.0f32; self.nv];
                self.m.forward(toks, pos, &mut scratch, false)
            }
        }
    }
}

impl Serve for Engine {
    fn name(&self) -> &str {
        &self.name
    }

    fn effort_levels(&self) -> &'static [&'static str] {
        &crate::api::EFFORT_LEVELS
    }

    fn count(&self, c: &Chat) -> usize {
        self.tok.encode(&prompt(c, &self.tok), true).map_or(0, |v| v.len())
    }

    fn reply(&mut self, c: &Chat, emit: &mut dyn FnMut(bool, &str) -> bool) -> format::Result<Reply> {
        self.reply_events(c, emit, &mut |_| true, None)
    }

    fn reply_events(
        &mut self,
        c: &Chat,
        emit: &mut dyn FnMut(bool, &str) -> bool,
        on_call: &mut dyn FnMut(CallPiece) -> bool,
        mut progress: Option<&mut crate::serve::PromptProgress<'_>>,
    ) -> format::Result<Reply> {
        let prompt = prompt(c, &self.tok);
        let mut ids = self.tok.encode(&prompt, true)?;
        let images = crate::legacy_vision::images_of(&c.msgs)?;
        if !images.is_empty() {
            let (tower, pad) =
                self.tower.as_ref().ok_or_else(|| format::Error("Inkling vision is unavailable".into()))?;
            let rows = images
                .iter()
                .map(|image| tower.embed(image, crate::legacy_vision::max_rows()))
                .collect::<format::Result<Vec<_>>>()?;
            ids = crate::legacy_vision::expand(&ids, *pad, &rows)?;
        }
        // The last permission note is not replayed in the next request. Save a convolution state before it so a
        // later turn can retain the rest of the conversation instead of falling back to an older block boundary.
        let note_checkpoint = if self.cache_checkpoints && images.is_empty() {
            crate::chat::format::transient_note_offset(&prompt)
                .and_then(|offset| {
                    self.tok
                        .encode(&prompt[..offset], true)
                        .ok()
                        .map(|prefix| prefix.iter().zip(&ids).take_while(|(a, b)| a == b).count().saturating_sub(2))
                })
                .filter(|&p| p > 0 && p < ids.len())
        } else {
            None
        };
        let _ = self.tok.take_dropped();
        if ids.is_empty() {
            return Err(format::Error("the prompt could not be tokenized".into()));
        }
        if ids.len() >= self.ctx {
            return Err(crate::chat::serve::too_long(ids.len(), self.ctx));
        }
        let max = c.max.min(self.ctx - ids.len());
        let tp = std::time::Instant::now();
        // the longest prefix already read, kept one token short so the last prompt token runs for its logits
        let keep = self.seen.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        let mut last = vec![0.0f32; self.nv];
        // a chat saved on disk that the prompt begins with, when that is further on (and the chat being left saved,
        // from its mark, before anything here moves the state)
        let loaded = self.saved.begin(&mut Keep { m: &mut self.m, marks: &self.marks }, &ids, keep);
        // a mark gone back to through a broken link: the whole prompt is read again from a new connection
        let (keep, mut recovered) = if loaded > keep {
            // The disk snapshot can replace the window rows belonging to the old marks.
            self.marks.clear();
            (loaded, false)
        } else {
            match self.rewind(keep) {
                Ok(k) => (k, false),
                Err(e) => {
                    self.recover(&ids, &mut last, e)?;
                    (0, true)
                }
            }
        };
        self.seen = ids[..keep].to_vec();
        let mut connected = progress.as_mut().is_none_or(|report| report(ids.len(), keep, keep, 0));
        let mut p0 = keep;
        while p0 < ids.len() && !recovered {
            // Keep a mark before the last row too, so an identical request can refresh its logits.
            let end = if self.cache_checkpoints && p0 + 1 < ids.len() { ids.len() - 1 } else { ids.len() };
            let mut p1 = (p0 + self.block).min(end);
            if let Some(checkpoint) = note_checkpoint.filter(|&p| p0 < p && p < p1) {
                p1 = checkpoint;
            }
            // Only the last block needs logits.
            let ids_b = ids[p0..p1].to_vec();
            if let Err(e) = self.fwd(&ids_b, p0 as u32, if p1 == ids.len() { Some(&mut last) } else { None }) {
                self.recover(&ids, &mut last, e)?;
                recovered = true;
            }
            p0 = p1;
            if self.cache_checkpoints && !recovered {
                self.mark_local(p1);
            }
            if !recovered
                && connected
                && let Some(report) = &mut progress
            {
                connected = report(ids.len(), keep, p0, tp.elapsed().as_millis() as u64);
            }
        }
        let keep = if recovered { 0 } else { keep };
        if recovered
            && connected
            && let Some(report) = &mut progress
        {
            connected = report(ids.len(), keep, ids.len(), tp.elapsed().as_millis() as u64);
        }
        let read = ids.len() - keep;
        let prompt_s = tp.elapsed().as_secs_f64();
        self.seen = ids.clone();
        if self.cache_checkpoints {
            self.mark_local(ids.len());
        } else {
            if self.marks.len() == MARKS {
                self.marks.remove(0);
            }
            // The worker's half gets a slot no other retained mark uses.
            let slot = (0..MARKS).find(|k| self.marks.iter().all(|m| m.2 != *k)).unwrap_or(0);
            match self.pipe.as_mut().map(|pp| pp.save(slot)) {
                Some(Err(e)) => self.recover(&ids, &mut last, e)?,
                _ => self.marks.push((ids.len(), self.m.conv_state(), slot)),
            }
        }
        self.saved.read(&ids);
        if !connected {
            return Err(format::Error("client disconnected during prompt processing".into()));
        }
        let tg = std::time::Instant::now();
        let (mut pend, mut n_out, mut n_think) = (Vec::<u8>::new(), 0usize, 0usize);
        let mut finish = "length";
        let marks = Marks::of(&self.tok).ok_or_else(|| format::Error("Inkling chat markers are missing".into()))?;
        let mut reader = Blocks::new();
        let mut calls_stream = (c.stream && crate::switches::on("TORC_INKLING_STREAM_CALLS")).then(CallStream::default);
        let mut pos = ids.len();
        let mut sp = crate::chat::serve::sampling(c);
        loop {
            let t = if c.think_budget.is_some_and(|budget| reader.thinking() && n_think >= budget) {
                eprintln!("torc-server: Inkling reasoning closed after {n_think} tokens");
                marks.end
            } else {
                sp.pick(&last)
            };
            n_out += 1;
            if self.stops.contains(&t) {
                finish = "stop";
                break;
            }
            n_think += usize::from(reader.thinking() && t != marks.end);
            if reader.calling()
                && [marks.model, marks.think, marks.text, marks.call, marks.end].contains(&t)
                && let Some(stream) = &mut calls_stream
            {
                if !stream.valid(&reader) {
                    return Err(format::Error("Inkling generated an incomplete or invalid tool call".into()));
                }
                *stream = CallStream::default();
            }
            if !reader.mark(t, &marks) {
                pend.extend(self.tok.decode(t));
                let cut = std::str::from_utf8(&pend).map_or_else(|e| e.valid_up_to(), str::len);
                let piece = String::from_utf8_lossy(&pend[..cut]).into_owned();
                pend.drain(..cut);
                if !reader.push(&piece, emit) {
                    break;
                }
                if let Some(stream) = &mut calls_stream
                    && !stream.feed(&reader, on_call)
                {
                    break;
                }
            }
            if n_out == max || pos + 1 >= self.ctx {
                break;
            }
            if let Err(e) = self.fwd(&[t], pos as u32, Some(&mut last)) {
                // the reply so far and t read again from a new connection; the reply goes on from there
                let mut toks = self.seen.clone();
                toks.push(t);
                self.recover(&toks, &mut last, e)?;
            }
            self.seen.push(t);
            pos += 1;
        }
        self.kept = keep;
        self.timed = (read, prompt_s, prompt_s, n_out, tg.elapsed().as_secs_f64());
        self.replies += 1;
        if calls_stream.as_ref().is_some_and(|stream| !stream.valid(&reader)) {
            return Err(format::Error("Inkling generated an incomplete or invalid tool call".into()));
        }
        reader.finish();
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

    fn idle(&mut self) {
        self.saved.idle(&mut Keep { m: &mut self.m, marks: &self.marks });
    }
}

/// Loads an Inkling 2 file for torc-server: the worker pool is up already, `ctx` is the context length and `name`
/// the name it is served under (the file's own when None).
pub fn open(path: &str, ctx: usize, name: Option<String>) -> Box<dyn Serve> {
    let t0 = std::time::Instant::now();
    let m = Ink::load(path, ctx as u32).unwrap_or_else(|e| {
        eprintln!("{path}: {}", e.0);
        std::process::exit(1)
    });
    let tok = crate::tok::Tokenizer::open(path).unwrap_or_else(|e| {
        eprintln!("tokenizer: {}", e.0);
        std::process::exit(1)
    });
    let nv = m.n_vocab();
    // the end of the model's turn, and the file's own end token
    let mut stops: Vec<u32> = tok.find("<|content_model_end_sampling|>").into_iter().collect();
    if let Some(eos) =
        format::meta::Meta::parse(&m.w.file.metadata).ok().and_then(|x| x.u32("tokenizer.ggml.eos_token_id"))
        && !stops.contains(&eos)
    {
        stops.push(eos);
    }
    let name = name.unwrap_or_else(|| {
        std::path::Path::new(path).file_stem().map_or("inkling-2-mini".into(), |s| s.to_string_lossy().into_owned())
    });
    let mut e = Engine {
        m,
        tok,
        tower: None,
        nv,
        ctx,
        seen: Vec::new(),
        marks: Vec::new(),
        stops,
        name,
        // TORC_BLOCK, else the tune file's (torc-tune), else Inkling's rule: 512 on one machine, 256 on two (Ink::load)
        block: crate::tune::block().min(BLOCK_MAX),
        pipe: None,
        cache_checkpoints: false,
        kept: 0,
        timed: (0, 0.0, 0.0, 0, 0.0),
        replies: 0,
        // switched on below once it is known whether the model runs on one machine
        saved: crate::chat::saved::Saved::new(false, &[0; 32], ""),
    };
    // a warm-up turn, so the first request does not pay the first-use costs
    {
        e.pipe = super::pipe::Pipe::from_env(&e.m).unwrap_or_else(|er| {
            eprintln!("{}", er.0);
            std::process::exit(1)
        });
        // saved chats on disk: on one machine (a pipeline worker's half of the state is not saved with them)
        e.cache_checkpoints = e.pipe.is_none() && crate::switches::on("TORC_INK_CACHE_CHECKPOINTS");
        if let Some(path) = crate::switches::get("TORC_MMPROJ") {
            match (e.pipe.is_none(), e.tok.find(super::chat::IMAGE), super::vision::Tower::open(&path)) {
                (true, Some(pad), Ok(tower)) if tower.out_dim() == e.m.h.d_model => {
                    e.tower = Some((tower, pad));
                    crate::legacy_vision::set_enabled(true);
                    eprintln!("torc-server: Inkling vision on ({path})");
                }
                (_, _, Err(error)) => eprintln!("torc-server: Inkling vision: {error}"),
                _ => eprintln!("torc-server: Inkling vision needs a matching projector and one machine"),
            }
        }
        e.saved = crate::chat::saved::Saved::new(
            e.pipe.is_none() && e.tower.is_none(),
            &e.m.w.file.header.model_id,
            "inkling2",
        );
        let mut last = vec![0.0f32; nv];
        let _ = e.fwd(&[0u32; 16], 0, Some(&mut last));
        let _ = e.fwd(&[0], 16, Some(&mut last));
        e.m.reset();
    }
    eprintln!("torc-server: Inkling 2, ctx {ctx}, loaded in {:.1} s (stops {:?})", t0.elapsed().as_secs_f64(), e.stops);
    Box::new(e)
}
