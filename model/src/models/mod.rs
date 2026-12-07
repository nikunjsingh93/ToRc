//! models - one folder per model: its chat format (chat.rs: the prompt and the tool calls), and for a model with a
//! network of its own, the forward pass and its server half (serve.rs, behind chat/serve.rs's Serve). A new network is
//! a new folder here and one line in torc-server's dispatch.
//!
//! qwen: Qwen3.6 (qwen35moe, qwen35), Qwen3-Next (qwen3next), Qwen3 MoE (qwen3moe), Qwen3.8 Flash Next (qwen4exp)
//! and the text half of Qwen3 VL (qwen3vl: dense, every layer attending, its picture side in vision/), with their MTP
//! blocks, and the engine the next four run on. gemma: Gemma 4 and its drafter. gptoss: gpt-oss. inkling: Inkling 2
//! Mini. ernie, glm, moonlight, lfm2: ERNIE 4.5, GLM-4.7-Flash, Moonlight and LFM2, whose networks the qwen engine
//! covers, so each folder holds only the model's chat format (chat.rs); a new chat format is a new folder here and one
//! line in qwen/serve.rs.

/// The architectures (GGUF general.architecture) the qwen engine runs. `dflash` is a drafter: it converts and loads
/// (under `Model::dflash`) but is never run on its own — it has no token_embd or output of its own.
pub const QWEN_ENGINE: [&str; 11] = [
    "qwen35moe",
    "qwen3next",
    "qwen35",
    "qwen4exp",
    "qwen3moe",
    "qwen3vl",
    "ernie4_5-moe",
    "deepseek2",
    "lfm2moe",
    "bailingmoe3",
    "dflash",
];

/// Every architecture ToRc runs as a model of its own: the qwen engine's, Gemma 4, gpt-oss and Inkling 2
/// (`torc-server --archs` prints them). `dflash` is deliberately not here: it is a drafter, so the app must not offer
/// one of its files as a model — a drafter loads with `dflash=<file>`. `QWEN_ENGINE` carries it, since the file still
/// converts and loads.
pub const ARCHS: [&str; 13] = [
    "qwen35moe",
    "qwen3next",
    "qwen35",
    "qwen4exp",
    "qwen3moe",
    "qwen3vl",
    "ernie4_5-moe",
    "deepseek2",
    "lfm2moe",
    "bailingmoe3",
    "gemma4",
    "gpt-oss",
    "inkling2_loop",
];

pub mod bailing;
pub mod ernie;
pub mod gemma;
pub mod glm;
pub mod gptoss;
pub mod inkling;
pub mod lfm2;
pub mod moonlight;
pub mod qwen;

#[cfg(test)]
mod tests {
    #[test]
    fn every_architecture_is_listed() {
        // every arch the engine runs as a model is in ARCHS; a drafter is in the engine list only, so that a file of
        // its own is never offered as a model
        assert!(super::QWEN_ENGINE.iter().filter(|&&a| a != "dflash").all(|a| super::ARCHS.contains(a)));
        assert!(super::QWEN_ENGINE.contains(&"dflash") && !super::ARCHS.contains(&"dflash"));
        assert!(super::ARCHS.contains(&"gemma4") && super::ARCHS.contains(&"gpt-oss"));
    }
}
