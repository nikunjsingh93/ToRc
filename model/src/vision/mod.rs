//! vision/ - a picture to the rows of embeddings the language model reads.
//!
//! A vision model is two files. The language model is what `Model` already runs; the second (llama.cpp calls it
//! `--mmproj`) holds a CLIP-style tower for the picture and a merger that writes the language model's width. This
//! folder reads that file (mmproj), runs the tower (encoder), and turns the bytes of a JPEG or a PNG into normalised
//! pixels (pixel).
//!
//! What leaves here is one f32 row per image token, in the order the prompt's image placeholders are read, plus the
//! grid those tokens sit on. `Engine::apply_images` (models/qwen/serve.rs) expands each `<|vision_start|>
//! <|image_pad|> <|vision_end|>` marker to that grid and hands the rows to the forward pass, which pastes them over
//! the placeholders' embeddings.
//!
//! The tower runs on the same dense path as the language model (Q8_0 rows against Q8_0 vectors, split by rows), which
//! is what makes it repeat: the same picture gives the same rows at any thread count. Its weights come from the file
//! as fp16 and are requantised to Q8_0 at load, because this engine has no fp16 product.
//!
//! A picture costs seconds before a single prompt token exists, so the pass reports its own progress to
//! [status](crate::status): the grid it will cost the prompt and the tower's block count, which is what the status
//! page shows while a request is holding a picture.

pub mod encoder;
pub mod mmproj;
pub mod pixel;

pub use encoder::{Encoded, fit, fits, tokens_for};
pub use mmproj::{Info, Mmproj, SUPPORTED};
pub use pixel::{Pixmap, Resize, decode};
