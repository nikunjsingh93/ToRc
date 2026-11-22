//! inkling - Inkling 2 (inkling2: Inkling 2 Mini): the model (inkling.rs), its DSpark drafter (dspark.rs), its chat
//! format (chat.rs) and its server half (serve.rs).

pub mod chat;
pub mod dspark;
#[cfg(feature = "gpu")]
pub mod gpu;
#[allow(clippy::module_inception)]
pub mod inkling;
pub mod serve;
pub mod vision;
