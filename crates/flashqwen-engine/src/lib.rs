//! FlashQwen engine: weights on the GPU and the Qwen4 forward pass (docs/MODEL.md).

pub mod codectest;
pub mod cpu_moe;
pub mod kbench;
pub mod kv;
pub mod model;
pub mod offload;
pub mod ops;
pub mod selftest;
pub mod vision;

pub use model::{Engine, Sampling, SpecStats};
