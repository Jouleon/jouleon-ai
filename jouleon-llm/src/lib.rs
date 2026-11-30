//! # jouleon-llm
//!
//! Implementations of [`jouleon_ai::LlmBackend`] for the Jouleon assistant (Phase 6):
//!
//! - `local` feature: GGUF models through llama.cpp, tool calls as grammar-constrained JSON.
//! - `cloud` feature: opt-in cloud model with the user's own API key.
//!
//! Without features the crate only offers the shared prompt/protocol helpers, so the rest of the
//! workspace builds without a C++ toolchain. Task P6-LLM-01 fills this crate.
