//! # jouleon-llm
//!
//! Implementations of [`jouleon_ai::LlmBackend`] for the Jouleon assistant (Phase 6):
//!
//! - [`protocol`] (always): JSON reply protocol, GBNF grammar from the tool specs, prompt
//!   rendering for chat templates without tool support, incremental answer extraction.
//! - [`models`] (always): recommended GGUF models for the app's download dialog.
//! - [`prompted`] (always): [`prompted::PromptedBackend`] for text-only models of the operating
//!   system (Gemini Nano on Android), reached through a caller-supplied function.
//! - `local` feature: [`local::LocalBackend`], GGUF models through llama.cpp, tool calls as
//!   grammar-constrained JSON. `vulkan` / `metal` add GPU offload.
//! - `cloud` feature: [`cloud::CloudBackend`], opt-in Anthropic Messages API with the user's own
//!   API key.
//!
//! Without features the crate builds without a C++ toolchain and without network code.

pub mod models;
pub mod prompted;
pub mod protocol;

#[cfg(feature = "local")]
pub mod local;

#[cfg(feature = "cloud")]
pub mod cloud;

#[cfg(test)]
mod compact_grammar_tests;
#[cfg(test)]
mod gbnf_match;
