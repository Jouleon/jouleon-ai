//! # jouleon-ai
//!
//! - [`tools`]: the tool definitions that both the built-in AI assistant and the MCP server use.
//!   There is exactly one definition per tool, so the assistant and external agents see the same
//!   capabilities. The AI never calculates numbers itself; it calls these tools.
//! - [`reference`]: runner for the reference cases in `tests/reference/` (used by the test suite
//!   and `jouleon check`).
//! - [`LlmBackend`]: abstraction over language model providers. Phase 5 adds a local backend
//!   (llama.cpp) and an optional, opt-in cloud backend.

// The nested JSON schemas of the circuit tools need more than the default 128.
#![recursion_limit = "256"]

pub mod reference;
pub mod tools;

/// Display text of a core loss-model warning (re-export of `jouleon_io::loss_warning_message`).
pub use jouleon_io::loss_warning_message;

/// A chat message for an LLM backend.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// What the model wants to do next.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelTurn {
    /// A text answer for the user.
    Text(String),
    /// A tool call (name and JSON arguments), executed with [`tools::call`].
    ToolCall {
        name: String,
        arguments: serde_json::Value,
    },
}

/// A language model provider (local or cloud).
pub trait LlmBackend {
    /// Name shown in the UI, e.g. "local: qwen-3b-q4" or "cloud (opt-in)".
    fn name(&self) -> &str;
    /// True if no data leaves the device.
    fn is_local(&self) -> bool;
    /// Generates the next turn for the conversation, given the available tools.
    fn next_turn(
        &mut self,
        messages: &[ChatMessage],
        tools: &[tools::ToolSpec],
    ) -> Result<ModelTurn, String>;
}
