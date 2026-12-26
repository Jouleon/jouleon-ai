//! # jouleon-ai
//!
//! - [`tools`]: the tool definitions that both the built-in AI assistant and the MCP server use.
//!   There is exactly one definition per tool, so the assistant and external agents see the same
//!   capabilities. The AI never calculates numbers itself; it calls these tools.
//! - [`reference`]: runner for the reference cases in `tests/reference/` (used by the test suite
//!   and `jouleon check`).
//! - [`LlmBackend`]: abstraction over language model providers. The backends live in the
//!   `jouleon-llm` crate: a local one (llama.cpp, GGUF models) and an optional, opt-in cloud one.
//! - [`assistant`]: the conversation loop that drives a backend, executes its tool calls and
//!   checks the numbers of its answer (Phase 6, task P6-AI-01).
//! - [`sketch`]: reads the photo of a hand-drawn circuit with a backend that sees pictures.

// The nested JSON schemas of the circuit tools need more than the default 128.
#![recursion_limit = "256"]

pub mod app_actions;
pub mod assistant;
pub mod commands;
pub mod reference;
pub mod sketch;
pub mod tools;

/// Display text of a core loss-model warning (re-export of `jouleon_io::loss_warning_message`).
pub use jouleon_io::loss_warning_message;

/// Who wrote a [`ChatMessage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Instructions for the model (first message only).
    System,
    /// The person using Jouleon.
    User,
    /// The model. May carry tool calls in [`ChatMessage::tool_calls`].
    Assistant,
    /// The result of one tool call; [`ChatMessage::tool_call_id`] names the call it answers.
    Tool,
}

/// One tool call requested by the model.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    /// Identifier that the matching [`Role::Tool`] message repeats. Cloud APIs assign it; local
    /// backends number the calls (`"call_1"`, `"call_2"`, ...).
    pub id: String,
    /// Tool name from [`tools::specs`].
    pub name: String,
    /// JSON arguments, checked by [`tools::call`] against the tool's input schema.
    pub arguments: serde_json::Value,
}

/// A chat message for an LLM backend.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    pub role: Role,
    /// Text of the message. For [`Role::Tool`] the JSON result (or error text) of the call.
    pub content: String,
    /// Tool calls of an [`Role::Assistant`] message; empty otherwise.
    pub tool_calls: Vec<ToolCall>,
    /// For [`Role::Tool`]: the [`ToolCall::id`] this result answers.
    pub tool_call_id: Option<String>,
    /// Backend-specific content of an [`Role::Assistant`] message that must be sent back
    /// unchanged on the next request (e.g. the cloud API's thinking blocks). Set by the backend
    /// in [`ModelTurn::raw`], copied here by the caller, never interpreted elsewhere.
    pub raw: Option<serde_json::Value>,
}

impl ChatMessage {
    /// A plain text message without tool calls.
    pub fn text(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            raw: None,
        }
    }
}

/// What the model wants to do next: text for the user and/or tool calls.
///
/// If `tool_calls` is empty the turn ends the model's answer. Otherwise the caller executes the
/// calls with [`tools::call`], appends one [`Role::Tool`] message per call and asks again.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ModelTurn {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    /// Opaque content to store in [`ChatMessage::raw`] of the assistant message for this turn.
    pub raw: Option<serde_json::Value>,
}

/// Sampling options for one [`LlmBackend::next_turn`] call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenerateOptions {
    /// Upper bound on generated tokens for this turn.
    pub max_tokens: u32,
    /// Sampling temperature for local models, 0 = greedy. Valid range 0..=2. Cloud backends
    /// whose API no longer accepts sampling parameters ignore it.
    pub temperature: f32,
    /// If true, the turn must be a tool call: a grammar-constrained (local) backend only admits
    /// tool calls and the [`NO_TOOL`] escape for this turn, no answer text. Backends that cannot
    /// constrain their output (cloud) ignore it. Default false.
    pub require_tool_call: bool,
    /// Seed of the random sampler for this turn (used by local backends when `temperature >
    /// 0`); `None` = the backend's own seed (for `jouleon-llm`'s local backend
    /// `LocalOptions::seed`, default [`DEFAULT_SEED`]). Lets the eval repeat a prompt with
    /// several seeds. Backends without a seeded sampler (cloud) ignore it. Default `None`.
    pub seed: Option<u32>,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_tokens: 1024,
            temperature: 0.2,
            require_tool_call: false,
            seed: None,
        }
    }
}

/// Default seed of the random sampler of local backends (`jouleon-llm`'s `LocalOptions::seed`)
/// and base seed of the assistant eval (`assistant::eval`, seeds base + 0, 1, ...). The bytes
/// spell "JOUL".
pub const DEFAULT_SEED: u32 = 0x4A4F_554C;

/// Name of the pseudo tool call a backend returns when [`GenerateOptions::require_tool_call`] is
/// set and the model finds no suitable tool. Its arguments are `{"reason": "<text>"}`. It is
/// never executed; the assistant loop answers with a short hint instead. Not a real tool and not
/// part of the MCP tool list.
pub const NO_TOOL: &str = "no_suitable_tool";

/// Errors of an [`LlmBackend`].
#[derive(Debug, Clone, PartialEq)]
pub enum LlmError {
    /// The `on_token` callback returned `false`.
    Cancelled,
    /// The model file could not be loaded (missing, not GGUF, out of memory).
    ModelLoad(String),
    /// The conversation does not fit into the model's context window.
    ContextOverflow { needed_tokens: usize, n_ctx: usize },
    /// Network or HTTP error of a cloud backend (message without the API key).
    Network(String),
    /// The cloud backend was used without the user's explicit opt-in or without an API key.
    NotAuthorised(String),
    /// Any other backend failure, including output that cannot be parsed as a turn.
    Backend(String),
}

impl std::fmt::Display for LlmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LlmError::Cancelled => write!(f, "cancelled"),
            LlmError::ModelLoad(m) => write!(f, "model could not be loaded: {m}"),
            LlmError::ContextOverflow {
                needed_tokens,
                n_ctx,
            } => write!(
                f,
                "conversation needs {needed_tokens} tokens, context window is {n_ctx}"
            ),
            LlmError::Network(m) => write!(f, "network error: {m}"),
            LlmError::NotAuthorised(m) => write!(f, "not authorised: {m}"),
            LlmError::Backend(m) => write!(f, "backend error: {m}"),
        }
    }
}

impl std::error::Error for LlmError {}

/// A picture for [`LlmBackend::next_turn_with_picture`]. It leaves the device with a backend that
/// is not local: the caller needs the user's consent for this picture and removes data that does
/// not belong to it (camera data, position).
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Picture {
    /// `image/png` or `image/jpeg`.
    pub media_type: String,
    /// The file content.
    pub data: Vec<u8>,
    /// Width, px.
    pub width: u32,
    /// Height, px.
    pub height: u32,
}

impl Picture {
    /// A picture from the content of its file; `width` and `height` in px.
    pub fn new(media_type: impl Into<String>, data: Vec<u8>, width: u32, height: u32) -> Self {
        Self {
            media_type: media_type.into(),
            data,
            width,
            height,
        }
    }
}

impl std::fmt::Debug for Picture {
    /// Without the content.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Picture({}, {} x {} px, {} bytes)",
            self.media_type,
            self.width,
            self.height,
            self.data.len()
        )
    }
}

/// A language model provider (local or cloud).
///
/// Implementations live in `jouleon-llm`; tests use scripted backends. A backend only produces
/// text and tool calls: it never executes tools and never computes physics.
pub trait LlmBackend: Send {
    /// Name shown in the UI, e.g. "local: qwen2.5-3b-instruct-q4_k_m" or "cloud: claude (opt-in)".
    fn name(&self) -> &str;
    /// True if no data leaves the device.
    fn is_local(&self) -> bool;
    /// Generates the next turn for the conversation, given the available tools.
    ///
    /// `on_token` receives the visible text as it is generated (may be called zero times by
    /// backends that do not stream); returning `false` cancels with [`LlmError::Cancelled`].
    fn next_turn(
        &mut self,
        messages: &[ChatMessage],
        tools: &[tools::ToolSpec],
        options: &GenerateOptions,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<ModelTurn, LlmError>;

    /// Length in tokens (count) of the prompt of the last [`LlmBackend::next_turn`] call, as the
    /// backend's tokenizer counts it (also when that call failed with
    /// [`LlmError::ContextOverflow`]); `None` before the first call or when the backend does not
    /// count tokens (the default). The eval reports it to size the context window.
    fn last_prompt_tokens(&self) -> Option<usize> {
        None
    }

    /// True if [`LlmBackend::next_turn_with_picture`] works. Default: false.
    fn reads_pictures(&self) -> bool {
        false
    }

    /// Like [`LlmBackend::next_turn`] with a picture that belongs to the first [`Role::User`]
    /// message; every turn of such a conversation passes the same picture. The default is an
    /// error, see [`LlmBackend::reads_pictures`].
    fn next_turn_with_picture(
        &mut self,
        _picture: &Picture,
        _messages: &[ChatMessage],
        _tools: &[tools::ToolSpec],
        _options: &GenerateOptions,
        _on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<ModelTurn, LlmError> {
        Err(LlmError::Backend(format!(
            "{} cannot read pictures",
            self.name()
        )))
    }
}
