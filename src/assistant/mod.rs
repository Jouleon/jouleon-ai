//! The built-in assistant (strategy §7, task P6-AI-01): a backend-independent conversation loop
//! that lets a language model call the [`tools`] and checks that every number in
//! its answer comes from a tool result or from the user.
//!
//! One user message is answered by [`Assistant::run_turn`]:
//!
//! 1. ask the backend for the next turn ([`LlmBackend::next_turn`]), streaming its text as
//!    [`AssistantEvent::Token`];
//! 2. if the turn has tool calls, run each with [`tools::call`] (only tools of the configured
//!    [`ToolSet`]), report [`AssistantEvent::ToolCallStarted`] / [`AssistantEvent::ToolCallFinished`],
//!    append the (possibly truncated) results and go to 1;
//! 3. a turn without tool calls is the answer: the [`guard`] lists its untraceable numbers and
//!    [`AssistantEvent::Answer`] reports both.
//!
//! The loop stops with an error after [`AssistantConfig::max_steps`] model turns, on a backend
//! error, or when cancelled (observer returns `false`, or [`CancelHandle::cancel`] from another
//! thread). The assistant is `Send`, synchronous and has no global state, so the FFI layer can
//! run it on a worker thread.

pub mod eval;
pub mod guard;
mod prompts;
mod schema;
mod scripted;
mod toolset;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde_json::{json, Value};

pub use guard::UnverifiedNumber;
pub use prompts::{Language, SYSTEM_PROMPT_DE, SYSTEM_PROMPT_EN};
pub use scripted::{ScriptLog, ScriptedBackend, ScriptedRequest, ScriptedTurn, TurnFn};
pub use toolset::{ToolSet, COMPACT_TOOLS};

use crate::tools::{self, ToolSpec};
use crate::{ChatMessage, GenerateOptions, LlmBackend, LlmError, Role, ToolCall};

/// Default [`AssistantConfig::max_steps`]: model turns per user message.
pub const DEFAULT_MAX_STEPS: usize = 8;

/// Settings of an [`Assistant`].
#[derive(Debug, Clone, PartialEq)]
pub struct AssistantConfig {
    /// Language of the system prompt.
    pub language: Language,
    /// Tools offered to the model.
    pub tool_set: ToolSet,
    /// Maximum number of model turns for one user message (count, >= 1). Every turn that
    /// requests tools uses one step; the answer needs one more.
    pub max_steps: usize,
    /// Maximum length of one tool result in the conversation, in characters (Unicode scalar
    /// values, >= 200). Longer results are shortened ([`shorten_tool_result`]: long arrays
    /// first, then a hard cut) and marked, so a small context window is not filled by one long
    /// result. The events and [`AssistantAnswer::tool_calls`] carry the full result.
    pub max_tool_result_chars: usize,
    /// Sampling options for every model turn.
    pub generate: GenerateOptions,
}

impl AssistantConfig {
    /// For small local models: [`ToolSet::Compact`], tool results cut at 3 000 characters,
    /// at most 1 024 tokens per turn.
    pub fn local(language: Language) -> Self {
        Self {
            language,
            tool_set: ToolSet::Compact,
            max_steps: DEFAULT_MAX_STEPS,
            max_tool_result_chars: 3_000,
            generate: GenerateOptions::default(),
        }
    }

    /// For cloud and large models: [`ToolSet::Full`], tool results cut at 20 000 characters,
    /// at most 4 096 tokens per turn.
    pub fn cloud(language: Language) -> Self {
        Self {
            language,
            tool_set: ToolSet::Full,
            max_steps: DEFAULT_MAX_STEPS,
            max_tool_result_chars: 20_000,
            generate: GenerateOptions {
                max_tokens: 4096,
                ..GenerateOptions::default()
            },
        }
    }
}

impl Default for AssistantConfig {
    /// [`AssistantConfig::local`] in English.
    fn default() -> Self {
        Self::local(Language::English)
    }
}

/// One executed tool call.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCallRecord {
    /// Call id from the model ([`ToolCall::id`]).
    pub id: String,
    /// Tool name.
    pub name: String,
    /// Arguments as the model gave them.
    pub arguments: Value,
    /// The tool's JSON result, or its error message (also for a tool outside the tool set).
    pub result: Result<Value, String>,
}

/// Why [`Assistant::run_turn`] gave no answer.
#[derive(Debug, Clone, PartialEq)]
pub enum AssistantError {
    /// Cancelled by the observer or a [`CancelHandle`].
    Cancelled,
    /// The model still requested tools after this many turns.
    StepLimit {
        /// The configured [`AssistantConfig::max_steps`].
        max_steps: usize,
    },
    /// The backend failed.
    Backend(LlmError),
}

impl std::fmt::Display for AssistantError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AssistantError::Cancelled => write!(f, "cancelled"),
            AssistantError::StepLimit { max_steps } => write!(
                f,
                "no answer after {max_steps} model turns (step limit); ask a narrower question"
            ),
            AssistantError::Backend(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for AssistantError {}

/// Progress of [`Assistant::run_turn`], for the UI.
#[derive(Debug, Clone, PartialEq)]
pub enum AssistantEvent {
    /// Visible model text as it is generated (all turns, including text next to tool calls).
    Token(String),
    /// A tool call is about to run.
    ToolCallStarted {
        /// Call id from the model.
        id: String,
        /// Tool name.
        name: String,
        /// Arguments as the model gave them.
        arguments: Value,
    },
    /// A tool call finished.
    ToolCallFinished {
        /// Call id from the model.
        id: String,
        /// Tool name.
        name: String,
        /// Full JSON result, or the tool's error message.
        result: Result<Value, String>,
    },
    /// The final answer and its numbers that no tool result or user message supports.
    ///
    /// The marking is best effort: the [`guard`] compares values, units and rounding but cannot
    /// prove a number right. Percentages and small integers (0 to 10, years) are treated
    /// leniently, a made-up value can pass when it is close to an unrelated tool value of the
    /// same unit, and an unusual number format can be marked although it is correct. The UI
    /// should say so next to the marks; unmarked numbers are not verified, only not suspicious.
    Answer {
        /// Answer text of the last model turn.
        text: String,
        /// Untraceable numbers, to be marked in the UI (see [`guard`]; best effort).
        unverified_numbers: Vec<UnverifiedNumber>,
    },
    /// The turn ended without an answer.
    Error(AssistantError),
}

/// Result of [`Assistant::run_turn`].
#[derive(Debug, Clone, PartialEq)]
pub struct AssistantAnswer {
    /// Answer text of the last model turn.
    pub text: String,
    /// Untraceable numbers in `text` (see [`guard`]).
    pub unverified_numbers: Vec<UnverifiedNumber>,
    /// Tool calls of this user message, in execution order.
    pub tool_calls: Vec<ToolCallRecord>,
    /// Model turns used (count, 1..=max_steps).
    pub steps: usize,
}

/// Cancels a running [`Assistant::run_turn`] from another thread. Cheap to clone.
///
/// The loop checks the flag before every model turn, for every streamed token and before every
/// tool call; a tool that is already running finishes first. [`Assistant::run_turn`] clears the
/// flag when it starts.
#[derive(Debug, Clone, Default)]
pub struct CancelHandle(Arc<AtomicBool>);

impl CancelHandle {
    /// Requests cancellation.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    /// True if cancellation was requested.
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }

    fn reset(&self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// The assistant: a backend, a conversation and the loop that runs tools for the model.
pub struct Assistant {
    backend: Box<dyn LlmBackend>,
    config: AssistantConfig,
    specs: Vec<ToolSpec>,
    messages: Vec<ChatMessage>,
    cancel: CancelHandle,
}

impl Assistant {
    /// A new conversation with `backend`; starts with the system prompt of `config.language`.
    pub fn new(backend: Box<dyn LlmBackend>, config: AssistantConfig) -> Self {
        let specs = config.tool_set.specs();
        let mut a = Self {
            backend,
            config,
            specs,
            messages: Vec::new(),
            cancel: CancelHandle::default(),
        };
        a.reset();
        a
    }

    /// The backend's display name ([`LlmBackend::name`]).
    pub fn backend_name(&self) -> &str {
        self.backend.name()
    }

    /// True if no data leaves the device ([`LlmBackend::is_local`]).
    pub fn is_local(&self) -> bool {
        self.backend.is_local()
    }

    /// The settings.
    pub fn config(&self) -> &AssistantConfig {
        &self.config
    }

    /// The tools offered to the model.
    pub fn tool_specs(&self) -> &[ToolSpec] {
        &self.specs
    }

    /// The conversation so far, starting with the system message.
    pub fn messages(&self) -> &[ChatMessage] {
        &self.messages
    }

    /// A handle that cancels the running turn from another thread.
    pub fn cancel_handle(&self) -> CancelHandle {
        self.cancel.clone()
    }

    /// Clears the conversation (keeps the backend and the settings).
    pub fn reset(&mut self) {
        self.messages = vec![ChatMessage::text(
            Role::System,
            self.config.language.system_prompt(),
        )];
    }

    /// Changes the language and starts a new conversation with its system prompt.
    pub fn set_language(&mut self, language: Language) {
        self.config.language = language;
        self.reset();
    }

    /// Answers one user message; see the [module docs](self) for the loop.
    ///
    /// `observer` receives every [`AssistantEvent`]; returning `false` from it cancels the turn
    /// (its return value for `Answer` and `Error` is ignored). On success the user message, the
    /// model turns and the tool results stay in the conversation. On error the conversation is
    /// rolled back to before the user message, so it never ends with unanswered tool calls,
    /// and an [`AssistantEvent::Error`] is sent.
    pub fn run_turn(
        &mut self,
        user_text: &str,
        observer: &mut dyn FnMut(AssistantEvent) -> bool,
    ) -> Result<AssistantAnswer, AssistantError> {
        self.cancel.reset();
        let rollback = self.messages.len();
        let result = self.run_steps(user_text, observer);
        match result {
            Ok(answer) => {
                observer(AssistantEvent::Answer {
                    text: answer.text.clone(),
                    unverified_numbers: answer.unverified_numbers.clone(),
                });
                Ok(answer)
            }
            Err(e) => {
                self.messages.truncate(rollback);
                observer(AssistantEvent::Error(e.clone()));
                Err(e)
            }
        }
    }

    fn run_steps(
        &mut self,
        user_text: &str,
        observer: &mut dyn FnMut(AssistantEvent) -> bool,
    ) -> Result<AssistantAnswer, AssistantError> {
        self.messages
            .push(ChatMessage::text(Role::User, user_text.to_string()));
        let mut records = Vec::new();
        for step in 1..=self.config.max_steps.max(1) {
            if self.cancel.is_cancelled() {
                return Err(AssistantError::Cancelled);
            }
            let cancel = &self.cancel;
            let turn = self
                .backend
                .next_turn(
                    &self.messages,
                    &self.specs,
                    &self.config.generate,
                    &mut |t: &str| {
                        if cancel.is_cancelled() || !observer(AssistantEvent::Token(t.to_string()))
                        {
                            cancel.cancel();
                            return false;
                        }
                        true
                    },
                )
                .map_err(|e| match e {
                    LlmError::Cancelled => AssistantError::Cancelled,
                    e => AssistantError::Backend(e),
                })?;
            if self.cancel.is_cancelled() {
                return Err(AssistantError::Cancelled);
            }
            self.messages.push(ChatMessage {
                role: Role::Assistant,
                content: turn.text.clone(),
                tool_calls: turn.tool_calls.clone(),
                tool_call_id: None,
                raw: turn.raw.clone(),
            });
            if turn.tool_calls.is_empty() {
                let unverified_numbers = self.check_numbers(&turn.text);
                return Ok(AssistantAnswer {
                    text: turn.text,
                    unverified_numbers,
                    tool_calls: records,
                    steps: step,
                });
            }
            for call in turn.tool_calls {
                let record = self.execute(call, observer)?;
                let content = match &record.result {
                    Ok(v) => v.clone(),
                    Err(e) => json!({ "error": e }),
                };
                self.messages.push(ChatMessage {
                    role: Role::Tool,
                    content: shorten_tool_result(&content, self.config.max_tool_result_chars),
                    tool_calls: Vec::new(),
                    tool_call_id: Some(record.id.clone()),
                    raw: None,
                });
                records.push(record);
            }
        }
        Err(AssistantError::StepLimit {
            max_steps: self.config.max_steps.max(1),
        })
    }

    /// Runs one tool call (if it is in the tool set) and reports it to the observer.
    fn execute(
        &self,
        call: ToolCall,
        observer: &mut dyn FnMut(AssistantEvent) -> bool,
    ) -> Result<ToolCallRecord, AssistantError> {
        if self.cancel.is_cancelled()
            || !observer(AssistantEvent::ToolCallStarted {
                id: call.id.clone(),
                name: call.name.clone(),
                arguments: call.arguments.clone(),
            })
        {
            return Err(AssistantError::Cancelled);
        }
        let result = if self.specs.iter().any(|s| s.name == call.name) {
            tools::call(&call.name, &call.arguments)
        } else {
            let names: Vec<&str> = self.specs.iter().map(|s| s.name).collect();
            Err(format!(
                "tool {} is not available here; available tools: {}",
                call.name,
                names.join(", ")
            ))
        };
        let record = ToolCallRecord {
            id: call.id,
            name: call.name,
            arguments: call.arguments,
            result,
        };
        if !observer(AssistantEvent::ToolCallFinished {
            id: record.id.clone(),
            name: record.name.clone(),
            result: record.result.clone(),
        }) {
            self.cancel.cancel();
            return Err(AssistantError::Cancelled);
        }
        Ok(record)
    }

    /// Guard over the whole conversation: tool results as the model saw them, user messages.
    fn check_numbers(&self, answer: &str) -> Vec<UnverifiedNumber> {
        let of = |role: Role| -> Vec<&str> {
            self.messages
                .iter()
                .filter(|m| m.role == role)
                .map(|m| m.content.as_str())
                .collect()
        };
        guard::check(answer, &of(Role::Tool), &of(Role::User))
    }
}

/// Smallest accepted [`AssistantConfig::max_tool_result_chars`].
const MIN_TOOL_RESULT_CHARS: usize = 200;

/// Array lengths tried by [`shorten_tool_result`], longest first.
const ARRAY_KEEP: [usize; 5] = [32, 16, 8, 4, 2];

/// The JSON text of a tool result for the conversation, at most `max_chars` characters (at
/// least 200).
///
/// A result that fits is returned unchanged (compact JSON). Otherwise long arrays are shortened
/// first, keeping valid JSON: an array with more than n elements keeps its first n and gets a
/// last string element `"... k more items (truncated by Jouleon)"`, with n = 32, 16, 8, 4, 2
/// until the text fits. If even that is too long, the text is cut by
/// [`truncate_tool_result`].
pub fn shorten_tool_result(result: &Value, max_chars: usize) -> String {
    let max_chars = max_chars.max(MIN_TOOL_RESULT_CHARS);
    let text = result.to_string();
    if text.chars().count() <= max_chars {
        return text;
    }
    for keep in ARRAY_KEEP {
        let short = shorten_arrays(result, keep).to_string();
        if short.chars().count() <= max_chars {
            return short;
        }
    }
    truncate_tool_result(
        &shorten_arrays(result, ARRAY_KEEP[ARRAY_KEEP.len() - 1]).to_string(),
        max_chars,
    )
}

/// `v` with every array longer than `keep` cut to `keep` elements plus a marker string.
fn shorten_arrays(v: &Value, keep: usize) -> Value {
    match v {
        Value::Array(a) => {
            let mut out: Vec<Value> = a
                .iter()
                .take(keep)
                .map(|x| shorten_arrays(x, keep))
                .collect();
            if a.len() > keep {
                out.push(Value::String(format!(
                    "... {} more items (truncated by Jouleon)",
                    a.len() - keep
                )));
            }
            Value::Array(out)
        }
        Value::Object(o) => Value::Object(
            o.iter()
                .map(|(k, x)| (k.clone(), shorten_arrays(x, keep)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// Cuts `content` to at most `max_chars` characters (at least 200) including a note that says
/// how much was left out. Unchanged if it fits.
pub fn truncate_tool_result(content: &str, max_chars: usize) -> String {
    let max_chars = max_chars.max(MIN_TOOL_RESULT_CHARS);
    let total = content.chars().count();
    if total <= max_chars {
        return content.to_string();
    }
    // The note is ASCII and shorter than 160 characters.
    let keep = max_chars - 160;
    let cut: String = content.chars().take(keep).collect();
    format!(
        "{cut} ... [truncated by Jouleon: {keep} of {total} characters shown; \
         call the tool with fewer points or ask a narrower question]"
    )
}

#[cfg(test)]
mod tests;
