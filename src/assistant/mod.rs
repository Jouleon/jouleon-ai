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
//! Safeguards for small local models:
//!
//! - With [`AssistantConfig::require_first_tool_call`] the first model turn after the user
//!   message must be a tool call ([`GenerateOptions::require_tool_call`]). If the model reports
//!   that no tool fits ([`crate::NO_TOOL`]), the loop answers with a short hint
//!   ([`Language::no_tool_answer`]) instead of letting the model answer from memory.
//! - After a failed tool call the next turn must again be a tool call (at most [`MAX_REPAIRS`]
//!   times per message), so the model repairs its arguments with the hint of
//!   [`tool_error_hint`] instead of answering with the error. If it reports no suitable tool in
//!   such a turn, it is asked again without the constraint and answers from what it has.
//! - An answer that presents a tool result although no tool was called for this message
//!   ([`looks_like_invented_tool_result`]) is discarded ([`AssistantEvent::Retry`]); the model
//!   is asked once more with a hint, then the turn fails with
//!   [`AssistantError::InventedToolResult`].
//!
//! **Project context** ([`Assistant::set_project`], task V1-AI-01): a session can hold the
//! project open in the app. `validate_project` / `evaluate_project` then use it when the model
//! leaves out `project` (their schema marks it optional), `list_components` / `get_component`
//! also see the components embedded in it, a bounded summary
//! ([`context::project_summary`]) is appended to the system prompt, and the guard accepts
//! numbers quoted from the project.
//!
//! The loop stops with an error after [`AssistantConfig::max_steps`] model turns, on a backend
//! error, or when cancelled (observer returns `false`, or [`CancelHandle::cancel`] from another
//! thread). The assistant is `Send`, synchronous and has no global state, so the FFI layer can
//! run it on a worker thread.

pub mod context;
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

use crate::tools::{self, ToolContext, ToolSpec};
use crate::{ChatMessage, GenerateOptions, LlmBackend, LlmError, Role, ToolCall, NO_TOOL};

/// With [`AssistantConfig::require_first_tool_call`], the turn after a failed tool call must
/// again call a tool (or report that none fits), at most this many times per user message.
pub const MAX_REPAIRS: usize = 2;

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
    /// Sampling options for every model turn ([`GenerateOptions::require_tool_call`] is set by
    /// the loop, see `require_first_tool_call`).
    pub generate: GenerateOptions,
    /// If true, the first model turn after each user message must call a tool (or report that
    /// none fits); see the [module docs](self). True for [`AssistantConfig::local`]: small models
    /// otherwise tend to answer from memory with made-up numbers.
    pub require_first_tool_call: bool,
}

impl AssistantConfig {
    /// For small local models: [`ToolSet::Compact`], tool results cut at 3 000 characters,
    /// at most 1 024 tokens per turn, first turn must call a tool.
    pub fn local(language: Language) -> Self {
        Self {
            language,
            tool_set: ToolSet::Compact,
            max_steps: DEFAULT_MAX_STEPS,
            max_tool_result_chars: 3_000,
            generate: GenerateOptions::default(),
            require_first_tool_call: true,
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
            require_first_tool_call: false,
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
    /// The model presented a tool result without calling a tool, also after a hint.
    InventedToolResult,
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
            AssistantError::InventedToolResult => write!(
                f,
                "the model wrote a tool result without calling a tool; answer discarded"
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
    /// The text streamed for the last model turn is discarded (it presented a tool result
    /// without a tool call); the model is asked again. The UI should remove that text.
    Retry {
        /// Why the text was discarded, for logs.
        reason: String,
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
    context: ToolContext,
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
            context: ToolContext::default(),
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

    /// Clears the conversation (keeps the backend, the settings and the open project).
    pub fn reset(&mut self) {
        self.messages = vec![ChatMessage::text(Role::System, self.system_prompt())];
    }

    /// The system prompt: the one of the language, plus the project summary when a project
    /// is open.
    fn system_prompt(&self) -> String {
        let base = self.config.language.system_prompt();
        match context::project_summary(&self.context, self.config.language) {
            Some(summary) => format!("{base}\n\n{summary}"),
            None => base.to_string(),
        }
    }

    /// Sets (or with `None` clears) the project open in the app, the JSON object of a
    /// `.jouleon` file as the app would save it. The conversation is kept; its system message
    /// gets the new project summary, and later tool calls use the new project (see the
    /// [module docs](self)).
    ///
    /// Fails, leaving the previous project in place, if `project` is not a JSON object or its
    /// embedded `components` section is malformed. The project itself is checked by the tools
    /// when the model calls them (a tool error then names the problem).
    pub fn set_project(&mut self, project: Option<Value>) -> Result<(), String> {
        let (context, specs) = match project {
            Some(p) => (
                ToolContext::with_project(p)?,
                context::specs_with_project(self.config.tool_set.specs()),
            ),
            None => (ToolContext::default(), self.config.tool_set.specs()),
        };
        self.context = context;
        self.specs = specs;
        let prompt = self.system_prompt();
        match self.messages.first_mut() {
            Some(m) if m.role == Role::System => m.content = prompt,
            _ => self
                .messages
                .insert(0, ChatMessage::text(Role::System, prompt)),
        }
        Ok(())
    }

    /// The open project, if one is set ([`Assistant::set_project`]).
    pub fn project(&self) -> Option<&Value> {
        self.context.project.as_ref()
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
        let mut require_tool = self.config.require_first_tool_call && !self.specs.is_empty();
        let mut retried = false;
        let mut repairs = 0;
        for step in 1..=self.config.max_steps.max(1) {
            if self.cancel.is_cancelled() {
                return Err(AssistantError::Cancelled);
            }
            let options = GenerateOptions {
                require_tool_call: require_tool,
                ..self.config.generate
            };
            require_tool = false;
            let cancel = &self.cancel;
            let turn = self
                .backend
                .next_turn(&self.messages, &self.specs, &options, &mut |t: &str| {
                    if cancel.is_cancelled() || !observer(AssistantEvent::Token(t.to_string())) {
                        cancel.cancel();
                        return false;
                    }
                    true
                })
                .map_err(|e| match e {
                    LlmError::Cancelled => AssistantError::Cancelled,
                    e => AssistantError::Backend(e),
                })?;
            if self.cancel.is_cancelled() {
                return Err(AssistantError::Cancelled);
            }
            if let Some(no_tool) = turn.tool_calls.iter().find(|c| c.name == NO_TOOL) {
                if !records.is_empty() {
                    // After tool calls (a repair turn) "no tool" means the model gives up on
                    // repairing: let it answer from the results and errors it has.
                    continue;
                }
                let reason = no_tool.arguments["reason"].as_str().unwrap_or_default();
                let text = self.config.language.no_tool_answer(reason);
                self.messages
                    .push(ChatMessage::text(Role::Assistant, text.clone()));
                let unverified_numbers = self.check_numbers(&text);
                return Ok(AssistantAnswer {
                    text,
                    unverified_numbers,
                    tool_calls: records,
                    steps: step,
                });
            }
            if turn.tool_calls.is_empty()
                && records.is_empty()
                && looks_like_invented_tool_result(&turn.text)
            {
                if retried {
                    return Err(AssistantError::InventedToolResult);
                }
                retried = true;
                if !observer(AssistantEvent::Retry {
                    reason: "tool result without a tool call".into(),
                }) {
                    return Err(AssistantError::Cancelled);
                }
                self.messages.push(ChatMessage::text(
                    Role::User,
                    self.config.language.invented_tool_result_hint(),
                ));
                require_tool = self.config.require_first_tool_call && !self.specs.is_empty();
                continue;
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
            let mut failed = false;
            for call in turn.tool_calls {
                let record = self.execute(call, observer)?;
                failed |= record.result.is_err();
                let content = match &record.result {
                    Ok(v) => v.clone(),
                    Err(e) => match self
                        .specs
                        .iter()
                        .find(|s| s.name == record.name)
                        .and_then(|s| tool_error_hint(s, e))
                    {
                        Some(hint) => json!({ "error": e, "hint": hint }),
                        None => json!({ "error": e }),
                    },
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
            // A failed call usually has a fixable argument (the hint says which): make the model
            // repair it instead of answering with the error, at most MAX_REPAIRS times.
            if failed && repairs < MAX_REPAIRS && self.config.require_first_tool_call {
                repairs += 1;
                require_tool = true;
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
            tools::call_with(&call.name, &call.arguments, &self.context)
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

    /// Guard over the whole conversation: tool results as the model saw them, user messages,
    /// and the open project (read like a tool result: dimensions from its keys).
    fn check_numbers(&self, answer: &str) -> Vec<UnverifiedNumber> {
        let of = |role: Role| -> Vec<&str> {
            self.messages
                .iter()
                .filter(|m| m.role == role)
                .map(|m| m.content.as_str())
                .collect()
        };
        let project = self.context.project.as_ref().map(Value::to_string);
        let mut sources = of(Role::Tool);
        sources.extend(project.as_deref());
        guard::check(answer, &sources, &of(Role::User))
    }
}

/// A hint for the model after the tool error `error` of `spec`, or `None` if there is nothing
/// to add. The tool error stays as it is (the user sees it unchanged); the hint only helps the
/// model to repair its call:
///
/// - `<path>: missing number|object|string: <key>`: what `<path>.<key>` is (its description
///   from the input schema, with the unit) and how to add it;
/// - `give [either] <a> or <b>, not both`: pass only one of the two.
pub fn tool_error_hint(spec: &ToolSpec, error: &str) -> Option<String> {
    for kind in ["missing number: ", "missing object: ", "missing string: "] {
        let Some(at) = error.find(kind) else { continue };
        let key: String = error[at + kind.len()..]
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if key.is_empty() {
            return None;
        }
        // "geometry: missing number: r_return" -> path "geometry"; "coils[2]: ..." -> "coils".
        let path = error[..at]
            .trim_end_matches([' ', ':'])
            .rsplit([' ', ':'])
            .next()
            .unwrap_or("")
            .split('[')
            .next()
            .unwrap_or("")
            .to_string();
        let parent = if path.is_empty() {
            Some(&spec.input_schema)
        } else {
            find_property(&spec.input_schema, &path)
        };
        let description = parent
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.get(&key))
            .or_else(|| find_property(&spec.input_schema, &key))
            .and_then(|p| p.get("description"))
            .and_then(Value::as_str);
        let target = if path.is_empty() {
            "the arguments".to_string()
        } else {
            format!("\"{path}\"")
        };
        let what = match description {
            Some(d) => format!(" ({d})"),
            None => String::new(),
        };
        let name = if path.is_empty() {
            key.clone()
        } else {
            format!("{path}.{key}")
        };
        return Some(format!(
            "{name} is required here{what}. Call {tool} again with all arguments and add \
             \"{key}\": <value> to {target}; take the value from the user's message (SI units) \
             or ask the user for it.",
            tool = spec.name
        ));
    }
    let at = error.find(", not both")?;
    let head = error[..at].rsplit("give ").next()?;
    let head = head.strip_prefix("either ").unwrap_or(head);
    let (a, b) = head.split_once(" or ")?;
    Some(format!(
        "Pass only one of {a} and {b}: keep the one the user's message gives values for, leave \
         the other out, and call {tool} again.",
        tool = spec.name
    ))
}

/// The first schema of a property named `name` anywhere in `schema` (depth first).
fn find_property<'a>(schema: &'a Value, name: &str) -> Option<&'a Value> {
    match schema {
        Value::Object(o) => {
            if let Some(p) = o.get("properties").and_then(|p| p.get(name)) {
                return Some(p);
            }
            o.values().find_map(|v| find_property(v, name))
        }
        Value::Array(a) => a.iter().find_map(|v| find_property(v, name)),
        _ => None,
    }
}

/// True if an answer `text` presents itself as a tool result or as raw tool output: it mentions
/// a "tool result" (English or German wording, any case) or starts with a JSON object or array.
/// Only meaningful for an answer of a user message for which no tool was called.
pub fn looks_like_invented_tool_result(text: &str) -> bool {
    let lower = text.to_lowercase();
    let t = lower.trim_start();
    t.starts_with('{')
        || t.starts_with('[')
        || [
            "tool result",
            "tool-result",
            "tool output",
            "tool-ergebnis",
            "toolergebnis",
            "werkzeugergebnis",
            "werkzeug-ergebnis",
            "ergebnis des tools",
            "ergebnis des werkzeugs",
        ]
        .iter()
        .any(|k| lower.contains(k))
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
