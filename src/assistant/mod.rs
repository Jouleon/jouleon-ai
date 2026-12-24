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
//! - If that "no tool fits" reply names, as a whole word (any case), a tool the model is
//!   offered ([`named_tool`]), the reply is discarded once per user message
//!   ([`AssistantEvent::Retry`]), a hint ([`Language::named_tool_hint`]) is added and the next
//!   turn must again be a tool call or [`crate::NO_TOOL`]. The hint is a question with an
//!   exit (call the tool if it answers the question, otherwise report again that no tool
//!   fits), because a correct refusal can name a tool too ("buck_losses only models a buck,
//!   not a flyback"); the forced grammar of a local backend still admits `no_tool`, so the
//!   exit stays reachable. A second refusal is answered as above. This one-shot re-ask has
//!   its own budget (see the budget below): it needs a turn before any tool record of the
//!   message.
//! - If the user message contains a Jouleon project as JSON ([`contains_project_json`]) and a
//!   tool of [`context::PROJECT_TOOLS`] is offered, a hint ([`Language::pasted_project_hint`])
//!   follows the user message before the first model turn: pass the project unchanged as
//!   `project` to the offered project tool that fits the question (it lists them with their
//!   purpose and orders none), instead of copying its values into a tool without `project`.
//!   The model's calls are never rewritten. A hint up
//!   front costs no extra model turn, unlike discarding a wrong first call, and the model
//!   would see the same hint in that second turn.
//! - After a failed tool call the next turn must again be a tool call (at most [`MAX_REPAIRS`]
//!   times per message), so the model repairs its arguments with the hint of
//!   [`tool_error_hint`] instead of answering with the error. If it reports no suitable tool in
//!   such a turn, it is asked again without the constraint and answers from what it has.
//! - If the model is about to answer (a turn without tool calls) while a call of this message
//!   to an offered tool failed and no later call of the same tool succeeded
//!   ([`unrepaired_failure`]), the answer is discarded once per user message
//!   ([`AssistantEvent::Retry`]), a hint ([`Language::failed_call_hint`]: the tool, its error,
//!   correct the arguments with the values of the message and call it again, or say that it
//!   cannot answer) is added and the next turn must be a tool call or [`crate::NO_TOOL`]. A 7B
//!   model left out the Foster network the question gave, got "give exactly one of `cauer` or
//!   `foster`", reported in the forced repair turn that no tool fits and then answered in
//!   prose without numbers (v2.12.0 eval, tj-step). [`crate::NO_TOOL`] in the forced turn
//!   lets it answer from what it has, as in a repair turn; that answer is not asked again.
//! - An answer that presents a tool result although no tool was called for this message
//!   ([`looks_like_invented_tool_result`]) is discarded ([`AssistantEvent::Retry`]); the model
//!   is asked once more with a hint, then the turn fails with
//!   [`AssistantError::InventedToolResult`].
//! - If the model is about to answer (a turn without tool calls) after a successful
//!   `list_components` call of this message listed an id that the user's message names (whole
//!   token, any case) and no call of this message passes as an argument, the loop discards the
//!   answer ([`AssistantEvent::Retry`]), adds a hint ([`Language::fetch_component_hint`]) and
//!   forces the next turn to be a tool call, at most [`MAX_FOLLOW_UPS`] times per message, so
//!   the model fetches the record with `get_component` instead of answering from the list. A
//!   model that lists first and then calls another tool with the id is not interrupted.
//!   Reporting no suitable tool in the forced turn lets it answer from what it has.
//! - If the model is about to answer after a successful, stable `controller_design` of this message
//!   for the own circuit that is open in the app (it has the inductance of the design), without a later call of `app_change_project`, the answer is
//!   discarded once ([`AssistantEvent::Retry`]), a hint ([`Language::apply_design_hint`]: the design is
//!   not in the circuit yet; call `app_change_project` if I asked for it) is added and the next turn
//!   must be a tool call or [`crate::NO_TOOL`], which lets it answer from the design alone. The change
//!   itself still needs the user's consent. Qwen2.5 7B told the user to call the tool (2026-12-24).
//! - **Budget of the re-asks:** each re-ask above (invented tool result, named tool,
//!   `list_components` follow-up, failed call, design not applied) fires at most once per user
//!   message and discards one model turn, so together they add at most five model turns per
//!   message, plus one for each forced turn that the model answers with [`crate::NO_TOOL`] after
//!   it has called tools. The last four need [`AssistantConfig::require_first_tool_call`]; with it a
//!   backend that enforces [`GenerateOptions::require_tool_call`] never returns text in the
//!   forced first turn, so the invented-result re-ask cannot fire and a local model gets at
//!   most four extra turns per message. Repair turns ([`MAX_REPAIRS`]) replace an answer
//!   instead of discarding one. Every turn, discarded or not, counts against
//!   [`AssistantConfig::max_steps`], which bounds the total.
//! - With [`AssistantConfig::engineering_units`] the model sees tool results with SI prefixes
//!   ([`units::engineering`]); events and records keep the raw values.
//!
//! **Project context** ([`Assistant::set_project`], task V1-AI-01): a session can hold the
//! project open in the app. `validate_project` / `evaluate_project` then use it when the model
//! leaves out `project` (their schema marks it optional), `list_components` / `get_component`
//! also see the components embedded in it, a bounded summary
//! ([`context::project_summary`]) is appended to the system prompt, and the guard accepts
//! numbers quoted from the project.
//!
//! **Operating the app** ([`Assistant::set_app_host`], jouleon/jouleon#380): with an
//! [`AppHost`] the model can also open views, calculate, plot, start or open a project, change
//! values and undo ([`crate::app_actions`]). The host runs the action and may ask the user
//! first; its result is the only source for "done", never the text of the model.
//!
//! **Long and saved conversations** ([`Assistant::restore`], jouleon/jouleon#382): earlier turns
//! are trimmed, oldest first, before a message that would not fit the model; see [`PastTurn`].
//!
//! The loop stops with an error after [`AssistantConfig::max_steps`] model turns, on a backend
//! error, or when cancelled (observer returns `false`, or [`CancelHandle::cancel`] from another
//! thread). The assistant is `Send`, synchronous and has no global state, so the FFI layer can
//! run it on a worker thread.

pub mod context;
pub mod eval;
pub mod eval_app;
pub mod guard;
mod history;
mod prompts;
mod schema;
mod scripted;
mod toolset;
pub mod units;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde_json::{json, Value};

pub use guard::UnverifiedNumber;
pub use history::{PastTurn, COMPACT_HISTORY_CHARS, FULL_HISTORY_CHARS};
pub use prompts::{Language, SYSTEM_PROMPT_DE, SYSTEM_PROMPT_EN};
pub use scripted::{ScriptLog, ScriptedBackend, ScriptedRequest, ScriptedTurn, TurnFn};
pub use toolset::{ToolSet, COMPACT_TOOLS, REPLACED_BY_APP, SMALL_CONTEXT_TOOLS};

use crate::app_actions::{is_app_action, AppAction, AppHost};
use crate::tools::{self, ToolContext, ToolSpec};
use crate::{ChatMessage, GenerateOptions, LlmBackend, LlmError, Role, ToolCall, NO_TOOL};

/// With [`AssistantConfig::require_first_tool_call`], the turn after a failed tool call must
/// again call a tool (or report that none fits), at most this many times per user message.
pub const MAX_REPAIRS: usize = 2;

/// With [`AssistantConfig::require_first_tool_call`], at most this many follow-up calls per
/// user message are forced when the model answers after `list_components` named a component of
/// the user's message that was not fetched or used (see the [module docs](self)).
pub const MAX_FOLLOW_UPS: usize = 1;

/// With [`AssistantConfig::require_first_tool_call`], at most this many answers per user
/// message are discarded because a failed tool call was not repaired (see the
/// [module docs](self)): the model is asked to correct the call or to say that the tool cannot
/// answer.
pub const MAX_FAILED_CALL_REASKS: usize = 1;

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
    /// If true, numbers of tool results are shown to the model in engineering units
    /// ([`units::engineering`]: `8.6207e-4` under `r_ohm_per_m` becomes `"862.1 µΩ/m"`), which
    /// small models quote more reliably. Display only: the events and
    /// [`AssistantAnswer::tool_calls`] carry the raw result. True for
    /// [`AssistantConfig::local`], false for [`AssistantConfig::cloud`].
    pub engineering_units: bool,
}

impl AssistantConfig {
    /// For small local models: [`ToolSet::Compact`], tool results cut at 2 000 characters and
    /// shown in engineering units, at most 1 024 tokens per turn, first turn must call a tool.
    pub fn local(language: Language) -> Self {
        Self {
            language,
            tool_set: ToolSet::Compact,
            max_steps: DEFAULT_MAX_STEPS,
            max_tool_result_chars: 2_000,
            generate: GenerateOptions::default(),
            require_first_tool_call: true,
            engineering_units: true,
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
            engineering_units: false,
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
    /// without a tool call, answered from `list_components` without fetching the component
    /// the user named, reported that no tool fits while naming one, or answered while a failed
    /// tool call was not repaired); the model is asked again. The UI should remove that text.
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
    host: Option<Arc<dyn AppHost>>,
    /// Index in `messages` of the user message of every finished turn.
    turn_starts: Vec<usize>,
    /// Length of `messages` after the last finished turn.
    finished: usize,
    /// Tool results and user messages that left the conversation, sources for the guard.
    archive: Vec<(Role, String)>,
    history_limit: usize,
    /// Tokens of a small context window ([`Assistant::fit_context`]).
    small_context: Option<u32>,
}

/// Below this context window in tokens (prompt and reply together) the compact tool set does not
/// fit ([`Assistant::fit_context`]): its text alone is about 7 000 tokens.
pub const SMALL_CONTEXT_TOKENS: u32 = 10_000;

impl Assistant {
    /// A new conversation with `backend`; starts with the system prompt of `config.language`.
    pub fn new(backend: Box<dyn LlmBackend>, config: AssistantConfig) -> Self {
        let specs = config.tool_set.specs();
        let mut a = Self {
            history_limit: history::default_limit(config.tool_set),
            turn_starts: Vec::new(),
            finished: 0,
            archive: Vec::new(),
            backend,
            config,
            specs,
            messages: Vec::new(),
            cancel: CancelHandle::default(),
            context: ToolContext::default(),
            host: None,
            small_context: None,
        };
        a.reset();
        a
    }

    /// Lets the model operate the app: with a `host` the app actions
    /// ([`crate::app_actions::app_specs`]) are offered next to the tools and the system prompt
    /// says how to use them; `None` takes them away again. The conversation is kept.
    ///
    /// The host's project ([`AppHost::project`]) becomes the open project after every action,
    /// so a later tool call of the same turn works with the changed project.
    pub fn set_app_host(&mut self, host: Option<Arc<dyn AppHost>>) {
        self.host = host;
        self.refresh();
    }

    /// Fits the conversation into the backend's context window of `tokens` (prompt and reply
    /// together), e.g. the 4 000 tokens of Gemini Nano on many phones. Below
    /// [`SMALL_CONTEXT_TOKENS`] only the app actions and [`SMALL_CONTEXT_TOOLS`] are offered,
    /// tool results are cut at 800 characters, a reply has at most 512 tokens and earlier turns
    /// keep 1 200 characters. Before every model turn the earlier turns, then the earlier tool
    /// results of the running turn, are shortened until prompt and reply fit by an estimate of
    /// 3.5 characters per token: a platform model does not report an overflow. A larger window
    /// changes nothing. The conversation is kept.
    pub fn fit_context(&mut self, tokens: u32) {
        if tokens >= SMALL_CONTEXT_TOKENS {
            return;
        }
        self.small_context = Some(tokens);
        self.history_limit = self.history_limit.min(1_200);
        let c = &mut self.config;
        c.max_tool_result_chars = c.max_tool_result_chars.min(800);
        c.generate.max_tokens = c.generate.max_tokens.min(512);
        self.refresh();
    }

    /// Rebuilds the offered tools and the system message for the current project and host.
    fn refresh(&mut self) {
        let specs = match self.host {
            Some(_) => self.config.tool_set.specs_with_app(),
            None => self.config.tool_set.specs(),
        };
        let specs = if self.small_context.is_some() {
            specs
                .into_iter()
                .filter(|s| is_app_action(s.name) || SMALL_CONTEXT_TOOLS.contains(&s.name))
                .collect()
        } else {
            specs
        };
        // With an app the list does not depend on whether a project is open: the first project of a
        // conversation would otherwise make a local model evaluate the whole list again.
        self.specs = if self.host.is_some() || self.context.project.is_some() {
            context::specs_with_project(specs)
        } else {
            specs
        };
        let prompt = self.system_prompt();
        match self.messages.first_mut() {
            Some(m) if m.role == Role::System => m.content = prompt,
            _ => self
                .messages
                .insert(0, ChatMessage::text(Role::System, prompt)),
        }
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
        self.turn_starts.clear();
        self.finished = self.messages.len();
        self.archive.clear();
    }

    /// Whether an own circuit is open in the app that the assistant operates.
    fn has_open_circuit(&self) -> bool {
        self.host.is_some()
            && self
                .context
                .project
                .as_ref()
                .is_some_and(|p| p["study"]["type"] == "circuit")
    }

    /// The system prompt: the one of the language, plus the project summary when a project
    /// is open.
    fn system_prompt(&self) -> String {
        let mut prompt = self.config.language.system_prompt().to_string();
        if self.host.is_some() {
            prompt.push_str("\n\n");
            prompt.push_str(self.config.language.app_prompt());
            if self.has_open_circuit() && self.specs.iter().any(|s| s.name == "controller_design") {
                prompt.push('\n');
                prompt.push_str(self.config.language.controller_prompt());
            }
        }
        if let Some(summary) =
            context::summary(&self.context, self.config.language, self.host.is_some())
        {
            prompt.push_str("\n\n");
            prompt.push_str(&summary);
        }
        prompt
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
        self.context = match project {
            Some(p) => ToolContext::with_project(p)?,
            None => ToolContext::default(),
        };
        self.refresh();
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

    /// Sets the sampler seed of later model turns ([`GenerateOptions::seed`]; `None` = the
    /// backend's own seed). The conversation is kept. Used by [`eval::run_repeated`].
    pub fn set_seed(&mut self, seed: Option<u32>) {
        self.config.generate.seed = seed;
    }

    /// Prompt length in tokens of the backend's last model turn
    /// ([`LlmBackend::last_prompt_tokens`]); `None` if the backend does not count tokens.
    /// Within one [`Assistant::run_turn`] the conversation only grows, so after the turn this is
    /// its longest prompt.
    pub fn last_prompt_tokens(&self) -> Option<usize> {
        self.backend.last_prompt_tokens()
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
        self.finished = self.messages.len();
        self.trim_history();
        let result = self.run_steps(user_text, observer);
        match result {
            Ok(answer) => {
                self.turn_starts.push(self.finished);
                self.finished = self.messages.len();
                observer(AssistantEvent::Answer {
                    text: answer.text.clone(),
                    unverified_numbers: answer.unverified_numbers.clone(),
                });
                Ok(answer)
            }
            Err(e) => {
                self.messages.truncate(self.finished);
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
        if self.config.require_first_tool_call && contains_project_json(user_text) {
            let offered: Vec<&str> = self.specs.iter().map(|s| s.name).collect();
            if let Some(hint) = self.config.language.pasted_project_hint(&offered) {
                self.messages.push(ChatMessage::text(Role::User, hint));
            }
        }
        let mut records = Vec::new();
        let mut require_tool = self.config.require_first_tool_call && !self.specs.is_empty();
        let mut retried = false;
        let mut named_tool_retried = false;
        let mut repairs = 0;
        let mut follow_ups = 0;
        let mut failed_call_reasks = 0;
        let mut design_reasked = false;
        for step in 1..=self.config.max_steps.max(1) {
            if self.cancel.is_cancelled() {
                return Err(AssistantError::Cancelled);
            }
            let options = GenerateOptions {
                require_tool_call: require_tool,
                ..self.config.generate
            };
            require_tool = false;
            self.make_room();
            let turn = loop {
                let cancel = &self.cancel;
                let turn = self.backend.next_turn(
                    &self.messages,
                    &self.specs,
                    &options,
                    &mut |t: &str| {
                        if cancel.is_cancelled() || !observer(AssistantEvent::Token(t.to_string()))
                        {
                            cancel.cancel();
                            return false;
                        }
                        true
                    },
                );
                match turn {
                    Ok(turn) => break turn,
                    Err(LlmError::Cancelled) => return Err(AssistantError::Cancelled),
                    // Earlier turns make room (nothing was generated yet).
                    Err(LlmError::ContextOverflow { .. }) if self.shorten_history() => {}
                    Err(e) => return Err(AssistantError::Backend(e)),
                }
            };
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
                // "No tool fits ... we can use the thermal_step_response tool": the model
                // named a tool it is offered. Ask once more before accepting the refusal. The
                // turn is forced, and a forced turn admits NO_TOOL, so the model can still
                // refuse ("buck_losses only models a buck, not a flyback").
                if self.config.require_first_tool_call && !named_tool_retried {
                    if let Some(tool) = named_tool(reason, &self.specs) {
                        named_tool_retried = true;
                        if !observer(AssistantEvent::Retry {
                            reason: format!("no-tool reply that names the tool {tool}"),
                        }) {
                            return Err(AssistantError::Cancelled);
                        }
                        self.messages.push(ChatMessage::text(
                            Role::User,
                            self.config.language.named_tool_hint(&tool),
                        ));
                        require_tool = true;
                        continue;
                    }
                }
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
            // The model is about to answer after it listed the components but neither fetched
            // nor used the one the user named: discard the answer and ask it to call
            // get_component, at most MAX_FOLLOW_UPS times. Only here, so a model that lists
            // first and then calls the tool the question needs (buck_losses with the id) is
            // never interrupted.
            if turn.tool_calls.is_empty()
                && !records.is_empty()
                && follow_ups < MAX_FOLLOW_UPS
                && self.config.require_first_tool_call
            {
                if let Some(id) = unfetched_component(user_text, &records) {
                    follow_ups += 1;
                    if !observer(AssistantEvent::Retry {
                        reason: format!("answer without fetching the listed component {id}"),
                    }) {
                        return Err(AssistantError::Cancelled);
                    }
                    self.messages.push(ChatMessage::text(
                        Role::User,
                        self.config.language.fetch_component_hint(&id),
                    ));
                    require_tool = true;
                    continue;
                }
            }
            // The model is about to answer although a call failed and was not repaired (it
            // may have reported "no tool" in the repair turn): discard the answer and ask it
            // to correct the call, at most MAX_FAILED_CALL_REASKS times. The forced turn still
            // admits NO_TOOL, which lets it answer from what it has.
            if turn.tool_calls.is_empty()
                && failed_call_reasks < MAX_FAILED_CALL_REASKS
                && self.config.require_first_tool_call
            {
                if let Some((tool, error)) = unrepaired_failure(&records, &self.specs) {
                    failed_call_reasks += 1;
                    if !observer(AssistantEvent::Retry {
                        reason: format!("answer after the failed call of {tool}"),
                    }) {
                        return Err(AssistantError::Cancelled);
                    }
                    self.messages.push(ChatMessage::text(
                        Role::User,
                        self.config.language.failed_call_hint(&tool, &error),
                    ));
                    require_tool = true;
                    continue;
                }
            }
            // The model is about to answer with a controller design that it did not put into the
            // open circuit. The forced turn admits NO_TOOL for a user who only asked for gains.
            if turn.tool_calls.is_empty()
                && !design_reasked
                && self.config.require_first_tool_call
                && self.host.is_some()
                && self
                    .context
                    .project
                    .as_ref()
                    .is_some_and(|p| design_not_applied(&records, &self.specs, p))
            {
                design_reasked = true;
                if !observer(AssistantEvent::Retry {
                    reason: "answer with a controller design that is not in the circuit".into(),
                }) {
                    return Err(AssistantError::Cancelled);
                }
                self.messages.push(ChatMessage::text(
                    Role::User,
                    self.config.language.apply_design_hint(),
                ));
                require_tool = true;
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
                let content = if self.config.engineering_units {
                    units::engineering(&content)
                } else {
                    content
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
        &mut self,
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
        let offered = self.specs.iter().any(|s| s.name == call.name);
        let result = if let (true, true, Some(host)) =
            (offered, is_app_action(&call.name), self.host.clone())
        {
            let result = AppAction::parse(&call.name, &call.arguments).and_then(|a| host.run(a));
            if result.is_ok() {
                // A project the tools cannot read stays out of the context; the action itself
                // has happened.
                let _ = self.set_project(host.project());
            }
            // Small models fill in values and parts of their own and then try to repair them.
            result.map_err(|e| match call.arguments.get("values") {
                Some(_) => format!(
                    "{e}. Give only the values the user named and leave out all others; the \
                     template has a value for them"
                ),
                None => e,
            })
        } else if offered {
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
    /// and the open project (read like a tool result: dimensions from its keys). Messages that
    /// were trimmed count as well.
    fn check_numbers(&self, answer: &str) -> Vec<UnverifiedNumber> {
        let of = |role: Role| -> Vec<&str> {
            self.messages
                .iter()
                .filter(|m| m.role == role)
                .map(|m| m.content.as_str())
                .chain(
                    self.archive
                        .iter()
                        .filter(|(r, _)| *r == role)
                        .map(|(_, text)| text.as_str()),
                )
                .collect()
        };
        let project = self.context.project.as_ref().map(Value::to_string);
        let mut sources = of(Role::Tool);
        sources.extend(project.as_deref());
        guard::check(answer, &sources, &of(Role::User))
    }
}

/// The name and error of the last failed call in `records` to a tool of `specs` that no later
/// call of the same tool in `records` repaired (succeeded); `None` if every failed call was
/// repaired or went to a tool that is not offered (calling it again would fail the same way).
/// Calls of other tools in between do not count as a repair.
pub fn unrepaired_failure(
    records: &[ToolCallRecord],
    specs: &[ToolSpec],
) -> Option<(String, String)> {
    records.iter().enumerate().rev().find_map(|(i, r)| {
        let error = r.result.as_ref().err()?;
        let offered = specs.iter().any(|s| s.name == r.name && s.name != NO_TOOL);
        let repaired = records[i + 1..]
            .iter()
            .any(|later| later.name == r.name && later.result.is_ok());
        (offered && !repaired).then(|| (r.name.clone(), error.clone()))
    })
}

/// Whether the last successful `controller_design` in `records` is a stable design for the own
/// circuit of `project` and has no later call of `app_change_project`, which has to be one of the
/// offered `specs`. The check of given gains is no design.
fn design_not_applied(records: &[ToolCallRecord], specs: &[ToolSpec], project: &Value) -> bool {
    let Some((i, design, result)) = records.iter().enumerate().rev().find_map(|(i, r)| {
        let result = r.result.as_ref().ok()?;
        (r.name == "controller_design").then_some((i, r, result))
    }) else {
        return false;
    };
    specs.iter().any(|s| s.name == "app_change_project")
        && !records[i..].iter().any(|r| r.name == "app_change_project")
        && design.arguments.get("kp").is_none_or(Value::is_null)
        && ["full_load", "min_load"]
            .iter()
            .all(|load| result[load]["stable"] == true)
        && tools::controller::is_for_circuit(&design.arguments, project)
}

/// The first component id of a successful `list_components` result in `records` that occurs in
/// `user_text` as a whole token (case-insensitive; a token is delimited by characters other
/// than letters, digits, `-` and `_`) and in the arguments of none of `records`; `None` if there
/// is none. The id is returned as the tool result spells it.
fn unfetched_component(user_text: &str, records: &[ToolCallRecord]) -> Option<String> {
    let user = user_text.to_lowercase();
    let arguments: Vec<String> = records
        .iter()
        .map(|r| r.arguments.to_string().to_lowercase())
        .collect();
    let mut ids = Vec::new();
    for r in records.iter().filter(|r| r.name == "list_components") {
        if let Ok(v) = &r.result {
            collect_ids(v, &mut ids);
        }
    }
    ids.into_iter().find(|id| {
        let lower = id.to_lowercase();
        !lower.is_empty()
            && contains_token(&user, &lower)
            && !arguments.iter().any(|a| a.contains(&lower))
    })
}

/// The string values of every `id` key in `v` (depth first, in order).
fn collect_ids(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::Array(a) => a.iter().for_each(|x| collect_ids(x, out)),
        Value::Object(o) => {
            if let Some(Value::String(id)) = o.get("id") {
                out.push(id.clone());
            }
            o.iter()
                .filter(|(k, _)| k.as_str() != "id")
                .for_each(|(_, x)| collect_ids(x, out));
        }
        _ => {}
    }
}

/// True if `token` occurs in `text` with no letter, digit, `-` or `_` directly before or after.
fn contains_token(text: &str, token: &str) -> bool {
    token_position(text, token).is_some()
}

/// Byte position of the first occurrence of `token` in `text` with no letter, digit, `-` or `_`
/// directly before or after; `None` if there is none.
fn token_position(text: &str, token: &str) -> Option<usize> {
    let joined = |c: char| c.is_alphanumeric() || c == '-' || c == '_';
    text.match_indices(token).map(|(at, _)| at).find(|&at| {
        !text[..at].chars().next_back().is_some_and(joined)
            && !text[at + token.len()..].chars().next().is_some_and(joined)
    })
}

/// The tool of `specs` whose name occurs earliest in `reason` as a whole token (any case; see
/// [`contains_token`]: `thermal_step_responses` or `thermal step response` do not name
/// `thermal_step_response`), as the spec spells it; `None` if `reason` names none. The
/// [`NO_TOOL`] pseudo tool never counts. Used on the reason of a "no tool fits" reply: a model
/// that names a fitting tool there is asked once to call it (see the [module docs](self)).
pub fn named_tool(reason: &str, specs: &[ToolSpec]) -> Option<String> {
    let reason = reason.to_lowercase();
    specs
        .iter()
        .filter(|s| s.name != NO_TOOL && !s.name.is_empty())
        .filter_map(|s| token_position(&reason, &s.name.to_lowercase()).map(|at| (at, s.name)))
        .min_by_key(|(at, _)| *at)
        .map(|(_, name)| name.to_string())
}

/// At most this many `{` positions of one user message are tried by [`contains_project_json`]
/// (bounds the work on text with many unbalanced braces).
const MAX_JSON_STARTS: usize = 64;

/// True if `text` contains a JSON object that looks like a Jouleon project: a JSON value
/// starting at a `{` of `text` parses, and it or an object nested in it has an unsigned integer
/// `format_version` and an object `study`, the two keys every project version requires
/// (`jouleon_io` reads `format_version` first, `Project::study` has no default). Schematic
/// files (`format_version`, no `study`) and other JSON do not count. Deliberately no full
/// validation: a project with an error should still go to `evaluate_project`, whose error
/// names the problem.
pub fn contains_project_json(text: &str) -> bool {
    let mut from = 0;
    for _ in 0..MAX_JSON_STARTS {
        let Some(offset) = text[from..].find('{') else {
            return false;
        };
        let at = from + offset;
        let mut values = serde_json::Deserializer::from_str(&text[at..]).into_iter::<Value>();
        match values.next() {
            Some(Ok(v)) => {
                if has_project_object(&v) {
                    return true;
                }
                // Skip the parsed object; objects nested in it were checked.
                from = at + values.byte_offset().max(1);
            }
            _ => from = at + 1,
        }
    }
    false
}

/// True if `v` or a value nested in it is an object with an unsigned integer `format_version`
/// and an object `study`.
fn has_project_object(v: &Value) -> bool {
    match v {
        Value::Object(o) => {
            (o.get("format_version").is_some_and(Value::is_u64)
                && o.get("study").is_some_and(Value::is_object))
                || o.values().any(has_project_object)
        }
        Value::Array(a) => a.iter().any(has_project_object),
        _ => false,
    }
}

/// A hint for the model after the tool error `error` of `spec`, or `None` if there is nothing
/// to add. The tool error stays as it is (the user sees it unchanged); the hint only helps the
/// model to repair its call:
///
/// - `<path>: missing number|object|string: <key>`: what `<path>.<key>` is (its description
///   from the input schema, with the unit) and how to add it;
/// - `give [either] <a> or <b>, not both`: pass only one of the two;
/// - `give exactly one of <a> or <b>` (keys optionally in backticks): name both keys and pass
///   the one the user's message gives values for (a 7B model left out the Foster network the
///   question gave, v2.12.0 eval, tj-step);
/// - `unknown component: <id>`: take a library id from `list_components`, or pass a Jouleon
///   project from the user's message to `evaluate_project` (a 7B model copied the part ids of
///   a pasted project into `buck_losses`, v2.12.0 eval, project-eval).
pub fn tool_error_hint(spec: &ToolSpec, error: &str) -> Option<String> {
    if let Some(at) = error.find("unknown component: ") {
        let id = error[at + "unknown component: ".len()..].trim();
        return Some(format!(
            "\"{id}\" is not an id of the component library: take one from list_components or \
             ask the user. If the user's message contains a Jouleon project (JSON with \
             format_version, parts, thermal, study), call evaluate_project with that JSON \
             unchanged as project instead of {tool}.",
            tool = spec.name
        ));
    }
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
    if let Some(at) = error.find("give exactly one of ") {
        let list = error[at + "give exactly one of ".len()..].trim_end_matches(['.', ' ']);
        let key = |k: &str| {
            let k = k.trim().trim_matches('`');
            (!k.is_empty()
                && k.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.'))
            .then(|| k.to_string())
        };
        let (a, b) = list.split_once(" or ")?;
        let (a, b) = (key(a)?, key(b)?);
        return Some(format!(
            "Pass exactly one of {a} and {b}: give the one the user's message gives values for, \
             with all its values, and call {tool} again.",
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
