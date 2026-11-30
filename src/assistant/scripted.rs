//! [`ScriptedBackend`]: an [`LlmBackend`] that plays back prepared turns. A test helper, public
//! so that other crates (FFI, CLI, app tests) can drive the assistant without a model.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::tools::ToolSpec;
use crate::{ChatMessage, GenerateOptions, LlmBackend, LlmError, ModelTurn, ToolCall};

/// A turn function: computes the turn from the conversation so far (e.g. to quote a tool
/// result).
pub type TurnFn = Box<dyn FnMut(&[ChatMessage]) -> ModelTurn + Send>;

/// One prepared reply of a [`ScriptedBackend`].
pub enum ScriptedTurn {
    /// Return this turn; its text is streamed word by word through `on_token`.
    Turn(ModelTurn),
    /// Compute the turn from the messages, then stream it like [`ScriptedTurn::Turn`].
    Dynamic(TurnFn),
    /// Fail with this error.
    Error(LlmError),
}

impl ScriptedTurn {
    /// A final answer without tool calls.
    pub fn text(text: impl Into<String>) -> Self {
        ScriptedTurn::Turn(ModelTurn {
            text: text.into(),
            ..ModelTurn::default()
        })
    }

    /// One tool call with id `call_<name>` and no text.
    pub fn call(name: &str, arguments: Value) -> Self {
        Self::calls(vec![(name, arguments)])
    }

    /// Several tool calls in one turn, ids `call_<name>_<index>`.
    pub fn calls(calls: Vec<(&str, Value)>) -> Self {
        ScriptedTurn::Turn(ModelTurn {
            tool_calls: calls
                .into_iter()
                .enumerate()
                .map(|(i, (name, arguments))| ToolCall {
                    id: format!("call_{name}_{i}"),
                    name: name.to_string(),
                    arguments,
                })
                .collect(),
            ..ModelTurn::default()
        })
    }

    /// A turn computed from the conversation.
    pub fn dynamic(f: impl FnMut(&[ChatMessage]) -> ModelTurn + Send + 'static) -> Self {
        ScriptedTurn::Dynamic(Box::new(f))
    }
}

/// What a [`ScriptedBackend`] received in one `next_turn` call.
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptedRequest {
    /// The conversation as passed to the backend.
    pub messages: Vec<ChatMessage>,
    /// Names of the offered tools.
    pub tools: Vec<String>,
    /// The sampling options of the call.
    pub options: GenerateOptions,
}

/// Shared log of the requests a [`ScriptedBackend`] received; stays readable after the backend
/// is moved into an assistant.
pub type ScriptLog = Arc<Mutex<Vec<ScriptedRequest>>>;

/// A test backend that returns prepared [`ScriptedTurn`]s in order and records every request.
///
/// It never runs a model and never computes anything; when the script is used up it fails with
/// [`LlmError::Backend`]. Text is streamed through `on_token` one word at a time, so token
/// events and cancellation can be tested.
pub struct ScriptedBackend {
    name: String,
    local: bool,
    turns: VecDeque<ScriptedTurn>,
    log: ScriptLog,
}

impl ScriptedBackend {
    /// A local backend named `"scripted"` that plays `turns`.
    pub fn new(turns: Vec<ScriptedTurn>) -> Self {
        Self {
            name: "scripted".to_string(),
            local: true,
            turns: turns.into(),
            log: ScriptLog::default(),
        }
    }

    /// Sets whether the backend reports itself as local ([`LlmBackend::is_local`]).
    pub fn with_local(mut self, local: bool) -> Self {
        self.local = local;
        self
    }

    /// Handle to the request log.
    pub fn log(&self) -> ScriptLog {
        Arc::clone(&self.log)
    }
}

impl LlmBackend for ScriptedBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn is_local(&self) -> bool {
        self.local
    }

    fn next_turn(
        &mut self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        options: &GenerateOptions,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<ModelTurn, LlmError> {
        if let Ok(mut log) = self.log.lock() {
            log.push(ScriptedRequest {
                messages: messages.to_vec(),
                tools: tools.iter().map(|t| t.name.to_string()).collect(),
                options: *options,
            });
        }
        let turn = match self.turns.pop_front() {
            None => return Err(LlmError::Backend("script exhausted".to_string())),
            Some(ScriptedTurn::Error(e)) => return Err(e),
            Some(ScriptedTurn::Turn(t)) => t,
            Some(ScriptedTurn::Dynamic(mut f)) => f(messages),
        };
        for piece in turn.text.split_inclusive(' ') {
            if !on_token(piece) {
                return Err(LlmError::Cancelled);
            }
        }
        Ok(turn)
    }
}
