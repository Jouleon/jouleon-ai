//! Earlier turns of a conversation (jouleon/jouleon#382): restoring a saved one, and trimming a
//! long one so that the next question still fits the model.
//!
//! The user keeps seeing the whole conversation; only the copy that the model gets is trimmed,
//! the oldest turn first: first its tool calls and results go and question and answer stay,
//! then the whole turn. The numbers of what was taken out stay known to the
//! [`guard`](super::guard), so an answer that quotes an earlier result is not flagged because
//! the result has left the conversation.

use super::{truncate_tool_result, Assistant, ToolSet};
use crate::{ChatMessage, Role};

/// Characters of earlier turns that a [`ToolSet::Compact`] conversation keeps: about 1 700
/// tokens next to the tool texts and the project in the 12 288 tokens of the local backend.
pub const COMPACT_HISTORY_CHARS: usize = 6_000;

/// Characters of earlier turns that a [`ToolSet::Full`] conversation keeps, about 50 000 tokens.
pub const FULL_HISTORY_CHARS: usize = 200_000;

/// Characters per token of JSON and German text, for the estimate of a small context window. On
/// the low side of the usual 3.5 to 4 for such text; no tokenizer of the platform model is known.
const CHARS_PER_TOKEN: f64 = 3.5;
/// Characters of the reply format in front of the tools (`jouleon-llm`, `protocol::instructions`).
const REPLY_FORMAT_CHARS: usize = 700;
/// Characters around one tool in the list (heading, "Input schema:").
const TOOL_FRAME_CHARS: usize = 25;
/// Characters around one message (role, "Tool result for ... (...):").
const MESSAGE_FRAME_CHARS: usize = 60;

/// One earlier turn of a saved conversation ([`Assistant::restore`]).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PastTurn {
    /// The user's message.
    pub user: String,
    /// The answer as shown; empty for a turn that ended without one (it is left out).
    pub answer: String,
    /// The JSON results of the turn's tool calls: sources of the numbers of later answers, not
    /// shown to the model again.
    pub tool_results: Vec<String>,
}

impl Assistant {
    /// Starts a new conversation that continues `turns` (oldest first), e.g. a saved one after
    /// a restart, or the visible one after a change of model or language. Backend, settings,
    /// project and app host stay. Turns that do not fit the model are left out when the next
    /// message is sent.
    pub fn restore(&mut self, turns: &[PastTurn]) {
        self.reset();
        for t in turns {
            for r in &t.tool_results {
                self.archive.push((Role::Tool, r.clone()));
            }
            if t.answer.trim().is_empty() {
                continue;
            }
            self.turn_starts.push(self.messages.len());
            self.messages
                .push(ChatMessage::text(Role::User, t.user.clone()));
            self.messages
                .push(ChatMessage::text(Role::Assistant, t.answer.clone()));
        }
    }

    /// Characters of earlier turns that the model gets at most (default
    /// [`COMPACT_HISTORY_CHARS`] or [`FULL_HISTORY_CHARS`], by the tool set).
    pub fn set_history_limit(&mut self, chars: usize) {
        self.history_limit = chars;
    }

    /// Trims the earlier turns to the limit.
    pub(super) fn trim_history(&mut self) {
        let end = self.messages.len();
        while self.history_chars(end) > self.history_limit && self.shorten_history() {}
    }

    /// Shortens the conversation until the next model turn fits a small context window
    /// ([`Assistant::fit_context`]): first the earlier turns, then the tool results of the running
    /// turn, the oldest first and the newest last. Without a small window nothing happens.
    pub(super) fn make_room(&mut self) {
        let Some(tokens) = self.small_context else {
            return;
        };
        let reply = self.config.generate.max_tokens;
        let limit = (f64::from(tokens.saturating_sub(reply)) * CHARS_PER_TOKEN) as usize;
        while self.prompt_chars() > limit && self.shorten_history() {}
        for i in self.finished.max(1)..self.messages.len() {
            if self.prompt_chars() <= limit {
                return;
            }
            let m = &mut self.messages[i];
            if m.role != Role::Tool {
                continue;
            }
            let short = truncate_tool_result(&m.content, 0);
            if short != m.content {
                let full = std::mem::replace(&mut m.content, short);
                self.archive.push((Role::Tool, full));
            }
        }
    }

    /// Characters of the whole prompt as a model without native tool calls gets it: system
    /// message, reply format, tools and conversation.
    fn prompt_chars(&self) -> usize {
        let tools: usize = self
            .specs
            .iter()
            .map(|s| {
                s.name.len()
                    + s.description.chars().count()
                    + s.client_input_schema().to_string().chars().count()
                    + TOOL_FRAME_CHARS
            })
            .sum();
        let end = self.messages.len();
        let frames = end * MESSAGE_FRAME_CHARS;
        let system = self
            .messages
            .first()
            .map_or(0, |m| m.content.chars().count());
        system + REPLY_FORMAT_CHARS + tools + self.history_chars(end) + frames
    }

    /// Characters of the messages after the system message and before `end`.
    fn history_chars(&self, end: usize) -> usize {
        let end = end.min(self.messages.len());
        self.messages[1.min(end)..end]
            .iter()
            .map(|m| {
                let calls: usize = m
                    .tool_calls
                    .iter()
                    .map(|c| c.name.len() + c.arguments.to_string().len())
                    .sum();
                m.content.chars().count() + calls
            })
            .sum()
    }

    /// One step of trimming; `false` if there is nothing earlier left. `turn_starts` holds the
    /// finished turns only, so the running one is never touched.
    pub(super) fn shorten_history(&mut self) -> bool {
        let ends: Vec<usize> = self.turn_starts[..]
            .iter()
            .skip(1)
            .copied()
            .chain([self.finished])
            .collect();
        // The oldest turn with tool traffic keeps its question and its answer.
        for (k, (&start, &end)) in self.turn_starts.iter().zip(&ends).enumerate() {
            if end - start <= 2 {
                continue;
            }
            let answer = self.messages[end - 1].content.clone();
            let question = self.messages[start].clone();
            let short = [question, ChatMessage::text(Role::Assistant, answer)];
            let removed: Vec<ChatMessage> = self.messages.splice(start..end, short).collect();
            self.keep_sources(&removed[1..]);
            self.moved(k + 1, end - start - 2);
            return true;
        }
        let Some(&end) = ends.first().filter(|_| !self.turn_starts.is_empty()) else {
            return false;
        };
        let start = self.turn_starts.remove(0);
        let removed: Vec<ChatMessage> = self.messages.drain(start..end).collect();
        self.keep_sources(&removed);
        self.moved(0, end - start);
        true
    }

    /// The turns from `first` on, and the end of the finished ones, moved `by` messages forward.
    fn moved(&mut self, first: usize, by: usize) {
        for s in &mut self.turn_starts[first..] {
            *s -= by;
        }
        self.finished -= by;
    }

    fn keep_sources(&mut self, removed: &[ChatMessage]) {
        self.archive.extend(
            removed
                .iter()
                .filter(|m| matches!(m.role, Role::Tool | Role::User))
                .map(|m| (m.role, m.content.clone())),
        );
    }
}

/// The default of [`Assistant::set_history_limit`].
pub(super) fn default_limit(tool_set: ToolSet) -> usize {
    match tool_set {
        ToolSet::Compact => COMPACT_HISTORY_CHARS,
        ToolSet::Full => FULL_HISTORY_CHARS,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::assistant::{AssistantConfig, ScriptedBackend, ScriptedTurn};
    use crate::{LlmBackend, LlmError};

    fn contents(a: &Assistant) -> Vec<&str> {
        a.messages()[1..]
            .iter()
            .map(|m| m.content.as_str())
            .collect()
    }

    fn assistant(turns: Vec<ScriptedTurn>) -> Assistant {
        let backend: Box<dyn LlmBackend> = Box::new(ScriptedBackend::new(turns));
        Assistant::new(
            backend,
            AssistantConfig::cloud(super::super::Language::English),
        )
    }

    fn list_and_answer(answer: &str) -> Vec<ScriptedTurn> {
        vec![
            ScriptedTurn::call("get_component", json!({ "id": "example-si-100v" })),
            ScriptedTurn::text(answer),
        ]
    }

    #[test]
    fn tool_traffic_goes_first_then_whole_turns() {
        let mut turns = list_and_answer("First answer.");
        turns.extend(list_and_answer("Second answer."));
        turns.push(ScriptedTurn::text("Third answer."));
        let mut a = assistant(turns);
        a.run_turn("One?", &mut |_| true).unwrap();
        a.run_turn("Two?", &mut |_| true).unwrap();
        assert_eq!(a.messages().len(), 1 + 4 + 4);
        assert!(a.shorten_history());
        assert_eq!(contents(&a)[..3], ["One?", "First answer.", "Two?"]);
        assert_eq!(a.messages().len(), 1 + 2 + 4);
        assert!(a.shorten_history());
        assert_eq!(
            contents(&a),
            ["One?", "First answer.", "Two?", "Second answer."]
        );
        assert!(a.shorten_history());
        assert_eq!(contents(&a), ["Two?", "Second answer."]);
        a.run_turn("Three?", &mut |_| true).unwrap();
        assert_eq!(
            contents(&a),
            ["Two?", "Second answer.", "Three?", "Third answer."]
        );
        assert!(a.shorten_history() && a.shorten_history());
        assert!(!a.shorten_history());
        assert_eq!(a.messages().len(), 1);
    }

    /// The limit is applied before a turn; numbers of a result that has left the conversation
    /// are still traceable.
    #[test]
    fn a_long_conversation_is_trimmed_and_stays_traceable() {
        let mut turns = list_and_answer("Noted.");
        turns.push(ScriptedTurn::text("R_DS(on) was 4 mΩ, not 7.77 mΩ."));
        let mut a = assistant(turns);
        a.set_history_limit(50);
        a.run_turn("Show example-si-100v", &mut |_| true).unwrap();
        let r = &a.messages()[3].content;
        let r_on = serde_json::from_str::<serde_json::Value>(r).unwrap();
        assert!(r_on.to_string().contains("0.004"), "{r_on}");
        let answer = a.run_turn("And R_DS(on)?", &mut |_| true).unwrap();
        assert_eq!(contents(&a)[..2], ["Show example-si-100v", "Noted."]);
        let flagged: Vec<&str> = answer
            .unverified_numbers
            .iter()
            .map(|n| n.text.as_str())
            .collect();
        assert_eq!(flagged.len(), 1, "{flagged:?}");
        assert!(flagged[0].contains("7.77"));
    }

    #[test]
    fn a_saved_conversation_goes_on() {
        let backend = ScriptedBackend::new(vec![ScriptedTurn::text("It was 12.5 W.")]);
        let log = backend.log();
        let mut a = Assistant::new(
            Box::new(backend),
            AssistantConfig::cloud(super::super::Language::English),
        );
        a.restore(&[
            PastTurn {
                user: "Losses?".into(),
                answer: "They are in the table.".into(),
                tool_results: vec![json!({ "total_loss_w": 12.5 }).to_string()],
            },
            PastTurn {
                user: "Cancelled".into(),
                ..PastTurn::default()
            },
        ]);
        let answer = a.run_turn("How much?", &mut |_| true).unwrap();
        assert!(answer.unverified_numbers.is_empty());
        let sent = &log.lock().unwrap()[0].messages;
        let roles: Vec<Role> = sent.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            [Role::System, Role::User, Role::Assistant, Role::User]
        );
        a.reset();
        assert_eq!(a.messages().len(), 1);
        assert!(!a.shorten_history());
    }

    /// A backend that reports an overflow gets the conversation again, one step shorter.
    #[test]
    fn an_overflow_drops_the_oldest_turns() {
        let overflow = || {
            ScriptedTurn::Error(LlmError::ContextOverflow {
                needed_tokens: 13_000,
                n_ctx: 12_288,
            })
        };
        let past = |n: usize| PastTurn {
            user: format!("Question {n}"),
            answer: format!("Answer {n}"),
            tool_results: Vec::new(),
        };
        let mut a = assistant(vec![overflow(), ScriptedTurn::text("Here.")]);
        a.restore(&[past(1), past(2)]);
        a.run_turn("Now?", &mut |_| true).unwrap();
        assert_eq!(contents(&a), ["Question 2", "Answer 2", "Now?", "Here."]);
        // Nothing left to drop: the error is reported and the conversation is kept.
        let mut a = assistant(vec![overflow(), overflow()]);
        a.restore(&[past(1)]);
        assert!(a.run_turn("Now?", &mut |_| true).is_err());
        assert_eq!(a.messages().len(), 1);
    }
}
