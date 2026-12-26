//! Backend for text-only models that the operating system provides (feature independent).
//!
//! Some platforms offer an on-device model only through their own API, outside the Rust process:
//! on Android, Gemini Nano through AICore and the ML Kit GenAI Prompt API (V11-AND-02). Such a
//! model takes a system instruction and one prompt and returns text; it has neither native tool
//! calling nor a grammar. [`PromptedBackend`] adapts it to [`LlmBackend`] with the JSON reply
//! protocol of [`crate::protocol`]: the conversation is rendered into a [`PromptRequest`], the
//! caller-supplied `generate` function runs the platform model, and [`protocol::parse_turn`]
//! reads the reply. The conversation loop, the tools and the number guard stay in `jouleon-ai`;
//! the platform model only chooses tools and words.
//!
//! The same adapter serves the desktop "Claude subscription" access (issue #341): the app runs
//! the user's own, signed-in Claude Code CLI (`claude -p`) as `generate`. That model is not on
//! the device, so it is built with [`PromptedBackend::remote`] and reports
//! [`LlmBackend::is_local`] `false`.

use jouleon_ai::tools::ToolSpec;
use jouleon_ai::{ChatMessage, GenerateOptions, LlmBackend, LlmError, ModelTurn, Picture};

use crate::protocol;

/// One generation request for a platform model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptRequest {
    /// System instruction: the assistant's system prompt plus the reply format and the tool list
    /// ([`protocol::instructions`]).
    pub system: String,
    /// The conversation so far as plain text, ending with `Assistant:` (see [`render_prompt`]).
    pub prompt: String,
    /// Upper bound on generated tokens.
    pub max_tokens: u32,
}

/// Generates the reply text for one [`PromptRequest`]; `Err` carries a user-facing message.
pub type GenerateFn = dyn FnMut(&PromptRequest) -> Result<String, String> + Send;

/// Like [`GenerateFn`], with a picture that goes to the model in front of the prompt.
pub type PictureFn = dyn FnMut(&PromptRequest, &Picture) -> Result<String, String> + Send;

/// [`LlmBackend`] around a platform model reached through `generate`.
pub struct PromptedBackend {
    name: String,
    generate: Box<GenerateFn>,
    read_picture: Option<Box<PictureFn>>,
    local: bool,
}

impl PromptedBackend {
    /// `name` is shown in the UI (e.g. `"local: Gemini Nano (Android AICore)"`); the backend
    /// counts as local (no data leaves the device).
    pub fn new(name: impl Into<String>, generate: Box<GenerateFn>) -> Self {
        Self {
            name: name.into(),
            generate,
            read_picture: None,
            local: true,
        }
    }

    /// The backend with `read_picture` for turns with a picture
    /// ([`LlmBackend::next_turn_with_picture`]).
    pub fn with_pictures(mut self, read_picture: Box<PictureFn>) -> Self {
        self.read_picture = Some(read_picture);
        self
    }

    /// Like [`PromptedBackend::new`], for a model that runs off the device (the user's Claude
    /// Code CLI, which sends the conversation to Anthropic): [`LlmBackend::is_local`] is
    /// `false`. The caller must have the user's cloud consent before building it.
    pub fn remote(name: impl Into<String>, generate: Box<GenerateFn>) -> Self {
        Self {
            local: false,
            ..Self::new(name, generate)
        }
    }
}

/// Renders the conversation for a model that takes one system instruction and one prompt.
///
/// Uses [`protocol::render_conversation`] (tool calls as the protocol JSON, tool results as user
/// messages) and writes the turns as `User:` / `Assistant:` paragraphs, ending with an open
/// `Assistant:` turn.
pub fn render_prompt(
    messages: &[ChatMessage],
    tools: &[ToolSpec],
    max_tokens: u32,
) -> PromptRequest {
    let rendered = protocol::render_conversation(messages, tools);
    let mut system = String::new();
    let mut prompt = String::new();
    for m in rendered {
        match m.role {
            "system" => system = m.content,
            role => {
                let label = if role == "assistant" {
                    "Assistant"
                } else {
                    "User"
                };
                prompt.push_str(label);
                prompt.push_str(":\n");
                prompt.push_str(&m.content);
                prompt.push_str("\n\n");
            }
        }
    }
    prompt.push_str("Assistant:\n");
    PromptRequest {
        system,
        prompt,
        max_tokens,
    }
}

/// Reads a platform model's reply. Platform models have no grammar, so a reply that is not the
/// protocol JSON is taken as a plain answer, unless a tool call is required in this turn (then it
/// is an error, and the assistant loop reports it).
pub fn parse_reply(
    text: &str,
    first_id: usize,
    require_tool_call: bool,
) -> Result<ModelTurn, LlmError> {
    match protocol::parse_turn(text, first_id) {
        Ok(turn) => Ok(turn),
        Err(e) if require_tool_call || text.trim().is_empty() => Err(LlmError::Backend(e)),
        Err(_) => Ok(ModelTurn {
            text: text.trim().to_string(),
            tool_calls: Vec::new(),
            raw: None,
        }),
    }
}

impl LlmBackend for PromptedBackend {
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
        let request = render_prompt(messages, tools, options.max_tokens);
        let text = (self.generate)(&request).map_err(LlmError::Backend)?;
        finish(&text, messages, options, on_token)
    }

    fn reads_pictures(&self) -> bool {
        self.read_picture.is_some()
    }

    fn next_turn_with_picture(
        &mut self,
        picture: &Picture,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        options: &GenerateOptions,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<ModelTurn, LlmError> {
        let Some(read) = &mut self.read_picture else {
            return Err(LlmError::Backend(format!(
                "{} cannot read pictures",
                self.name
            )));
        };
        let request = render_prompt(messages, tools, options.max_tokens);
        let text = read(&request, picture).map_err(LlmError::Backend)?;
        finish(&text, messages, options, on_token)
    }
}

/// The turn in the reply `text` to `messages`.
fn finish(
    text: &str,
    messages: &[ChatMessage],
    options: &GenerateOptions,
    on_token: &mut dyn FnMut(&str) -> bool,
) -> Result<ModelTurn, LlmError> {
    let turn = parse_reply(
        text,
        protocol::tool_calls_so_far(messages) + 1,
        options.require_tool_call,
    )?;
    if !turn.text.is_empty() && !on_token(&turn.text) {
        return Err(LlmError::Cancelled);
    }
    Ok(turn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jouleon_ai::{Role, ToolCall};
    use serde_json::json;

    fn msg(role: Role, content: &str) -> ChatMessage {
        ChatMessage {
            role,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            raw: None,
        }
    }

    #[test]
    fn prompt_has_system_instructions_and_ends_with_open_assistant_turn() {
        let messages = vec![
            msg(Role::System, "You are Jouleon."),
            msg(Role::User, "Losses of the buck?"),
        ];
        let r = render_prompt(&messages, &[], 512);
        assert!(r.system.starts_with("You are Jouleon."));
        assert!(r.system.contains("Reply with exactly one JSON object"));
        assert_eq!(r.prompt, "User:\nLosses of the buck?\n\nAssistant:\n");
        assert_eq!(r.max_tokens, 512);
    }

    #[test]
    fn tool_call_and_result_are_rendered_in_the_protocol_format() {
        let mut call = msg(Role::Assistant, "");
        call.tool_calls = vec![ToolCall {
            id: "call_1".into(),
            name: "list_components".into(),
            arguments: json!({}),
        }];
        let mut result = msg(Role::Tool, "[\"example-mosfet\"]");
        result.tool_call_id = Some("call_1".into());
        let messages = vec![msg(Role::User, "Parts?"), call, result];
        let r = render_prompt(&messages, &[], 256);
        assert_eq!(
            r.prompt,
            "User:\nParts?\n\nAssistant:\n{\"arguments\":{},\"tool\":\"list_components\"}\n\n\
             User:\nTool result for call_1 (list_components):\n[\"example-mosfet\"]\n\n\
             Assistant:\n"
        );
    }

    #[test]
    fn replies_in_code_fences_and_plain_text_are_read() {
        let t = parse_reply(
            "```json\n{\"tool\": \"list_components\", \"arguments\": {}}\n```",
            3,
            true,
        )
        .unwrap();
        assert_eq!(t.tool_calls[0].name, "list_components");
        assert_eq!(t.tool_calls[0].id, "call_3");
        let t = parse_reply("Hallo! Wie kann ich helfen?", 1, false).unwrap();
        assert_eq!(t.text, "Hallo! Wie kann ich helfen?");
        assert!(parse_reply("Hallo!", 1, true).is_err());
        assert!(parse_reply("  ", 1, false).is_err());
    }

    #[test]
    fn backend_streams_the_answer_and_counts_tool_ids() {
        let mut seen = Vec::new();
        let mut backend = PromptedBackend::new(
            "local: test",
            Box::new(|r: &PromptRequest| {
                assert!(r.prompt.ends_with("Assistant:\n"));
                Ok("{\"answer\": \"42 W laut Werkzeug\"}".to_string())
            }),
        );
        assert!(backend.is_local());
        let turn = backend
            .next_turn(
                &[msg(Role::User, "?")],
                &[],
                &GenerateOptions::default(),
                &mut |t| {
                    seen.push(t.to_string());
                    true
                },
            )
            .unwrap();
        assert_eq!(turn.text, "42 W laut Werkzeug");
        assert_eq!(seen, vec!["42 W laut Werkzeug".to_string()]);
        let cancelled = backend.next_turn(
            &[msg(Role::User, "?")],
            &[],
            &GenerateOptions::default(),
            &mut |_| false,
        );
        assert!(matches!(cancelled, Err(LlmError::Cancelled)));
    }

    #[test]
    fn a_picture_goes_to_its_own_function() {
        let picture = Picture {
            media_type: "image/png".into(),
            data: vec![1, 2, 3],
            width: 4,
            height: 3,
        };
        let generate = |_: &PromptRequest| -> Result<String, String> { panic!("no picture") };
        let read = |b: &mut PromptedBackend| {
            b.next_turn_with_picture(
                &picture,
                &[msg(Role::User, "What is it?")],
                &[],
                &GenerateOptions::default(),
                &mut |_| true,
            )
        };
        let mut blind = PromptedBackend::remote("cloud: test", Box::new(generate));
        assert!(!blind.reads_pictures());
        assert!(read(&mut blind).is_err());
        let mut sees = blind.with_pictures(Box::new(|r: &PromptRequest, p: &Picture| {
            assert_eq!(p.data, [1, 2, 3]);
            assert!(r.prompt.contains("What is it?"));
            Ok("{\"answer\": \"a buck\"}".into())
        }));
        assert!(sees.reads_pictures());
        assert_eq!(read(&mut sees).unwrap().text, "a buck");
    }

    #[test]
    fn remote_backend_is_not_local() {
        let backend =
            PromptedBackend::remote("cloud: test", Box::new(|_: &PromptRequest| Ok("x".into())));
        assert!(!backend.is_local());
        assert_eq!(backend.name(), "cloud: test");
    }

    #[test]
    fn platform_errors_are_backend_errors() {
        let mut backend = PromptedBackend::new(
            "local: test",
            Box::new(|_: &PromptRequest| Err("AICore busy".into())),
        );
        let e = backend
            .next_turn(
                &[msg(Role::User, "?")],
                &[],
                &GenerateOptions::default(),
                &mut |_| true,
            )
            .unwrap_err();
        assert_eq!(e, LlmError::Backend("AICore busy".into()));
    }

    /// A window of 4 000 tokens is never exceeded, by the text that really goes to the model: long
    /// questions, several tool calls per turn, several turns. The platform reports no overflow.
    #[test]
    fn a_small_window_is_never_exceeded() {
        use jouleon_ai::app_actions::{AppAction, AppHost, HeadlessApp};
        use jouleon_ai::assistant::{Assistant, AssistantConfig, Language};
        use std::sync::{Arc, Mutex};

        const TOKENS: u32 = 4_000;
        let app = Arc::new(HeadlessApp::new(None));
        let new = AppAction::parse("app_new_project", &json!({ "template": "b6" })).unwrap();
        app.run(new).unwrap();
        let sizes = Arc::new(Mutex::new(Vec::new()));
        let log = sizes.clone();
        let mut calls = 0;
        let generate = move |r: &PromptRequest| {
            let chars = r.system.chars().count() + r.prompt.chars().count();
            log.lock()
                .unwrap()
                .push(chars as f64 / 3.5 + f64::from(r.max_tokens));
            calls += 1;
            Ok(match calls % 4 {
                1 => json!({ "tool": "app_change_project", "arguments": { "changes": [
                    { "parameter": "f_sw", "value": 1e4 + f64::from(calls) } ] } }),
                2 => json!({ "tool": "app_calculate", "arguments": {} }),
                3 => json!({ "tool": "evaluate_project", "arguments": {} }),
                _ => json!({ "answer": "Fertig, die Verluste stehen in den Ergebnissen. ".repeat(6) }),
            }
            .to_string())
        };
        let backend = PromptedBackend::new("local: test", Box::new(generate));
        let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::German));
        a.set_project(app.project()).unwrap();
        a.set_app_host(Some(app.clone()));
        a.fit_context(TOKENS);
        for _ in 0..4 {
            let question = "Stelle die Schaltfrequenz ein und rechne bitte. ".repeat(4);
            let answer = a.run_turn(&question, &mut |_| true).unwrap();
            assert_eq!(answer.tool_calls.len(), 3);
            assert!(answer.tool_calls.iter().all(|c| c.result.is_ok()));
        }
        let sizes = sizes.lock().unwrap();
        assert_eq!(sizes.len(), 16);
        let largest = sizes.iter().copied().fold(0.0, f64::max);
        assert!(largest <= f64::from(TOKENS), "{sizes:?}");
    }
}
