//! Opt-in cloud backend: Anthropic Messages API (feature `cloud`).
//!
//! Cloud use is strictly opt-in: a [`CloudBackend`] can only be built with
//! [`CloudConsent::UserOptedIn`] and a non-empty API key that the user entered. The conversation
//! (including tool results) is sent to the provider, so [`LlmBackend::is_local`] is `false`.
//!
//! Request shape (API version [`ANTHROPIC_VERSION`]):
//!
//! - native tool use (`tools` from the specs, `tool_choice` auto; forced tool choice is
//!   rejected by current models),
//! - adaptive thinking (`thinking: {"type": "adaptive"}`), no sampling parameters
//!   (`temperature`/`top_p` are rejected by current models, so [`GenerateOptions::temperature`]
//!   is ignored),
//! - server-side refusal fallback (`fallbacks: "default"`, beta header [`FALLBACK_BETA`]),
//! - streaming (server-sent events), so `on_token` receives the visible text as it arrives,
//! - a [`Picture`] as a base64 image block in front of the text of the first user message.
//!
//! The assistant content array of every response (thinking blocks with signatures, text,
//! tool_use, fallback markers) is returned in [`ModelTurn::raw`]; the caller stores it in
//! [`ChatMessage::raw`] and it is replayed unchanged as the assistant content on later requests,
//! which the API requires for thinking blocks. Tool results go back as one user message holding
//! all `tool_result` blocks of a turn.
//!
//! The API key is sent only in the `x-api-key` header. It never appears in errors or in `Debug`
//! output.

use base64::Engine as _;
use jouleon_ai::tools::ToolSpec;
use jouleon_ai::{
    ChatMessage, GenerateOptions, LlmBackend, LlmError, ModelTurn, Picture, Role, ToolCall,
};
use serde_json::{json, Map, Value};
use std::io::{BufRead, BufReader, Read};
use std::sync::Arc;
use std::time::Duration;

/// Default model.
pub const DEFAULT_MODEL: &str = "claude-opus-5-5";
/// Default API base URL.
pub const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
/// Value of the `anthropic-version` header.
pub const ANTHROPIC_VERSION: &str = "2026-10-21";
/// Beta header value that enables `fallbacks: "default"`.
pub const FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";

/// The user's decision about sending conversations to the cloud provider.
///
/// The app sets [`CloudConsent::UserOptedIn`] only after the user explicitly enabled the cloud
/// assistant; there is no default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CloudConsent {
    /// The user has not opted in; [`CloudBackend::new`] refuses.
    NotGiven,
    /// The user explicitly enabled the cloud assistant.
    UserOptedIn,
}

/// Settings of the cloud backend.
#[derive(Clone, PartialEq, Eq)]
pub struct CloudOptions {
    /// The user's API key. Never logged; redacted in `Debug`.
    pub api_key: String,
    /// Model id, default [`DEFAULT_MODEL`].
    pub model: String,
    /// API base URL without trailing `/v1/...`, default [`DEFAULT_BASE_URL`].
    pub base_url: String,
    /// Output token limit per request (thinking + text + tool calls), default 16000. The
    /// effective limit is the larger of this and [`GenerateOptions::max_tokens`], because
    /// adaptive thinking needs room beyond the visible reply.
    pub max_tokens: u32,
    /// Timeout for connecting and for each read of the response stream, in s. Default 120.
    pub timeout_s: u64,
}

impl Default for CloudOptions {
    fn default() -> Self {
        Self {
            api_key: String::new(),
            model: DEFAULT_MODEL.into(),
            base_url: DEFAULT_BASE_URL.into(),
            max_tokens: 16000,
            timeout_s: 120,
        }
    }
}

impl std::fmt::Debug for CloudOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CloudOptions")
            .field("api_key", &redacted_key(&self.api_key))
            .field("model", &self.model)
            .field("base_url", &self.base_url)
            .field("max_tokens", &self.max_tokens)
            .field("timeout_s", &self.timeout_s)
            .finish()
    }
}

fn redacted_key(key: &str) -> &'static str {
    if key.is_empty() {
        "<empty>"
    } else {
        "<redacted>"
    }
}

/// Anthropic Messages API backend (opt-in, user's own API key).
pub struct CloudBackend {
    options: CloudOptions,
    agent: ureq::Agent,
    name: String,
}

impl std::fmt::Debug for CloudBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CloudBackend")
            .field("name", &self.name)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl CloudBackend {
    /// Creates the backend.
    ///
    /// Errors: [`LlmError::NotAuthorised`] without [`CloudConsent::UserOptedIn`] or with an
    /// empty API key; [`LlmError::Backend`] for an invalid base URL.
    pub fn new(consent: CloudConsent, options: CloudOptions) -> Result<Self, LlmError> {
        if consent != CloudConsent::UserOptedIn {
            return Err(LlmError::NotAuthorised(
                "the cloud assistant is off; enable it in the settings to send conversations \
                 to the cloud provider"
                    .into(),
            ));
        }
        if options.api_key.trim().is_empty() {
            return Err(LlmError::NotAuthorised("no API key configured".into()));
        }
        // The API key travels in a header, so plain http is only accepted for a local test
        // server on the loopback interface.
        let loopback_http = ["http://127.0.0.1", "http://localhost", "http://[::1]"]
            .iter()
            .any(|p| {
                options.base_url.strip_prefix(p).is_some_and(|rest| {
                    rest.is_empty() || rest.starts_with(':') || rest.starts_with('/')
                })
            });
        if !(options.base_url.starts_with("https://") || loopback_http) {
            return Err(LlmError::Backend(format!(
                "base URL must start with https:// (plain http only for a loopback test server; \
                 got {})",
                options.base_url
            )));
        }
        let timeout = Some(Duration::from_secs(options.timeout_s.max(1)));
        let mut config = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(timeout)
            .timeout_recv_response(timeout)
            .timeout_per_read(timeout)
            // The key travels in `x-api-key`, which ureq would repeat to the target of a
            // redirect (it drops only `Authorization`). The API has no redirects.
            .max_redirects(0)
            .user_agent(concat!("jouleon/", env!("CARGO_PKG_VERSION")));
        if options.base_url.starts_with("https://") {
            config = config.tls_config(tls_config());
        }
        let agent = config.build().new_agent();
        let name = format!("cloud: {} (opt-in)", options.model);
        Ok(Self {
            options,
            agent,
            name,
        })
    }

    /// The JSON request body for a conversation (without `stream`), as sent to `/v1/messages`.
    pub fn request_body(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        options: &GenerateOptions,
    ) -> Value {
        let mut body = Map::new();
        body.insert("model".into(), json!(self.options.model));
        body.insert(
            "max_tokens".into(),
            json!(self.options.max_tokens.max(options.max_tokens)),
        );
        let system: Vec<&str> = messages
            .iter()
            .filter(|m| m.role == Role::System)
            .map(|m| m.content.as_str())
            .collect();
        if !system.is_empty() {
            body.insert("system".into(), json!(system.join("\n\n")));
        }
        body.insert("messages".into(), Value::Array(api_messages(messages)));
        if !tools.is_empty() {
            let tools: Vec<Value> = tools
                .iter()
                .map(|t| {
                    json!({
                        "name": t.name,
                        "description": t.description,
                        "input_schema": t.client_input_schema(),
                    })
                })
                .collect();
            body.insert("tools".into(), Value::Array(tools));
            body.insert("tool_choice".into(), json!({ "type": "auto" }));
        }
        body.insert("thinking".into(), json!({ "type": "adaptive" }));
        body.insert("fallbacks".into(), json!("default"));
        Value::Object(body)
    }

    /// Sends `body` and reads the streamed reply.
    fn send(
        &self,
        mut body: Value,
        max_tokens: u32,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<ModelTurn, LlmError> {
        body["stream"] = json!(true);
        let url = format!(
            "{}/v1/messages",
            self.options.base_url.trim_end_matches('/')
        );
        let response = self
            .agent
            .post(&url)
            .header("x-api-key", self.options.api_key.trim())
            .header("anthropic-version", ANTHROPIC_VERSION)
            .header("anthropic-beta", FALLBACK_BETA)
            .header("content-type", "application/json")
            .header("accept", "text/event-stream")
            .send(body.to_string())
            .map_err(|e| LlmError::Network(self.redact(&e.to_string())))?;
        let status = response.status().as_u16();
        let mut reader = response.into_body().into_reader();
        if (300..400).contains(&status) {
            return Err(LlmError::Network(format!(
                "HTTP {status}: the server redirects to another address, which is not followed; \
                 check the base URL"
            )));
        }
        if status != 200 {
            let mut text = String::new();
            let _ = reader.by_ref().take(64 * 1024).read_to_string(&mut text);
            return Err(http_error(status, &self.redact(&text)));
        }
        let result = read_stream(BufReader::new(reader), on_token)?;
        finish(result, self.options.max_tokens.max(max_tokens)).map_err(|e| match e {
            LlmError::Backend(m) => LlmError::Backend(self.redact(&m)),
            LlmError::Network(m) => LlmError::Network(self.redact(&m)),
            other => other,
        })
    }

    fn redact(&self, s: &str) -> String {
        let key = self.options.api_key.trim();
        if key.is_empty() {
            s.to_string()
        } else {
            s.replace(key, "<redacted>")
        }
    }
}

/// Root certificates of the operating system.
#[cfg(not(target_os = "android"))]
fn native_roots() -> Vec<rustls::pki_types::CertificateDer<'static>> {
    rustls_native_certs::load_native_certs().certs
}

/// Root certificates of Android: the system store (one PEM file per CA) and, from Android 14,
/// the updatable Conscrypt APEX store. Android has no OpenSSL bundle file, so
/// `load_native_certs` finds nothing there (V11-AND-01).
#[cfg(target_os = "android")]
fn native_roots() -> Vec<rustls::pki_types::CertificateDer<'static>> {
    use std::path::Path;
    let mut certs = Vec::new();
    for dir in [
        "/apex/com.android.conscrypt/cacerts",
        "/system/etc/security/cacerts",
    ] {
        let dir = Path::new(dir);
        if dir.is_dir() {
            certs.extend(rustls_native_certs::load_certs_from_paths(None, Some(dir)).certs);
        }
    }
    certs.sort_unstable_by(|a, b| a.as_ref().cmp(b.as_ref()));
    certs.dedup();
    certs
}

/// TLS with the ring provider and the operating system's root certificates.
fn tls_config() -> ureq::tls::TlsConfig {
    let native = native_roots();
    let roots: Vec<ureq::tls::Certificate<'static>> = native
        .iter()
        .map(|c| ureq::tls::Certificate::from_der(c.as_ref()).to_owned())
        .collect();
    ureq::tls::TlsConfig::builder()
        .root_certs(ureq::tls::RootCerts::from(roots))
        .unversioned_rustls_crypto_provider(Arc::new(rustls::crypto::ring::default_provider()))
        .build()
}

/// Converts the conversation (without system messages) to API messages.
fn api_messages(messages: &[ChatMessage]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut tool_results: Vec<Value> = Vec::new();
    let flush = |out: &mut Vec<Value>, results: &mut Vec<Value>| {
        if !results.is_empty() {
            out.push(json!({ "role": "user", "content": std::mem::take(results) }));
        }
    };
    for m in messages {
        match m.role {
            Role::System => {}
            Role::Tool => tool_results.push(json!({
                "type": "tool_result",
                "tool_use_id": m.tool_call_id.as_deref().unwrap_or_default(),
                "content": m.content,
            })),
            Role::User => {
                flush(&mut out, &mut tool_results);
                out.push(json!({ "role": "user", "content": m.content }));
            }
            Role::Assistant => {
                flush(&mut out, &mut tool_results);
                let content = match &m.raw {
                    Some(raw) => raw.clone(),
                    None => {
                        let mut blocks = Vec::new();
                        if !m.content.is_empty() {
                            blocks.push(json!({ "type": "text", "text": m.content }));
                        }
                        for c in &m.tool_calls {
                            blocks.push(json!({
                                "type": "tool_use",
                                "id": c.id,
                                "name": c.name,
                                "input": c.arguments,
                            }));
                        }
                        if blocks.is_empty() {
                            continue;
                        }
                        Value::Array(blocks)
                    }
                };
                out.push(json!({ "role": "assistant", "content": content }));
            }
        }
    }
    flush(&mut out, &mut tool_results);
    out
}

impl LlmBackend for CloudBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn is_local(&self) -> bool {
        false
    }

    fn next_turn(
        &mut self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        options: &GenerateOptions,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<ModelTurn, LlmError> {
        let body = self.request_body(messages, tools, options);
        self.send(body, options.max_tokens, on_token)
    }

    fn reads_pictures(&self) -> bool {
        true
    }

    fn next_turn_with_picture(
        &mut self,
        picture: &Picture,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        options: &GenerateOptions,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<ModelTurn, LlmError> {
        let mut body = self.request_body(messages, tools, options);
        add_picture(&mut body, picture)?;
        self.send(body, options.max_tokens, on_token)
    }
}

/// Puts the picture in front of the text of the first user message.
fn add_picture(body: &mut Value, picture: &Picture) -> Result<(), LlmError> {
    let content = body["messages"]
        .as_array_mut()
        .and_then(|m| m.iter_mut().find(|m| m["role"] == "user"))
        .map(|m| &mut m["content"])
        .filter(|c| c.is_string())
        .ok_or_else(|| LlmError::Backend("a picture needs a question".into()))?;
    let text = content.take();
    *content = json!([
        { "type": "image", "source": {
            "type": "base64",
            "media_type": picture.media_type,
            "data": base64::engine::general_purpose::STANDARD.encode(&picture.data),
        } },
        { "type": "text", "text": text },
    ]);
    Ok(())
}

/// Maps a non-200 response to an error with the API's message.
fn http_error(status: u16, body: &str) -> LlmError {
    let parsed: Option<Value> = serde_json::from_str(body).ok();
    let kind = parsed
        .as_ref()
        .and_then(|v| v["error"]["type"].as_str())
        .unwrap_or("error")
        .to_string();
    let message = parsed
        .as_ref()
        .and_then(|v| v["error"]["message"].as_str())
        .map(str::to_string)
        .unwrap_or_else(|| body.chars().take(500).collect());
    let text = format!("HTTP {status} {kind}: {message}");
    match status {
        401 | 403 => LlmError::NotAuthorised(text),
        408 | 429 | 500..=599 => LlmError::Network(text),
        _ => LlmError::Backend(text),
    }
}

/// The assembled message of a stream.
#[derive(Debug, Default)]
struct StreamResult {
    content: Vec<Value>,
    stop_reason: Option<String>,
    stop_details: Option<Value>,
}

/// Reads the server-sent events of a streaming Messages response.
fn read_stream(
    reader: impl BufRead,
    on_token: &mut dyn FnMut(&str) -> bool,
) -> Result<StreamResult, LlmError> {
    let mut result = StreamResult::default();
    // Partial JSON of tool_use inputs, by block index.
    let mut partial_json: Vec<Option<String>> = Vec::new();
    let mut data = String::new();
    let mut stopped = false;
    for line in reader.lines() {
        let line = line.map_err(|e| LlmError::Network(format!("reading response: {e}")))?;
        if let Some(d) = line.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(d.strip_prefix(' ').unwrap_or(d));
            continue;
        }
        if !line.is_empty() || data.is_empty() {
            continue; // `event:` lines, comments, keep-alives
        }
        let event: Value = serde_json::from_str(&std::mem::take(&mut data))
            .map_err(|e| LlmError::Backend(format!("invalid event from the API: {e}")))?;
        match event["type"].as_str().unwrap_or_default() {
            "content_block_start" => {
                let index = event["index"].as_u64().unwrap_or(0) as usize;
                let mut block = event["content_block"].clone();
                if result.content.len() <= index {
                    result.content.resize(index + 1, Value::Null);
                    partial_json.resize(index + 1, None);
                }
                if block["type"] == "tool_use" {
                    partial_json[index] = Some(String::new());
                }
                if block["type"] == "text" {
                    if let Some(t) = block["text"].as_str().filter(|t| !t.is_empty()) {
                        if !on_token(t) {
                            return Err(LlmError::Cancelled);
                        }
                    }
                }
                if block.is_null() {
                    block = json!({});
                }
                result.content[index] = block;
            }
            "content_block_delta" => {
                let index = event["index"].as_u64().unwrap_or(0) as usize;
                let Some(block) = result.content.get_mut(index) else {
                    continue;
                };
                let delta = &event["delta"];
                match delta["type"].as_str().unwrap_or_default() {
                    "text_delta" => {
                        let t = delta["text"].as_str().unwrap_or_default();
                        append_str(block, "text", t);
                        if !t.is_empty() && !on_token(t) {
                            return Err(LlmError::Cancelled);
                        }
                    }
                    "thinking_delta" => {
                        append_str(block, "thinking", delta["thinking"].as_str().unwrap_or(""))
                    }
                    "signature_delta" => {
                        block["signature"] = delta["signature"].clone();
                    }
                    "input_json_delta" => {
                        if let Some(Some(p)) = partial_json.get_mut(index) {
                            p.push_str(delta["partial_json"].as_str().unwrap_or_default());
                        }
                    }
                    "citations_delta" => {
                        if !block["citations"].is_array() {
                            block["citations"] = json!([]);
                        }
                        if let Some(c) = block["citations"].as_array_mut() {
                            c.push(delta["citation"].clone());
                        }
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                let index = event["index"].as_u64().unwrap_or(0) as usize;
                if let Some(Some(p)) = partial_json.get_mut(index).map(Option::take) {
                    let input: Value = if p.trim().is_empty() {
                        json!({})
                    } else {
                        serde_json::from_str(&p).map_err(|e| {
                            LlmError::Backend(format!("tool input is not valid JSON: {e}"))
                        })?
                    };
                    result.content[index]["input"] = input;
                }
            }
            "message_delta" => {
                if let Some(r) = event["delta"]["stop_reason"].as_str() {
                    result.stop_reason = Some(r.to_string());
                }
                if !event["delta"]["stop_details"].is_null() {
                    result.stop_details = Some(event["delta"]["stop_details"].clone());
                }
            }
            "message_stop" => {
                stopped = true;
                break;
            }
            "error" => {
                let kind = event["error"]["type"].as_str().unwrap_or("error");
                let msg = event["error"]["message"].as_str().unwrap_or_default();
                let text = format!("{kind}: {msg}");
                return Err(match kind {
                    "overloaded_error" | "rate_limit_error" | "api_error" => {
                        LlmError::Network(text)
                    }
                    _ => LlmError::Backend(text),
                });
            }
            _ => {} // message_start, ping, unknown events
        }
    }
    if !stopped {
        return Err(LlmError::Network(
            "the response stream ended before message_stop".into(),
        ));
    }
    result.content.retain(|b| !b.is_null());
    Ok(result)
}

fn append_str(block: &mut Value, field: &str, add: &str) {
    let mut s = block[field].as_str().unwrap_or_default().to_string();
    s.push_str(add);
    block[field] = Value::String(s);
}

/// Turns a finished stream into a [`ModelTurn`] or a readable error.
fn finish(result: StreamResult, max_tokens: u32) -> Result<ModelTurn, LlmError> {
    match result.stop_reason.as_deref() {
        Some("refusal") => {
            let category = result
                .stop_details
                .as_ref()
                .and_then(|d| d["category"].as_str())
                .map(|c| format!(" (category: {c})"))
                .unwrap_or_default();
            return Err(LlmError::Backend(format!(
                "the cloud model declined this request{category}; rephrase it or use the \
                 local model"
            )));
        }
        Some("max_tokens") => {
            return Err(LlmError::Backend(format!(
                "the cloud model's reply was cut off at max_tokens = {max_tokens}; raise the \
                 limit in the cloud settings"
            )));
        }
        Some("model_context_window_exceeded") => {
            return Err(LlmError::Backend(
                "the conversation no longer fits into the cloud model's context window; \
                 start a new conversation"
                    .into(),
            ));
        }
        _ => {}
    }
    let content = drop_declined_partial(result.content);
    let mut text = String::new();
    let mut tool_calls = Vec::new();
    for b in &content {
        match b["type"].as_str() {
            Some("text") => text.push_str(b["text"].as_str().unwrap_or_default()),
            Some("tool_use") => tool_calls.push(ToolCall {
                id: b["id"].as_str().unwrap_or_default().to_string(),
                name: b["name"].as_str().unwrap_or_default().to_string(),
                arguments: b.get("input").cloned().unwrap_or_else(|| json!({})),
            }),
            _ => {}
        }
    }
    Ok(ModelTurn {
        text,
        tool_calls,
        raw: Some(Value::Array(content)),
    })
}

/// After a mid-output server-side fallback the API wants the declined model's thinking,
/// redacted_thinking and tool_use blocks (and other non-text blocks) before the last `fallback`
/// block omitted when the turn is echoed back; text blocks and the fallback block stay in place.
/// Tool calls of the declined partial are never executed.
fn drop_declined_partial(content: Vec<Value>) -> Vec<Value> {
    let Some(last_fallback) = content.iter().rposition(|b| b["type"] == "fallback") else {
        return content;
    };
    content
        .into_iter()
        .enumerate()
        .filter(|(i, b)| *i >= last_fallback || b["type"] == "text")
        .map(|(_, b)| b)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn backend() -> CloudBackend {
        CloudBackend::new(
            CloudConsent::UserOptedIn,
            CloudOptions {
                api_key: "sk-test-secret".into(),
                base_url: "http://127.0.0.1:1".into(),
                ..CloudOptions::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn needs_consent_and_key() {
        let opts = CloudOptions {
            api_key: "k".into(),
            ..CloudOptions::default()
        };
        assert!(matches!(
            CloudBackend::new(CloudConsent::NotGiven, opts),
            Err(LlmError::NotAuthorised(_))
        ));
        assert!(matches!(
            CloudBackend::new(CloudConsent::UserOptedIn, CloudOptions::default()),
            Err(LlmError::NotAuthorised(_))
        ));
        assert!(matches!(
            CloudBackend::new(
                CloudConsent::UserOptedIn,
                CloudOptions {
                    api_key: "k".into(),
                    base_url: "ftp://x".into(),
                    ..CloudOptions::default()
                }
            ),
            Err(LlmError::Backend(_))
        ));
    }

    #[test]
    fn plain_http_only_on_loopback() {
        let with = |url: &str| {
            CloudBackend::new(
                CloudConsent::UserOptedIn,
                CloudOptions {
                    api_key: "k".into(),
                    base_url: url.into(),
                    ..CloudOptions::default()
                },
            )
        };
        for ok in [
            "http://127.0.0.1:8080",
            "http://localhost",
            "http://[::1]:9/x",
        ] {
            assert!(with(ok).is_ok(), "{ok}");
        }
        for bad in [
            "http://api.example.com",
            "http://127.0.0.1.example.com",
            "http://localhost.evil",
        ] {
            assert!(matches!(with(bad), Err(LlmError::Backend(_))), "{bad}");
        }
    }

    #[test]
    fn https_backend_builds_with_system_roots() {
        let b = CloudBackend::new(
            CloudConsent::UserOptedIn,
            CloudOptions {
                api_key: "k".into(),
                ..CloudOptions::default()
            },
        )
        .unwrap();
        assert_eq!(b.options.base_url, "https://api.anthropic.com");
    }

    #[test]
    fn debug_never_shows_the_key() {
        let b = backend();
        let dbg = format!("{b:?}");
        assert!(!dbg.contains("sk-test-secret"), "{dbg}");
        assert!(dbg.contains("<redacted>"));
        assert_eq!(b.name(), "cloud: claude-opus-5-5 (opt-in)");
        assert!(!b.is_local());
        assert_eq!(b.redact("bad key sk-test-secret"), "bad key <redacted>");
    }

    #[test]
    fn request_body_shape() {
        let b = backend();
        let tools = [ToolSpec {
            name: "buck_losses",
            description: "Losses. Units: V.",
            input_schema: json!({"type": "object", "properties": {}}),
        }];
        let raw = json!([
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "tool_use", "id": "toolu_1", "name": "buck_losses", "input": {}}
        ]);
        let mut assistant = ChatMessage::text(Role::Assistant, "");
        assistant.tool_calls = vec![ToolCall {
            id: "toolu_1".into(),
            name: "buck_losses".into(),
            arguments: json!({}),
        }];
        assistant.raw = Some(raw.clone());
        let mut r = ChatMessage::text(Role::Tool, "{\"total_w\":1}");
        r.tool_call_id = Some("toolu_1".into());
        let msgs = [
            ChatMessage::text(Role::System, "sys"),
            ChatMessage::text(Role::User, "hi"),
            assistant,
            r,
        ];
        let body = b.request_body(
            &msgs,
            &tools,
            &GenerateOptions {
                max_tokens: 100,
                temperature: 0.7,
                ..GenerateOptions::default()
            },
        );
        assert_eq!(body["model"], "claude-opus-5-5");
        assert_eq!(body["max_tokens"], 16000);
        assert_eq!(body["system"], "sys");
        assert_eq!(body["thinking"], json!({"type": "adaptive"}));
        assert_eq!(body["fallbacks"], "default");
        assert_eq!(body["tool_choice"], json!({"type": "auto"}));
        assert!(body.get("temperature").is_none());
        assert!(body.get("top_p").is_none());
        assert_eq!(body["tools"][0]["name"], "buck_losses");
        assert_eq!(
            body["messages"][0],
            json!({"role": "user", "content": "hi"})
        );
        assert_eq!(
            body["messages"][1],
            json!({"role": "assistant", "content": raw})
        );
        assert_eq!(
            body["messages"][2],
            json!({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "{\"total_w\":1}"}
            ]})
        );
        assert_eq!(body["messages"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn assistant_without_raw_is_rebuilt_and_empty_ones_skipped() {
        let mut a = ChatMessage::text(Role::Assistant, "Let me check.");
        a.tool_calls = vec![ToolCall {
            id: "t1".into(),
            name: "x".into(),
            arguments: json!({"a": 1}),
        }];
        let mut r1 = ChatMessage::text(Role::Tool, "1");
        r1.tool_call_id = Some("t1".into());
        let mut r2 = ChatMessage::text(Role::Tool, "2");
        r2.tool_call_id = Some("t2".into());
        let msgs = api_messages(&[
            ChatMessage::text(Role::User, "q"),
            ChatMessage::text(Role::Assistant, ""),
            a,
            r1,
            r2,
        ]);
        assert_eq!(msgs.len(), 3);
        assert_eq!(
            msgs[1]["content"],
            json!([
                {"type": "text", "text": "Let me check."},
                {"type": "tool_use", "id": "t1", "name": "x", "input": {"a": 1}}
            ])
        );
        assert_eq!(msgs[2]["content"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn http_errors_are_classified() {
        let e = http_error(
            401,
            r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#,
        );
        assert_eq!(
            e,
            LlmError::NotAuthorised("HTTP 401 authentication_error: invalid x-api-key".into())
        );
        assert!(matches!(http_error(529, "{}"), LlmError::Network(_)));
        assert!(matches!(http_error(400, "bad"), LlmError::Backend(m) if m.contains("bad")));
    }

    #[test]
    fn refusal_and_max_tokens_are_errors() {
        let r = StreamResult {
            content: vec![],
            stop_reason: Some("refusal".into()),
            stop_details: Some(json!({"category": "cyber"})),
        };
        assert!(
            matches!(finish(r, 10), Err(LlmError::Backend(m)) if m.contains("category: cyber"))
        );
        let r = StreamResult {
            content: vec![json!({"type": "text", "text": "abc"})],
            stop_reason: Some("max_tokens".into()),
            stop_details: None,
        };
        assert!(
            matches!(finish(r, 10), Err(LlmError::Backend(m)) if m.contains("max_tokens = 10"))
        );
    }

    #[test]
    fn declined_partial_is_dropped_before_the_last_fallback() {
        let content = vec![
            json!({"type": "thinking", "thinking": "", "signature": "a"}),
            json!({"type": "text", "text": "Partial "}),
            json!({"type": "tool_use", "id": "x", "name": "n", "input": {}}),
            json!({"type": "fallback", "from": {"model": "m1"}, "to": {"model": "m2"}}),
            json!({"type": "thinking", "thinking": "", "signature": "b"}),
            json!({"type": "text", "text": "answer"}),
        ];
        let turn = finish(
            StreamResult {
                content,
                stop_reason: Some("end_turn".into()),
                stop_details: None,
            },
            10,
        )
        .unwrap();
        assert!(turn.tool_calls.is_empty());
        assert_eq!(turn.text, "Partial answer");
        let raw = turn.raw.unwrap();
        let types: Vec<&str> = raw
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b["type"].as_str().unwrap())
            .collect();
        assert_eq!(types, ["text", "fallback", "thinking", "text"]);
    }

    fn sse(events: &[Value]) -> String {
        events
            .iter()
            .map(|e| format!("event: {}\ndata: {}\n\n", e["type"].as_str().unwrap(), e))
            .collect()
    }

    #[test]
    fn stream_assembles_blocks() {
        let body = sse(&[
            json!({"type": "message_start", "message": {"id": "msg_1", "content": []}}),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG"}}),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "ping"}),
            json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Compu"}}),
            json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "ting."}}),
            json!({"type": "content_block_stop", "index": 1}),
            json!({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_9", "name": "buck_losses", "input": {}}}),
            json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"v_in\": 4"}}),
            json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "8}"}}),
            json!({"type": "content_block_stop", "index": 2}),
            json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}}),
            json!({"type": "message_stop"}),
        ]);
        let mut tokens = Vec::new();
        let r = read_stream(body.as_bytes(), &mut |t| {
            tokens.push(t.to_string());
            true
        })
        .unwrap();
        assert_eq!(tokens, ["Compu", "ting."]);
        let turn = finish(r, 10).unwrap();
        assert_eq!(turn.text, "Computing.");
        assert_eq!(
            turn.tool_calls,
            vec![ToolCall {
                id: "toolu_9".into(),
                name: "buck_losses".into(),
                arguments: json!({"v_in": 48}),
            }]
        );
        assert_eq!(
            turn.raw.unwrap(),
            json!([
                {"type": "thinking", "thinking": "hm", "signature": "SIG"},
                {"type": "text", "text": "Computing."},
                {"type": "tool_use", "id": "toolu_9", "name": "buck_losses", "input": {"v_in": 48}}
            ])
        );
    }

    #[test]
    fn stream_cancel_error_and_truncation() {
        let body = sse(&[
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}}),
            json!({"type": "message_stop"}),
        ]);
        assert_eq!(
            read_stream(body.as_bytes(), &mut |_| false).unwrap_err(),
            LlmError::Cancelled
        );
        let body = sse(&[
            json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}),
        ]);
        assert_eq!(
            read_stream(body.as_bytes(), &mut |_| true).unwrap_err(),
            LlmError::Network("overloaded_error: Overloaded".into())
        );
        let body = sse(&[json!({"type": "message_start", "message": {}})]);
        assert!(matches!(
            read_stream(body.as_bytes(), &mut |_| true),
            Err(LlmError::Network(_))
        ));
    }
}
