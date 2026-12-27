//! Cloud backend against a mock HTTP server on 127.0.0.1 (no network, no real API key).
#![cfg(feature = "cloud")]

use jouleon_ai::tools::ToolSpec;
use jouleon_ai::{ChatMessage, GenerateOptions, LlmBackend, LlmError, Picture, Role};
use jouleon_llm::cloud::{CloudBackend, CloudConsent, CloudOptions};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::thread;

const KEY: &str = "sk-ant-mock-0123456789";

/// A captured request.
struct Request {
    request_line: String,
    headers: Vec<(String, String)>,
    body: Value,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Serves one request with `status` and `body`, returns the base URL and the captured request.
fn serve_once(
    status: &'static str,
    content_type: &'static str,
    body: String,
) -> (String, mpsc::Receiver<Request>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut request_line = String::new();
        reader.read_line(&mut request_line).unwrap();
        let mut headers = Vec::new();
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let line = line.trim_end();
            if line.is_empty() {
                break;
            }
            let (k, v) = line.split_once(':').unwrap();
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
        let len: usize = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
            .map(|(_, v)| v.parse().unwrap())
            .expect("content-length");
        let mut buf = vec![0; len];
        reader.read_exact(&mut buf).unwrap();
        let mut stream = stream;
        write!(
            stream,
            "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        stream.flush().unwrap();
        tx.send(Request {
            request_line: request_line.trim_end().to_string(),
            headers,
            body: serde_json::from_slice(&buf).unwrap(),
        })
        .unwrap();
    });
    (url, rx)
}

fn sse(events: &[Value]) -> String {
    events
        .iter()
        .map(|e| format!("event: {}\ndata: {}\n\n", e["type"].as_str().unwrap(), e))
        .collect()
}

fn backend(base_url: String) -> CloudBackend {
    CloudBackend::new(
        CloudConsent::UserOptedIn,
        CloudOptions {
            api_key: KEY.into(),
            base_url,
            ..CloudOptions::default()
        },
    )
    .unwrap()
}

fn tools() -> Vec<ToolSpec> {
    vec![ToolSpec {
        name: "buck_losses",
        description: "Buck losses. Units: V, A, Hz, °C, W.",
        input_schema: json!({"type": "object", "properties": {"v_in": {"type": "number"}}}),
    }]
}

#[test]
fn tool_call_round_trip() {
    let events = sse(&[
        json!({"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "content": [], "model": "claude-opus-5-5"}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "EqQBCgIYAhIM"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "I'll compute "}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "that."}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_01", "name": "buck_losses", "input": {}}}),
        json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": ""}}),
        json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"v_in\": 48.0}"}}),
        json!({"type": "content_block_stop", "index": 2}),
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": null}, "usage": {"output_tokens": 42}}),
        json!({"type": "message_stop"}),
    ]);
    let (url, rx) = serve_once("200 OK", "text/event-stream", events);
    let mut b = backend(url);
    let msgs = vec![
        ChatMessage::text(Role::System, "You are Jouleon's assistant."),
        ChatMessage::text(Role::User, "Losses at 48 V?"),
    ];
    let mut streamed = String::new();
    let turn = b
        .next_turn(&msgs, &tools(), &GenerateOptions::default(), &mut |t| {
            streamed.push_str(t);
            true
        })
        .unwrap();
    assert_eq!(streamed, "I'll compute that.");
    assert_eq!(turn.text, "I'll compute that.");
    assert_eq!(turn.tool_calls.len(), 1);
    assert_eq!(turn.tool_calls[0].id, "toolu_01");
    assert_eq!(turn.tool_calls[0].name, "buck_losses");
    assert_eq!(turn.tool_calls[0].arguments, json!({"v_in": 48.0}));
    let raw = turn.raw.clone().unwrap();
    assert_eq!(raw[0]["signature"], "EqQBCgIYAhIM");

    let req = rx.recv().unwrap();
    assert_eq!(req.request_line, "POST /v1/messages HTTP/1.1");
    assert_eq!(req.header("x-api-key"), Some(KEY));
    assert_eq!(req.header("anthropic-version"), Some("2026-10-21"));
    assert_eq!(
        req.header("anthropic-beta"),
        Some("server-side-fallback-2026-07-01")
    );
    assert_eq!(req.header("content-type"), Some("application/json"));
    let body = &req.body;
    assert_eq!(body["model"], "claude-opus-5-5");
    assert_eq!(body["stream"], true);
    assert_eq!(body["thinking"], json!({"type": "adaptive"}));
    assert_eq!(body["fallbacks"], "default");
    assert_eq!(body["system"], "You are Jouleon's assistant.");
    assert_eq!(
        body["tools"][0]["description"],
        "Buck losses. Units: V, A, Hz, °C, W."
    );
    assert!(body.get("temperature").is_none());
    assert!(body.get("top_p").is_none());
    assert!(body["tool_choice"] == json!({"type": "auto"}));
    assert!(
        !body.to_string().contains(KEY),
        "key must only be in the header"
    );

    // Second request: the assistant turn is replayed from raw, tool results follow.
    let (url2, rx2) = serve_once(
        "200 OK",
        "text/event-stream",
        sse(&[
            json!({"type": "message_start", "message": {"id": "msg_2", "content": []}}),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Total: 3.1 W"}}),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
            json!({"type": "message_stop"}),
        ]),
    );
    let mut b2 = backend(url2);
    let mut assistant = ChatMessage::text(Role::Assistant, turn.text.clone());
    assistant.tool_calls = turn.tool_calls.clone();
    assistant.raw = turn.raw.clone();
    let mut result = ChatMessage::text(Role::Tool, r#"{"total_w":3.1}"#);
    result.tool_call_id = Some("toolu_01".into());
    let mut msgs2 = msgs.clone();
    msgs2.push(assistant);
    msgs2.push(result);
    let turn2 = b2
        .next_turn(&msgs2, &tools(), &GenerateOptions::default(), &mut |_| true)
        .unwrap();
    assert_eq!(turn2.text, "Total: 3.1 W");
    assert!(turn2.tool_calls.is_empty());
    let req2 = rx2.recv().unwrap();
    let m = req2.body["messages"].as_array().unwrap();
    assert_eq!(m.len(), 3);
    assert_eq!(m[1], json!({"role": "assistant", "content": raw}));
    assert_eq!(
        m[2],
        json!({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_01", "content": "{\"total_w\":3.1}"}
        ]})
    );
}

#[test]
fn authentication_error_does_not_leak_the_key() {
    let body = json!({"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})
        .to_string();
    let (url, _rx) = serve_once("401 Unauthorized", "application/json", body);
    let mut b = backend(url);
    let err = b
        .next_turn(
            &[ChatMessage::text(Role::User, "hi")],
            &[],
            &GenerateOptions::default(),
            &mut |_| true,
        )
        .unwrap_err();
    assert_eq!(
        err,
        LlmError::NotAuthorised("HTTP 401 authentication_error: invalid x-api-key".into())
    );
    assert!(!err.to_string().contains(KEY));
}

#[test]
fn error_echoing_the_key_is_redacted() {
    let body = format!(
        "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":\"bad header {KEY}\"}}}}"
    );
    let (url, _rx) = serve_once("400 Bad Request", "application/json", body);
    let mut b = backend(url);
    let err = b
        .next_turn(
            &[ChatMessage::text(Role::User, "hi")],
            &[],
            &GenerateOptions::default(),
            &mut |_| true,
        )
        .unwrap_err();
    let text = err.to_string();
    assert!(!text.contains(KEY), "{text}");
    assert!(text.contains("<redacted>"));
}

#[test]
fn refusal_is_a_readable_error() {
    let (url, _rx) = serve_once(
        "200 OK",
        "text/event-stream",
        sse(&[
            json!({"type": "message_start", "message": {"id": "m", "content": []}}),
            json!({"type": "message_delta", "delta": {"stop_reason": "refusal", "stop_details": {"type": "refusal", "category": "cyber"}}}),
            json!({"type": "message_stop"}),
        ]),
    );
    let err = backend(url)
        .next_turn(
            &[ChatMessage::text(Role::User, "hi")],
            &[],
            &GenerateOptions::default(),
            &mut |_| true,
        )
        .unwrap_err();
    assert!(
        matches!(&err, LlmError::Backend(m) if m.contains("declined") && m.contains("cyber")),
        "{err:?}"
    );
}

#[test]
fn connection_refused_is_a_network_error() {
    // Bind and drop to get a port that is (very likely) closed.
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let err = backend(format!("http://127.0.0.1:{port}"))
        .next_turn(
            &[ChatMessage::text(Role::User, "hi")],
            &[],
            &GenerateOptions::default(),
            &mut |_| true,
        )
        .unwrap_err();
    assert!(matches!(&err, LlmError::Network(_)), "{err:?}");
    assert!(!err.to_string().contains(KEY));
}

/// Also in a later turn the picture stands in front of the text of the first user message, so that
/// the history stays the same.
#[test]
fn picture_is_part_of_the_first_user_message() {
    let picture = Picture::new("image/png", b"\x89PNG\r\n".to_vec(), 4, 3);
    let reply = sse(&[
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "A buck."}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
        json!({"type": "message_stop"}),
    ]);
    let (url, rx) = serve_once("200 OK", "text/event-stream", reply);
    let mut b = backend(url);
    assert!(b.reads_pictures());
    let mut call = ChatMessage::text(Role::Assistant, "Looking.");
    call.raw = Some(json!([{ "type": "text", "text": "Looking." }]));
    let messages = [
        ChatMessage::text(Role::System, "You read drawings."),
        ChatMessage::text(Role::User, "What is it?"),
        call,
        ChatMessage::text(Role::User, "And?"),
    ];
    let options = GenerateOptions {
        max_tokens: 32_000,
        ..GenerateOptions::default()
    };
    let turn = b
        .next_turn_with_picture(&picture, &messages, &tools(), &options, &mut |_| true)
        .unwrap();
    assert_eq!(turn.text, "A buck.");
    let body = rx.recv().unwrap().body;
    assert_eq!(body["max_tokens"], 32_000);
    assert_eq!(body["stream"], true);
    // base64 of the six bytes, by hand: 89504E 470D0A -> iVBO Rw0K.
    assert_eq!(
        body["messages"][0]["content"],
        json!([
            { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "iVBORw0K" } },
            { "type": "text", "text": "What is it?" }
        ])
    );
    assert_eq!(body["messages"][2]["content"], "And?");
    // Without a question there is nothing the picture belongs to.
    let e = b
        .next_turn_with_picture(&picture, &messages[..1], &[], &options, &mut |_| true)
        .unwrap_err();
    assert!(e.to_string().contains("a picture needs a question"));
}

/// A redirect is an error: the target must not get the key or the conversation.
#[test]
fn a_redirect_is_not_followed() {
    let target = TcpListener::bind("127.0.0.1:0").unwrap();
    target.set_nonblocking(true).unwrap();
    let location = format!("http://{}/v1/messages", target.local_addr().unwrap());
    for code in ["301", "302", "303", "307", "308"] {
        let status = format!("{code} Moved\r\nLocation: {location}");
        let (url, rx) = serve_once(status.leak(), "text/plain", String::new());
        let e = backend(url)
            .next_turn(
                &[ChatMessage::text(Role::User, "Hi")],
                &[],
                &GenerateOptions::default(),
                &mut |_| true,
            )
            .unwrap_err();
        assert!(
            matches!(&e, LlmError::Network(m) if m.contains("redirects") && !m.contains(KEY)),
            "{code}: {e}"
        );
        assert_eq!(rx.recv().unwrap().header("x-api-key"), Some(KEY));
        // Nothing was sent to the other address: no connection is waiting there.
        assert_eq!(
            target.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock,
            "{code}"
        );
    }
}
