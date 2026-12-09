//! End-to-end test of the local backend with a tiny random-weight GGUF model
//! (`tests/data/tiny-llama.gguf`, written by `scripts/llm/make_tiny_gguf.py`).
//!
//! The model's output is noise, so the tests check what the grammar guarantees: every reply is
//! one valid `{"tool": ...}` / `{"answer": ...}` object with a known tool name, and the
//! arguments follow the tool's schema where the grammar encodes it.
#![cfg(feature = "local")]

use jouleon_ai::tools::ToolSpec;
use jouleon_ai::{ChatMessage, GenerateOptions, LlmBackend, LlmError, Role};
use jouleon_llm::local::{LocalBackend, LocalOptions};
use serde_json::{json, Value};
use std::path::PathBuf;

fn model_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/tiny-llama.gguf")
}

/// Options for the grammar tests. The random-weight model produces noise: these tests check
/// what the grammar guarantees, so the repetition penalty and the loop stop (both sampler
/// features, tested in `loop_stop_*` below) are off; with them the noise often never closes its
/// JSON within max_tokens or is stopped as a loop.
fn options(seed: u32) -> LocalOptions {
    LocalOptions {
        // Prompt (~950 tokens with the protocol instructions) + max_tokens 1200 of the tests.
        n_ctx: 4096,
        n_threads: 2,
        seed,
        repeat_penalty: 1.0,
        stop_on_loop: false,
        ..LocalOptions::default()
    }
}

fn greedy() -> GenerateOptions {
    GenerateOptions {
        max_tokens: 1200,
        temperature: 0.0,
        ..GenerateOptions::default()
    }
}

fn tools() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "buck_losses",
            description: "Buck converter losses. Units: V, A, Hz.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "v_in": {"type": "number", "description": "Input voltage in V"},
                    "mode": {"type": "string", "enum": ["ccm", "dcm"]},
                    "sync": {"type": "boolean"}
                },
                "required": ["v_in", "mode"]
            }),
        },
        ToolSpec {
            name: "list_components",
            description: "List components.",
            input_schema: json!({"type": "object", "properties": {}}),
        },
    ]
}

fn conversation() -> Vec<ChatMessage> {
    vec![
        ChatMessage::text(Role::System, "You are Jouleon's assistant."),
        ChatMessage::text(Role::User, "Losses of a 48 V buck at 200 kHz, 25 °C?"),
    ]
}

#[test]
fn missing_file_is_a_model_load_error() {
    let err = LocalBackend::load("/nonexistent/model.gguf", LocalOptions::default()).unwrap_err();
    assert!(matches!(err, LlmError::ModelLoad(m) if m.contains("not found")));
}

#[test]
fn non_gguf_file_is_a_model_load_error() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let err = LocalBackend::load(path, LocalOptions::default()).unwrap_err();
    assert!(matches!(err, LlmError::ModelLoad(_)), "{err:?}");
}

#[test]
fn loads_and_uses_the_gguf_chat_template() {
    let backend = LocalBackend::load(model_path(), options(1)).unwrap();
    assert!(backend.is_local());
    assert_eq!(backend.name(), "local: tiny-llama");
    let prompt = backend.prompt(&conversation(), &tools());
    assert!(prompt.starts_with("<|im_start|>system\nYou are Jouleon's assistant."));
    assert!(prompt.contains("## buck_losses"));
    assert!(prompt.contains("<|im_start|>user\nLosses of a 48 V buck at 200 kHz, 25 °C?<|im_end|>"));
    assert!(prompt.ends_with("<|im_start|>assistant\n"));
}

#[test]
fn grammar_constrained_generation_yields_valid_turns() {
    let tools = tools();
    let mut backend = LocalBackend::load(model_path(), options(7)).unwrap();
    let mut answers = 0;
    let mut calls = 0;
    for (i, temperature) in [0.0, 0.8, 1.0, 1.5].into_iter().enumerate() {
        let opts = GenerateOptions {
            max_tokens: 1200,
            temperature,
            ..GenerateOptions::default()
        };
        let mut streamed = String::new();
        let turn = backend
            .next_turn(&conversation(), &tools, &opts, &mut |t| {
                streamed.push_str(t);
                true
            })
            .unwrap_or_else(|e| panic!("run {i} (temperature {temperature}): {e}"));
        eprintln!("run {i}: {turn:?}");
        if let Some(call) = turn.tool_calls.first() {
            calls += 1;
            assert_eq!(turn.tool_calls.len(), 1);
            assert_eq!(call.id, "call_1");
            assert!(turn.text.is_empty());
            assert!(streamed.is_empty());
            match call.name.as_str() {
                "buck_losses" => {
                    let args = call.arguments.as_object().unwrap();
                    assert!(args["v_in"].is_number(), "{args:?}");
                    assert!(["ccm", "dcm"].contains(&args["mode"].as_str().unwrap()));
                    if let Some(s) = args.get("sync") {
                        assert!(s.is_boolean());
                    }
                    assert!(args
                        .keys()
                        .all(|k| ["v_in", "mode", "sync"].contains(&k.as_str())));
                }
                "list_components" => assert!(call.arguments.is_object()),
                other => panic!("unknown tool {other}"),
            }
        } else {
            answers += 1;
            // The streamed text is exactly the answer.
            assert_eq!(streamed, turn.text);
        }
    }
    assert_eq!(answers + calls, 4);
}

#[test]
fn context_overflow_is_reported_before_decoding() {
    let mut backend = LocalBackend::load(
        model_path(),
        LocalOptions {
            n_ctx: 256,
            ..options(1)
        },
    )
    .unwrap();
    let err = backend
        .next_turn(
            &conversation(),
            &tools(),
            &GenerateOptions::default(),
            &mut |_| true,
        )
        .unwrap_err();
    match err {
        LlmError::ContextOverflow {
            needed_tokens,
            n_ctx,
        } => {
            assert_eq!(n_ctx, 256);
            assert!(needed_tokens > 256);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn cancel_stops_an_answer() {
    // Without tools only the answer branch is possible, so text is streamed.
    let mut backend = LocalBackend::load(model_path(), options(3)).unwrap();
    let opts = GenerateOptions {
        max_tokens: 1200,
        temperature: 1.0,
        ..GenerateOptions::default()
    };
    let mut seen = 0;
    let res = backend.next_turn(&conversation(), &[], &opts, &mut |_| {
        seen += 1;
        false
    });
    match res {
        Err(LlmError::Cancelled) => assert_eq!(seen, 1),
        // An empty answer streams nothing and cannot be cancelled.
        Ok(turn) => {
            assert_eq!(seen, 0);
            assert_eq!(turn.text, "");
        }
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn turn_numbering_continues_after_earlier_calls() {
    let mut backend = LocalBackend::load(model_path(), options(11)).unwrap();
    let mut msgs = conversation();
    let mut a = ChatMessage::text(Role::Assistant, "");
    a.tool_calls = vec![jouleon_ai::ToolCall {
        id: "call_1".into(),
        name: "list_components".into(),
        arguments: json!({}),
    }];
    msgs.push(a);
    let mut r = ChatMessage::text(Role::Tool, "[]");
    r.tool_call_id = Some("call_1".into());
    msgs.push(r);
    let only_list = [ToolSpec {
        name: "list_components",
        description: "List components.",
        input_schema: json!({"type": "object", "properties": {}}),
    }];
    let prompt = backend.prompt(&msgs, &only_list);
    assert!(prompt.contains("Tool result for call_1 (list_components):\n[]"));
    let turn = backend
        .next_turn(
            &msgs,
            &only_list,
            &GenerateOptions {
                max_tokens: 1200,
                temperature: 0.0,
                ..GenerateOptions::default()
            },
            &mut |_| true,
        )
        .unwrap();
    if let Some(c) = turn.tool_calls.first() {
        assert_eq!(c.id, "call_2");
        assert_eq!(c.name, "list_components");
        let _: &Value = &c.arguments;
    }
}

#[test]
fn loop_stop_ends_a_looping_reply_early() {
    // With greedy sampling and no penalty the noise model falls into a loop on this short
    // prompt: without the loop stop it runs into max_tokens, with it the reply ends early with
    // an error that says why.
    let msgs = vec![
        ChatMessage::text(Role::System, "You are Jouleon's assistant."),
        ChatMessage::text(Role::User, "Losses?"),
    ];
    let run = |stop_on_loop: bool| {
        let mut b = LocalBackend::load(
            model_path(),
            LocalOptions {
                stop_on_loop,
                ..options(7)
            },
        )
        .unwrap();
        let mut streamed = 0usize;
        let r = b.next_turn(&msgs, &tools(), &greedy(), &mut |t| {
            streamed += t.len();
            true
        });
        r.unwrap_err()
    };
    let without = run(false);
    assert!(
        matches!(&without, LlmError::Backend(m) if m.contains("truncated after 1200 tokens")),
        "{without:?}"
    );
    let with = run(true);
    assert!(
        matches!(&with, LlmError::Backend(m) if m.contains("repeats itself")),
        "{with:?}"
    );
}

#[test]
fn required_tool_call_never_yields_an_answer() {
    let tools = tools();
    let mut backend = LocalBackend::load(model_path(), options(5)).unwrap();
    for temperature in [0.0, 0.8, 1.0, 1.5] {
        let opts = GenerateOptions {
            max_tokens: 1200,
            temperature,
            require_tool_call: true,
            ..GenerateOptions::default()
        };
        let mut streamed = String::new();
        let turn = backend
            .next_turn(&conversation(), &tools, &opts, &mut |t| {
                streamed.push_str(t);
                true
            })
            .unwrap_or_else(|e| panic!("temperature {temperature}: {e}"));
        assert!(turn.text.is_empty(), "{turn:?}");
        assert!(streamed.is_empty());
        assert_eq!(turn.tool_calls.len(), 1);
        let name = turn.tool_calls[0].name.as_str();
        assert!(
            ["buck_losses", "list_components", jouleon_ai::NO_TOOL].contains(&name),
            "{name}"
        );
    }
}

#[test]
fn kv_cache_reuse_gives_the_same_reply_as_a_fresh_context() {
    // Greedy decoding is deterministic, so a backend that reuses its cache must reply exactly
    // like a freshly loaded one: for the same conversation twice, for a grown conversation and
    // for a conversation that shares only the system prompt.
    let tools = tools();
    let first = conversation();
    let mut grown = first.clone();
    let mut call = ChatMessage::text(Role::Assistant, "");
    call.tool_calls = vec![jouleon_ai::ToolCall {
        id: "call_1".into(),
        name: "list_components".into(),
        arguments: json!({}),
    }];
    grown.push(call);
    let mut result = ChatMessage::text(Role::Tool, r#"[{"id":"example-si-100v"}]"#);
    result.tool_call_id = Some("call_1".into());
    grown.push(result);
    let other = vec![
        ChatMessage::text(Role::System, "You are Jouleon's assistant."),
        ChatMessage::text(Role::User, "Which components are there?"),
    ];
    let fresh = |msgs: &[ChatMessage]| {
        let mut b = LocalBackend::load(model_path(), options(9)).unwrap();
        b.next_turn(msgs, &tools, &greedy(), &mut |_| true)
    };
    let mut reused = LocalBackend::load(model_path(), options(9)).unwrap();
    for msgs in [&first, &first, &grown, &other, &first] {
        let a = reused.next_turn(msgs, &tools, &greedy(), &mut |_| true);
        let b = fresh(msgs);
        assert_eq!(a, b);
    }
}
