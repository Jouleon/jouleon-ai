use serde_json::json;

use super::*;
use crate::ModelTurn;

fn buck_args() -> Value {
    json!({ "v_in": 48, "v_out": 12, "i_out": 20, "i_ripple": 4, "f_sw": 200e3,
            "high_side": "example-si-100v", "low_side": "example-si-100v", "r_th_case_ambient": 2.0 })
}

/// Content of the last tool message, parsed.
fn last_tool_result(messages: &[ChatMessage]) -> Value {
    let m = messages
        .iter()
        .rev()
        .find(|m| m.role == Role::Tool)
        .unwrap();
    serde_json::from_str(&m.content).unwrap()
}

/// Records all events; never cancels.
fn collect(events: &mut Vec<AssistantEvent>) -> impl FnMut(AssistantEvent) -> bool + '_ {
    move |e| {
        events.push(e);
        true
    }
}

#[test]
fn assistant_is_send() {
    fn send<T: Send>() {}
    send::<Assistant>();
    send::<CancelHandle>();
    send::<AssistantEvent>();
}

#[test]
fn tool_results_reach_the_answer() {
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("buck_losses", buck_args()),
        ScriptedTurn::dynamic(|m| {
            let r = last_tool_result(m);
            ModelTurn {
                text: format!(
                    "buck_losses gives {} W in total, T_j high side {} °C.",
                    r["total_w"], r["high_side"]["t_j_c"]
                ),
                ..ModelTurn::default()
            }
        }),
    ]);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::default());
    let mut events = Vec::new();
    let answer = a
        .run_turn("Buck 48 V to 12 V?", &mut collect(&mut events))
        .unwrap();

    let direct = tools::call("buck_losses", &buck_args()).unwrap();
    assert!(answer.text.contains(&direct["total_w"].to_string()));
    assert!(answer.unverified_numbers.is_empty(), "{answer:?}");
    assert_eq!(answer.steps, 2);
    assert_eq!(answer.tool_calls.len(), 1);
    assert_eq!(answer.tool_calls[0].result, Ok(direct.clone()));

    // Events: start, finish, streamed tokens, answer.
    assert!(
        matches!(&events[0], AssistantEvent::ToolCallStarted { name, .. } if name == "buck_losses")
    );
    assert!(
        matches!(&events[1], AssistantEvent::ToolCallFinished { result: Ok(v), .. } if *v == direct)
    );
    let streamed: String = events
        .iter()
        .filter_map(|e| match e {
            AssistantEvent::Token(t) => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(streamed, answer.text);
    assert!(
        matches!(events.last(), Some(AssistantEvent::Answer { text, unverified_numbers }) if *text == answer.text && unverified_numbers.is_empty())
    );

    // Conversation: system, user, assistant with the call, tool result, answer.
    let roles: Vec<Role> = a.messages().iter().map(|m| m.role).collect();
    assert_eq!(
        roles,
        [
            Role::System,
            Role::User,
            Role::Assistant,
            Role::Tool,
            Role::Assistant
        ]
    );
    assert_eq!(a.messages()[0].content, SYSTEM_PROMPT_EN);
    assert_eq!(
        a.messages()[3].tool_call_id.as_deref(),
        Some("call_buck_losses_0")
    );
    // The backend saw the compact tool set and the tool result.
    let log = log.lock().unwrap();
    assert_eq!(log.len(), 2);
    let mut offered = log[0].tools.clone();
    offered.sort();
    let mut compact: Vec<&str> = COMPACT_TOOLS.to_vec();
    compact.sort();
    assert_eq!(offered, compact);
    assert_eq!(log[1].messages.len(), 4);
}

#[test]
fn invented_numbers_are_flagged() {
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("buck_losses", buck_args()),
        ScriptedTurn::text("The total loss is 99.9 W at 48 V input."),
    ]);
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::default());
    let answer = a.run_turn("Buck 48 V to 12 V?", &mut |_| true).unwrap();
    let texts: Vec<&str> = answer
        .unverified_numbers
        .iter()
        .map(|u| u.text.as_str())
        .collect();
    assert_eq!(texts, ["99.9 W"]);
}

#[test]
fn step_limit_stops_and_rolls_back() {
    let turns = (0..5)
        .map(|_| ScriptedTurn::call("list_components", json!({})))
        .collect();
    let config = AssistantConfig {
        max_steps: 3,
        ..AssistantConfig::default()
    };
    let mut a = Assistant::new(Box::new(ScriptedBackend::new(turns)), config);
    let mut events = Vec::new();
    let err = a.run_turn("loop", &mut collect(&mut events)).unwrap_err();
    assert_eq!(err, AssistantError::StepLimit { max_steps: 3 });
    assert_eq!(
        events.last(),
        Some(&AssistantEvent::Error(AssistantError::StepLimit {
            max_steps: 3
        }))
    );
    let calls = events
        .iter()
        .filter(|e| matches!(e, AssistantEvent::ToolCallFinished { .. }))
        .count();
    assert_eq!(calls, 3);
    assert_eq!(a.messages().len(), 1, "rolled back to the system prompt");
}

#[test]
fn observer_cancels_while_streaming() {
    let backend = ScriptedBackend::new(vec![ScriptedTurn::text("one two three four")]);
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::default());
    let mut tokens = 0;
    let err = a
        .run_turn("hi", &mut |e| {
            if matches!(e, AssistantEvent::Token(_)) {
                tokens += 1;
                return tokens < 2;
            }
            true
        })
        .unwrap_err();
    assert_eq!(err, AssistantError::Cancelled);
    assert_eq!(tokens, 2);
    assert_eq!(a.messages().len(), 1);
}

#[test]
fn cancel_handle_stops_before_the_next_step() {
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("list_components", json!({})),
        ScriptedTurn::text("never reached"),
    ]);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::default());
    let handle = a.cancel_handle();
    let err = a
        .run_turn("hi", &mut |e| {
            if matches!(e, AssistantEvent::ToolCallFinished { .. }) {
                // e.g. the UI's stop button on another thread
                handle.cancel();
            }
            true
        })
        .unwrap_err();
    assert_eq!(err, AssistantError::Cancelled);
    assert_eq!(log.lock().unwrap().len(), 1);
    // The next turn starts uncancelled.
    let backend = ScriptedBackend::new(vec![ScriptedTurn::text("ok")]);
    let mut b = Assistant::new(Box::new(backend), AssistantConfig::default());
    b.cancel_handle().cancel();
    assert_eq!(b.run_turn("hi", &mut |_| true).unwrap().text, "ok");
}

#[test]
fn long_tool_results_are_truncated_for_the_model_only() {
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("list_components", json!({})),
        ScriptedTurn::text("Here is the list."),
    ]);
    let config = AssistantConfig {
        max_tool_result_chars: 300,
        ..AssistantConfig::default()
    };
    let mut a = Assistant::new(Box::new(backend), config);
    let mut events = Vec::new();
    a.run_turn("list", &mut collect(&mut events)).unwrap();
    let tool_msg = &a.messages()[3];
    assert!(tool_msg.content.chars().count() <= 300);
    assert!(tool_msg.content.contains("truncated by Jouleon"));
    let full = tools::call("list_components", &json!({})).unwrap();
    assert!(full.to_string().len() > 300);
    assert!(events.iter().any(
        |e| matches!(e, AssistantEvent::ToolCallFinished { result: Ok(v), .. } if *v == full)
    ));
}

#[test]
fn long_arrays_are_shortened_to_valid_json() {
    let v = json!({ "total_w": 1.5, "points": (0..1000).collect::<Vec<_>>(), "nested": [{ "xs": (0..50).collect::<Vec<_>>() }] });
    let s = shorten_tool_result(&v, 400);
    assert!(s.chars().count() <= 400, "{s}");
    let back: Value = serde_json::from_str(&s).unwrap();
    assert_eq!(back["total_w"], json!(1.5));
    assert!(back["points"].as_array().unwrap().len() <= 33);
    assert!(s.contains("more items (truncated by Jouleon)"));
    // Fits: unchanged.
    assert_eq!(
        shorten_tool_result(&json!({"a": [1, 2]}), 300),
        "{\"a\":[1,2]}"
    );
}

#[test]
fn truncation_respects_characters() {
    let s = "Ω".repeat(1000);
    let t = truncate_tool_result(&s, 250);
    assert!(t.chars().count() <= 250);
    assert!(t.starts_with("ΩΩ"));
    assert_eq!(truncate_tool_result("short", 10), "short");
    // Below the minimum budget the minimum applies.
    assert!(truncate_tool_result(&s, 1).chars().count() <= 200);
}

#[test]
fn tools_outside_the_set_and_tool_errors_go_back_to_the_model() {
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::calls(vec![
            ("transient_simulate", json!({})),
            ("buck_losses", json!({ "v_in": 48 })),
        ]),
        ScriptedTurn::text("No tool fits."),
    ]);
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::German));
    let answer = a.run_turn("?", &mut |_| true).unwrap();
    let e0 = answer.tool_calls[0].result.as_ref().unwrap_err();
    assert!(e0.contains("not available"), "{e0}");
    assert!(answer.tool_calls[1].result.is_err());
    let tool_msgs: Vec<&ChatMessage> = a
        .messages()
        .iter()
        .filter(|m| m.role == Role::Tool)
        .collect();
    assert_eq!(tool_msgs.len(), 2);
    assert!(tool_msgs[0].content.starts_with("{\"error\":"));
    assert_eq!(a.messages()[0].content, SYSTEM_PROMPT_DE);
    // The full set offers the circuit tools.
    let a = Assistant::new(
        Box::new(ScriptedBackend::new(vec![])),
        AssistantConfig::cloud(Language::English),
    );
    assert!(a
        .tool_specs()
        .iter()
        .any(|s| s.name == "transient_simulate"));
}

#[test]
fn backend_errors_end_the_turn() {
    let backend = ScriptedBackend::new(vec![ScriptedTurn::Error(LlmError::ContextOverflow {
        needed_tokens: 9000,
        n_ctx: 4096,
    })]);
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::default());
    let mut events = Vec::new();
    let err = a.run_turn("hi", &mut collect(&mut events)).unwrap_err();
    assert!(matches!(
        err,
        AssistantError::Backend(LlmError::ContextOverflow { .. })
    ));
    assert!(matches!(events.last(), Some(AssistantEvent::Error(_))));
    // The conversation goes on after an error.
    assert_eq!(a.messages().len(), 1);
}

#[test]
fn raw_backend_content_is_kept_in_the_conversation() {
    let backend = ScriptedBackend::new(vec![ScriptedTurn::Turn(ModelTurn {
        text: "ok".into(),
        tool_calls: Vec::new(),
        raw: Some(json!([{ "type": "thinking" }])),
    })]);
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::default());
    a.run_turn("hi", &mut |_| true).unwrap();
    assert_eq!(a.messages()[2].raw, Some(json!([{ "type": "thinking" }])));
}
