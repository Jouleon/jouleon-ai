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

#[test]
fn local_config_requires_a_tool_call_only_in_the_first_turn() {
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("list_components", json!({})),
        ScriptedTurn::text("Here is the list."),
        ScriptedTurn::call("list_components", json!({})),
        ScriptedTurn::text("Same list."),
    ]);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    a.run_turn("list", &mut |_| true).unwrap();
    a.run_turn("again", &mut |_| true).unwrap();
    let forced: Vec<bool> = log
        .lock()
        .unwrap()
        .iter()
        .map(|r| r.options.require_tool_call)
        .collect();
    // First turn after each user message only.
    assert_eq!(forced, [true, false, true, false]);
}

#[test]
fn cloud_config_never_requires_a_tool_call() {
    let backend = ScriptedBackend::new(vec![ScriptedTurn::text("Hi.")]).with_local(false);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::cloud(Language::English));
    a.run_turn("hello", &mut |_| true).unwrap();
    assert!(!log.lock().unwrap()[0].options.require_tool_call);
}

#[test]
fn no_suitable_tool_gives_a_short_hint_without_numbers() {
    let backend = ScriptedBackend::new(vec![ScriptedTurn::call(
        crate::NO_TOOL,
        json!({"reason": "weather question"}),
    )]);
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::German));
    let mut events = Vec::new();
    let answer = a
        .run_turn("Wie wird das Wetter?", &mut collect(&mut events))
        .unwrap();
    assert!(answer
        .text
        .starts_with("Dafür passt kein Jouleon-Werkzeug (weather question)"));
    assert!(answer.tool_calls.is_empty());
    assert!(answer.unverified_numbers.is_empty());
    // The pseudo tool is never executed.
    assert!(!events
        .iter()
        .any(|e| matches!(e, AssistantEvent::ToolCallStarted { .. })));
    let last = a.messages().last().unwrap();
    assert_eq!(last.role, Role::Assistant);
    assert!(last.tool_calls.is_empty());
}

#[test]
fn invented_tool_result_is_retried_once_with_a_hint() {
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::text("Tool result: buck_losses total 12.3 W"),
        ScriptedTurn::call("list_components", json!({})),
        ScriptedTurn::text("The library lists the parts."),
    ]);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    let mut events = Vec::new();
    let answer = a
        .run_turn("Which parts?", &mut collect(&mut events))
        .unwrap();
    assert_eq!(answer.text, "The library lists the parts.");
    assert!(events
        .iter()
        .any(|e| matches!(e, AssistantEvent::Retry { .. })));
    // The invented text is not in the conversation; the hint is, and the retry is forced.
    assert!(!a.messages().iter().any(|m| m.content.contains("12.3")));
    assert!(a
        .messages()
        .iter()
        .any(|m| m.role == Role::User && m.content.starts_with("Jouleon: your last reply")));
    let forced: Vec<bool> = log
        .lock()
        .unwrap()
        .iter()
        .map(|r| r.options.require_tool_call)
        .collect();
    assert_eq!(forced, [true, true, false]);
}

#[test]
fn invented_tool_result_twice_is_an_error() {
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::text("{\"losses\": 16.32}"),
        ScriptedTurn::text("Tool-Ergebnis: 16.32 W"),
    ]);
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::German));
    let err = a.run_turn("Verluste?", &mut |_| true).unwrap_err();
    assert_eq!(err, AssistantError::InventedToolResult);
    // Rolled back to the system prompt.
    assert_eq!(a.messages().len(), 1);
}

#[test]
fn tool_result_wording_after_a_real_call_is_accepted() {
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("list_components", json!({})),
        ScriptedTurn::text("The tool result lists the parts."),
    ]);
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    let answer = a.run_turn("parts?", &mut |_| true).unwrap();
    assert_eq!(answer.text, "The tool result lists the parts.");
}

#[test]
fn invented_tool_result_detection() {
    for t in [
        "Tool result: 3 W",
        "  {\"a\": 1}",
        "[1, 2]",
        "Laut Tool-Ergebnis sind es 3 W",
        "Das Werkzeugergebnis lautet",
        "TOOL OUTPUT: x",
    ] {
        assert!(looks_like_invented_tool_result(t), "{t}");
    }
    for t in [
        "No tool fits this question.",
        "Die Verluste hängen von R_DS(on) ab.",
        "",
    ] {
        assert!(!looks_like_invented_tool_result(t), "{t}");
    }
}

fn spec(name: &str) -> ToolSpec {
    tools::specs().into_iter().find(|s| s.name == name).unwrap()
}

#[test]
fn hints_for_missing_arguments_name_the_field_and_its_unit() {
    let h = tool_error_hint(
        &spec("field2d_extract_rl"),
        "geometry: missing number: r_return",
    )
    .unwrap();
    assert!(h.starts_with("geometry.r_return is required here ("), "{h}");
    assert!(
        h.contains("radius of the coaxial thin return conductor"),
        "{h}"
    );
    assert!(h.contains(" in m"), "{h}");
    assert!(
        h.contains("add \"r_return\": <value> to \"geometry\""),
        "{h}"
    );
    let h = tool_error_hint(
        &spec("field2d_extract_rl"),
        "materials: missing number: sigma",
    )
    .unwrap();
    assert!(h.contains("materials.sigma"), "{h}");
    assert!(h.contains("S/m"), "{h}");
    let h = tool_error_hint(
        &spec("magnetics_losses"),
        "core: give steinmetz or material, not both",
    )
    .unwrap();
    assert!(
        h.starts_with("Pass only one of steinmetz and material"),
        "{h}"
    );
    let h = tool_error_hint(
        &spec("buck_thermal"),
        "give either high_side_id or high_side, not both",
    )
    .unwrap();
    assert!(
        h.starts_with("Pass only one of high_side_id and high_side"),
        "{h}"
    );
    assert_eq!(
        tool_error_hint(&spec("buck_losses"), "v_in must be > 0"),
        None
    );
}

#[test]
fn tool_errors_reach_the_model_with_a_hint_and_the_user_unchanged() {
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call(
            "field2d_extract_rl",
            json!({"template": "busbar", "geometry": {"width": 0.01, "thickness": 0.002},
                   "materials": {"sigma": 5.8e7}, "frequencies": [0]}),
        ),
        ScriptedTurn::text("The radius of the return conductor is missing."),
    ]);
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    let answer = a.run_turn("busbar R?", &mut |_| true).unwrap();
    let err = answer.tool_calls[0].result.clone().unwrap_err();
    assert!(err.contains("missing number: r_return"), "{err}");
    assert!(!err.contains("hint"));
    let to_model = last_tool_result(a.messages());
    assert_eq!(to_model["error"], json!(err));
    assert!(to_model["hint"]
        .as_str()
        .unwrap()
        .starts_with("geometry.r_return is required here"));
}

#[test]
fn failed_tool_calls_are_repaired_with_a_forced_call_at_most_twice() {
    let bad = json!({"template": "busbar", "geometry": {"width": 0.01, "thickness": 0.002},
                     "materials": {"sigma": 5.8e7}, "frequencies": [0]});
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("field2d_extract_rl", bad.clone()),
        ScriptedTurn::call("field2d_extract_rl", bad.clone()),
        ScriptedTurn::call("field2d_extract_rl", bad),
        ScriptedTurn::text("The return radius is missing."),
    ]);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    a.run_turn("busbar R?", &mut |_| true).unwrap();
    let forced: Vec<bool> = log
        .lock()
        .unwrap()
        .iter()
        .map(|r| r.options.require_tool_call)
        .collect();
    assert_eq!(forced, [true, true, true, false]);
}

#[test]
fn no_tool_in_a_repair_turn_lets_the_model_answer() {
    let bad = json!({"template": "busbar", "geometry": {"width": 0.01, "thickness": 0.002},
                     "materials": {"sigma": 5.8e7}, "frequencies": [0]});
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("field2d_extract_rl", bad),
        ScriptedTurn::call(crate::NO_TOOL, json!({"reason": "cannot fix"})),
        ScriptedTurn::text("The tool needs the return radius r_return."),
    ]);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    let answer = a.run_turn("busbar R?", &mut |_| true).unwrap();
    assert_eq!(answer.text, "The tool needs the return radius r_return.");
    assert_eq!(answer.steps, 3);
    let forced: Vec<bool> = log
        .lock()
        .unwrap()
        .iter()
        .map(|r| r.options.require_tool_call)
        .collect();
    assert_eq!(forced, [true, true, false]);
}

// ---------------------------------------------------------------------------------------------
// Project context (V1-AI-01)
// ---------------------------------------------------------------------------------------------

/// The example project of the eval prompt `project-eval` (format 5, half bridge).
fn open_project() -> Value {
    json!({
        "format_version": 5, "name": "Example: SiC half bridge", "units": "si",
        "parts": [
            { "id": "high_side", "library_id": "example-sic-1200v", "kind": "mosfet" },
            { "id": "low_side", "library_id": "example-sic-1200v", "kind": "mosfet" }
        ],
        "thermal": { "type": "per_device", "t_ambient": 40.0, "devices": [
            { "part": "high_side", "r_case_ambient": 1.0 },
            { "part": "low_side", "r_case_ambient": 1.0 }
        ] },
        "study": { "type": "half_bridge",
                   "operating_point": { "v_dc": 800.0, "v_out": 400.0, "i_l_avg": 20.0,
                                        "i_ripple": 8.0, "f_sw": 50000.0 },
                   "high_side": "high_side", "low_side": "low_side" },
        "simulation": { "mode": "analytic" }
    })
}

/// Acceptance 2 of V1-AI-01: with the open project as context the model calls
/// evaluate_project without `project` and gets the project's result.
#[test]
fn open_project_is_evaluated_without_the_model_sending_it() {
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("evaluate_project", json!({})),
        ScriptedTurn::dynamic(|m| {
            let r = last_tool_result(m);
            ModelTurn {
                text: format!(
                    "evaluate_project: total loss {} W at v_dc = 800 V.",
                    r["total_loss_w"]
                ),
                ..ModelTurn::default()
            }
        }),
    ]);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::default());
    a.set_project(Some(open_project())).unwrap();
    let answer = a.run_turn("Evaluate my project.", &mut |_| true).unwrap();
    let direct = tools::call("evaluate_project", &json!({ "project": open_project() })).unwrap();
    assert_eq!(answer.tool_calls[0].arguments, json!({}));
    assert_eq!(answer.tool_calls[0].result, Ok(direct.clone()));
    // 800 V is quoted from the project, not from a tool result or the user.
    assert!(answer.unverified_numbers.is_empty(), "{answer:?}");

    // The model saw the summary and a schema in which project is optional.
    let system = log.lock().unwrap()[0].messages[0].content.clone();
    assert!(system.starts_with(SYSTEM_PROMPT_EN), "{system}");
    assert!(system.contains("Open project in Jouleon: \"Example: SiC half bridge\""));
    assert!(system.contains("v_dc = 800.0"), "{system}");
    let eval = a
        .tool_specs()
        .iter()
        .find(|t| t.name == "evaluate_project")
        .unwrap();
    assert!(!eval.input_schema["required"]
        .as_array()
        .unwrap()
        .contains(&json!("project")));
}

#[test]
fn project_can_be_replaced_and_cleared() {
    let mut a = Assistant::new(
        Box::new(ScriptedBackend::new(vec![])),
        AssistantConfig::local(Language::German),
    );
    assert!(a.project().is_none());
    assert_eq!(a.messages()[0].content, SYSTEM_PROMPT_DE);
    a.set_project(Some(open_project())).unwrap();
    assert!(a.messages()[0].content.contains("geöffnetes Projekt"));
    // reset and set_language keep the project.
    a.reset();
    assert!(a.messages()[0].content.contains("geöffnetes Projekt"));
    a.set_language(Language::English);
    assert!(a.messages()[0].content.contains("Open project in Jouleon"));
    // Not an object: rejected, the old project stays.
    assert!(a.set_project(Some(json!([1, 2]))).is_err());
    assert_eq!(a.project(), Some(&open_project()));
    a.set_project(None).unwrap();
    assert_eq!(a.messages()[0].content, SYSTEM_PROMPT_EN);
    let eval = a
        .tool_specs()
        .iter()
        .find(|t| t.name == "evaluate_project")
        .unwrap();
    assert!(eval.input_schema["required"]
        .as_array()
        .unwrap()
        .contains(&json!("project")));
}

/// Without an open project an omitted `project` stays the old tool error; a project
/// passed by the model wins over the open one.
#[test]
fn project_argument_rules() {
    let ctx = tools::ToolContext::with_project(open_project()).unwrap();
    let err = tools::call("evaluate_project", &json!({})).unwrap_err();
    assert_eq!(err, "missing object: project");
    let mut other = open_project();
    other["study"]["operating_point"]["i_l_avg"] = json!(10.0);
    let with_other = tools::call_with(
        "evaluate_project",
        &json!({ "project": other.clone() }),
        &ctx,
    )
    .unwrap();
    assert_eq!(
        with_other,
        tools::call("evaluate_project", &json!({ "project": other })).unwrap()
    );
    let v = tools::call_with("validate_project", &json!({}), &ctx).unwrap();
    assert_eq!(v["name"], "Example: SiC half bridge");
}

/// list_components / get_component see the components embedded in the open project.
#[test]
fn embedded_components_are_listed_and_fetched() {
    let mut record =
        serde_json::to_value(jouleon_library::find("example-si-100v").unwrap()).unwrap();
    record["id"] = json!("example-project-switch");
    let mut project = open_project();
    project["components"] = json!({ "parts": [record.clone()] });
    let ctx = tools::ToolContext::with_project(project).unwrap();
    assert_eq!(ctx.components.parts.len(), 1);

    let list = tools::call_with("list_components", &json!({}), &ctx).unwrap();
    let builtin = tools::call("list_components", &json!({})).unwrap();
    let list = list.as_array().unwrap();
    assert_eq!(list.len(), builtin.as_array().unwrap().len() + 1);
    let last = list.last().unwrap();
    assert_eq!(last["id"], "example-project-switch");
    assert_eq!(last["origin"], "project");
    assert!(builtin
        .as_array()
        .unwrap()
        .iter()
        .all(|e| e.get("origin").is_none()));

    let got = tools::call_with(
        "get_component",
        &json!({ "id": "example-project-switch" }),
        &ctx,
    )
    .unwrap();
    assert_eq!(got["origin"], "project");
    assert_eq!(got["component"], record);
    assert!(tools::call("get_component", &json!({ "id": "example-project-switch" })).is_err());
    let b = tools::call_with("get_component", &json!({ "id": "example-si-100v" }), &ctx).unwrap();
    assert!(b.get("origin").is_none());

    // A malformed section is reported when the project is set.
    let mut bad = open_project();
    bad["components"] = json!({ "parts": [{ "id": "x" }] });
    let e = tools::ToolContext::with_project(bad).unwrap_err();
    assert!(e.starts_with("project components:"), "{e}");
}

/// The inputs of the reference cases of the tools added for the v2.0 cases (V20-REF) satisfy
/// the tools' input schemas, including the unknown-key rule of the eval check.
#[test]
fn v20_reference_case_inputs_satisfy_the_tool_schemas() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/reference");
    let cases = [
        "mission/rc-step",
        "mission/rc-step-trapezoidal",
        "mission/periodic-square",
        "mission/energy-balance",
        "mission/rainflow-astm-e1049",
        "field2d/f6-transient-slab-first-mode",
        "field2d/f6-axisym-hollow-cylinder",
        "field2d/f2-saturated-gapped-ring",
        "magnetics/design-buck-proposal",
        "optimize/buck-f-sw-isothermal",
        "examples/buck-drive-cycle-mission",
    ];
    for id in cases {
        let text = std::fs::read_to_string(dir.join(id).join("case.json")).unwrap();
        let case: serde_json::Value = serde_json::from_str(&text).unwrap();
        let spec = spec(case["tool"].as_str().unwrap());
        let errors = super::schema::validate(&spec.input_schema, &case["input"]);
        assert!(errors.is_empty(), "{id}: {errors:?}");
    }
}
