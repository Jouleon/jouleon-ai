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
        // Answer after the unrepaired buck_losses error: asked once more (failed-call re-ask).
        ScriptedTurn::text("No tool fits."),
        ScriptedTurn::call(crate::NO_TOOL, json!({ "reason": "cannot fix" })),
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
    // A project part id passed as a library id (v2.12.0 eval, project-eval).
    let h = tool_error_hint(&spec("buck_losses"), "unknown component: high_side").unwrap();
    assert!(
        h.starts_with("\"high_side\" is not an id of the component library"),
        "{h}"
    );
    assert!(h.contains("list_components"), "{h}");
    assert!(
        h.contains(
            "call evaluate_project with that JSON unchanged as project instead of buck_losses"
        ),
        "{h}"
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
        // Answer after the unrepaired error: asked once more (failed-call re-ask), the model
        // reports that no tool fits and answers.
        ScriptedTurn::text("The radius of the return conductor is missing."),
        ScriptedTurn::call(crate::NO_TOOL, json!({ "reason": "r_return unknown" })),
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
        // The answer after the unrepaired error is discarded once (failed-call re-ask, not a
        // repair): one more forced turn, whose no_tool reply lets the model answer.
        ScriptedTurn::call(crate::NO_TOOL, json!({ "reason": "r_return unknown" })),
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
    // Two repair turns after the first and second failure, none after the third.
    assert_eq!(forced, [true, true, true, false, true, false]);
}

#[test]
fn no_tool_in_a_repair_turn_lets_the_model_answer() {
    let bad = json!({"template": "busbar", "geometry": {"width": 0.01, "thickness": 0.002},
                     "materials": {"sigma": 5.8e7}, "frequencies": [0]});
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("field2d_extract_rl", bad),
        ScriptedTurn::call(crate::NO_TOOL, json!({"reason": "cannot fix"})),
        ScriptedTurn::text("The radius is missing."),
        // That answer follows an unrepaired error: discarded once, forced turn, and no_tool
        // there again lets the model answer.
        ScriptedTurn::call(crate::NO_TOOL, json!({"reason": "cannot fix"})),
        ScriptedTurn::text("The tool needs the return radius r_return."),
    ]);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    let answer = a.run_turn("busbar R?", &mut |_| true).unwrap();
    assert_eq!(answer.text, "The tool needs the return radius r_return.");
    assert_eq!(answer.steps, 5);
    let forced: Vec<bool> = log
        .lock()
        .unwrap()
        .iter()
        .map(|r| r.options.require_tool_call)
        .collect();
    assert_eq!(forced, [true, true, false, true, false]);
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
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/shared/reference");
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

// ---------------------------------------------------------------------------------------------
// list_components → get_component follow-up (#173 item 3) and engineering units (item 2)
// ---------------------------------------------------------------------------------------------

/// `require_tool_call` of every backend request.
fn forced(log: &ScriptLog) -> Vec<bool> {
    log.lock()
        .unwrap()
        .iter()
        .map(|r| r.options.require_tool_call)
        .collect()
}

#[test]
fn listed_but_unfetched_component_is_fetched_with_a_forced_call() {
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("list_components", json!({})),
        // About to answer from the list: discarded, hint, forced call.
        ScriptedTurn::text("The list names example-si-100v."),
        ScriptedTurn::call("get_component", json!({ "id": "example-si-100v" })),
        ScriptedTurn::text("get_component gives the record."),
    ]);
    let log = backend.log();
    let mut events = Vec::new();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    let answer = a
        .run_turn(
            "What is the R_DS(on) of the EXAMPLE-SI-100V?",
            &mut collect(&mut events),
        )
        .unwrap();
    assert_eq!(forced(&log), [true, false, true, false]);
    assert_eq!(answer.tool_calls.len(), 2);
    assert_eq!(answer.text, "get_component gives the record.");
    assert!(events.iter().any(
        |e| matches!(e, AssistantEvent::Retry { reason } if reason.contains("example-si-100v"))
    ));
    // The forced turn saw the hint right after the list result; the discarded answer is gone.
    let log = log.lock().unwrap();
    let msgs = &log[2].messages;
    let hint = msgs.last().unwrap();
    assert_eq!(hint.role, Role::User);
    assert_eq!(
        hint.content,
        Language::English.fetch_component_hint("example-si-100v")
    );
    assert!(hint.content.contains("get_component"));
    assert_eq!(msgs[msgs.len() - 2].role, Role::Tool);
    assert!(a
        .messages()
        .iter()
        .all(|m| m.content != "The list names example-si-100v."));
}

#[test]
fn no_follow_up_when_the_id_was_used_or_fetched() {
    let prompt = "What are the switch losses of a synchronous buck converter from 48 V to 12 V \
                  at 20 A, 200 kHz and 4 A ripple? Both switches are example-si-100v.";
    // The id is a call argument (buck-losses), in the same turn as the list or later.
    let scripts = [
        vec![
            ScriptedTurn::calls(vec![
                ("list_components", json!({})),
                ("buck_losses", buck_args()),
            ]),
            ScriptedTurn::text("Done."),
        ],
        vec![
            ScriptedTurn::call("buck_losses", buck_args()),
            ScriptedTurn::call("list_components", json!({})),
            ScriptedTurn::text("Done."),
        ],
        // Fetched in the same turn as the list.
        vec![
            ScriptedTurn::calls(vec![
                ("list_components", json!({})),
                ("get_component", json!({ "id": "example-si-100v" })),
            ]),
            ScriptedTurn::text("Done."),
        ],
        // Finding 2 of the v2.12.0 review: listed first, then the loss tool with the id.
        vec![
            ScriptedTurn::call("list_components", json!({})),
            ScriptedTurn::call("buck_losses", buck_args()),
            ScriptedTurn::text("Done."),
        ],
    ];
    for (i, turns) in scripts.into_iter().enumerate() {
        let n = turns.len();
        let backend = ScriptedBackend::new(turns);
        let log = backend.log();
        let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
        a.run_turn(prompt, &mut |_| true).unwrap();
        let mut want = vec![false; n];
        want[0] = true;
        assert_eq!(forced(&log), want, "script {i}");
        assert!(
            a.messages()
                .iter()
                .all(|m| !m.content.contains("Call get_component with id")),
            "script {i}"
        );
    }
    // An id the user does not name as a whole token: no follow-up.
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("list_components", json!({})),
        ScriptedTurn::text("Here is the list."),
    ]);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    a.run_turn("Is there an example-si-100v2 or an si-100v?", &mut |_| true)
        .unwrap();
    assert_eq!(forced(&log), [true, false]);
}

#[test]
fn follow_up_is_forced_at_most_once_per_message() {
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("list_components", json!({})),
        ScriptedTurn::text("Discarded."),
        // The model ignores the hint and lists again, then answers: no second follow-up.
        ScriptedTurn::call("list_components", json!({})),
        ScriptedTurn::text("Here is the list."),
        // Next user message: the follow-up is available again.
        ScriptedTurn::call("list_components", json!({})),
        ScriptedTurn::text("Discarded."),
        ScriptedTurn::call(crate::NO_TOOL, json!({ "reason": "none" })),
        ScriptedTurn::text("The list names it."),
    ]);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::German));
    let answer = a
        .run_turn("Daten von example-igbt-1200v?", &mut |_| true)
        .unwrap();
    assert_eq!(answer.text, "Here is the list.");
    assert_eq!(forced(&log), [true, false, true, false]);
    // NO_TOOL in the forced turn falls through to an answer.
    let answer = a
        .run_turn("Und example-igbt-1200v?", &mut |_| true)
        .unwrap();
    assert_eq!(answer.text, "The list names it.");
    assert_eq!(
        forced(&log),
        [true, false, true, false, true, false, true, false]
    );
    let hints = a
        .messages()
        .iter()
        .filter(|m| m.content == Language::German.fetch_component_hint("example-igbt-1200v"))
        .count();
    assert_eq!(hints, 2);
    assert!(a.messages().iter().all(|m| m.content != "Discarded."));
}

#[test]
fn loss_prompts_that_name_a_component_are_not_interrupted_after_a_list() {
    // Finding 2 of the v2.12.0 review: list_components → loss tool → answer, for the built-in
    // prompts that name a library component, gets no hint and no forced call.
    let prompts = crate::assistant::eval::builtin_prompts().unwrap();
    for id in ["buck-losses", "b6-losses"] {
        let p = prompts.iter().find(|p| p.id == id).unwrap();
        let calls: Vec<(&str, Value)> = p
            .example_calls
            .iter()
            .map(|c| (c.name.as_str(), c.arguments.clone()))
            .collect();
        let backend = ScriptedBackend::new(vec![
            ScriptedTurn::call("list_components", json!({})),
            ScriptedTurn::calls(calls.clone()),
            ScriptedTurn::text("Done."),
        ]);
        let log = backend.log();
        let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
        let answer = a.run_turn(&p.prompt, &mut |_| true).unwrap();
        assert_eq!(forced(&log), [true, false, false], "{id}");
        assert_eq!(answer.tool_calls.len(), 1 + calls.len(), "{id}");
        assert!(answer.tool_calls.iter().all(|c| c.result.is_ok()), "{id}");
        assert!(
            a.messages()
                .iter()
                .all(|m| !m.content.contains("get_component with id")),
            "{id}"
        );
    }
}

#[test]
fn cloud_config_has_no_follow_up_and_raw_numbers() {
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("list_components", json!({})),
        ScriptedTurn::text("Here is the list."),
    ]);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::cloud(Language::English));
    a.run_turn("example-si-100v?", &mut |_| true).unwrap();
    assert_eq!(forced(&log), [false, false]);
    let full = tools::call("list_components", &json!({})).unwrap();
    assert_eq!(last_tool_result(a.messages()), full);
}

#[test]
fn model_sees_engineering_units_and_the_guard_traces_them() {
    let args = json!({ "template": "busbar",
        "geometry": { "width": 0.01, "thickness": 0.002, "r_return": 0.05 },
        "materials": { "sigma": 5.8e7 }, "frequencies": [0] });
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("field2d_extract_rl", args.clone()),
        ScriptedTurn::dynamic(|m| {
            // Quote the first formatted string of the tool message.
            let r = last_tool_result(m);
            let s = r.to_string();
            let at = s.find("Ω/m\"").unwrap();
            let start = s[..at].rfind('"').unwrap() + 1;
            ModelTurn {
                text: format!(
                    "field2d_extract_rl gives R' = {}.",
                    &s[start..at + "Ω/m".len()]
                ),
                ..ModelTurn::default()
            }
        }),
    ]);
    let mut events = Vec::new();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    let answer = a
        .run_turn("Busbar R and L at DC?", &mut collect(&mut events))
        .unwrap();
    let raw = tools::call("field2d_extract_rl", &args).unwrap();
    // Events and records carry the raw result, the model saw the formatted one.
    assert_eq!(answer.tool_calls[0].result, Ok(raw.clone()));
    assert!(events
        .iter()
        .any(|e| matches!(e, AssistantEvent::ToolCallFinished { result: Ok(v), .. } if *v == raw)));
    let shown = last_tool_result(a.messages());
    assert_eq!(shown, units::engineering(&raw));
    assert_ne!(shown, raw);
    assert!(answer.text.contains("Ω/m"), "{}", answer.text);
    assert!(answer.unverified_numbers.is_empty(), "{answer:?}");
    // The eval's citation check reads the raw results.
    let raw_text = raw.to_string();
    assert!(
        guard::cited(&answer.text, &[&raw_text]) > 0,
        "{}",
        answer.text
    );
}

// ---------------------------------------------------------------------------------------------
// Refusal that names a tool, pasted project JSON (#173, second fix round of the 7B eval)
// ---------------------------------------------------------------------------------------------

/// The example call of a built-in eval prompt, as a scripted turn.
fn example_call(id: &str) -> (String, Value) {
    let prompts = crate::assistant::eval::builtin_prompts().unwrap();
    let p = prompts.iter().find(|p| p.id == id).unwrap();
    let c = &p.example_calls[0];
    (c.name.clone(), c.arguments.clone())
}

/// The prompt text of a built-in eval prompt.
fn builtin_prompt(id: &str) -> String {
    let prompts = crate::assistant::eval::builtin_prompts().unwrap();
    prompts.iter().find(|p| p.id == id).unwrap().prompt.clone()
}

/// The reason of the 7B refusal in the v2.12.0 eval (tj-step, seed 1246713165).
const TJ_STEP_REFUSAL: &str = "No specific tool is designed to simulate the temperature \
    response of a component with a given Foster network over time steps. However, we can use \
    the thermal_step_response tool to approximate this scenario.";

#[test]
fn refusal_that_names_an_offered_tool_is_asked_again_once() {
    let (name, args) = example_call("tj-step");
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call(crate::NO_TOOL, json!({ "reason": TJ_STEP_REFUSAL })),
        ScriptedTurn::call(&name, args.clone()),
        ScriptedTurn::text("thermal_step_response gives the curve."),
    ]);
    let log = backend.log();
    let mut events = Vec::new();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    let answer = a
        .run_turn(&builtin_prompt("tj-step"), &mut collect(&mut events))
        .unwrap();
    assert_eq!(forced(&log), [true, true, false]);
    assert_eq!(answer.text, "thermal_step_response gives the curve.");
    assert_eq!(answer.tool_calls.len(), 1);
    assert_eq!(answer.tool_calls[0].name, "thermal_step_response");
    // The real tool ran with the example arguments.
    assert_eq!(
        answer.tool_calls[0].result,
        Ok(tools::call("thermal_step_response", &args).unwrap())
    );
    assert!(events
        .iter()
        .any(|e| matches!(e, AssistantEvent::Retry { reason }
        if reason.contains("thermal_step_response"))));
    // The forced turn saw the hint right after the user message; the refusal is gone.
    let log = log.lock().unwrap();
    let msgs = &log[1].messages;
    assert_eq!(
        msgs.last().unwrap().content,
        Language::English.named_tool_hint("thermal_step_response")
    );
    assert_eq!(msgs[msgs.len() - 2].content, builtin_prompt("tj-step"));
    assert!(a
        .messages()
        .iter()
        .all(|m| !m.content.contains("No Jouleon tool fits")));
}

#[test]
fn second_refusal_stays_a_refusal_and_the_budget_is_per_message() {
    let refusal = || {
        ScriptedTurn::call(
            crate::NO_TOOL,
            json!({ "reason": "Kein Tool; evtl. THERMAL_IMPEDANCE." }),
        )
    };
    let backend = ScriptedBackend::new(vec![
        refusal(),
        refusal(),
        // Next user message: asked again once more.
        refusal(),
        refusal(),
    ]);
    let log = backend.log();
    let mut events = Vec::new();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::German));
    for i in 1..=2 {
        let answer = a
            .run_turn("Zth eines Kühlkörpers?", &mut collect(&mut events))
            .unwrap();
        assert!(
            answer.text.starts_with("Dafür passt kein Jouleon-Werkzeug"),
            "{answer:?}"
        );
        assert!(answer.tool_calls.is_empty());
        assert_eq!(forced(&log).len(), 2 * i);
    }
    assert_eq!(forced(&log), [true, true, true, true]);
    let hints = a
        .messages()
        .iter()
        .filter(|m| m.content == Language::German.named_tool_hint("thermal_impedance"))
        .count();
    assert_eq!(hints, 2);
    assert_eq!(
        events
            .iter()
            .filter(|e| matches!(e, AssistantEvent::Retry { .. }))
            .count(),
        2
    );
}

#[test]
fn refusal_that_names_no_offered_tool_stays_a_refusal() {
    for reason in [
        "weather question",
        "",
        // Not whole tokens of a tool name.
        "a thermal step response tool would be needed",
        "thermal_step_responses are not supported",
        "use my_thermal_impedance",
        // A tool of the full set only, not offered to a local model.
        "rainflow counting is needed",
        // The pseudo tool itself.
        "no_suitable_tool",
    ] {
        let backend = ScriptedBackend::new(vec![ScriptedTurn::call(
            crate::NO_TOOL,
            json!({ "reason": reason }),
        )]);
        let log = backend.log();
        let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
        let answer = a.run_turn("Something else?", &mut |_| true).unwrap();
        assert!(answer.text.starts_with("No Jouleon tool fits"), "{reason}");
        assert_eq!(forced(&log), [true], "{reason}");
    }
    assert!(!ToolSet::Compact.contains("rainflow"));
}

#[test]
fn cloud_config_accepts_a_refusal_that_names_a_tool() {
    let backend = ScriptedBackend::new(vec![ScriptedTurn::call(
        crate::NO_TOOL,
        json!({ "reason": TJ_STEP_REFUSAL }),
    )])
    .with_local(false);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::cloud(Language::English));
    let answer = a
        .run_turn(&builtin_prompt("tj-step"), &mut |_| true)
        .unwrap();
    assert!(answer.text.starts_with("No Jouleon tool fits"));
    assert_eq!(forced(&log), [false]);
}

#[test]
fn negated_tool_mention_is_asked_once_and_a_second_refusal_is_the_answer() {
    const REASON: &str = "buck_losses only models a buck, not a flyback";
    let second = "No offered tool models a flyback converter.";
    for language in [Language::English, Language::German] {
        let backend = ScriptedBackend::new(vec![
            ScriptedTurn::call(crate::NO_TOOL, json!({ "reason": REASON })),
            ScriptedTurn::call(crate::NO_TOOL, json!({ "reason": second })),
        ]);
        let log = backend.log();
        let mut events = Vec::new();
        let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(language));
        let answer = a
            .run_turn(
                "Losses of a 48 V to 12 V flyback at 100 kHz?",
                &mut collect(&mut events),
            )
            .unwrap();
        // Asked again once; the second turn is forced, so its grammar still admits no_tool.
        assert_eq!(forced(&log), [true, true]);
        assert_eq!(answer.text, language.no_tool_answer(second));
        assert!(answer.tool_calls.is_empty());
        assert_eq!(answer.steps, 2);
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, AssistantEvent::Retry { reason }
                    if reason.contains("buck_losses")))
                .count(),
            1
        );
        // The re-ask offered the exit, not an order to call buck_losses.
        let log = log.lock().unwrap();
        let hint = &log[1].messages.last().unwrap().content;
        assert_eq!(*hint, language.named_tool_hint("buck_losses"));
        assert!(!hint.contains("Call buck_losses now"), "{hint}");
    }
}

#[test]
fn named_tool_finds_the_earliest_whole_token() {
    let specs = ToolSet::Compact.specs();
    let find = |r: &str| named_tool(r, &specs);
    assert_eq!(
        find(TJ_STEP_REFUSAL).as_deref(),
        Some("thermal_step_response")
    );
    assert_eq!(
        find("Either `thermal_impedance` or thermal_step_response.").as_deref(),
        Some("thermal_impedance")
    );
    assert_eq!(find("(Buck_Losses)").as_deref(), Some("buck_losses"));
    assert_eq!(find("buck-losses"), None);
    assert_eq!(find("half_bridge_losses_v2"), None);
    assert_eq!(find(""), None);
}

#[test]
fn pasted_project_gets_the_evaluate_project_hint_and_the_example_call_evaluates() {
    let prompt = builtin_prompt("project-eval");
    let (name, args) = example_call("project-eval");
    assert_eq!(name, "evaluate_project");
    // The format-5 project of the prompt still evaluates with the current format.
    let direct = tools::call("evaluate_project", &args).unwrap();
    for language in [Language::German, Language::English] {
        let backend = ScriptedBackend::new(vec![
            ScriptedTurn::call(&name, args.clone()),
            ScriptedTurn::text("evaluate_project gives the losses."),
        ]);
        let log = backend.log();
        let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(language));
        let answer = a.run_turn(&prompt, &mut |_| true).unwrap();
        assert_eq!(forced(&log), [true, false]);
        assert_eq!(answer.tool_calls[0].result, Ok(direct.clone()));
        // The first model turn saw the user message, then the hint.
        let log = log.lock().unwrap();
        let msgs = &log[0].messages;
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[1].content, prompt);
        assert_eq!(msgs[2].role, Role::User);
        assert_eq!(
            msgs[2].content,
            language.pasted_project_hint(COMPACT_TOOLS).unwrap()
        );
    }
}

#[test]
fn pasted_project_with_an_optimise_question_goes_to_optimize_design() {
    let prompts = crate::assistant::eval::builtin_prompts_v2().unwrap();
    let p = prompts.iter().find(|p| p.id == "optimise-f-sw").unwrap();
    let project = p.project.clone().unwrap();
    let mut args = p.example_calls[0].arguments.clone();
    args["project"] = project.clone();
    assert_eq!(p.example_calls[0].name, "optimize_design");
    let direct = tools::call("optimize_design", &args).unwrap();
    // The project is pasted into the message, no project is open.
    let text = format!("{}\n\n{project}", p.prompt);
    for language in [Language::English, Language::German] {
        let backend = ScriptedBackend::new(vec![
            ScriptedTurn::call("optimize_design", args.clone()),
            ScriptedTurn::text("optimize_design proposes a switching frequency."),
        ]);
        let log = backend.log();
        let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(language));
        let answer = a.run_turn(&text, &mut |_| true).unwrap();
        assert_eq!(forced(&log), [true, false]);
        assert_eq!(answer.tool_calls.len(), 1);
        assert_eq!(answer.tool_calls[0].name, "optimize_design");
        assert_eq!(answer.tool_calls[0].result, Ok(direct.clone()));
        // The hint before the first turn is about the argument: it names optimize_design
        // with its purpose next to evaluate_project and does not order an evaluation.
        let log = log.lock().unwrap();
        let hint = &log[0].messages.last().unwrap().content;
        assert_eq!(*hint, language.pasted_project_hint(COMPACT_TOOLS).unwrap());
        let optimise = match language {
            Language::English => "optimize_design to optimise",
            Language::German => "optimize_design zum Optimieren",
        };
        assert!(hint.contains(optimise), "{hint}");
        assert!(hint.contains("evaluate_project"), "{hint}");
    }
}

#[test]
fn messages_without_a_project_and_cloud_config_get_no_project_hint() {
    let cases = [
        builtin_prompt("buck-losses"),
        "Is {\"a\": 1} a project?".to_string(),
        // A schematic file has format_version but no study.
        "Check {\"format_version\": 1, \"components\": []}".to_string(),
        // Not valid JSON.
        "{\"format_version\": 5, \"study\": {".to_string(),
        "Was bedeutet format_version und study?".to_string(),
    ];
    for text in &cases {
        let backend = ScriptedBackend::new(vec![
            ScriptedTurn::call("buck_losses", buck_args()),
            ScriptedTurn::text("Done."),
        ]);
        let log = backend.log();
        let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
        a.run_turn(text, &mut |_| true).unwrap();
        let log = log.lock().unwrap();
        assert_eq!(log[0].messages.last().unwrap().content, *text, "{text}");
    }
    // Cloud models see the project message unchanged.
    let prompt = builtin_prompt("project-eval");
    let backend = ScriptedBackend::new(vec![ScriptedTurn::text("Done.")]).with_local(false);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::cloud(Language::German));
    a.run_turn(&prompt, &mut |_| true).unwrap();
    let log = log.lock().unwrap();
    assert_eq!(log[0].messages.last().unwrap().content, prompt);
    assert!(a
        .messages()
        .iter()
        .all(|m| !m.content.contains("format_version und study")));
}

#[test]
fn project_json_detection() {
    let project = open_project().to_string();
    assert!(contains_project_json(&project));
    assert!(contains_project_json(&format!(
        "Werte {{das}} aus: {project} bitte"
    )));
    // Nested in a wrapper, and after another JSON object.
    assert!(contains_project_json(&format!(
        "{{\"project\": {project}}}"
    )));
    assert!(contains_project_json(&format!(
        "{{\"x\": 1}} and {project}"
    )));
    // Not a project.
    for text in [
        "",
        "no braces",
        "{",
        "}{",
        "{\"format_version\": \"5\", \"study\": {}}",
        "{\"format_version\": 5, \"study\": \"buck\"}",
        "{\"format_version\": -1, \"study\": {}}",
        "{\"study\": {}}",
    ] {
        assert!(!contains_project_json(text), "{text}");
    }
    // Many unbalanced braces before the project: the scan gives up, no panic.
    let noisy = format!("{}{project}", "{ ".repeat(100));
    assert!(!contains_project_json(&noisy));
}

// ---------------------------------------------------------------------------------------------
// Answer after an unrepaired failed call (#173, third fix round of the 7B eval)
// ---------------------------------------------------------------------------------------------

/// The tj-step example arguments without the Foster network, as the 7B model called the tool
/// (v2.12.0 eval, tj-step, seeds 1246713165 and 1246713166), and the full example arguments.
fn tj_step_calls() -> (Value, Value) {
    let (name, good) = example_call("tj-step");
    assert_eq!(name, "thermal_step_response");
    let mut bad = good.clone();
    bad.as_object_mut().unwrap().remove("foster");
    assert!(tools::call("thermal_step_response", &bad).is_err());
    (bad, good)
}

/// The 7B answer after the error (seed 1246713165), shortened.
const TJ_STEP_PROSE: &str = "The tool thermal_step_response requires either a Cauer or Foster \
    network. Please ensure the Foster network elements are correctly formatted and try again.";

fn retries(events: &[AssistantEvent]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match e {
            AssistantEvent::Retry { reason } => Some(reason.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn answer_after_an_unrepaired_failed_call_is_asked_again_once() {
    let (bad, good) = tj_step_calls();
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("thermal_step_response", bad),
        // Forced repair turn: the model gives up.
        ScriptedTurn::call(crate::NO_TOOL, json!({ "reason": "wrong format" })),
        // Prose without numbers: discarded, hint, forced turn.
        ScriptedTurn::text(TJ_STEP_PROSE),
        ScriptedTurn::call("thermal_step_response", good.clone()),
        ScriptedTurn::text("thermal_step_response gives 41.15, 42.53 and 45 °C."),
    ]);
    let log = backend.log();
    let mut events = Vec::new();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    let answer = a
        .run_turn(&builtin_prompt("tj-step"), &mut collect(&mut events))
        .unwrap();
    assert_eq!(forced(&log), [true, true, false, true, false]);
    assert_eq!(answer.steps, 5);
    assert_eq!(
        answer.text,
        "thermal_step_response gives 41.15, 42.53 and 45 °C."
    );
    assert_eq!(answer.tool_calls.len(), 2);
    let error = answer.tool_calls[0].result.clone().unwrap_err();
    assert_eq!(error, "give exactly one of `cauer` or `foster`");
    assert_eq!(
        answer.tool_calls[1].result,
        Ok(tools::call("thermal_step_response", &good).unwrap())
    );
    assert_eq!(
        retries(&events),
        ["answer after the failed call of thermal_step_response"]
    );
    // The error reached the model with a hint that names both keys.
    let log = log.lock().unwrap();
    let error_msg = log[1]
        .messages
        .iter()
        .rev()
        .find(|m| m.role == Role::Tool)
        .unwrap();
    let to_model: Value = serde_json::from_str(&error_msg.content).unwrap();
    assert!(to_model["hint"]
        .as_str()
        .unwrap()
        .starts_with("Pass exactly one of cauer and foster"));
    // The forced turn saw the re-ask hint right after the tool error; the prose is gone.
    let msgs = &log[3].messages;
    assert_eq!(
        msgs.last().unwrap().content,
        Language::English.failed_call_hint("thermal_step_response", &error)
    );
    assert_eq!(msgs.last().unwrap().role, Role::User);
    assert_eq!(msgs[msgs.len() - 2].role, Role::Tool);
    assert!(a.messages().iter().all(|m| m.content != TJ_STEP_PROSE));
    assert!(answer.unverified_numbers.is_empty(), "{answer:?}");
}

#[test]
fn no_reask_after_a_successful_retry_of_the_same_tool() {
    let (bad, good) = tj_step_calls();
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("thermal_step_response", bad),
        ScriptedTurn::call("thermal_step_response", good),
        ScriptedTurn::text("thermal_step_response gives the curve."),
    ]);
    let log = backend.log();
    let mut events = Vec::new();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    let answer = a
        .run_turn(&builtin_prompt("tj-step"), &mut collect(&mut events))
        .unwrap();
    assert_eq!(forced(&log), [true, true, false]);
    assert_eq!(answer.text, "thermal_step_response gives the curve.");
    assert!(retries(&events).is_empty(), "{events:?}");
}

#[test]
fn failed_call_reask_fires_once_per_message() {
    let (bad, _) = tj_step_calls();
    let script = || {
        vec![
            ScriptedTurn::call("thermal_step_response", bad.clone()),
            ScriptedTurn::call(crate::NO_TOOL, json!({ "reason": "wrong format" })),
            ScriptedTurn::text("first prose"),
            // Re-asked: fails again, gives up again and answers again; that answer stands.
            ScriptedTurn::call("thermal_step_response", bad.clone()),
            ScriptedTurn::call(crate::NO_TOOL, json!({ "reason": "still wrong" })),
            ScriptedTurn::text("second prose"),
        ]
    };
    let mut turns = script();
    turns.extend(script());
    let backend = ScriptedBackend::new(turns);
    let log = backend.log();
    let mut events = Vec::new();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::German));
    for i in 1..=2 {
        let answer = a
            .run_turn(&builtin_prompt("tj-step"), &mut collect(&mut events))
            .unwrap();
        assert_eq!(answer.text, "second prose");
        assert_eq!(answer.steps, 6);
        assert_eq!(answer.tool_calls.len(), 2);
        // The budget is per message: one re-ask in each.
        assert_eq!(retries(&events).len(), i);
    }
    assert_eq!(
        forced(&log),
        [true, true, false, true, true, false, true, true, false, true, true, false]
    );
    let hint = Language::German.failed_call_hint(
        "thermal_step_response",
        "give exactly one of `cauer` or `foster`",
    );
    assert_eq!(a.messages().iter().filter(|m| m.content == hint).count(), 2);
    assert!(a.messages().iter().all(|m| m.content != "first prose"));
}

#[test]
fn no_tool_after_the_failed_call_reask_lets_the_model_answer() {
    let (bad, _) = tj_step_calls();
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("thermal_step_response", bad),
        ScriptedTurn::text(TJ_STEP_PROSE),
        // The exit of the hint: the forced turn reports that no tool fits.
        ScriptedTurn::call(
            crate::NO_TOOL,
            json!({ "reason": "thermal_step_response cannot answer this" }),
        ),
        ScriptedTurn::text("thermal_step_response cannot answer this question."),
    ]);
    let log = backend.log();
    let mut events = Vec::new();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    let answer = a
        .run_turn(&builtin_prompt("tj-step"), &mut collect(&mut events))
        .unwrap();
    // The prose came in the forced repair turn (a backend without a grammar), was discarded,
    // and the re-ask turn was forced again.
    assert_eq!(forced(&log), [true, true, true, false]);
    assert_eq!(
        answer.text,
        "thermal_step_response cannot answer this question."
    );
    assert_eq!(answer.steps, 4);
    assert_eq!(retries(&events).len(), 1);
}

#[test]
fn cloud_config_answers_after_a_failed_call_without_reask() {
    let (bad, _) = tj_step_calls();
    let backend = ScriptedBackend::new(vec![
        ScriptedTurn::call("thermal_step_response", bad),
        ScriptedTurn::text(TJ_STEP_PROSE),
    ])
    .with_local(false);
    let log = backend.log();
    let mut events = Vec::new();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::cloud(Language::English));
    let answer = a
        .run_turn(&builtin_prompt("tj-step"), &mut collect(&mut events))
        .unwrap();
    assert_eq!(answer.text, TJ_STEP_PROSE);
    assert_eq!(forced(&log), [false, false]);
    assert!(retries(&events).is_empty(), "{events:?}");
}

#[test]
fn unrepaired_failure_finds_the_last_unrepaired_offered_call() {
    let specs = ToolSet::Compact.specs();
    let rec = |name: &str, ok: bool| ToolCallRecord {
        id: String::new(),
        name: name.into(),
        arguments: json!({}),
        result: if ok {
            Ok(json!({}))
        } else {
            Err(format!("{name} error"))
        },
    };
    let find = |records: &[ToolCallRecord]| unrepaired_failure(records, &specs);
    assert_eq!(find(&[]), None);
    assert_eq!(find(&[rec("buck_losses", true)]), None);
    assert_eq!(
        find(&[rec("buck_losses", false)]),
        Some(("buck_losses".into(), "buck_losses error".into()))
    );
    // Repaired by a later call of the same tool.
    assert_eq!(
        find(&[rec("buck_losses", false), rec("buck_losses", true)]),
        None
    );
    // A success of another tool is no repair; the last unrepaired failure is named.
    assert_eq!(
        find(&[
            rec("list_components", false),
            rec("buck_losses", false),
            rec("get_component", true),
        ]),
        Some(("buck_losses".into(), "buck_losses error".into()))
    );
    assert_eq!(
        find(&[
            rec("list_components", false),
            rec("buck_losses", false),
            rec("buck_losses", true),
        ]),
        Some(("list_components".into(), "list_components error".into()))
    );
    // A tool that is not offered would fail the same way again.
    assert!(!ToolSet::Compact.contains("transient_simulate"));
    assert_eq!(find(&[rec("transient_simulate", false)]), None);
}

#[test]
fn hint_for_exactly_one_of_two_keys_names_both() {
    let h = tool_error_hint(
        &spec("thermal_step_response"),
        "give exactly one of `cauer` or `foster`",
    )
    .unwrap();
    assert_eq!(
        h,
        "Pass exactly one of cauer and foster: give the one the user's message gives values \
         for, with all its values, and call thermal_step_response again."
    );
    let h = tool_error_hint(
        &spec("magnetics_losses"),
        "core: give exactly one of a.b or c_d.",
    )
    .unwrap();
    assert!(h.starts_with("Pass exactly one of a.b and c_d:"), "{h}");
    // More than two alternatives or a value instead of a key: no hint.
    assert_eq!(
        tool_error_hint(
            &spec("thermal_step_response"),
            "give exactly one of transformer, project or example: true"
        ),
        None
    );
}
