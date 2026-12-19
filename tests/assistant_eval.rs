//! The example prompts (`crates/jouleon-ai/tests/assistant/prompts.json`) through the assistant loop with scripted
//! backends: a perfect transcript scores 100 %, wrong tools, bad arguments and invented
//! numbers are detected.

use jouleon_ai::assistant::eval::{self, EvalPrompt};
use jouleon_ai::assistant::{
    Assistant, AssistantConfig, Language, ScriptedBackend, ScriptedTurn, ToolSet,
};
use jouleon_ai::{ChatMessage, ModelTurn, Role};
use serde_json::{json, Value};

/// First non-integer number in a JSON value (depth first), as JSON text, or a number shown in
/// engineering units (`"306.3 mW"`, `AssistantConfig::engineering_units`).
fn first_fraction(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => s
            .split_once(' ')
            .filter(|(n, _)| n.parse::<f64>().is_ok())
            .map(|_| s.clone()),
        Value::Number(n) => n
            .as_f64()
            .filter(|x| x.is_finite() && x.fract() != 0.0)
            .map(|_| n.to_string()),
        Value::Array(a) => a.iter().find_map(first_fraction),
        Value::Object(o) => o.values().find_map(first_fraction),
        _ => None,
    }
}

/// An answer that quotes one number of each tool result of the current user message.
fn citing_answer(messages: &[ChatMessage]) -> ModelTurn {
    // The user message, not a hint of the loop (they start with "Jouleon:").
    let last_user = messages
        .iter()
        .rposition(|m| m.role == Role::User && !m.content.starts_with("Jouleon:"))
        .unwrap();
    let quotes: Vec<String> = messages[last_user..]
        .iter()
        .filter(|m| m.role == Role::Tool)
        .filter_map(|m| serde_json::from_str::<Value>(&m.content).ok())
        .filter_map(|v| first_fraction(&v))
        .collect();
    ModelTurn {
        text: format!("The tool returned {}.", quotes.join(" and ")),
        ..ModelTurn::default()
    }
}

/// The correct transcript of a prompt: its example calls, then a citing answer.
fn perfect_script(p: &EvalPrompt) -> Vec<ScriptedTurn> {
    vec![
        ScriptedTurn::calls(
            p.example_calls
                .iter()
                .map(|c| (c.name.as_str(), c.arguments.clone()))
                .collect(),
        ),
        ScriptedTurn::dynamic(citing_answer),
    ]
}

fn prompts() -> Vec<EvalPrompt> {
    eval::builtin_prompts().unwrap()
}

fn assistant(turns: Vec<ScriptedTurn>) -> Assistant {
    Assistant::new(
        Box::new(ScriptedBackend::new(turns)),
        AssistantConfig::local(Language::English),
    )
}

#[test]
fn builtin_prompts_cover_the_milestone_topics_in_both_languages() {
    let ps = prompts();
    assert_eq!(ps.len(), 8);
    let de = ps.iter().filter(|p| p.language == Language::German).count();
    assert!((3..=5).contains(&de), "{de} German prompts");
    let expected: Vec<&str> = ps
        .iter()
        .flat_map(|p| p.expected_calls.iter())
        .flat_map(|c| c.any_of.iter().map(String::as_str))
        .collect();
    for tool in [
        "buck_losses",
        "b6_losses",
        "thermal_step_response",
        "thermal_impedance",
        "list_components",
        "get_component",
        "field2d_extract_rl",
        "magnetics_losses",
        "evaluate_project",
    ] {
        assert!(expected.contains(&tool), "{tool}");
    }
    // The example prompts can be answered with the compact tool set of small local models.
    for p in &ps {
        assert!(!p.example_calls.is_empty(), "{}", p.id);
        for c in &p.example_calls {
            assert!(ToolSet::Compact.contains(&c.name), "{}: {}", p.id, c.name);
        }
    }
}

#[test]
fn perfect_transcripts_score_100_percent() {
    let ps = prompts();
    let script = ps.iter().flat_map(perfect_script).collect();
    let mut a = assistant(script);
    let mut answers = Vec::new();
    let report = eval::run(&mut a, &ps, &mut |id, e| {
        if let jouleon_ai::assistant::AssistantEvent::Answer { text, .. } = e {
            answers.push((id.to_string(), text));
        }
        true
    });
    assert!(report.all_passed(), "{}\n{answers:?}", report.to_text());
    assert_eq!(report.score(), 1.0);
    assert_eq!(answers.len(), ps.len());
    // Tool results reach every answer.
    for (id, text) in &answers {
        assert!(text.chars().any(|c| c.is_ascii_digit()), "{id}: {text}");
    }
    assert!(report.to_text().contains("score 100.0 %"));
    assert_eq!(report.to_json()["score"], json!(1.0));
    assert_eq!(report.backend, "scripted");
}

#[test]
fn a_wrong_tool_is_detected() {
    let ps: Vec<EvalPrompt> = prompts()
        .into_iter()
        .filter(|p| p.id == "buck-losses")
        .collect();
    let mut a = assistant(vec![
        ScriptedTurn::call("list_components", json!({})),
        // The prompt names example-si-100v: the first answer is discarded and the model is
        // asked to fetch it (forced turn); it answers from the list again.
        ScriptedTurn::dynamic(citing_answer),
        ScriptedTurn::dynamic(citing_answer),
    ]);
    let report = eval::run(&mut a, &ps, &mut |_, _| true);
    let r = &report.results[0];
    assert!(!r.tool_choice);
    assert!(
        r.args_valid && r.numbers_traceable && r.cites_tool_result,
        "{r:?}"
    );
    assert_eq!(report.score(), 0.75);
    assert!(report
        .to_text()
        .contains("expected a call of buck_losses or buck_thermal"));
}

#[test]
fn bad_arguments_invented_numbers_and_failures_are_detected() {
    let ps: Vec<EvalPrompt> = prompts()
        .into_iter()
        .filter(|p| p.id == "buck-losses")
        .collect();
    let mut args = ps[0].example_calls[0].arguments.clone();
    args["inductance"] = json!(15e-6);
    args.as_object_mut().unwrap().remove("f_sw");
    let script = vec![
        // 1: invented key and missing f_sw (the tool fails), answer with a made-up number.
        ScriptedTurn::call("buck_losses", args),
        ScriptedTurn::text("About 7.5 W."),
        // That answer follows an unrepaired tool error: discarded once and re-asked; the
        // model reports that no tool fits and gives the same answer, which stands.
        ScriptedTurn::call(jouleon_ai::NO_TOOL, json!({ "reason": "cannot fix" })),
        ScriptedTurn::text("About 7.5 W."),
        // 2: no answer at all (backend gives up).
        ScriptedTurn::Error(jouleon_ai::LlmError::Backend("model crashed".into())),
    ];
    let mut a = assistant(script);
    let twice = vec![ps[0].clone(), ps[0].clone()];
    let report = eval::run(&mut a, &twice, &mut |_, _| true);
    let r = &report.results[0];
    assert!(r.tool_choice);
    assert!(!r.args_valid);
    assert!(r
        .problems
        .iter()
        .any(|p| p.contains("unknown property inductance")));
    assert!(r.problems.iter().any(|p| p.contains("without all of")));
    assert!(r.problems.iter().any(|p| p.contains("tool error")));
    assert_eq!(r.unverified_numbers, ["7.5 W"]);
    assert!(!r.numbers_traceable && !r.cites_tool_result);
    let r = &report.results[1];
    assert_eq!(r.passed_checks(), 0);
    assert!(r.problems[0].contains("model crashed"));
    assert!(!report.all_passed());
}

#[test]
fn prompt_files_are_checked() {
    assert!(eval::parse_prompts("{}").is_err());
    assert!(eval::parse_prompts(r#"{"version": 1, "prompts": [{"id": "x", "language": "fr", "prompt": "?", "expected_calls": []}]}"#).is_err());
    let dup = r#"{"version": 1, "prompts": [
        {"id": "x", "language": "en", "prompt": "?", "expected_calls": []},
        {"id": "x", "language": "de", "prompt": "?", "expected_calls": []}]}"#;
    assert!(eval::parse_prompts(dup).unwrap_err().contains("duplicate"));
}

#[test]
fn run_in_forces_one_language_and_run_keeps_the_prompts_own() {
    let prompts = prompts();
    let script = || {
        prompts
            .iter()
            .flat_map(perfect_script)
            .collect::<Vec<ScriptedTurn>>()
    };
    let system_prompts = |language: Option<Language>| {
        let backend = ScriptedBackend::new(script());
        let log = backend.log();
        let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
        let report = eval::run_in(&mut a, &prompts, language, &mut |_, _| true);
        assert!(report.all_passed(), "{}", report.to_text());
        assert!(report.results.iter().all(|r| r.elapsed_s >= 0.0));
        let log = log.lock().unwrap();
        log.iter()
            .map(|r| r.messages[0].content.clone())
            .collect::<Vec<_>>()
    };
    // Two model turns per prompt.
    let own: Vec<String> = prompts
        .iter()
        .flat_map(|p| [p.language, p.language])
        .map(|l| l.system_prompt().to_string())
        .collect();
    assert_eq!(system_prompts(None), own);
    assert!(system_prompts(Some(Language::German))
        .iter()
        .all(|s| s == jouleon_ai::assistant::SYSTEM_PROMPT_DE));
}
