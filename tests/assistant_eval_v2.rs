//! The 2.0 example prompts (`tests/assistant/prompts_v2.json`: "optimise f_sw for minimal
//! loss", "design an inductor for 22 µH at 20 A", "how hot does the IGBT get over this drive
//! cycle") through the assistant loop with a scripted model: the correct transcript calls the
//! right tool with schema-valid arguments (the open project where the prompt has one) and
//! scores 100 %; a wrong tool is detected.

use jouleon_ai::assistant::eval::{self, EvalPrompt};
use jouleon_ai::assistant::{
    Assistant, AssistantConfig, Language, ScriptedBackend, ScriptedTurn, ToolSet,
};
use jouleon_ai::{ChatMessage, ModelTurn, Role};
use serde_json::Value;

/// First non-integer number in a JSON value (depth first), as JSON text.
fn first_fraction(v: &Value) -> Option<String> {
    match v {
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
    let last_user = messages.iter().rposition(|m| m.role == Role::User).unwrap();
    let quotes: Vec<String> = messages[last_user..]
        .iter()
        .filter(|m| m.role == Role::Tool)
        .filter_map(|m| serde_json::from_str::<Value>(&m.content).ok())
        .filter_map(|v| first_fraction(&v))
        .collect();
    ModelTurn {
        text: format!(
            "The tool returned {}. This is a proposal only; the project is not changed.",
            quotes.join(" and ")
        ),
        ..ModelTurn::default()
    }
}

fn prompts() -> Vec<(EvalPrompt, Option<Value>)> {
    let ps = eval::builtin_prompts_v2().unwrap();
    let projects = eval::builtin_prompts_v2_projects().unwrap();
    assert_eq!(ps.len(), projects.len());
    ps.into_iter().zip(projects).collect()
}

fn assistant(turns: Vec<ScriptedTurn>, project: Option<Value>) -> Assistant {
    // The settings of a large model (full tool set, results up to 20 000 characters); the
    // backend is the scripted one, nothing leaves the machine.
    let config = AssistantConfig::cloud(Language::English);
    assert_eq!(config.tool_set, ToolSet::Full);
    let mut a = Assistant::new(Box::new(ScriptedBackend::new(turns)), config);
    a.set_project(project).unwrap();
    a
}

#[test]
fn v2_prompts_cover_the_three_new_tools() {
    let ps = prompts();
    assert_eq!(ps.len(), 3);
    let ids: Vec<&str> = ps.iter().map(|(p, _)| p.id.as_str()).collect();
    assert_eq!(
        ids,
        ["optimise-f-sw", "inductor-design", "igbt-drive-cycle"]
    );
    for ((p, project), tool) in ps.iter().zip([
        "optimize_design",
        "magnetics_design",
        "load_profile_simulate",
    ]) {
        assert_eq!(p.expected_calls[0].any_of, [tool]);
        assert_eq!(p.example_calls[0].name, tool);
        assert!(ToolSet::Full.contains(tool));
        // The drive-cycle and optimizer prompts use the open project (no project argument).
        if project.is_some() {
            assert!(
                p.example_calls[0].arguments.get("project").is_none(),
                "{}",
                p.id
            );
        }
    }
}

#[test]
fn perfect_v2_transcripts_score_100_percent() {
    for (p, project) in prompts() {
        let script = vec![
            ScriptedTurn::calls(
                p.example_calls
                    .iter()
                    .map(|c| (c.name.as_str(), c.arguments.clone()))
                    .collect(),
            ),
            ScriptedTurn::dynamic(citing_answer),
        ];
        let mut a = assistant(script, project.clone());
        let mut results = Vec::new();
        let report = eval::run(&mut a, std::slice::from_ref(&p), &mut |_, e| {
            if let jouleon_ai::assistant::AssistantEvent::ToolCallFinished { result, .. } = e {
                results.push(result);
            }
            true
        });
        assert!(
            report.all_passed(),
            "{}\n{:?}",
            report.to_text(),
            report.results[0].answer
        );
        // The tool ran on the open project: its result equals a direct call with it.
        let mut args = p.example_calls[0].arguments.clone();
        if let Some(project) = project {
            args["project"] = project;
        }
        let direct = jouleon_ai::tools::call(&p.example_calls[0].name, &args).unwrap();
        assert_eq!(results.len(), 1, "{}", p.id);
        assert_eq!(results[0].as_ref().unwrap(), &direct, "{}", p.id);
    }
}

#[test]
fn drive_cycle_prompt_reports_the_igbt_junction_temperature() {
    let (p, project) = prompts().remove(2);
    let mut args = p.example_calls[0].arguments.clone();
    args["project"] = project.unwrap();
    let r = jouleon_ai::tools::call("load_profile_simulate", &args).unwrap();
    // B6: six IGBTs, then six diodes, each with its peak junction temperature in °C.
    let devices = r["devices"].as_array().unwrap();
    assert_eq!(devices.len(), 12);
    assert_eq!(devices[0]["part"], "igbt_a_upper");
    assert!(devices[0]["t_j_max_c"].as_f64().unwrap() > devices[0]["t_j_min_c"].as_f64().unwrap());
}

#[test]
fn a_wrong_tool_for_the_optimizer_prompt_is_detected() {
    let (p, project) = prompts().remove(0);
    let script = vec![
        ScriptedTurn::call("evaluate_project", serde_json::json!({})),
        ScriptedTurn::dynamic(citing_answer),
    ];
    let mut a = assistant(script, project);
    let report = eval::run(&mut a, &[p], &mut |_, _| true);
    let r = &report.results[0];
    assert!(!r.tool_choice, "{r:?}");
    assert!(r.args_valid, "{r:?}");
    assert!(report
        .to_text()
        .contains("expected a call of optimize_design"));
}
