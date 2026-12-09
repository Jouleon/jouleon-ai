//! Eval tooling of v2.12.0 with scripted backends: the `values` check (`expected_results`),
//! the call log and prompt token count of a result, repeated runs over several sampler seeds
//! with majority scoring, and prompts that open a project.

use jouleon_ai::assistant::eval::{self, EvalPrompt};
use jouleon_ai::assistant::{
    Assistant, AssistantConfig, Language, ScriptedBackend, ScriptedTurn, ToolSet,
};
use jouleon_ai::tools::ToolSpec;
use jouleon_ai::{ChatMessage, GenerateOptions, LlmBackend, LlmError, ModelTurn, Role};
use serde_json::{json, Value};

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

/// The example calls of `p` with `edit` applied to the arguments of the first one, then a
/// citing answer.
fn script(p: &EvalPrompt, edit: impl Fn(&mut Value)) -> Vec<ScriptedTurn> {
    let mut calls: Vec<(&str, Value)> = p
        .example_calls
        .iter()
        .map(|c| (c.name.as_str(), c.arguments.clone()))
        .collect();
    edit(&mut calls[0].1);
    vec![
        ScriptedTurn::calls(calls),
        ScriptedTurn::dynamic(citing_answer),
    ]
}

fn v1(id: &str) -> EvalPrompt {
    eval::builtin_prompts()
        .unwrap()
        .into_iter()
        .find(|p| p.id == id)
        .unwrap()
}

fn local(turns: Vec<ScriptedTurn>) -> Assistant {
    Assistant::new(
        Box::new(ScriptedBackend::new(turns)),
        AssistantConfig::local(Language::English),
    )
}

#[test]
fn expected_results_of_the_builtin_prompts() {
    let ps = eval::builtin_prompts().unwrap();
    let with: Vec<&str> = ps
        .iter()
        .filter(|p| !p.expected_results.is_empty())
        .map(|p| p.id.as_str())
        .collect();
    assert_eq!(with, ["busbar-rl", "inductor-losses"]);
    let ind = v1("inductor-losses");
    let e = &ind.expected_results;
    assert_eq!(e.len(), 2);
    assert_eq!(
        (e[0].tool.as_str(), e[0].path.as_str()),
        ("magnetics_losses", "/core/p_core_w")
    );
    // Reference case losses/igse-triangle: 0.30631063743854187 W.
    assert!(e[0].matches(0.306_310_637_438_541_87));
    // Closed form 0.01 Ω·(1 + 0.00393/K·60 K)·(10² + 4²/12) A² = 1.252277 W.
    assert!(e[1].matches(0.01 * (1.0 + 0.00393 * 60.0) * (100.0 + 16.0 / 12.0)));
    // Finding 1 of the v2.12.0 plan: 0.30631·0.5^1.45 = 0.11212 W must fail.
    assert!(!e[0].matches(0.112_12));
    // R'_dc = 1/(σ·A) = 1/(58e6 S/m · 2e-5 m²).
    let bus = v1("busbar-rl");
    assert!(bus.expected_results[0].matches(1.0 / (58e6 * 0.01 * 0.002)));
    assert!(ps.iter().all(|p| p.project.is_none()));
}

#[test]
fn perfect_inductor_transcript_passes_all_five_checks() {
    let p = v1("inductor-losses");
    let mut a = local(script(&p, |_| {}));
    let report = eval::run(&mut a, std::slice::from_ref(&p), &mut |_, _| true);
    let r = &report.results[0];
    assert_eq!(r.values_match, Some(true), "{}", report.to_text());
    assert_eq!((r.checks(), r.passed_checks()), (5, 5));
    assert!(report.all_passed());
    assert_eq!(report.score(), 1.0);
    assert_eq!(r.calls.len(), 1);
    assert_eq!(r.calls[0].name, "magnetics_losses");
    assert!(r.calls[0].ok);
    assert_eq!(r.calls[0].arguments, p.example_calls[0].arguments);
    // The scripted backend counts no tokens.
    assert_eq!(r.prompt_tokens_max, None);
    let j = report.to_json();
    assert_eq!(j["results"][0]["values_match"], true);
    assert_eq!(
        j["results"][0]["calls"][0]["arguments"]["core"]["flux"]["f"],
        200000
    );
    assert_eq!(j["results"][0]["prompt_tokens_max"], Value::Null);
    assert!(report
        .to_text()
        .contains("tool  args  nums  cite  vals  prompt"));
}

#[test]
fn flux_frequency_100_khz_fails_only_the_values_check() {
    let p = v1("inductor-losses");
    let mut a = local(script(&p, |args| args["core"]["flux"]["f"] = json!(100e3)));
    let report = eval::run(&mut a, std::slice::from_ref(&p), &mut |_, _| true);
    let r = &report.results[0];
    assert!(
        r.tool_choice && r.args_valid && r.numbers_traceable && r.cites_tool_result,
        "{}",
        report.to_text()
    );
    assert_eq!(r.values_match, Some(false));
    assert!(!r.passed());
    assert_eq!(report.score(), 0.8);
    // Only the core value is off; the winding (its own current frequency) is right.
    let values: Vec<&String> = r
        .problems
        .iter()
        .filter(|l| l.starts_with("values:"))
        .collect();
    assert_eq!(values.len(), 1, "{:?}", r.problems);
    assert!(values[0].contains("/core/p_core_w"), "{}", values[0]);
    assert_eq!(r.calls[0].arguments["core"]["flux"]["f"], json!(100e3));
    let text = report.to_text();
    assert!(
        text.contains("ok    ok    ok    ok    FAIL  inductor-losses"),
        "{text}"
    );
}

#[test]
fn busbar_values_check_accepts_any_frequency_order_but_needs_the_dc_point() {
    // Finding 1 of the v2.12.0 review: the tool keeps the caller's frequency order, so the
    // DC point may be results[1]. R'_dc = 1/(58e6 S/m · 2e-5 m²) = 8.6207e-4 Ω/m must still
    // be produced; the 100 kHz value alone (5.7× higher) fails.
    let p = v1("busbar-rl");
    assert_eq!(p.expected_results[0].path, "/results/*/r_ohm_per_m");
    let run = |freqs: Value| {
        let mut a = local(script(&p, |args| args["frequencies"] = freqs.clone()));
        eval::run(&mut a, std::slice::from_ref(&p), &mut |_, _| true)
    };
    let report = run(json!([100000, 0]));
    let r = &report.results[0];
    assert_eq!(r.calls[0].arguments["frequencies"], json!([100000, 0]));
    assert_eq!(r.values_match, Some(true), "{}", report.to_text());
    let report = run(json!([100000]));
    let r = &report.results[0];
    assert!(r.args_valid, "{}", report.to_text());
    assert_eq!(r.values_match, Some(false), "{}", report.to_text());
    assert!(r
        .problems
        .iter()
        .any(|l| l.starts_with("values:") && l.contains("/results/*/r_ohm_per_m")));
}

#[test]
fn a_failed_tool_call_or_missing_tool_fails_values() {
    let p = v1("inductor-losses");
    // Wrong tool: no magnetics_losses result at all.
    let mut a = local(vec![
        ScriptedTurn::call("list_components", json!({})),
        ScriptedTurn::dynamic(citing_answer),
        // A turn that fails: every check fails, values included.
        ScriptedTurn::Error(LlmError::Backend("model crashed".into())),
    ]);
    let report = eval::run(&mut a, &[p.clone(), p], &mut |_, _| true);
    let r = &report.results[0];
    assert_eq!(r.values_match, Some(false));
    assert!(r
        .problems
        .iter()
        .any(|l| l.contains("no successful magnetics_losses call")));
    let r = &report.results[1];
    assert_eq!(
        (r.values_match, r.passed_checks(), r.checks()),
        (Some(false), 0, 5)
    );
}

#[test]
fn expected_results_are_parsed_and_checked() {
    let file = |entry: &str| {
        format!(
            r#"{{"version": 1, "prompts": [{{"id": "x", "language": "en", "prompt": "?",
                "expected_calls": [], "expected_results": [{entry}]}}]}}"#
        )
    };
    let ok = eval::parse_prompts(&file(
        r#"{"tool": "t", "path": "/a/0", "value": 2.0, "rel_tol": 0.1, "source": "hand"}"#,
    ))
    .unwrap();
    let e = &ok[0].expected_results[0];
    assert_eq!(
        (e.tool.as_str(), e.path.as_str(), e.value, e.rel_tol),
        ("t", "/a/0", 2.0, 0.1)
    );
    assert!(e.matches(2.19) && e.matches(1.81) && !e.matches(2.21) && !e.matches(1.79));
    for bad in [
        r#"{"tool": "t", "path": "a/0", "value": 2.0, "rel_tol": 0.1}"#,
        r#"{"tool": "t", "path": "/a", "value": "2", "rel_tol": 0.1}"#,
        r#"{"tool": "t", "path": "/a", "value": 2.0, "rel_tol": -0.1}"#,
        r#"{"path": "/a", "value": 2.0, "rel_tol": 0.1}"#,
    ] {
        assert!(eval::parse_prompts(&file(bad)).is_err(), "{bad}");
    }
    // Without the key: no values check.
    let none = eval::parse_prompts(
        r#"{"version": 1, "prompts": [{"id": "x", "language": "en", "prompt": "?",
            "expected_calls": []}]}"#,
    )
    .unwrap();
    assert!(none[0].expected_results.is_empty());
}

#[test]
fn repeated_runs_aggregate_by_majority_and_seeds_reach_the_backend() {
    let zth = v1("zth");
    let ind = v1("inductor-losses");
    let prompts = vec![zth.clone(), ind.clone()];
    let mut turns = Vec::new();
    // Run 1: both pass. Run 2: zth calls the wrong tool, inductor uses 100 kHz.
    // Run 3: zth passes, inductor 100 kHz again.
    turns.extend(script(&zth, |_| {}));
    turns.extend(script(&ind, |_| {}));
    turns.push(ScriptedTurn::call("list_components", json!({})));
    turns.push(ScriptedTurn::dynamic(citing_answer));
    turns.extend(script(&ind, |a| a["core"]["flux"]["f"] = json!(100e3)));
    turns.extend(script(&zth, |_| {}));
    turns.extend(script(&ind, |a| a["core"]["flux"]["f"] = json!(100e3)));
    let backend = ScriptedBackend::new(turns);
    let log = backend.log();
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    a.set_seed(Some(99));
    let mut after_run = Vec::new();
    let report = eval::run_repeated_with(
        &mut a,
        &prompts,
        None,
        &[7, 8, 9],
        &mut |_, _| true,
        &mut |r| after_run.push(r.runs.len()),
    );
    assert_eq!(after_run, [1, 2, 3]);
    // Every model turn of run k carried seed k; the assistant's seed is restored.
    let seeds: Vec<Option<u32>> = log.lock().unwrap().iter().map(|r| r.options.seed).collect();
    assert_eq!(seeds, [7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9].map(Some));
    assert_eq!(a.config().generate.seed, Some(99));
    assert_eq!(report.seeds, [7, 8, 9]);
    assert_eq!(report.runs.len(), 3);

    let s = report.summaries();
    assert_eq!(s[0].id, "zth");
    assert_eq!((s[0].runs, s[0].passed, s[0].passed_majority), (3, 2, true));
    assert_eq!((s[0].tool_choice, s[0].args_valid), (2, 3));
    assert_eq!(s[0].values_match, None);
    assert_eq!(s[1].id, "inductor-losses");
    assert_eq!((s[1].passed, s[1].passed_majority), (1, false));
    assert_eq!((s[1].tool_choice, s[1].values_match), (3, Some(1)));
    assert_eq!(report.majority_passed(), 1);
    assert!(!report.all_passed_majority());
    assert_eq!(report.runs_passed(), (3, 6));
    // Run scores (passed checks / checks, zth 4 + inductor 5): 9/9, (3 + 4)/9, (4 + 4)/9.
    let scores: Vec<f64> = report.runs.iter().map(|r| r.score()).collect();
    assert_eq!(scores, [1.0, 7.0 / 9.0, 8.0 / 9.0]);
    let (mean, min, max) = report.score_stats();
    assert!((mean - (1.0 + 7.0 / 9.0 + 8.0 / 9.0) / 3.0).abs() < 1e-15);
    assert_eq!((min, max), (7.0 / 9.0, 1.0));

    let text = report.to_text();
    assert!(
        text.contains("2/3   3/3   3/3   3/3   -     2/3   zth ok"),
        "{text}"
    );
    assert!(
        text.contains("3/3   3/3   3/3   3/3   1/3   1/3   inductor-losses FAIL"),
        "{text}"
    );
    assert!(text.contains("1 of 2 prompts passed by majority; 3 of 6 prompt runs passed"));
    let j = report.to_json();
    assert_eq!(j["seeds"], json!([7, 8, 9]));
    assert_eq!(j["runs"][2]["seed"], 9);
    assert_eq!(j["summary"]["majority_passed"], 1);
    assert_eq!(j["summary"]["per_prompt"][1]["values_match"], 1);
    assert_eq!(
        j["runs"][1]["results"][1]["calls"][0]["arguments"]["core"]["flux"]["f"],
        json!(100e3)
    );
}

#[test]
fn a_single_run_with_one_seed_is_the_plain_eval() {
    let p = v1("zth");
    let mut a = local(script(&p, |_| {}));
    let report = eval::run_repeated(&mut a, std::slice::from_ref(&p), None, &[1], &mut |_, _| {
        true
    });
    assert!(report.all_passed_majority());
    assert_eq!(report.runs[0].results[0].id, "zth");
    assert_eq!(a.config().generate.seed, None);
}

/// A scripted backend that reports 100 tokens per message of the prompt.
struct Counting {
    inner: ScriptedBackend,
    last: Option<usize>,
}

impl LlmBackend for Counting {
    fn name(&self) -> &str {
        "counting"
    }
    fn is_local(&self) -> bool {
        true
    }
    fn next_turn(
        &mut self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        options: &GenerateOptions,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<ModelTurn, LlmError> {
        self.last = Some(100 * messages.len());
        self.inner.next_turn(messages, tools, options, on_token)
    }
    fn last_prompt_tokens(&self) -> Option<usize> {
        self.last
    }
}

#[test]
fn prompt_tokens_max_is_the_longest_prompt_of_the_turn() {
    let p = v1("zth");
    let backend = Counting {
        inner: ScriptedBackend::new(script(&p, |_| {})),
        last: None,
    };
    let mut a = Assistant::new(Box::new(backend), AssistantConfig::local(Language::English));
    assert_eq!(a.last_prompt_tokens(), None);
    let report = eval::run(&mut a, std::slice::from_ref(&p), &mut |_, _| true);
    // Second model turn: system, user, assistant with the call, tool result = 4 messages.
    assert_eq!(report.results[0].prompt_tokens_max, Some(400));
    assert!(report.to_text().contains(", 400 prompt tokens"));
    assert_eq!(report.to_json()["results"][0]["prompt_tokens_max"], 400);
}

#[test]
fn v2_prompts_open_their_project_and_close_it_afterwards() {
    let ps = eval::builtin_prompts_v2().unwrap();
    assert_eq!(ps.len(), 3);
    assert_eq!(
        ps.iter().map(|p| p.project.is_some()).collect::<Vec<_>>(),
        [true, false, true]
    );
    assert_eq!(
        eval::builtin_prompts_v2_projects().unwrap(),
        ps.iter().map(|p| p.project.clone()).collect::<Vec<_>>()
    );
    // The two project prompts, asked by an assistant without a project: the tools see the
    // prompt's project (load_profile_simulate fails without one).
    let with: Vec<EvalPrompt> = ps.into_iter().filter(|p| p.project.is_some()).collect();
    let turns: Vec<ScriptedTurn> = with.iter().flat_map(|p| script(p, |_| {})).collect();
    let backend = ScriptedBackend::new(turns);
    let log = backend.log();
    let mut config = AssistantConfig::cloud(Language::English);
    config.tool_set = ToolSet::Full;
    let mut a = Assistant::new(Box::new(backend), config);
    let report = eval::run(&mut a, &with, &mut |_, _| true);
    assert!(report.all_passed(), "{}", report.to_text());
    assert!(a.project().is_none());
    // The project summary was in the system prompt of every model turn.
    let log = log.lock().unwrap();
    assert_eq!(log.len(), 4);
    for (r, p) in log.iter().zip([&with[0], &with[0], &with[1], &with[1]]) {
        let name = p.project.as_ref().unwrap()["name"].as_str().unwrap();
        assert!(r.messages[0].content.contains(name), "{}: {name}", p.id);
    }
}

#[test]
fn a_prompt_project_replaces_the_open_one_only_for_that_prompt() {
    let mut ps = eval::builtin_prompts_v2().unwrap();
    let drive = ps.remove(2);
    let design = ps.remove(1);
    let open = ps.remove(0).project.unwrap();
    let turns: Vec<ScriptedTurn> = [&drive, &design]
        .into_iter()
        .flat_map(|p| script(p, |_| {}))
        .collect();
    let mut config = AssistantConfig::cloud(Language::English);
    config.tool_set = ToolSet::Full;
    let mut a = Assistant::new(Box::new(ScriptedBackend::new(turns)), config);
    a.set_project(Some(open.clone())).unwrap();
    let report = eval::run(&mut a, &[drive, design], &mut |_, _| true);
    assert!(report.all_passed(), "{}", report.to_text());
    assert_eq!(a.project(), Some(&open));
}
