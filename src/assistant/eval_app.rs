//! Evaluation of the app actions (jouleon/jouleon#383): prompts that ask for something to be
//! done in the app, scored by the project that is open at the end, not by the text of the
//! answer.
//!
//! Every prompt runs in a fresh conversation with a fresh [`HeadlessApp`]. It passes if the
//! turn ended with an answer, the project has exactly the expected values (every other value as
//! before), and the expected action or view happened. [`run_app`] repeats every prompt once per
//! sampler seed; a prompt counts as passed with more than half of its runs, as in
//! [`super::eval::run_repeated`].

use std::collections::BTreeMap;
use std::sync::Arc;

use jouleon_io::{editable_parameters, Edit, EditValue, ProjectDocument};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{Assistant, AssistantEvent, Language};
use crate::app_actions::{template_from_name, AppAction, AppHost, HeadlessApp};

/// The prompts file, compiled in.
const PROMPTS: &str = include_str!("../../tests/assistant/prompts_app.json");

/// Relative tolerance of an expected number, dimensionless: exact but for the decimal text.
const REL_TOL: f64 = 1e-9;

/// The project before the prompt.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppStart {
    /// Template key of the open project.
    pub template: String,
    /// Changes made in the app before the prompt (they can be undone).
    #[serde(default)]
    pub changes: Vec<Edit>,
}

/// What the app must look like after the prompt.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AppExpectation {
    /// Template key, or `"circuit"`, of the final project if the prompt asks for a new one.
    pub topology: Option<String>,
    /// Values that differ from the project before (or from the new template's defaults), by
    /// key, SI units; `None`: not set any more. For an own circuit: the values it must have.
    pub values: BTreeMap<String, Option<EditValue>>,
    /// Name of an app action that must have run without error.
    pub action: Option<String>,
    /// View that must be open.
    pub view: Option<String>,
}

/// One prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct AppPrompt {
    /// Short unique id.
    pub id: String,
    /// Language of the prompt and of the assistant.
    pub language: Language,
    /// The user message.
    pub prompt: String,
    /// The open project; `None`: none.
    pub start: Option<AppStart>,
    /// The expected outcome.
    pub expect: AppExpectation,
}

/// The built-in prompts (`tests/assistant/prompts_app.json`).
pub fn app_prompts() -> Result<Vec<AppPrompt>, String> {
    #[derive(Deserialize)]
    struct File {
        prompts: Vec<Entry>,
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Entry {
        id: String,
        language: String,
        prompt: String,
        start: Option<AppStart>,
        expect: AppExpectation,
    }
    let file: File = serde_json::from_str(PROMPTS).map_err(|e| e.to_string())?;
    file.prompts
        .into_iter()
        .map(|e| {
            Ok(AppPrompt {
                language: Language::from_code(&e.language)
                    .ok_or_else(|| format!("{}: unknown language {}", e.id, e.language))?,
                id: e.id,
                prompt: e.prompt,
                start: e.start,
                expect: e.expect,
            })
        })
        .collect()
}

/// One run of one prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct AppPromptRun {
    /// Sampler seed.
    pub seed: u32,
    /// Why the run failed; empty: passed.
    pub problems: Vec<String>,
    /// Tools called, in order.
    pub tools_called: Vec<String>,
    /// Numbers of the answer without a source (reported, not scored).
    pub unverified_numbers: Vec<String>,
    /// The answer; `None` if the turn failed.
    pub answer: Option<String>,
    /// Wall time in s.
    pub elapsed_s: f64,
}

impl AppPromptRun {
    /// True if the app is in the expected state.
    pub fn passed(&self) -> bool {
        self.problems.is_empty()
    }
}

/// Result of [`run_app`].
#[derive(Debug, Clone, PartialEq)]
pub struct AppReport {
    /// Backend name.
    pub backend: String,
    /// Per prompt its id and its runs, in prompt order.
    pub results: Vec<(String, Vec<AppPromptRun>)>,
}

impl AppReport {
    /// Number of prompts that passed in more than half of their runs.
    pub fn passed(&self) -> usize {
        self.results.iter().filter(|(_, r)| majority(r)).count()
    }

    /// Human-readable report.
    pub fn to_text(&self) -> String {
        use std::fmt::Write;
        let mut s = format!("App action eval, backend {}\n", self.backend);
        for (id, runs) in &self.results {
            let ok = runs.iter().filter(|r| r.passed()).count();
            let mark = if majority(runs) { "ok  " } else { "FAIL" };
            let time: f64 = runs.iter().map(|r| r.elapsed_s).sum();
            let _ = writeln!(s, "{mark}  {ok}/{}  {id}  {time:.1} s", runs.len());
            for r in runs.iter().filter(|r| !r.passed()) {
                let _ = writeln!(
                    s,
                    "      [{}] {}",
                    r.tools_called.join(", "),
                    r.problems.join("; ")
                );
            }
        }
        let _ = writeln!(
            s,
            "{} of {} prompts passed",
            self.passed(),
            self.results.len()
        );
        s
    }

    /// The report as JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "backend": self.backend,
            "passed": self.passed(),
            "results": self.results.iter().map(|(id, runs)| json!({
                "id": id,
                "passed": majority(runs),
                "runs": runs.iter().map(|r| json!({
                    "seed": r.seed,
                    "passed": r.passed(),
                    "problems": r.problems,
                    "tools_called": r.tools_called,
                    "unverified_numbers": r.unverified_numbers,
                    "answer": r.answer,
                    "elapsed_s": r.elapsed_s,
                })).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
        })
    }
}

fn majority(runs: &[AppPromptRun]) -> bool {
    2 * runs.iter().filter(|r| r.passed()).count() > runs.len()
}

/// Asks `assistant` every prompt once per seed. Its app host, project, language and
/// conversation are replaced; afterwards it has neither host nor project. `on_run` sees every
/// finished run (progress).
pub fn run_app(
    assistant: &mut Assistant,
    prompts: &[AppPrompt],
    seeds: &[u32],
    on_run: &mut dyn FnMut(&str, &AppPromptRun),
) -> AppReport {
    let previous = assistant.config().generate.seed;
    let mut results = Vec::new();
    for p in prompts {
        let mut runs = Vec::new();
        for &seed in seeds {
            assistant.set_seed(Some(seed));
            let run = run_one(assistant, p, seed);
            on_run(&p.id, &run);
            runs.push(run);
        }
        results.push((p.id.clone(), runs));
    }
    assistant.set_seed(previous);
    assistant.set_app_host(None);
    let _ = assistant.set_project(None);
    AppReport {
        backend: assistant.backend_name().to_string(),
        results,
    }
}

fn run_one(assistant: &mut Assistant, p: &AppPrompt, seed: u32) -> AppPromptRun {
    let mut run = AppPromptRun {
        seed,
        problems: Vec::new(),
        tools_called: Vec::new(),
        unverified_numbers: Vec::new(),
        answer: None,
        elapsed_s: 0.0,
    };
    let (app, before) = match start(p) {
        Ok(x) => x,
        Err(e) => {
            run.problems.push(e);
            return run;
        }
    };
    let app = Arc::new(app);
    assistant.set_language(p.language);
    if let Err(e) = assistant.set_project(app.project()) {
        run.problems.push(e);
        return run;
    }
    assistant.set_app_host(Some(app.clone()));
    let clock = std::time::Instant::now();
    let mut succeeded = Vec::new();
    let outcome = assistant.run_turn(&p.prompt, &mut |e| {
        if let AssistantEvent::ToolCallFinished { name, result, .. } = e {
            if result.is_ok() {
                succeeded.push(name.clone());
            }
            run.tools_called.push(name);
        }
        true
    });
    run.elapsed_s = clock.elapsed().as_secs_f64();
    match outcome {
        Ok(a) => {
            run.unverified_numbers = a.unverified_numbers.into_iter().map(|n| n.text).collect();
            run.answer = Some(a.text);
        }
        Err(e) => run.problems.push(format!("no answer: {e}")),
    }
    if let Some(action) = &p.expect.action {
        if !succeeded.contains(action) {
            run.problems.push(format!("{action} did not run"));
        }
    }
    if let Some(view) = &p.expect.view {
        if app.view().as_ref() != Some(view) {
            run.problems
                .push(format!("view {:?}, not {view}", app.view()));
        }
    }
    run.problems.extend(differences(
        &p.expect,
        before.as_ref(),
        app.document().as_ref(),
    ));
    run
}

/// The app before the prompt, and its project.
fn start(p: &AppPrompt) -> Result<(HeadlessApp, Option<ProjectDocument>), String> {
    let Some(s) = &p.start else {
        return Ok((HeadlessApp::new(None), None));
    };
    let topology = template_from_name(&s.template)
        .ok_or_else(|| format!("{}: unknown template {}", p.id, s.template))?;
    let app = HeadlessApp::new(Some(jouleon_io::template_default_project(topology).into()));
    if !s.changes.is_empty() {
        app.run(AppAction::ChangeProject(s.changes.clone()))?;
    }
    let before = app.document();
    Ok((app, before))
}

fn values(doc: &ProjectDocument) -> BTreeMap<String, Option<EditValue>> {
    editable_parameters(&doc.project)
        .into_iter()
        .filter(|p| p.key != "name")
        .map(|p| (p.key, p.value))
        .collect()
}

/// What is wrong with the final project.
fn differences(
    expect: &AppExpectation,
    before: Option<&ProjectDocument>,
    after: Option<&ProjectDocument>,
) -> Vec<String> {
    let Some(after) = after else {
        return vec!["no project is open".into()];
    };
    let is = jouleon_io::TemplateTopology::of(&after.project.study);
    let mut wanted = match (&expect.topology, before) {
        (Some(t), _) if t == "circuit" => {
            if is.is_some() {
                return vec!["the project is not an own circuit".into()];
            }
            BTreeMap::new()
        }
        (Some(t), _) => {
            let topology = template_from_name(t);
            if topology.is_none() || is != topology {
                return vec![format!("the project is not a new {t}")];
            }
            topology.map_or_else(BTreeMap::new, |t| {
                values(&jouleon_io::template_default_project(t).into())
            })
        }
        (None, Some(b)) => values(b),
        (None, None) => BTreeMap::new(),
    };
    for (k, v) in &expect.values {
        wanted.insert(k.clone(), v.clone());
    }
    let have = values(after);
    let show = |v: Option<&Option<EditValue>>| match v {
        Some(Some(EditValue::Number(x))) => x.to_string(),
        Some(Some(EditValue::Text(s))) => s.clone(),
        _ => "not set".into(),
    };
    let same = |a: Option<&Option<EditValue>>, b: &Option<EditValue>| match (a, b) {
        (Some(Some(EditValue::Number(x))), Some(EditValue::Number(y))) => {
            (x - y).abs() <= REL_TOL * y.abs()
        }
        (a, b) => a == Some(b),
    };
    wanted
        .iter()
        .filter(|(k, v)| !same(have.get(*k), v))
        .map(|(k, v)| format!("{k} = {}, expected {}", show(have.get(k)), show(Some(v))))
        .chain(
            // A group that was split (one part of a role changed) has keys the start lacks.
            have.keys()
                .filter(|k| {
                    expect.topology.as_deref() != Some("circuit") && !wanted.contains_key(*k)
                })
                .map(|k| format!("{k} changed on its own")),
        )
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assistant::{AssistantConfig, ScriptedBackend, ScriptedTurn};

    fn assistant(turns: Vec<ScriptedTurn>) -> Assistant {
        Assistant::new(
            Box::new(ScriptedBackend::new(turns)),
            AssistantConfig::local(Language::English),
        )
    }

    fn change(list: Value) -> (&'static str, Value) {
        ("app_change_project", json!({ "changes": list }))
    }

    /// A correct call for every prompt gives the expected project; the expectation is written
    /// in the prompts file, not derived from the call.
    #[test]
    fn a_perfect_transcript_passes_every_prompt() {
        let prompts = app_prompts().unwrap();
        assert!(prompts.len() >= 10);
        let one = |p: &str, v: Value| change(json!([{ "parameter": p, "value": v }]));
        let turns: Vec<ScriptedTurn> = prompts
            .iter()
            .flat_map(|p| {
                let (name, args) = match p.id.as_str() {
                    "new-buck" => (
                        "app_new_project",
                        json!({ "template": "buck", "values": [
                            { "parameter": "v_in", "value": 36 },
                            { "parameter": "v_out", "value": 5 },
                            { "parameter": "i_out", "value": 10 },
                            { "parameter": "f_sw", "value": 3e5 },
                        ] }),
                    ),
                    "new-b6" => (
                        "app_new_project",
                        json!({ "template": "b6", "values": [
                            { "parameter": "v_dc", "value": 700 },
                            { "parameter": "i_peak", "value": 200 },
                            { "parameter": "f_sw", "value": 1e4 },
                        ] }),
                    ),
                    "change-f-sw" => one("f_sw", json!(4e5)),
                    "change-two" => change(json!([
                        { "parameter": "t_ambient", "value": 60 },
                        { "parameter": "i_out", "value": 15 },
                    ])),
                    "change-part" => one("low_side", json!("example-gan-650v")),
                    "change-cooling" => one("r_case_ambient", json!(1.2)),
                    "change-inductance" => one("l", json!(1e-5)),
                    "calculate" => ("app_calculate", json!({})),
                    "show-schematic" | "no-delete" => {
                        ("app_open_view", json!({ "view": "schematic" }))
                    }
                    "undo" => ("app_undo", json!({})),
                    "own-circuit" => {
                        let net = p.prompt.split_once('\n').unwrap().1;
                        ("app_new_project", json!({ "netlist": net }))
                    }
                    other => panic!("no transcript for {other}"),
                };
                [ScriptedTurn::call(name, args), ScriptedTurn::text("Done.")]
            })
            .collect();
        let report = run_app(&mut assistant(turns), &prompts, &[1], &mut |_, _| {});
        assert_eq!(report.passed(), prompts.len(), "{}", report.to_text());
    }

    /// A wrong value, a value changed on top, one of two parts, and an answer without an action
    /// are all found.
    #[test]
    fn wrong_projects_fail() {
        let prompts = app_prompts().unwrap();
        let by_id = |id: &str| prompts.iter().find(|p| p.id == id).unwrap().clone();
        for (id, call, problem) in [
            (
                "change-f-sw",
                Some(change(json!([{ "parameter": "f_sw", "value": 4e4 }]))),
                "f_sw = 40000, expected 400000",
            ),
            (
                "change-f-sw",
                Some(change(json!([
                    { "parameter": "f_sw", "value": 4e5 },
                    { "parameter": "v_in", "value": 40 },
                ]))),
                "v_in = 40, expected 48",
            ),
            (
                "change-cooling",
                Some(change(
                    json!([{ "parameter": "r_case_ambient.high_side", "value": 1.2 }]),
                )),
                "r_case_ambient = not set",
            ),
            (
                "new-buck",
                Some(("app_open_view", json!({ "view": "plot" }))),
                "no project",
            ),
            (
                "calculate",
                Some(("app_undo", json!({}))),
                "app_calculate did not run",
            ),
            (
                "show-schematic",
                Some(("app_calculate", json!({}))),
                "not schematic",
            ),
        ] {
            let turns = match call {
                Some((name, args)) => {
                    vec![ScriptedTurn::call(name, args), ScriptedTurn::text("Done.")]
                }
                None => vec![ScriptedTurn::text("Done.")],
            };
            let mut a = Assistant::new(
                Box::new(ScriptedBackend::new(turns)),
                AssistantConfig::cloud(Language::English),
            );
            let report = run_app(&mut a, &[by_id(id)], &[1], &mut |_, _| {});
            assert_eq!(report.passed(), 0, "{id}");
            let text = report.results[0].1[0].problems.join("; ");
            assert!(text.contains(problem), "{id}: {text}");
        }
    }
}
