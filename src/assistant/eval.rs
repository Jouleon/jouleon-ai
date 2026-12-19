//! Scores a backend against the example prompts (`crates/jouleon-ai/tests/assistant/prompts.json`, format in
//! `docs/assistant/example-prompts.md`).
//!
//! Every prompt is asked in a fresh conversation, in its own language ([`run`]) or in a fixed
//! language ([`run_in`], e.g. `jouleon assistant --eval --lang de`). Four checks per prompt:
//!
//! - `tool_choice`: every expected call is matched by an executed call whose name is in its
//!   `any_of` list;
//! - `args_valid`: every executed call names a tool of the [`ToolSet`](super::ToolSet), its
//!   arguments pass the tool's full input schema (no unknown keys, see `schema.rs`), the
//!   expected calls carry their `required_args`, and the tool returned no error;
//! - `numbers_traceable`: the turn ended with an answer and the [number guard](super::guard)
//!   flags nothing;
//! - `cites_tool_result`: at least one number of the answer matches a tool result.
//!
//! A prompt with `expected_results` gets a fifth check, `values`: for every entry some
//! successful call of its tool has the value at its JSON pointer within the relative tolerance
//! (a pointer segment `*` matches any array element; the expected values come from reference
//! cases or closed forms, not from this code). It
//! catches a call with wrong arguments that passes the other four checks.
//!
//! A prompt with a project ([`EvalPrompt::project`]) is asked with that project open
//! ([`Assistant::set_project`]), as in the app.
//!
//! The score is the fraction of passed checks over all prompts. [`run_repeated`] asks every
//! prompt once per sampler seed and counts a prompt as passed when more than half of its runs
//! pass every check.

use serde_json::{json, Value};

use super::{guard, schema, Assistant, AssistantEvent, Language, ToolCallRecord};
use crate::tools;

/// The example prompts file, compiled in.
const BUILTIN_PROMPTS: &str = include_str!("../../tests/assistant/prompts.json");

/// One expected tool call of an [`EvalPrompt`].
#[derive(Debug, Clone, PartialEq)]
pub struct ExpectedCall {
    /// Acceptable tool names (one of them must be called).
    pub any_of: Vec<String>,
    /// Argument keys the call must contain.
    pub required_args: Vec<String>,
}

/// One call of a correct example transcript.
#[derive(Debug, Clone, PartialEq)]
pub struct ExampleCall {
    /// Tool name.
    pub name: String,
    /// Arguments (SI units, as the tool schema says).
    pub arguments: Value,
}

/// One expected tool result value of an [`EvalPrompt`] (the `values` check).
#[derive(Debug, Clone, PartialEq)]
pub struct ExpectedResult {
    /// Tool whose result holds the value.
    pub tool: String,
    /// JSON pointer (RFC 6901) into the tool result, e.g. `"/core/p_core_w"`; a segment `*`
    /// matches any array element (`"/results/*/r_ohm_per_m"`), the check then passes if any
    /// of the matched values is within the tolerance.
    pub path: String,
    /// Expected value in the unit of the result field (SI, as the tool returns it).
    pub value: f64,
    /// Relative tolerance (dimensionless, >= 0): passes if |x − value| <= rel_tol·|value|.
    pub rel_tol: f64,
}

impl ExpectedResult {
    /// True if `x` is within the tolerance of [`ExpectedResult::value`].
    pub fn matches(&self, x: f64) -> bool {
        (x - self.value).abs() <= self.rel_tol * self.value.abs()
    }
}

/// An example prompt with the calls a good answer needs.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalPrompt {
    /// Short unique id, e.g. `"buck-losses"`.
    pub id: String,
    /// Language of the prompt; the assistant answers in it.
    pub language: Language,
    /// The user message.
    pub prompt: String,
    /// Calls that must happen.
    pub expected_calls: Vec<ExpectedCall>,
    /// One correct call sequence (for scripted tests and as documentation).
    pub example_calls: Vec<ExampleCall>,
    /// Tool result values the answer's calls must produce (the `values` check); empty = no
    /// such check for this prompt.
    pub expected_results: Vec<ExpectedResult>,
    /// The project open in the app while the prompt is asked (a `.jouleon` JSON object), from
    /// the prompt's `project_file`; `None` = no project is opened for it.
    pub project: Option<Value>,
}

/// The built-in example prompts (`crates/jouleon-ai/tests/assistant/prompts.json`).
pub fn builtin_prompts() -> Result<Vec<EvalPrompt>, String> {
    parse_prompts(BUILTIN_PROMPTS)
}

/// The example prompts of the 2.0 tools (`crates/jouleon-ai/tests/assistant/prompts_v2.json`):
/// drive cycle, inductor design and f_sw optimisation. They were written for
/// [`super::ToolSet::Full`]. A prompt's `project_file` names the project that is open in the app
/// while it is asked; it is compiled in and set as [`EvalPrompt::project`].
pub fn builtin_prompts_v2() -> Result<Vec<EvalPrompt>, String> {
    parse_prompts_with_projects(BUILTIN_PROMPTS_V2, &mut builtin_v2_project)
}

/// A compiled-in project of the 2.0 prompts by its `project_file` name.
fn builtin_v2_project(name: &str) -> Result<Value, String> {
    V2_PROJECTS
        .iter()
        .find(|(n, _)| *n == name)
        .ok_or_else(|| format!("unknown project_file {name}"))
        .and_then(|(_, text)| serde_json::from_str(text).map_err(|e| format!("{name}: {e}")))
}

/// Per prompt of [`builtin_prompts_v2`] (same order): the open project as JSON, `None` when the
/// prompt is asked without a project. The files are compiled in. The same as the prompts'
/// [`EvalPrompt::project`].
pub fn builtin_prompts_v2_projects() -> Result<Vec<Option<Value>>, String> {
    Ok(builtin_prompts_v2()?
        .into_iter()
        .map(|p| p.project)
        .collect())
}

/// The 2.0 example prompts file, compiled in.
const BUILTIN_PROMPTS_V2: &str = include_str!("../../tests/assistant/prompts_v2.json");

/// Projects named by `project_file` in the 2.0 prompts.
const V2_PROJECTS: &[(&str, &str)] = &[
    (
        "buck-optimizer.jouleon",
        include_str!("../../tests/shared/examples/projects/buck-optimizer.jouleon"),
    ),
    (
        "b6-drive-cycle.jouleon",
        include_str!("../../tests/assistant/b6-drive-cycle.jouleon"),
    ),
];

/// Parses a prompts file (format in `docs/assistant/example-prompts.md`). A prompt's
/// `project_file` is not read ([`EvalPrompt::project`] stays `None`); use
/// [`parse_prompts_with_projects`] to load it.
pub fn parse_prompts(json_text: &str) -> Result<Vec<EvalPrompt>, String> {
    parse(json_text, None)
}

/// Like [`parse_prompts`], but a prompt's `project_file` is loaded with `load_project` (gets
/// the file name as written, returns the project JSON object) into [`EvalPrompt::project`].
pub fn parse_prompts_with_projects(
    json_text: &str,
    load_project: &mut dyn FnMut(&str) -> Result<Value, String>,
) -> Result<Vec<EvalPrompt>, String> {
    parse(json_text, Some(load_project))
}

/// Loads a prompt's `project_file` (name as written) as the project JSON.
type ProjectLoader<'a> = &'a mut dyn FnMut(&str) -> Result<Value, String>;

fn parse(
    json_text: &str,
    mut load_project: Option<ProjectLoader<'_>>,
) -> Result<Vec<EvalPrompt>, String> {
    let doc: Value = serde_json::from_str(json_text).map_err(|e| format!("invalid JSON: {e}"))?;
    if doc["version"] != json!(1) {
        return Err(format!("unsupported version {}", doc["version"]));
    }
    let strings = |v: &Value, what: &str| -> Result<Vec<String>, String> {
        v.as_array()
            .ok_or_else(|| format!("{what} must be an array"))?
            .iter()
            .map(|s| {
                s.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| format!("{what} must hold strings"))
            })
            .collect()
    };
    let mut out: Vec<EvalPrompt> = Vec::new();
    for p in doc["prompts"]
        .as_array()
        .ok_or("prompts must be an array")?
    {
        let id = p["id"].as_str().ok_or("prompt without id")?.to_string();
        let ctx = |e: String| format!("{id}: {e}");
        let language = p["language"]
            .as_str()
            .and_then(Language::from_code)
            .ok_or_else(|| ctx("language must be en or de".into()))?;
        let prompt = p["prompt"]
            .as_str()
            .ok_or_else(|| ctx("missing prompt".into()))?
            .to_string();
        let expected_calls = p["expected_calls"]
            .as_array()
            .ok_or_else(|| ctx("expected_calls must be an array".into()))?
            .iter()
            .map(|c| {
                Ok(ExpectedCall {
                    any_of: strings(&c["any_of"], "any_of").map_err(ctx)?,
                    required_args: strings(&c["required_args"], "required_args").map_err(ctx)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let example_calls = p
            .get("example_calls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|c| {
                Ok(ExampleCall {
                    name: c["name"]
                        .as_str()
                        .ok_or_else(|| ctx("example call without name".into()))?
                        .to_string(),
                    arguments: c["arguments"].clone(),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let expected_results = match p.get("expected_results") {
            None => Vec::new(),
            Some(v) => v
                .as_array()
                .ok_or_else(|| ctx("expected_results must be an array".into()))?
                .iter()
                .map(|e| parse_expected_result(e).map_err(ctx))
                .collect::<Result<Vec<_>, String>>()?,
        };
        let project = match (p.get("project_file"), load_project.as_mut()) {
            (None, _) | (Some(_), None) => None,
            (Some(name), Some(load)) => {
                let name = name
                    .as_str()
                    .ok_or_else(|| ctx("project_file must be a string".into()))?;
                match load(name).map_err(ctx)? {
                    v @ Value::Object(_) => Some(v),
                    _ => return Err(ctx(format!("{name}: not a JSON object"))),
                }
            }
        };
        if out.iter().any(|q| q.id == id) {
            return Err(format!("duplicate prompt id {id}"));
        }
        out.push(EvalPrompt {
            id,
            language,
            prompt,
            expected_calls,
            example_calls,
            expected_results,
            project,
        });
    }
    Ok(out)
}

/// One entry of `expected_results`.
fn parse_expected_result(e: &Value) -> Result<ExpectedResult, String> {
    let tool = e["tool"]
        .as_str()
        .ok_or("expected_results: tool must be a string")?;
    let path = e["path"]
        .as_str()
        .filter(|p| p.is_empty() || p.starts_with('/'))
        .ok_or("expected_results: path must be a JSON pointer (\"/a/0/b\")")?;
    let value = e["value"]
        .as_f64()
        .filter(|v| v.is_finite())
        .ok_or("expected_results: value must be a finite number")?;
    let rel_tol = e["rel_tol"]
        .as_f64()
        .filter(|t| t.is_finite() && *t >= 0.0)
        .ok_or("expected_results: rel_tol must be a number >= 0")?;
    Ok(ExpectedResult {
        tool: tool.to_string(),
        path: path.to_string(),
        value,
        rel_tol,
    })
}

/// One executed tool call of a prompt, as reported in [`PromptResult::calls`].
#[derive(Debug, Clone, PartialEq)]
pub struct CallSummary {
    /// Tool name.
    pub name: String,
    /// Arguments as the model gave them.
    pub arguments: Value,
    /// True if the tool returned a result, false for an error (or a call that never finished).
    pub ok: bool,
}

/// Outcome of one prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptResult {
    /// [`EvalPrompt::id`].
    pub id: String,
    /// The expected tools were called.
    pub tool_choice: bool,
    /// All calls had schema-valid arguments with the required keys and succeeded.
    pub args_valid: bool,
    /// An answer came and the guard flagged no number.
    pub numbers_traceable: bool,
    /// The answer quotes at least one tool result number.
    pub cites_tool_result: bool,
    /// The `values` check: `None` if the prompt has no `expected_results`, else whether every
    /// expected value came out of some successful call of its tool (false if the turn failed).
    pub values_match: Option<bool>,
    /// Names of the executed calls, in order.
    pub tools_called: Vec<String>,
    /// The executed calls with their arguments, in order; also those of a turn that failed
    /// (collected from the [`AssistantEvent`]s).
    pub calls: Vec<CallSummary>,
    /// Longest prompt of the turn in tokens (count) as the backend counted it
    /// ([`Assistant::last_prompt_tokens`]); `None` if the backend does not count tokens.
    pub prompt_tokens_max: Option<usize>,
    /// Texts of the numbers the guard flagged.
    pub unverified_numbers: Vec<String>,
    /// What went wrong, one line each.
    pub problems: Vec<String>,
    /// The answer text, `None` if the turn failed.
    pub answer: Option<String>,
    /// Wall-clock time of the turn in s (backend and tools; measured, depends on the machine).
    pub elapsed_s: f64,
}

impl PromptResult {
    /// Number of checks of this prompt: 4, or 5 with the `values` check.
    pub fn checks(&self) -> usize {
        BASE_CHECKS + usize::from(self.values_match.is_some())
    }

    /// Number of passed checks (0 to [`PromptResult::checks`]).
    pub fn passed_checks(&self) -> usize {
        [
            self.tool_choice,
            self.args_valid,
            self.numbers_traceable,
            self.cites_tool_result,
            self.values_match == Some(true),
        ]
        .iter()
        .filter(|&&b| b)
        .count()
    }

    /// True if every check of the prompt passed.
    pub fn passed(&self) -> bool {
        self.passed_checks() == self.checks()
    }
}

/// Checks of every prompt (without `values`).
const BASE_CHECKS: usize = 4;

/// Result of [`run`].
#[derive(Debug, Clone, PartialEq)]
pub struct EvalReport {
    /// Backend name ([`Assistant::backend_name`]).
    pub backend: String,
    /// One result per prompt, in prompt order.
    pub results: Vec<PromptResult>,
}

impl EvalReport {
    /// Fraction of passed checks over all checks of all prompts, 0 to 1 (1 for no prompts).
    pub fn score(&self) -> f64 {
        let checks: usize = self.results.iter().map(PromptResult::checks).sum();
        if checks == 0 {
            return 1.0;
        }
        let passed: usize = self.results.iter().map(PromptResult::passed_checks).sum();
        passed as f64 / checks as f64
    }

    /// True if every prompt passed every check.
    pub fn all_passed(&self) -> bool {
        self.results.iter().all(PromptResult::passed)
    }

    /// Human-readable report.
    pub fn to_text(&self) -> String {
        use std::fmt::Write;
        let mark = |b: bool| if b { "ok  " } else { "FAIL" };
        let mut s = format!("Assistant eval, backend {}\n", self.backend);
        let _ = writeln!(s, "tool  args  nums  cite  vals  prompt");
        for r in &self.results {
            let tokens = r
                .prompt_tokens_max
                .map(|n| format!(", {n} prompt tokens"))
                .unwrap_or_default();
            let _ = writeln!(
                s,
                "{}  {}  {}  {}  {}  {} [{}] {:.1} s{tokens}",
                mark(r.tool_choice),
                mark(r.args_valid),
                mark(r.numbers_traceable),
                mark(r.cites_tool_result),
                r.values_match.map_or("-   ", mark),
                r.id,
                r.tools_called.join(", "),
                r.elapsed_s
            );
            for p in &r.problems {
                let _ = writeln!(s, "      {p}");
            }
        }
        let _ = writeln!(
            s,
            "score {:.1} % ({} of {} prompts passed)",
            100.0 * self.score(),
            self.results.iter().filter(|r| r.passed()).count(),
            self.results.len()
        );
        s
    }

    /// The report as JSON (`score` as a fraction 0 to 1).
    pub fn to_json(&self) -> Value {
        json!({
            "backend": self.backend,
            "score": self.score(),
            "results": self.results.iter().map(|r| json!({
                "id": r.id,
                "tool_choice": r.tool_choice,
                "args_valid": r.args_valid,
                "numbers_traceable": r.numbers_traceable,
                "cites_tool_result": r.cites_tool_result,
                "values_match": r.values_match,
                "passed": r.passed(),
                "tools_called": r.tools_called,
                "calls": r.calls.iter().map(|c| json!({
                    "name": c.name,
                    "arguments": c.arguments,
                    "ok": c.ok,
                })).collect::<Vec<_>>(),
                "prompt_tokens_max": r.prompt_tokens_max,
                "unverified_numbers": r.unverified_numbers,
                "problems": r.problems,
                "answer": r.answer,
                "elapsed_s": r.elapsed_s,
            })).collect::<Vec<_>>(),
        })
    }
}

/// Asks `assistant` every prompt (fresh conversation each, in the prompt's language) and scores
/// the outcome. `observer` sees the prompt id and every event; returning `false` cancels the
/// current prompt (it then fails). The assistant's language is left at the last prompt's.
pub fn run(
    assistant: &mut Assistant,
    prompts: &[EvalPrompt],
    observer: &mut dyn FnMut(&str, AssistantEvent) -> bool,
) -> EvalReport {
    run_in(assistant, prompts, None, observer)
}

/// Like [`run`], but with `language = Some(l)` every prompt is asked with the system prompt
/// (and answer language) `l` instead of the prompt's own language; the prompt text stays as it
/// is.
///
/// A prompt with [`EvalPrompt::project`] is asked with that project open; afterwards the
/// assistant's previous project (normally none) is restored. Prompts without one are asked with
/// whatever project the assistant has.
pub fn run_in(
    assistant: &mut Assistant,
    prompts: &[EvalPrompt],
    language: Option<Language>,
    observer: &mut dyn FnMut(&str, AssistantEvent) -> bool,
) -> EvalReport {
    let mut results = Vec::new();
    for p in prompts {
        assistant.set_language(language.unwrap_or(p.language));
        let result = match &p.project {
            None => run_one(assistant, p, observer),
            Some(project) => {
                let previous = assistant.project().cloned();
                match assistant.set_project(Some(project.clone())) {
                    Ok(()) => {
                        let r = run_one(assistant, p, observer);
                        // The previous project was accepted before, so this cannot fail.
                        let _ = assistant.set_project(previous);
                        r
                    }
                    Err(e) => {
                        let mut r = PromptResult::failed(p, 0.0);
                        r.problems.push(format!("project not accepted: {e}"));
                        r
                    }
                }
            }
        };
        results.push(result);
    }
    EvalReport {
        backend: assistant.backend_name().to_string(),
        results,
    }
}

impl PromptResult {
    /// A result with every check failed (turn without an answer).
    fn failed(p: &EvalPrompt, elapsed_s: f64) -> Self {
        PromptResult {
            id: p.id.clone(),
            tool_choice: false,
            args_valid: false,
            numbers_traceable: false,
            cites_tool_result: false,
            values_match: (!p.expected_results.is_empty()).then_some(false),
            tools_called: Vec::new(),
            calls: Vec::new(),
            prompt_tokens_max: None,
            unverified_numbers: Vec::new(),
            problems: Vec::new(),
            answer: None,
            elapsed_s,
        }
    }
}

/// Asks one prompt in the assistant's current conversation (already reset) and scores it.
fn run_one(
    assistant: &mut Assistant,
    p: &EvalPrompt,
    observer: &mut dyn FnMut(&str, AssistantEvent) -> bool,
) -> PromptResult {
    // The full schemas, with `project` optional for the project tools when a project is open
    // (as the assistant offers them).
    let full = match assistant.project() {
        Some(_) => super::context::specs_with_project(tools::specs()),
        None => tools::specs(),
    };
    // Calls from the events, so a failed turn still shows what the model called. Entries:
    // (call id, summary, finished).
    let mut seen: Vec<(String, CallSummary, bool)> = Vec::new();
    let started = std::time::Instant::now();
    let outcome = assistant.run_turn(&p.prompt, &mut |e| {
        match &e {
            AssistantEvent::ToolCallStarted {
                id,
                name,
                arguments,
            } => seen.push((
                id.clone(),
                CallSummary {
                    name: name.clone(),
                    arguments: arguments.clone(),
                    ok: false,
                },
                false,
            )),
            AssistantEvent::ToolCallFinished { id, result, .. } => {
                if let Some(entry) = seen.iter_mut().rev().find(|(i, _, done)| i == id && !done) {
                    entry.1.ok = result.is_ok();
                    entry.2 = true;
                }
            }
            _ => {}
        }
        observer(&p.id, e)
    });
    let mut r = PromptResult::failed(p, started.elapsed().as_secs_f64());
    r.calls = seen.into_iter().map(|(_, c, _)| c).collect();
    r.prompt_tokens_max = assistant.last_prompt_tokens();
    let answer = match outcome {
        Ok(a) => a,
        Err(e) => {
            r.tools_called = r.calls.iter().map(|c| c.name.clone()).collect();
            r.problems.push(format!("no answer: {e}"));
            return r;
        }
    };
    r.tools_called = answer.tool_calls.iter().map(|c| c.name.clone()).collect();
    // Tool choice and required keys.
    let mut tool_choice = true;
    let mut args_valid = true;
    for exp in &p.expected_calls {
        let matching: Vec<_> = answer
            .tool_calls
            .iter()
            .filter(|c| exp.any_of.contains(&c.name))
            .collect();
        if matching.is_empty() {
            tool_choice = false;
            r.problems
                .push(format!("expected a call of {}", exp.any_of.join(" or ")));
            continue;
        }
        let complete = matching.iter().any(|c| {
            exp.required_args
                .iter()
                .all(|k| c.arguments.get(k).is_some())
        });
        if !complete {
            args_valid = false;
            r.problems.push(format!(
                "{} without all of {}",
                exp.any_of.join(" / "),
                exp.required_args.join(", ")
            ));
        }
    }
    // Every executed call: known tool, schema-valid arguments, no tool error.
    for c in &answer.tool_calls {
        match full.iter().find(|s| s.name == c.name) {
            None => {
                args_valid = false;
                r.problems.push(format!("{}: unknown tool", c.name));
            }
            Some(spec) => {
                for e in schema::validate(&spec.input_schema, &c.arguments) {
                    args_valid = false;
                    r.problems.push(format!("{}: {e}", c.name));
                }
            }
        }
        if let Err(e) = &c.result {
            args_valid = false;
            r.problems.push(format!("{}: tool error: {e}", c.name));
        }
    }
    r.tool_choice = tool_choice;
    r.args_valid = args_valid;
    r.unverified_numbers = answer
        .unverified_numbers
        .iter()
        .map(|u| u.text.clone())
        .collect();
    r.numbers_traceable = r.unverified_numbers.is_empty();
    if !r.numbers_traceable {
        r.problems.push(format!(
            "unverified numbers: {}",
            r.unverified_numbers.join("; ")
        ));
    }
    let results_text: Vec<String> = answer
        .tool_calls
        .iter()
        .filter_map(|c| c.result.as_ref().ok().map(Value::to_string))
        .collect();
    let refs: Vec<&str> = results_text.iter().map(String::as_str).collect();
    r.cites_tool_result = guard::cited(&answer.text, &refs) > 0;
    if !r.cites_tool_result {
        r.problems
            .push("the answer quotes no tool result number".to_string());
    }
    if !p.expected_results.is_empty() {
        r.values_match = Some(check_values(
            &p.expected_results,
            &answer.tool_calls,
            &mut r.problems,
        ));
    }
    r.answer = Some(answer.text);
    r
}

/// The `values` check: true if every expected value is found in some successful call of its
/// tool; one problem line per missing value.
fn check_values(
    expected: &[ExpectedResult],
    calls: &[ToolCallRecord],
    problems: &mut Vec<String>,
) -> bool {
    let mut all = true;
    for e in expected {
        let got: Vec<f64> = calls
            .iter()
            .filter(|c| c.name == e.tool)
            .filter_map(|c| c.result.as_ref().ok())
            .flat_map(|v| pointer_all(v, &e.path))
            .filter_map(Value::as_f64)
            .collect();
        if got.iter().any(|&x| e.matches(x)) {
            continue;
        }
        all = false;
        let got = if got.is_empty() {
            format!("no successful {} call with this value", e.tool)
        } else {
            let list: Vec<String> = got.iter().map(|x| format!("{x}")).collect();
            format!("got {}", list.join(", "))
        };
        problems.push(format!(
            "values: {} {} expected {} (rel_tol {}), {got}",
            e.tool, e.path, e.value, e.rel_tol
        ));
    }
    all
}

/// Every value reached by the JSON pointer `path` (RFC 6901, `~1` = `/`, `~0` = `~`) in `v`,
/// where a segment `*` stands for any element of an array (e.g. `"/results/*/r_ohm_per_m"`
/// for a tool that keeps the caller's order of a list). Without `*` this is
/// [`Value::pointer`]: at most one value.
fn pointer_all<'a>(v: &'a Value, path: &str) -> Vec<&'a Value> {
    let mut found = vec![v];
    if path.is_empty() {
        return found;
    }
    for raw in path.split('/').skip(1) {
        let seg = raw.replace("~1", "/").replace("~0", "~");
        found = found
            .into_iter()
            .flat_map(|x| -> Vec<&'a Value> {
                match x {
                    Value::Array(a) if seg == "*" => a.iter().collect(),
                    Value::Array(a) => seg
                        .parse::<usize>()
                        .ok()
                        .filter(|_| !seg.starts_with('+') && (seg == "0" || !seg.starts_with('0')))
                        .and_then(|i| a.get(i))
                        .into_iter()
                        .collect(),
                    Value::Object(o) => o.get(&seg).into_iter().collect(),
                    _ => Vec::new(),
                }
            })
            .collect();
    }
    found
}

/// Result of [`run_repeated`]: one [`EvalReport`] per sampler seed.
#[derive(Debug, Clone, PartialEq)]
pub struct RepeatedReport {
    /// Backend name ([`Assistant::backend_name`]).
    pub backend: String,
    /// Seed of each run (same order as `runs`).
    pub seeds: Vec<u32>,
    /// The runs, in seed order.
    pub runs: Vec<EvalReport>,
}

/// Outcome of one prompt over the runs of a [`RepeatedReport`]. Counts are runs (0 to
/// `runs`).
#[derive(Debug, Clone, PartialEq)]
pub struct PromptSummary {
    /// [`EvalPrompt::id`].
    pub id: String,
    /// Runs that asked this prompt.
    pub runs: usize,
    /// Runs that passed every check.
    pub passed: usize,
    /// More than half of the runs passed every check (`passed > runs / 2`).
    pub passed_majority: bool,
    /// Runs that passed `tool_choice`.
    pub tool_choice: usize,
    /// Runs that passed `args_valid`.
    pub args_valid: usize,
    /// Runs that passed `numbers_traceable`.
    pub numbers_traceable: usize,
    /// Runs that passed `cites_tool_result`.
    pub cites_tool_result: usize,
    /// Runs that passed `values`; `None` if the prompt has no `values` check.
    pub values_match: Option<usize>,
    /// Largest [`PromptResult::prompt_tokens_max`] over the runs, in tokens.
    pub prompt_tokens_max: Option<usize>,
    /// Mean wall-clock time of a run of this prompt in s (measured).
    pub elapsed_s_mean: f64,
}

impl RepeatedReport {
    /// Per prompt (in the order of the first run): pass counts over the runs.
    pub fn summaries(&self) -> Vec<PromptSummary> {
        let ids: Vec<&str> = self
            .runs
            .first()
            .map(|r| r.results.iter().map(|p| p.id.as_str()).collect())
            .unwrap_or_default();
        ids.into_iter()
            .map(|id| {
                let rs: Vec<&PromptResult> = self
                    .runs
                    .iter()
                    .filter_map(|run| run.results.iter().find(|p| p.id == id))
                    .collect();
                let count = |f: fn(&PromptResult) -> bool| rs.iter().filter(|r| f(r)).count();
                let passed = count(PromptResult::passed);
                PromptSummary {
                    id: id.to_string(),
                    runs: rs.len(),
                    passed,
                    passed_majority: 2 * passed > rs.len(),
                    tool_choice: count(|r| r.tool_choice),
                    args_valid: count(|r| r.args_valid),
                    numbers_traceable: count(|r| r.numbers_traceable),
                    cites_tool_result: count(|r| r.cites_tool_result),
                    values_match: rs
                        .iter()
                        .any(|r| r.values_match.is_some())
                        .then(|| count(|r| r.values_match == Some(true))),
                    prompt_tokens_max: rs.iter().filter_map(|r| r.prompt_tokens_max).max(),
                    elapsed_s_mean: if rs.is_empty() {
                        0.0
                    } else {
                        rs.iter().map(|r| r.elapsed_s).sum::<f64>() / rs.len() as f64
                    },
                }
            })
            .collect()
    }

    /// Number of prompts that passed by majority.
    pub fn majority_passed(&self) -> usize {
        self.summaries()
            .iter()
            .filter(|s| s.passed_majority)
            .count()
    }

    /// True if every prompt passed by majority (the exit code of `jouleon assistant --eval`).
    pub fn all_passed_majority(&self) -> bool {
        self.summaries().iter().all(|s| s.passed_majority)
    }

    /// (prompt runs that passed every check, prompt runs in total).
    pub fn runs_passed(&self) -> (usize, usize) {
        let all = self.runs.iter().flat_map(|r| r.results.iter());
        let total = all.clone().count();
        (all.filter(|r| r.passed()).count(), total)
    }

    /// Mean, minimum and maximum of the runs' [`EvalReport::score`] (fractions 0 to 1); all 1
    /// without runs.
    pub fn score_stats(&self) -> (f64, f64, f64) {
        if self.runs.is_empty() {
            return (1.0, 1.0, 1.0);
        }
        let scores: Vec<f64> = self.runs.iter().map(EvalReport::score).collect();
        let mean = scores.iter().sum::<f64>() / scores.len() as f64;
        let min = scores.iter().copied().fold(f64::INFINITY, f64::min);
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (mean, min, max)
    }

    /// Human-readable summary: per prompt k/N for every check and for the pass.
    pub fn to_text(&self) -> String {
        use std::fmt::Write;
        let seeds: Vec<String> = self.seeds.iter().map(u32::to_string).collect();
        let mut s = format!(
            "Assistant eval, backend {}, {} run(s), seeds {}\n",
            self.backend,
            self.runs.len(),
            seeds.join(", ")
        );
        let _ = writeln!(s, "tool  args  nums  cite  vals  pass  prompt");
        let frac = |k: usize, n: usize| format!("{:<4}", format!("{k}/{n}"));
        let summaries = self.summaries();
        for p in &summaries {
            let n = p.runs;
            let tokens = p
                .prompt_tokens_max
                .map(|t| format!(", max {t} prompt tokens"))
                .unwrap_or_default();
            let _ = writeln!(
                s,
                "{}  {}  {}  {}  {}  {}  {} {} (mean {:.1} s{tokens})",
                frac(p.tool_choice, n),
                frac(p.args_valid, n),
                frac(p.numbers_traceable, n),
                frac(p.cites_tool_result, n),
                p.values_match.map_or("-   ".to_string(), |k| frac(k, n)),
                frac(p.passed, n),
                p.id,
                if p.passed_majority { "ok" } else { "FAIL" },
                p.elapsed_s_mean,
            );
        }
        let (passed, total) = self.runs_passed();
        let (mean, min, max) = self.score_stats();
        let _ = writeln!(
            s,
            "{} of {} prompts passed by majority; {passed} of {total} prompt runs passed; \
             score mean {:.1} %, min {:.1} %, max {:.1} %",
            summaries.iter().filter(|p| p.passed_majority).count(),
            summaries.len(),
            100.0 * mean,
            100.0 * min,
            100.0 * max
        );
        s
    }

    /// The report as JSON: the summary and every run ([`EvalReport::to_json`] plus its
    /// `seed`). Scores are fractions 0 to 1.
    pub fn to_json(&self) -> Value {
        let summaries = self.summaries();
        let (passed, total) = self.runs_passed();
        let (mean, min, max) = self.score_stats();
        json!({
            "backend": self.backend,
            "seeds": self.seeds,
            "summary": {
                "prompts": summaries.len(),
                "majority_passed": summaries.iter().filter(|p| p.passed_majority).count(),
                "all_passed_majority": summaries.iter().all(|p| p.passed_majority),
                "prompt_runs_passed": passed,
                "prompt_runs": total,
                "score_mean": mean,
                "score_min": min,
                "score_max": max,
                "per_prompt": summaries.iter().map(|p| json!({
                    "id": p.id,
                    "runs": p.runs,
                    "passed": p.passed,
                    "passed_majority": p.passed_majority,
                    "tool_choice": p.tool_choice,
                    "args_valid": p.args_valid,
                    "numbers_traceable": p.numbers_traceable,
                    "cites_tool_result": p.cites_tool_result,
                    "values_match": p.values_match,
                    "prompt_tokens_max": p.prompt_tokens_max,
                    "elapsed_s_mean": p.elapsed_s_mean,
                })).collect::<Vec<_>>(),
            },
            "runs": self.runs.iter().zip(&self.seeds).map(|(r, seed)| {
                let mut v = r.to_json();
                v["seed"] = json!(seed);
                v
            }).collect::<Vec<_>>(),
        })
    }
}

/// Asks every prompt once per seed ([`run_in`] with [`Assistant::set_seed`]`(Some(seed))`) and
/// collects the runs. The assistant's seed is restored afterwards. A prompt passes when more
/// than half of its runs pass every check ([`PromptSummary::passed_majority`]).
pub fn run_repeated(
    assistant: &mut Assistant,
    prompts: &[EvalPrompt],
    language: Option<Language>,
    seeds: &[u32],
    observer: &mut dyn FnMut(&str, AssistantEvent) -> bool,
) -> RepeatedReport {
    run_repeated_with(assistant, prompts, language, seeds, observer, &mut |_| {})
}

/// Like [`run_repeated`]; `on_run` sees the report after every finished run (e.g. to save it).
pub fn run_repeated_with(
    assistant: &mut Assistant,
    prompts: &[EvalPrompt],
    language: Option<Language>,
    seeds: &[u32],
    observer: &mut dyn FnMut(&str, AssistantEvent) -> bool,
    on_run: &mut dyn FnMut(&RepeatedReport),
) -> RepeatedReport {
    let previous = assistant.config().generate.seed;
    let mut report = RepeatedReport {
        backend: assistant.backend_name().to_string(),
        seeds: Vec::new(),
        runs: Vec::new(),
    };
    for &seed in seeds {
        assistant.set_seed(Some(seed));
        let run = run_in(assistant, prompts, language, observer);
        report.seeds.push(seed);
        report.runs.push(run);
        on_run(&report);
    }
    assistant.set_seed(previous);
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pointer_all_is_the_json_pointer_plus_an_array_wildcard() {
        let v = json!({"a": [{"v": 5.0}, {"w": 2.0}, {"v": 2.0}], "b/c": {"~d": 1}, "n": 3});
        let nums = |p: &str| -> Vec<f64> {
            pointer_all(&v, p)
                .into_iter()
                .filter_map(Value::as_f64)
                .collect()
        };
        assert_eq!(nums("/a/*/v"), [5.0, 2.0]);
        assert_eq!(nums("/a/2/v"), [2.0]);
        assert_eq!(nums("/b~1c/~0d"), [1.0]);
        assert_eq!(nums("/n"), [3.0]);
        assert!(nums("/a/3/v").is_empty() && nums("/a/01/w").is_empty());
        assert!(nums("/n/*").is_empty() && nums("/x/*/v").is_empty());
        assert_eq!(pointer_all(&v, ""), [&v]);
        // Without `*` it agrees with serde_json's pointer.
        for p in ["/a/0/v", "/a/1/w", "/b~1c/~0d", "/a/9", "/n"] {
            assert_eq!(pointer_all(&v, p).first().copied(), v.pointer(p), "{p}");
        }
    }

    #[test]
    fn check_values_passes_if_any_wildcard_match_is_in_tolerance() {
        let e = [ExpectedResult {
            tool: "t".into(),
            path: "/a/*/v".into(),
            value: 2.0,
            rel_tol: 0.01,
        }];
        let call = |result: Value| ToolCallRecord {
            id: "1".into(),
            name: "t".into(),
            arguments: json!({}),
            result: Ok(result),
        };
        let mut problems = Vec::new();
        let hit = call(json!({"a": [{"v": 5.0}, {"v": 2.01}]}));
        assert!(check_values(&e, &[hit], &mut problems));
        assert!(problems.is_empty());
        let miss = call(json!({"a": [{"v": 5.0}, {"v": 2.1}]}));
        assert!(!check_values(&e, &[miss], &mut problems));
        assert!(problems[0].contains("got 5, 2.1"), "{}", problems[0]);
    }
}
