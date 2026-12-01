//! Scores a backend against the example prompts (`tests/assistant/prompts.json`, format in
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
//! The score is the fraction of passed checks over all prompts.

use serde_json::{json, Value};

use super::{guard, schema, Assistant, AssistantEvent, Language};
use crate::tools;

/// The example prompts file, compiled in.
const BUILTIN_PROMPTS: &str = include_str!("../../../../tests/assistant/prompts.json");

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
}

/// The built-in example prompts (`tests/assistant/prompts.json`).
pub fn builtin_prompts() -> Result<Vec<EvalPrompt>, String> {
    parse_prompts(BUILTIN_PROMPTS)
}

/// The example prompts of the 2.0 tools (`crates/jouleon-ai/tests/assistant/prompts_v2.json`):
/// drive cycle, inductor design and f_sw optimisation. They need [`super::ToolSet::Full`];
/// a prompt's `project_file` key (not read by [`parse_prompts`]) names the project that is open
/// in the app while it is asked, see [`builtin_prompts_v2_projects`].
pub fn builtin_prompts_v2() -> Result<Vec<EvalPrompt>, String> {
    parse_prompts(BUILTIN_PROMPTS_V2)
}

/// Per prompt of [`builtin_prompts_v2`] (same order): the open project as JSON, `None` when the
/// prompt is asked without a project. The files are compiled in.
pub fn builtin_prompts_v2_projects() -> Result<Vec<Option<Value>>, String> {
    let doc: Value =
        serde_json::from_str(BUILTIN_PROMPTS_V2).map_err(|e| format!("invalid JSON: {e}"))?;
    doc["prompts"]
        .as_array()
        .ok_or("prompts must be an array")?
        .iter()
        .map(|p| match p.get("project_file").and_then(Value::as_str) {
            None => Ok(None),
            Some(name) => V2_PROJECTS
                .iter()
                .find(|(n, _)| *n == name)
                .ok_or_else(|| format!("unknown project_file {name}"))
                .and_then(|(_, text)| {
                    serde_json::from_str(text)
                        .map(Some)
                        .map_err(|e| format!("{name}: {e}"))
                }),
        })
        .collect()
}

/// The 2.0 example prompts file, compiled in.
const BUILTIN_PROMPTS_V2: &str = include_str!("../../tests/assistant/prompts_v2.json");

/// Projects named by `project_file` in the 2.0 prompts.
const V2_PROJECTS: &[(&str, &str)] = &[
    (
        "buck-optimizer.jouleon",
        include_str!("../../../../examples/projects/buck-optimizer.jouleon"),
    ),
    (
        "b6-drive-cycle.jouleon",
        include_str!("../../tests/assistant/b6-drive-cycle.jouleon"),
    ),
];

/// Parses a prompts file (format in `docs/assistant/example-prompts.md`).
pub fn parse_prompts(json_text: &str) -> Result<Vec<EvalPrompt>, String> {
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
        if out.iter().any(|q| q.id == id) {
            return Err(format!("duplicate prompt id {id}"));
        }
        out.push(EvalPrompt {
            id,
            language,
            prompt,
            expected_calls,
            example_calls,
        });
    }
    Ok(out)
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
    /// Names of the executed calls, in order.
    pub tools_called: Vec<String>,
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
    /// Number of passed checks (0 to 4).
    pub fn passed_checks(&self) -> usize {
        [
            self.tool_choice,
            self.args_valid,
            self.numbers_traceable,
            self.cites_tool_result,
        ]
        .iter()
        .filter(|&&b| b)
        .count()
    }

    /// True if all four checks passed.
    pub fn passed(&self) -> bool {
        self.passed_checks() == CHECKS
    }
}

/// Checks per prompt.
const CHECKS: usize = 4;

/// Result of [`run`].
#[derive(Debug, Clone, PartialEq)]
pub struct EvalReport {
    /// Backend name ([`Assistant::backend_name`]).
    pub backend: String,
    /// One result per prompt, in prompt order.
    pub results: Vec<PromptResult>,
}

impl EvalReport {
    /// Fraction of passed checks over all prompts, 0 to 1 (1 for no prompts).
    pub fn score(&self) -> f64 {
        if self.results.is_empty() {
            return 1.0;
        }
        let passed: usize = self.results.iter().map(PromptResult::passed_checks).sum();
        passed as f64 / (CHECKS * self.results.len()) as f64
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
        let _ = writeln!(s, "tool  args  nums  cite  prompt");
        for r in &self.results {
            let _ = writeln!(
                s,
                "{}  {}  {}  {}  {} [{}] {:.1} s",
                mark(r.tool_choice),
                mark(r.args_valid),
                mark(r.numbers_traceable),
                mark(r.cites_tool_result),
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
                "tools_called": r.tools_called,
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
pub fn run_in(
    assistant: &mut Assistant,
    prompts: &[EvalPrompt],
    language: Option<Language>,
    observer: &mut dyn FnMut(&str, AssistantEvent) -> bool,
) -> EvalReport {
    // The full schemas, with `project` optional for the project tools when a project is open
    // (as the assistant offers them).
    let full = match assistant.project() {
        Some(_) => super::context::specs_with_project(tools::specs()),
        None => tools::specs(),
    };
    let mut results = Vec::new();
    for p in prompts {
        assistant.set_language(language.unwrap_or(p.language));
        let started = std::time::Instant::now();
        let outcome = assistant.run_turn(&p.prompt, &mut |e| observer(&p.id, e));
        let elapsed_s = started.elapsed().as_secs_f64();
        let mut r = PromptResult {
            id: p.id.clone(),
            tool_choice: false,
            args_valid: false,
            numbers_traceable: false,
            cites_tool_result: false,
            tools_called: Vec::new(),
            unverified_numbers: Vec::new(),
            problems: Vec::new(),
            answer: None,
            elapsed_s,
        };
        let answer = match outcome {
            Ok(a) => a,
            Err(e) => {
                r.problems.push(format!("no answer: {e}"));
                results.push(r);
                continue;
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
        r.answer = Some(answer.text);
        results.push(r);
    }
    EvalReport {
        backend: assistant.backend_name().to_string(),
        results,
    }
}
