//! Runner for reference cases (`tests/reference/**/case.json`).
//!
//! A reference case calls one tool through [`crate::tools::call`], the same path the AI assistant
//! and the MCP server use, and compares numbers in the result with independently derived expected
//! values. Format: `docs/agents/verification/reference-cases.md`.
//!
//! Cases with `"slow": true` (FEM convergence studies and similar, over ~2 s in a debug build)
//! run once per CI run: [`run_dir`] skips them in debug builds (`cargo test`) and runs them in
//! release builds (`jouleon check` built with `--release` in CI and in `scripts/check.sh`); see
//! [`RunOptions`]. A skipped slow case is still format-checked and counted in the report
//! ([`Report::skipped_slow`]), never dropped silently.
//!
//! This module only reads files and compares numbers; it never computes physics. It is shared by
//! `crates/jouleon-cli/tests/reference_cases.rs` and the `jouleon check <dir>` command.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

/// Result of checking one reference case.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// Format is valid, the tool ran and every expected value is within tolerance.
    Passed,
    /// Format error, tool error or a value outside tolerance. Each entry is one message.
    Failed(Vec<String>),
    /// `"status": "pending"`: the format is valid but the case is not run (tool not implemented yet).
    Skipped,
    /// `"slow": true` and the run excludes slow cases ([`RunOptions::include_slow`] = `false`):
    /// the format is valid but the case is not run here. It runs in the release `jouleon check`.
    SkippedSlow,
}

/// Which cases a run executes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunOptions {
    /// Run cases with `"slow": true`. `false` reports them as [`Outcome::SkippedSlow`].
    pub include_slow: bool,
}

/// Environment variable that overrides the build-profile default of [`RunOptions::include_slow`]:
/// `1` runs slow cases, `0` skips them; unset or any other value keeps the default.
pub const SLOW_CASES_ENV: &str = "JOULEON_SLOW_CASES";

impl RunOptions {
    /// Every active case, slow ones included (what CI's release `jouleon check` runs).
    pub const ALL: Self = Self { include_slow: true };
    /// Every active case except slow ones (they are format-checked and reported as skipped).
    pub const SKIP_SLOW: Self = Self {
        include_slow: false,
    };
}

impl Default for RunOptions {
    /// Slow cases run in release builds and are skipped in debug builds (`cargo test`, a debug
    /// `jouleon check`), so they run once per CI run: in the release `jouleon check`.
    /// [`SLOW_CASES_ENV`] overrides this (`1` run, `0` skip).
    fn default() -> Self {
        let include_slow = match std::env::var(SLOW_CASES_ENV).as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => !cfg!(debug_assertions),
        };
        Self { include_slow }
    }
}

/// Report for one `case.json` file.
#[derive(Debug, Clone, PartialEq)]
pub struct CaseReport {
    /// Path of the `case.json` file.
    pub path: PathBuf,
    /// The case's `id` field, if present.
    pub id: Option<String>,
    /// The case's `slow` flag (`false` if absent).
    pub slow: bool,
    /// What happened.
    pub outcome: Outcome,
}

/// Report for a directory of reference cases.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Report {
    /// One entry per `case.json`, sorted by path.
    pub cases: Vec<CaseReport>,
}

impl Report {
    /// Number of passed cases.
    pub fn passed(&self) -> usize {
        self.count(|o| matches!(o, Outcome::Passed))
    }

    /// Number of failed cases.
    pub fn failed(&self) -> usize {
        self.count(|o| matches!(o, Outcome::Failed(_)))
    }

    /// Number of skipped cases: `pending` plus slow cases excluded from this run.
    pub fn skipped(&self) -> usize {
        self.count(|o| matches!(o, Outcome::Skipped | Outcome::SkippedSlow))
    }

    /// Number of active slow cases excluded from this run (subset of [`Report::skipped`]).
    pub fn skipped_slow(&self) -> usize {
        self.count(|o| matches!(o, Outcome::SkippedSlow))
    }

    /// True if at least one case was found and none failed.
    pub fn ok(&self) -> bool {
        !self.cases.is_empty() && self.failed() == 0
    }

    fn count(&self, f: impl Fn(&Outcome) -> bool) -> usize {
        self.cases.iter().filter(|c| f(&c.outcome)).count()
    }

    /// Human-readable report: one line per case, failure messages indented, summary at the end.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for c in &self.cases {
            let name = c.id.clone().unwrap_or_else(|| c.path.display().to_string());
            let tag = match c.outcome {
                Outcome::Passed => "PASS",
                Outcome::Failed(_) => "FAIL",
                Outcome::Skipped | Outcome::SkippedSlow => "SKIP",
            };
            let note = match c.outcome {
                Outcome::Skipped => " (pending)",
                Outcome::SkippedSlow => {
                    " (slow, skipped in debug builds; runs in release `jouleon check`)"
                }
                _ => "",
            };
            out.push_str(&format!("{tag}  {name}{note}\n"));
            if let Outcome::Failed(msgs) = &c.outcome {
                out.push_str(&format!("      {}\n", c.path.display()));
                for m in msgs {
                    out.push_str(&format!("      - {m}\n"));
                }
            }
        }
        if self.cases.is_empty() {
            out.push_str("no reference cases found\n");
        }
        let slow = match self.skipped_slow() {
            0 => String::new(),
            n => format!(", {n} of them slow"),
        };
        out.push_str(&format!(
            "\n{} passed, {} failed, {} skipped{slow} ({} cases)\n",
            self.passed(),
            self.failed(),
            self.skipped(),
            self.cases.len()
        ));
        out
    }

    /// Machine-readable report:
    /// `{ "ok", "passed", "failed", "skipped", "skipped_slow", "cases": [{ "id", "path", "status",
    /// "skip_reason", "slow", "failures" }] }` with `status` one of `"passed"`, `"failed"`,
    /// `"skipped"` and `skip_reason` `"pending"`, `"slow"` or `null`.
    pub fn to_json(&self) -> Value {
        let cases: Vec<Value> = self
            .cases
            .iter()
            .map(|c| {
                let (status, reason, failures) = match &c.outcome {
                    Outcome::Passed => ("passed", None, Vec::new()),
                    Outcome::Failed(m) => ("failed", None, m.clone()),
                    Outcome::Skipped => ("skipped", Some("pending"), Vec::new()),
                    Outcome::SkippedSlow => ("skipped", Some("slow"), Vec::new()),
                };
                json!({
                    "id": c.id,
                    "path": c.path.display().to_string(),
                    "status": status,
                    "skip_reason": reason,
                    "slow": c.slow,
                    "failures": failures,
                })
            })
            .collect();
        json!({
            "ok": self.ok(),
            "passed": self.passed(),
            "failed": self.failed(),
            "skipped": self.skipped(),
            "skipped_slow": self.skipped_slow(),
            "cases": cases,
        })
    }
}

/// Finds every `case.json` below `dir` (recursively), sorted by path.
///
/// Errors if `dir` or a subdirectory cannot be read.
pub fn collect_cases(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    collect_into(dir, &mut out)?;
    Ok(out)
}

fn collect_into(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    let mut entries = std::fs::read_dir(dir)?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_into(&path, out)?;
        } else if path.file_name().is_some_and(|n| n == "case.json") {
            out.push(path);
        }
    }
    Ok(())
}

/// Checks a parsed case: validates the format, and for `active` cases runs the tool through
/// [`crate::tools::call`] and compares every expected value.
///
/// An expected value passes if `|got − want| ≤ max(abs_tol, rel_tol·|want|)` (missing tolerances
/// count as 0). NaN never passes.
///
/// A case with `"expect_error": true` passes if and only if the tool returns an error (e.g.
/// thermal runaway: the tool must not return a number). Its `expected` list may be empty; any
/// entries there are format-checked but not compared, since an error has no result.
///
/// `"expect_warnings": ["fit range", …]` (strings) requires every listed substring to occur in
/// some entry of the result's `/warnings` (an array of strings); `[]` requires `/warnings` to
/// be absent or empty. Without the key the warnings are not checked
/// (`tests/reference/README.md`).
///
/// Runs the case even if it is slow ([`RunOptions::ALL`]); see [`check_case_with`].
pub fn check_case(case: &Value) -> Outcome {
    check_case_with(case, &RunOptions::ALL)
}

/// As [`check_case`], but an active case with `"slow": true` is format-checked only and reported
/// as [`Outcome::SkippedSlow`] when `opts.include_slow` is `false`.
pub fn check_case_with(case: &Value, opts: &RunOptions) -> Outcome {
    let mut fail = Vec::new();
    for key in ["id", "description", "source", "tool", "input", "expected"] {
        if case.get(key).is_none() {
            fail.push(format!("missing field `{key}`"));
        }
    }
    let status = case["status"].as_str().unwrap_or("active");
    if !matches!(status, "active" | "pending") {
        fail.push(format!("unknown status `{status}`"));
    }
    let Some(expected) = case["expected"].as_array() else {
        fail.push("`expected` must be an array".into());
        return Outcome::Failed(fail);
    };
    for e in expected {
        let has_tol = e.get("rel_tol").is_some() || e.get("abs_tol").is_some();
        if e["path"].as_str().is_none() || e["value"].as_f64().is_none() || !has_tol {
            fail.push(format!(
                "expected entry needs path, value and rel_tol or abs_tol: {e}"
            ));
        }
    }
    let expect_error = match case.get("expect_error") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(other) => {
            fail.push(format!("`expect_error` must be true or false, got {other}"));
            false
        }
    };
    let expect_warnings: Option<Vec<&str>> = match case.get("expect_warnings") {
        None => None,
        Some(Value::Array(a)) if a.iter().all(Value::is_string) => {
            Some(a.iter().filter_map(Value::as_str).collect())
        }
        Some(other) => {
            fail.push(format!(
                "`expect_warnings` must be an array of strings, got {other}"
            ));
            None
        }
    };
    let slow = match case.get("slow") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(other) => {
            fail.push(format!("`slow` must be true or false, got {other}"));
            false
        }
    };
    if !fail.is_empty() {
        return Outcome::Failed(fail);
    }
    if status == "pending" {
        return Outcome::Skipped;
    }
    if slow && !opts.include_slow {
        return Outcome::SkippedSlow;
    }

    let tool = case["tool"].as_str().unwrap_or_default();
    let result = match (crate::tools::call(tool, &case["input"]), expect_error) {
        (Ok(v), false) => v,
        (Err(msg), false) => {
            return Outcome::Failed(vec![format!("tool `{tool}` failed: {msg}")]);
        }
        // An unknown tool is a broken case, not the expected error.
        (Err(msg), true) if msg == format!("unknown tool: {tool}") => {
            return Outcome::Failed(vec![format!("expected an error, but {msg}")]);
        }
        (Err(_), true) => return Outcome::Passed,
        (Ok(v), true) => {
            return Outcome::Failed(vec![format!(
                "expected tool `{tool}` to return an error, got {v}"
            )]);
        }
    };
    if let Some(want) = &expect_warnings {
        let got: Vec<&str> = match result.get("warnings") {
            None => Vec::new(),
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).collect(),
            Some(other) => {
                fail.push(format!(
                    "/warnings must be an array of strings, got {other}"
                ));
                Vec::new()
            }
        };
        if want.is_empty() && !got.is_empty() {
            fail.push(format!("expected no warnings, got {got:?}"));
        }
        for w in want {
            if !got.iter().any(|g| g.contains(w)) {
                fail.push(format!("expected a warning containing {w:?}, got {got:?}"));
            }
        }
    }
    for e in expected {
        let (Some(pointer), Some(want)) = (e["path"].as_str(), e["value"].as_f64()) else {
            continue; // unreachable: checked above
        };
        let Some(got) = result.pointer(pointer).and_then(Value::as_f64) else {
            fail.push(format!("{pointer}: no number in result {result}"));
            continue;
        };
        let rel = e["rel_tol"].as_f64().unwrap_or(0.0);
        let abs = e["abs_tol"].as_f64().unwrap_or(0.0);
        let allowed = abs.max(rel * want.abs());
        if got.is_nan() || (got - want).abs() > allowed {
            fail.push(format!(
                "{pointer}: got {got}, expected {want} (|Δ| = {:.3e} > {allowed:.3e})",
                (got - want).abs()
            ));
        }
    }
    if fail.is_empty() {
        Outcome::Passed
    } else {
        Outcome::Failed(fail)
    }
}

/// Reads and checks one `case.json` file. Read and JSON errors become a failed outcome.
/// Runs the case even if it is slow ([`RunOptions::ALL`]); see [`check_case_file_with`].
pub fn check_case_file(path: &Path) -> CaseReport {
    check_case_file_with(path, &RunOptions::ALL)
}

/// As [`check_case_file`], with [`RunOptions`].
pub fn check_case_file_with(path: &Path, opts: &RunOptions) -> CaseReport {
    let parsed = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read file: {e}"))
        .and_then(|t| serde_json::from_str::<Value>(&t).map_err(|e| format!("invalid JSON: {e}")));
    match parsed {
        Ok(case) => CaseReport {
            path: path.to_path_buf(),
            id: case["id"].as_str().map(str::to_owned),
            slow: case["slow"].as_bool().unwrap_or(false),
            outcome: check_case_with(&case, opts),
        },
        Err(msg) => CaseReport {
            path: path.to_path_buf(),
            id: None,
            slow: false,
            outcome: Outcome::Failed(vec![msg]),
        },
    }
}

/// Collects and checks every case below `dir` with [`RunOptions::default`]: slow cases run in
/// release builds and are skipped (and counted) in debug builds unless [`SLOW_CASES_ENV`] says
/// otherwise. Errors only if the directory tree cannot be read.
pub fn run_dir(dir: &Path) -> std::io::Result<Report> {
    run_dir_with(dir, &RunOptions::default())
}

/// As [`run_dir`], with explicit [`RunOptions`].
pub fn run_dir_with(dir: &Path, opts: &RunOptions) -> std::io::Result<Report> {
    Ok(Report {
        cases: collect_cases(dir)?
            .iter()
            .map(|p| check_case_file_with(p, opts))
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Buck duty cycle D = V_out / V_in = 12 V / 48 V = 0.25 (closed form, ideal CCM buck).
    fn buck_case(expected_duty: f64, status: &str) -> Value {
        json!({
            "id": "test/buck-duty",
            "description": "duty cycle",
            "source": "closed form: D = V_out / V_in",
            "status": status,
            "tool": "buck_losses",
            "input": { "v_in": 48, "v_out": 12, "i_out": 20, "f_sw": 200e3,
                       "high_side": "example-si-100v", "low_side": "example-si-100v",
                       "r_th_case_ambient": 2.0 },
            "expected": [ { "path": "/duty", "value": expected_duty, "rel_tol": 1e-12 } ]
        })
    }

    #[test]
    fn passing_case() {
        assert_eq!(check_case(&buck_case(0.25, "active")), Outcome::Passed);
    }

    #[test]
    fn failing_case_reports_the_pointer() {
        let Outcome::Failed(msgs) = check_case(&buck_case(0.5, "active")) else {
            panic!("expected failure");
        };
        assert_eq!(msgs.len(), 1);
        assert!(
            msgs[0].starts_with("/duty: got 0.25, expected 0.5"),
            "{}",
            msgs[0]
        );
    }

    #[test]
    fn pending_case_is_skipped_even_with_unknown_tool() {
        let mut c = buck_case(0.25, "pending");
        c["tool"] = json!("not_implemented_yet");
        assert_eq!(check_case(&c), Outcome::Skipped);
    }

    #[test]
    fn pending_case_with_format_error_fails() {
        let mut c = buck_case(0.25, "pending");
        c["expected"] = json!([{ "path": "/duty", "value": 0.25 }]);
        assert!(matches!(check_case(&c), Outcome::Failed(_)));
    }

    #[test]
    fn unknown_status_and_missing_fields_fail() {
        let Outcome::Failed(msgs) = check_case(&json!({ "status": "maybe", "expected": [] }))
        else {
            panic!("expected failure");
        };
        assert!(msgs.iter().any(|m| m.contains("unknown status")));
        assert!(msgs.iter().any(|m| m.contains("missing field `tool`")));
    }

    #[test]
    fn tool_error_fails() {
        let mut c = buck_case(0.25, "active");
        c["input"] = json!({ "v_in": 48 });
        let Outcome::Failed(msgs) = check_case(&c) else {
            panic!("expected failure");
        };
        assert!(msgs[0].contains("tool `buck_losses` failed"));
    }

    #[test]
    fn abs_tol_is_used_for_zero_expected_value() {
        let mut c = buck_case(0.25, "active");
        c["expected"] =
            json!([{ "path": "/low_side/switching_w", "value": 0.0, "abs_tol": 1e-12 }]);
        assert_eq!(check_case(&c), Outcome::Passed);
    }

    /// Thermal runaway of the low side (topology/buck-runaway): loop gain
    /// R_th·P_c0·alpha = 1.1928 ≥ 1 (closed form in that case's README), so the tool must fail.
    #[test]
    fn expect_warnings_checks_substrings_and_emptiness() {
        // buck_losses warns beyond the CCM boundary (ΔI/2 = 25 A > I_out = 20 A).
        let mut c = buck_case(0.25, "active");
        c["input"]["i_ripple"] = json!(50);
        c["expect_warnings"] = json!(["CCM"]);
        assert_eq!(check_case(&c), Outcome::Passed);
        c["expect_warnings"] = json!(["fit range"]);
        assert!(matches!(check_case(&c), Outcome::Failed(_)));
        c["expect_warnings"] = json!([]);
        assert!(matches!(check_case(&c), Outcome::Failed(_)));
        let mut ok = buck_case(0.25, "active");
        // An explicit ripple: without l and i_ripple the tool warns that 0 A is assumed (#157).
        ok["input"]["i_ripple"] = json!(0);
        ok["expect_warnings"] = json!([]);
        assert_eq!(check_case(&ok), Outcome::Passed);
        ok["expect_warnings"] = json!("CCM");
        assert!(matches!(check_case(&ok), Outcome::Failed(_)));
    }

    fn runaway_case(status: &str) -> Value {
        let mut c = buck_case(0.25, status);
        c["expect_error"] = json!(true);
        c["expected"] = json!([]);
        c["input"] = json!({ "v_in": 48, "v_out": 12, "i_out": 40, "i_ripple": 0, "f_sw": 20e3,
                              "high_side": "example-si-100v", "low_side": "example-si-100v",
                              "t_ambient": 25, "r_th_case_ambient": 35.0 });
        c
    }

    #[test]
    fn expect_error_passes_iff_the_tool_fails() {
        assert_eq!(check_case(&runaway_case("active")), Outcome::Passed);
        // Same flag on a case whose tool succeeds: must fail and say so.
        let mut ok = buck_case(0.25, "active");
        ok["expect_error"] = json!(true);
        let Outcome::Failed(msgs) = check_case(&ok) else {
            panic!("expected failure");
        };
        assert!(msgs[0].contains("expected tool `buck_losses` to return an error"));
    }

    #[test]
    fn expect_error_does_not_accept_an_unknown_tool() {
        let mut c = runaway_case("active");
        c["tool"] = json!("no_such_tool");
        assert!(matches!(check_case(&c), Outcome::Failed(_)));
    }

    #[test]
    fn expect_error_must_be_a_bool_and_false_is_normal() {
        let mut c = runaway_case("active");
        c["expect_error"] = json!("yes");
        let Outcome::Failed(msgs) = check_case(&c) else {
            panic!("expected failure");
        };
        assert!(msgs[0].contains("`expect_error` must be true or false"));
        let mut normal = buck_case(0.25, "active");
        normal["expect_error"] = json!(false);
        assert_eq!(check_case(&normal), Outcome::Passed);
    }

    const SKIP_SLOW: RunOptions = RunOptions::SKIP_SLOW;

    #[test]
    fn slow_case_is_skipped_only_when_asked() {
        let mut c = buck_case(0.25, "active");
        c["slow"] = json!(true);
        assert_eq!(
            check_case(&c),
            Outcome::Passed,
            "a single case runs even if slow"
        );
        assert_eq!(check_case_with(&c, &RunOptions::ALL), Outcome::Passed);
        assert_eq!(check_case_with(&c, &SKIP_SLOW), Outcome::SkippedSlow);
        // A fast case runs either way; a pending slow case stays pending.
        c["slow"] = json!(false);
        assert_eq!(check_case_with(&c, &SKIP_SLOW), Outcome::Passed);
        let mut p = buck_case(0.25, "pending");
        p["slow"] = json!(true);
        assert_eq!(check_case_with(&p, &SKIP_SLOW), Outcome::Skipped);
    }

    #[test]
    fn skipped_slow_case_is_still_format_checked() {
        let mut c = buck_case(0.25, "active");
        c["slow"] = json!(true);
        c["expected"] = json!([{ "path": "/duty", "value": 0.25 }]);
        assert!(matches!(
            check_case_with(&c, &SKIP_SLOW),
            Outcome::Failed(_)
        ));
        let mut c = buck_case(0.25, "active");
        c["slow"] = json!("yes");
        let Outcome::Failed(msgs) = check_case_with(&c, &SKIP_SLOW) else {
            panic!("expected failure");
        };
        assert!(msgs[0].contains("`slow` must be true or false"));
    }

    #[test]
    fn report_counts_and_json() {
        let r = Report {
            cases: vec![
                CaseReport {
                    path: "a/case.json".into(),
                    id: Some("a".into()),
                    slow: false,
                    outcome: Outcome::Passed,
                },
                CaseReport {
                    path: "b/case.json".into(),
                    id: Some("b".into()),
                    slow: false,
                    outcome: Outcome::Skipped,
                },
                CaseReport {
                    path: "c/case.json".into(),
                    id: Some("c".into()),
                    slow: true,
                    outcome: Outcome::SkippedSlow,
                },
            ],
        };
        assert!(r.ok());
        let j = r.to_json();
        assert_eq!(j["passed"], 1);
        assert_eq!(j["skipped"], 2);
        assert_eq!(j["skipped_slow"], 1);
        assert_eq!(j["failed"], 0);
        assert_eq!(j["cases"][0]["skip_reason"], Value::Null);
        assert_eq!(j["cases"][1]["status"], "skipped");
        assert_eq!(j["cases"][1]["skip_reason"], "pending");
        assert_eq!(j["cases"][2]["skip_reason"], "slow");
        let text = r.to_text();
        assert!(text.contains("SKIP  b (pending)"));
        assert!(text.contains("SKIP  c (slow"));
        assert!(
            text.contains("2 skipped, 1 of them slow (3 cases)"),
            "{text}"
        );
        assert!(!Report::default().ok(), "an empty directory is not ok");
    }
}
