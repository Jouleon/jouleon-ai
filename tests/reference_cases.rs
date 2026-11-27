//! Runs every reference case in `tests/reference/**/case.json` through `jouleon_ai::tools::call`,
//! the same path the AI assistant and the MCP server use.
//!
//! Format: docs/agents/verification/reference-cases.md. Cases with `"status": "pending"` describe a
//! tool that does not exist yet; they are parsed (format check) but not run.

use std::path::{Path, PathBuf};

use serde_json::Value;

fn reference_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/reference")
}

fn collect_cases(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_cases(&path, out);
        } else if path.file_name().is_some_and(|n| n == "case.json") {
            out.push(path);
        }
    }
}

/// Checks one case. Returns a list of failure messages (empty = pass).
fn check_case(path: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(path).unwrap();
    let case: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => return vec![format!("invalid JSON: {e}")],
    };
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
        return fail;
    };
    for e in expected {
        let has_tol = e.get("rel_tol").is_some() || e.get("abs_tol").is_some();
        if e["path"].as_str().is_none() || e["value"].as_f64().is_none() || !has_tol {
            fail.push(format!(
                "expected entry needs path, value and rel_tol or abs_tol: {e}"
            ));
        }
    }
    if !fail.is_empty() || status == "pending" {
        return fail;
    }

    let tool = case["tool"].as_str().unwrap_or_default();
    let result = match jouleon_ai::tools::call(tool, &case["input"]) {
        Ok(v) => v,
        Err(msg) => return vec![format!("tool `{tool}` failed: {msg}")],
    };
    for e in expected {
        let pointer = e["path"].as_str().unwrap();
        let want = e["value"].as_f64().unwrap();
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
    fail
}

#[test]
fn reference_cases() {
    let mut cases = Vec::new();
    collect_cases(&reference_dir(), &mut cases);
    assert!(!cases.is_empty(), "no reference cases found");

    let mut report = String::new();
    for path in &cases {
        let failures = check_case(path);
        if !failures.is_empty() {
            report.push_str(&format!(
                "\n{}:\n  {}",
                path.display(),
                failures.join("\n  ")
            ));
        }
    }
    assert!(report.is_empty(), "reference case failures:{report}");
}
