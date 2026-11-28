//! Runs every reference case in `tests/reference/**/case.json` through `jouleon_ai::tools::call`,
//! the same path the AI assistant and the MCP server use.
//!
//! Format: docs/agents/verification/reference-cases.md. Cases with `"status": "pending"` describe a
//! tool that does not exist yet; they are parsed (format check) but not run. The checking logic
//! lives in `jouleon_ai::reference` and is shared with `jouleon check`.
//!
//! Slow cases (`"slow": true`) run once per CI run, in the release-mode
//! `jouleon check tests/reference` (CI and `scripts/check.sh`). In a debug build `reference_cases`
//! format-checks them and reports them as skipped (`JOULEON_SLOW_CASES=1` runs them);
//! `reference_cases_with_slow` always runs them
//! (`cargo test -p jouleon-ai --test reference_cases -- --ignored`).

use std::path::{Path, PathBuf};

use jouleon_ai::reference::{run_dir_with, RunOptions};

fn reference_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/reference")
}

fn run(opts: &RunOptions) {
    let dir = reference_dir();
    let report =
        run_dir_with(&dir, opts).unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()));
    assert!(!report.cases.is_empty(), "no reference cases found");
    // Shown with `--nocapture` and on failure: every skipped case and the slow count.
    eprint!("{}", report.to_text());
    assert!(
        report.failed() == 0,
        "reference case failures:\n{}",
        report.to_text()
    );
}

/// Every active case; slow ones only in release builds or with `JOULEON_SLOW_CASES=1`.
#[test]
fn reference_cases() {
    run(&RunOptions::default());
}

/// Every active case, slow ones included, also in a debug build.
#[test]
#[ignore = "P0-INT-03: slow reference cases run in release via `jouleon check tests/reference` (CI, scripts/check.sh)"]
fn reference_cases_with_slow() {
    run(&RunOptions::ALL);
}
