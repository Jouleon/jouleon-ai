//! Runs every reference case in `tests/reference/**/case.json` through `jouleon_ai::tools::call`,
//! the same path the AI assistant and the MCP server use.
//!
//! Format: docs/agents/verification/reference-cases.md. Cases with `"status": "pending"` describe a
//! tool that does not exist yet; they are parsed (format check) but not run. The checking logic
//! lives in `jouleon_ai::reference` and is shared with `jouleon check`.

use std::path::Path;

#[test]
fn reference_cases() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/reference");
    let report = jouleon_ai::reference::run_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()));
    assert!(!report.cases.is_empty(), "no reference cases found");
    assert!(
        report.failed() == 0,
        "reference case failures:\n{}",
        report.to_text()
    );
}
