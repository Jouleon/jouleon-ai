//! `workspace_changes_since_tag` (Git support G6, jouleon/jouleon#357) on a real workspace:
//! release v1.0.0, change f_sw and i_out, and the tool lists exactly those two changes with
//! units and the commit since the tag. Expected texts follow from the edit itself.
#![cfg(not(target_arch = "wasm32"))]

use jouleon_ai::tools;
use jouleon_vcs::{Signature, Workspace};
use serde_json::{json, Value};

const BUCK: &str = r#"{"format_version": 15, "name": "Buck", "units": "si",
 "parts": [{"id": "high_side", "library_id": "example-si-100v", "kind": "mosfet"},
           {"id": "low_side", "library_id": "example-si-100v", "kind": "mosfet"}],
 "thermal": {"type": "per_device", "t_ambient": 40.0,
             "devices": [{"part": "high_side", "r_case_ambient": 2.0}, {"part": "low_side", "r_case_ambient": 2.0}]},
 "study": {"type": "buck", "operating_point": {"v_in": 48.0, "v_out": 12.0, "i_out": 20.0, "i_ripple": 4.0, "f_sw": 200000.0},
           "high_side": "high_side", "low_side": "low_side"},
 "simulation": {"mode": "analytic"}}"#;

fn project(f_sw: f64, i_out: f64) -> String {
    let mut v: Value = serde_json::from_str(BUCK).unwrap();
    v["study"]["operating_point"]["f_sw"] = json!(f_sw);
    v["study"]["operating_point"]["i_out"] = json!(i_out);
    jouleon_io::ProjectDocument::from_json(&v.to_string())
        .unwrap()
        .to_json()
        .unwrap()
}

#[test]
fn lists_the_changed_values_and_commits_since_a_tag() {
    let dir = std::env::temp_dir().join(format!("jouleon-ai-ws-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let me = Signature {
        name: "Ada".into(),
        email: "ada@example.com".into(),
    };
    let w = Workspace::init(&dir, "Team", &me).unwrap();
    let file = dir.join("projects/buck.jouleon");
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, project(200e3, 20.0)).unwrap();
    w.commit_all("Add buck", &me).unwrap();
    w.create_tag("project/buck/v1.0.0", "First release", &me)
        .unwrap();
    std::fs::write(&file, project(250e3, 25.0)).unwrap();
    w.commit_all("Faster switching", &me).unwrap();

    let ws = dir.to_str().unwrap();
    let out = tools::call(
        "workspace_changes_since_tag",
        &json!({"workspace": ws, "tag": "project/buck/v1.0.0"}),
    )
    .unwrap();
    let files = out["files"].as_array().unwrap();
    assert_eq!(files.len(), 1, "{out}");
    assert_eq!(files[0]["path"], "projects/buck.jouleon");
    assert_eq!(files[0]["status"], "modified");
    let texts: Vec<&str> = files[0]["changes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["text"].as_str().unwrap())
        .collect();
    assert_eq!(texts.len(), 2, "{texts:?}");
    assert!(
        texts
            .iter()
            .any(|t| t.contains("f_sw") && t.contains("200 kHz") && t.contains("250 kHz")),
        "{texts:?}"
    );
    assert!(
        texts
            .iter()
            .any(|t| t.contains("i_out") && t.contains("20 A") && t.contains("25 A")),
        "{texts:?}"
    );
    let commits = out["commits"].as_array().unwrap();
    assert_eq!(commits.len(), 1, "{out}");
    assert_eq!(commits[0]["summary"], "Faster switching");

    // Uncommitted edits count too; a revision `to` limits the comparison to commits.
    std::fs::write(&file, project(300e3, 25.0)).unwrap();
    let now = tools::call(
        "workspace_changes_since_tag",
        &json!({"workspace": ws, "tag": "project/buck/v1.0.0"}),
    )
    .unwrap();
    assert!(now.to_string().contains("300 kHz"));
    let at_main = tools::call(
        "workspace_changes_since_tag",
        &json!({"workspace": ws, "tag": "project/buck/v1.0.0", "to": "main"}),
    )
    .unwrap();
    assert!(!at_main.to_string().contains("300 kHz"));

    // Unknown tags, missing arguments and folders without a workspace are tool errors.
    let err = tools::call(
        "workspace_changes_since_tag",
        &json!({"workspace": ws, "tag": "project/buck/v9.9.9"}),
    )
    .unwrap_err();
    assert!(err.contains("no tag"), "{err}");
    assert!(tools::call("workspace_changes_since_tag", &json!({"workspace": ws})).is_err());
    assert!(tools::call(
        "workspace_changes_since_tag",
        &json!({"workspace": std::env::temp_dir(), "tag": "x"})
    )
    .is_err());
    for path in [
        "//host/share/ws",
        r"\\host\share\ws",
        r"\/host/share/ws",
        r"/\host\share\ws",
    ] {
        let err = tools::call(
            "workspace_changes_since_tag",
            &json!({"workspace": path, "tag": "x"}),
        )
        .unwrap_err();
        assert!(err.contains("network path"), "{err}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
