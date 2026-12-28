//! Project-level tools (task P3-AI-07): `get_component`, `validate_project` and
//! `evaluate_project` through `tools::call`.
//!
//! The tools only map data, so the expected values are the direct library / `jouleon_io` calls
//! (pass-through check, as for every tool). The physics of `jouleon_io::evaluate` itself is
//! verified against the reference cases in `crates/jouleon-io/tests/v3.rs`. The project
//! fixtures are the stored `jouleon-io` test files (buck, half bridge, B6, and v1 / v2 files
//! that are migrated on read).

use jouleon_ai::tools;
use jouleon_io::{evaluate, Project};
use serde_json::{json, Value};

const V1_BUCK: &str = include_str!("shared/jouleon-io/data/v1_buck.jouleon");
const V2_BUCK_SHARED: &str = include_str!("shared/jouleon-io/data/v2_buck_shared_heatsink.jouleon");
const V3_BUCK: &str = include_str!("shared/jouleon-io/data/v3_buck.jouleon");
const V3_HALF_BRIDGE: &str = include_str!("shared/jouleon-io/data/v3_half_bridge.jouleon");
const V3_B6: &str = include_str!("shared/jouleon-io/data/v3_b6_shared_heatsink.jouleon");

const FIXTURES: [(&str, &str); 5] = [
    ("v1_buck", V1_BUCK),
    ("v2_buck_shared_heatsink", V2_BUCK_SHARED),
    ("v3_buck", V3_BUCK),
    ("v3_half_bridge", V3_HALF_BRIDGE),
    ("v3_b6_shared_heatsink", V3_B6),
];

fn project_json(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

/// The tool result must equal the direct `jouleon_io::evaluate` result field by field
/// (bit-identical: the tool only renames keys).
fn assert_same_as_direct(name: &str, text: &str, out: &Value) {
    let direct = evaluate(&Project::from_json(text).unwrap()).unwrap();
    let devices = out["devices"].as_array().unwrap();
    assert_eq!(devices.len(), direct.devices.len(), "{name}");
    for (got, want) in devices.iter().zip(&direct.devices) {
        assert_eq!(got["part"], want.part.as_str(), "{name}");
        assert_eq!(
            got["conduction_w"].as_f64(),
            Some(want.conduction),
            "{name}"
        );
        assert_eq!(got["switching_w"].as_f64(), Some(want.switching), "{name}");
        assert_eq!(
            got["reverse_recovery_w"].as_f64(),
            Some(want.reverse_recovery),
            "{name}"
        );
        assert_eq!(got["t_j_c"].as_f64(), Some(want.t_j), "{name}");
    }
    assert_eq!(
        out["total_loss_w"].as_f64(),
        Some(direct.total_loss),
        "{name}"
    );
    assert_eq!(out["efficiency"].as_f64(), direct.efficiency, "{name}");
    assert_eq!(out["t_sink_c"].as_f64(), direct.t_sink, "{name}");
    assert_eq!(out["efficiency"].is_null(), direct.efficiency.is_none());
    assert_eq!(out["t_sink_c"].is_null(), direct.t_sink.is_none());
}

#[test]
fn evaluate_project_fixtures_match_direct_evaluate() {
    for (name, text) in FIXTURES {
        let out = tools::call(
            "evaluate_project",
            &json!({ "project": project_json(text) }),
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_same_as_direct(name, text, &out);
    }
}

#[test]
fn evaluate_project_covers_buck_half_bridge_and_b6() {
    let n = |text: &str| {
        tools::call(
            "evaluate_project",
            &json!({ "project": project_json(text) }),
        )
        .unwrap()["devices"]
            .as_array()
            .unwrap()
            .len()
    };
    assert_eq!(n(V3_BUCK), 2);
    assert_eq!(n(V3_HALF_BRIDGE), 2);
    assert_eq!(n(V3_B6), 12);
    // Per-device thermal: no sink temperature; shared heat sink: a sink temperature.
    let b6 = tools::call(
        "evaluate_project",
        &json!({ "project": project_json(V3_B6) }),
    )
    .unwrap();
    assert!(b6["t_sink_c"].is_number());
    let buck = tools::call(
        "evaluate_project",
        &json!({ "project": project_json(V3_BUCK) }),
    )
    .unwrap();
    assert!(buck["t_sink_c"].is_null());
}

/// The output capacitor of a buck with an ESR: ΔI/√12 by hand, the loss in the total.
#[test]
fn evaluate_project_returns_the_output_capacitor() {
    let text = include_str!("shared/jouleon-io/data/v5_buck_inductor_heatsink.jouleon");
    let mut project = project_json(text);
    let plain = tools::call("evaluate_project", &json!({ "project": project })).unwrap();
    assert_eq!(plain["capacitor"]["p_esr_w"], json!(0.0));
    project["format_version"] = json!(15);
    project["simulation"] = json!({ "mode": "analytic", "esr": 0.01, "c_out": 1e-4 });
    let out = tools::call("evaluate_project", &json!({ "project": project })).unwrap();
    let ripple = project["study"]["operating_point"]["i_ripple"]
        .as_f64()
        .unwrap();
    let (c, i_rms) = (&out["capacitor"], ripple / 12f64.sqrt());
    assert!((c["i_rms_a"].as_f64().unwrap() / i_rms - 1.0).abs() < 1e-12);
    assert!((c["p_esr_w"].as_f64().unwrap() / (0.01 * i_rms * i_rms) - 1.0).abs() < 1e-12);
    assert!(c["v_ripple_v"].as_f64().unwrap() > 0.0);
    let more = out["total_loss_w"].as_f64().unwrap() - plain["total_loss_w"].as_f64().unwrap();
    assert!((more - 0.01 * i_rms * i_rms).abs() < 1e-9);
}

/// The inductor block of a version-5 buck is the `ProjectResult::inductor` of
/// `jouleon_io::evaluate` key by key; projects without an inductor give `null`.
#[test]
fn evaluate_project_passes_the_inductor_result_through() {
    for text in [
        include_str!("shared/jouleon-io/data/v5_buck_inductor_heatsink.jouleon"),
        include_str!("shared/jouleon-io/data/v5_buck_inductor_table.jouleon"),
    ] {
        let out = tools::call(
            "evaluate_project",
            &json!({ "project": project_json(text) }),
        )
        .unwrap();
        let want = evaluate(&Project::from_json(text).unwrap())
            .unwrap()
            .inductor
            .unwrap();
        let l = &out["inductor"];
        assert_eq!(l["p_core_w"].as_f64(), Some(want.p_core));
        assert_eq!(l["p_winding_w"].as_f64(), Some(want.p_winding));
        assert_eq!(
            l["p_winding_extrapolated_w"].as_f64(),
            Some(want.p_winding_extrapolated)
        );
        assert_eq!(
            l["winding_extrapolated"].as_bool(),
            Some(want.winding_extrapolated)
        );
        assert_eq!(l["t_winding_c"].as_f64(), Some(want.t_winding));
        assert_eq!(l["t_ref_c"].as_f64(), Some(want.t_ref));
        assert_eq!(l["iterations"].as_u64(), Some(want.iterations as u64));
    }
    let buck = tools::call(
        "evaluate_project",
        &json!({ "project": project_json(V3_BUCK) }),
    )
    .unwrap();
    assert!(buck["inductor"].is_null());
}

#[test]
fn validate_project_accepts_fixtures() {
    for (name, text) in FIXTURES {
        let out = tools::call(
            "validate_project",
            &json!({ "project": project_json(text) }),
        )
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let direct = Project::from_json(text).unwrap();
        assert_eq!(
            out,
            json!({
                "ok": true,
                "format_version": jouleon_io::FORMAT_VERSION,
                "name": direct.name,
                "mode": "analytic",
            }),
            "{name}"
        );
    }
}

/// Invalid projects give the `jouleon_io` error message unchanged.
#[test]
fn invalid_projects_give_the_io_error() {
    let mut dangling = project_json(V3_BUCK);
    dangling["study"]["high_side"] = json!("nowhere");
    let mut no_version = project_json(V3_BUCK);
    no_version.as_object_mut().unwrap().remove("format_version");
    let mut future = project_json(V3_BUCK);
    future["format_version"] = json!(99);
    let mut bad_type = project_json(V3_BUCK);
    bad_type["study"]["operating_point"]["v_in"] = json!("48 V");

    for (case, project) in [
        ("dangling", dangling),
        ("no_version", no_version),
        ("future", future),
        ("bad_type", bad_type),
    ] {
        let want = Project::from_json(&project.to_string())
            .unwrap_err()
            .to_string();
        for tool in ["validate_project", "evaluate_project"] {
            let got = tools::call(tool, &json!({ "project": project.clone() })).unwrap_err();
            assert_eq!(got, want, "{tool} {case}");
        }
    }
}

/// A project that passes the structural checks but cannot be evaluated (unknown library id):
/// `validate_project` accepts it, `evaluate_project` returns the `evaluate` error.
#[test]
fn evaluate_project_passes_evaluate_errors_through() {
    let mut p = project_json(V3_BUCK);
    p["parts"][0]["library_id"] = json!("example-does-not-exist");
    assert!(tools::call("validate_project", &json!({ "project": p.clone() })).is_ok());
    let want = evaluate(&Project::from_json(&p.to_string()).unwrap())
        .unwrap_err()
        .to_string();
    let got = tools::call("evaluate_project", &json!({ "project": p })).unwrap_err();
    assert_eq!(got, want);
    assert!(got.contains("example-does-not-exist"), "{got}");
}

#[test]
fn project_argument_must_be_an_object() {
    for tool in ["validate_project", "evaluate_project"] {
        assert_eq!(
            tools::call(tool, &json!({})).unwrap_err(),
            "missing object: project"
        );
        for bad in [json!(V3_BUCK), json!(3), json!([1, 2])] {
            let e = tools::call(tool, &json!({ "project": bad })).unwrap_err();
            assert!(e.contains("project must be an object"), "{tool}: {e}");
        }
    }
}

#[test]
fn get_component_returns_the_library_records_unchanged() {
    for s in jouleon_library::builtin() {
        let out = tools::call("get_component", &json!({ "id": s.id })).unwrap();
        assert_eq!(out["kind"], "mosfet");
        assert_eq!(out["component"], serde_json::to_value(&s).unwrap());
    }
    for r in jouleon_library::builtin_igbts() {
        let out = tools::call("get_component", &json!({ "id": r.id })).unwrap();
        assert_eq!(out["kind"], "igbt");
        assert_eq!(out["component"], serde_json::to_value(&r).unwrap());
    }
}

#[test]
fn get_component_units_cover_every_numeric_key() {
    fn numeric_keys(v: &Value, out: &mut Vec<String>) {
        match v {
            Value::Object(m) => m.iter().for_each(|(k, x)| {
                if x.is_number() || x.as_array().is_some_and(|a| a.iter().any(Value::is_number)) {
                    out.push(k.clone());
                } else {
                    numeric_keys(x, out);
                }
            }),
            Value::Array(a) => a.iter().for_each(|x| numeric_keys(x, out)),
            _ => {}
        }
    }
    let ids: Vec<String> = jouleon_library::builtin()
        .into_iter()
        .map(|s| s.id)
        .chain(jouleon_library::builtin_igbts().into_iter().map(|r| r.id))
        .collect();
    for id in ids {
        let out = tools::call("get_component", &json!({ "id": id })).unwrap();
        let mut keys = Vec::new();
        numeric_keys(&out["component"], &mut keys);
        assert!(!keys.is_empty());
        for k in keys {
            assert!(out["units"][&k].is_string(), "{id}: no unit for {k}");
        }
    }
    // Spot checks against the field doc comments of jouleon-core / jouleon-library.
    let mosfet = tools::call("get_component", &json!({ "id": "example-si-100v" })).unwrap();
    assert_eq!(mosfet["units"]["r_ds_on_25"], "Ω");
    assert_eq!(mosfet["units"]["r_ds_on_tc"], "1/K");
    assert_eq!(mosfet["units"]["r"], "K/W");
    assert_eq!(mosfet["units"]["tau"], "s");
    assert_eq!(mosfet["component"]["source"]["kind"], "example");
}

#[test]
fn get_component_invalid_input() {
    assert_eq!(
        tools::call("get_component", &json!({})).unwrap_err(),
        "missing string: id"
    );
    assert_eq!(
        tools::call("get_component", &json!({ "id": 7 })).unwrap_err(),
        "id must be a string, got 7"
    );
    assert_eq!(
        tools::call("get_component", &json!({ "id": "example-nope" })).unwrap_err(),
        "unknown component: example-nope"
    );
}

// ---------------------------------------------------------------------------------------------
// Format 7: embedded components and the open project as context (V1-AI-01)
// ---------------------------------------------------------------------------------------------

const V7_USER_COMPONENT: &str = include_str!("shared/examples/projects/user-component.jouleon");

/// A format-7 project whose high side is an embedded component evaluates as
/// `jouleon_io::evaluate_document` does, with the project passed or taken from the context.
#[test]
fn evaluate_project_uses_embedded_components() {
    let doc = jouleon_io::ProjectDocument::from_json(V7_USER_COMPONENT).unwrap();
    assert!(!doc.components.is_empty());
    let direct = jouleon_io::evaluate_document(&doc).unwrap();
    let project = project_json(V7_USER_COMPONENT);
    let passed = tools::call("evaluate_project", &json!({ "project": project.clone() })).unwrap();
    assert_eq!(passed["total_loss_w"], json!(direct.total_loss));
    for (d, out) in direct
        .devices
        .iter()
        .zip(passed["devices"].as_array().unwrap())
    {
        assert_eq!(out["part"], json!(d.part));
        assert_eq!(out["conduction_w"], json!(d.conduction));
        assert_eq!(out["t_j_c"], json!(d.t_j));
    }

    let ctx = tools::ToolContext::with_project(project).unwrap();
    let from_ctx = tools::call_with("evaluate_project", &json!({}), &ctx).unwrap();
    assert_eq!(from_ctx, passed);
    let v = tools::call_with("validate_project", &json!({}), &ctx).unwrap();
    assert_eq!(v["format_version"], json!(jouleon_io::FORMAT_VERSION));

    // The embedded record is listed and fetched like a library part, marked as the project's.
    let id = doc.components.parts[0].id.clone();
    let list = tools::call_with("list_components", &json!({}), &ctx).unwrap();
    let entry = list
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["id"] == json!(id))
        .unwrap();
    assert_eq!(entry["origin"], "project");
    let got = tools::call_with("get_component", &json!({ "id": id }), &ctx).unwrap();
    assert_eq!(got["origin"], "project");
    assert_eq!(
        got["component"],
        serde_json::to_value(&doc.components.parts[0]).unwrap()
    );
}
