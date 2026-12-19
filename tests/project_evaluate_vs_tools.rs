//! `evaluate` of the format-3 projects cross-checked against the `jouleon-ai` tools and the
//! expected values of the verified reference cases in `tests/reference/topology/**`
//! (independent closed-form values, not produced by this code).
//!
//! Moved from `crates/jouleon-io/tests/v3.rs` (multi-repo split, #319): jouleon-ai depends on
//! jouleon-io, so the cross-check of both lives here. The projects are the stored v3 files of
//! jouleon-io, which open as the hand-written projects of `jouleon-io/tests/common` (checked
//! there in `stored_v3_files_open_and_write_back_identically`).

use jouleon_io::{evaluate, Project, ProjectResult, Study};
use serde_json::{json, Value};

const CASE_BUCK: &str = include_str!("shared/reference/topology/buck-48v-12v-20a-si/case.json");
const CASE_HALF_BRIDGE: &str =
    include_str!("shared/reference/topology/half-bridge-dcdc-d05/case.json");
const CASE_B6: &str = include_str!("shared/reference/topology/b6-shared-heatsink/case.json");

fn buck() -> Project {
    Project::from_json(include_str!("shared/jouleon-io/data/v3_buck.jouleon")).unwrap()
}

fn half_bridge() -> Project {
    Project::from_json(include_str!(
        "shared/jouleon-io/data/v3_half_bridge.jouleon"
    ))
    .unwrap()
}

fn b6() -> Project {
    Project::from_json(include_str!(
        "shared/jouleon-io/data/v3_b6_shared_heatsink.jouleon"
    ))
    .unwrap()
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs().max(1e-300)
}

fn case(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

/// Checks `actual` against every expected entry of a reference case, with the case's own
/// tolerances (independent check of `evaluate`).
fn check_case_expected(case: &Value, actual: &Value) {
    for e in case["expected"].as_array().unwrap() {
        let path = e["path"].as_str().unwrap();
        let (want, got) = (e["value"].as_f64().unwrap(), actual.pointer(path));
        let got = got
            .and_then(Value::as_f64)
            .unwrap_or_else(|| panic!("{path}"));
        let ok = match (e.get("rel_tol"), e.get("abs_tol")) {
            (Some(r), _) => close(got, want, r.as_f64().unwrap()),
            (None, Some(a)) => (got - want).abs() <= a.as_f64().unwrap(),
            _ => panic!("{path}: no tolerance"),
        };
        assert!(ok, "{}: {path} = {got}, expected {want}", case["id"]);
    }
}

/// Every number of `a` equals the one of `b` at the same path to 1e-12 relative.
fn assert_close_1e12(a: &Value, b: &Value, path: &str) {
    let (x, y) = (a.pointer(path).unwrap(), b.pointer(path).unwrap());
    let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
    assert!(
        x == y || close(x, y, 1e-12),
        "{path}: evaluate {x} vs tool {y}"
    );
}

/// Efficiency by hand from the signed port power `p_out` in W and the independent total loss
/// `p_loss` in W of a reference case: P_in = P_delivered + P_loss, η = P_delivered / P_in
/// (forward p_out/(p_out + p_loss), reverse (|p_out| − p_loss)/|p_out|).
fn eta_by_hand(p_out: f64, p_loss: f64) -> f64 {
    if p_out >= 0.0 {
        p_out / (p_out + p_loss)
    } else {
        (-p_out - p_loss) / -p_out
    }
}

/// The reference case's `/total_w` expected value in W.
fn case_total(c: &Value) -> f64 {
    c["expected"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["path"] == "/total_w")
        .unwrap()["value"]
        .as_f64()
        .unwrap()
}

/// The `evaluate` result in the shape of the two-switch tool outputs.
fn two_switch_view(r: &ProjectResult) -> Value {
    let side = |k: usize| {
        let d = &r.devices[k];
        assert_eq!(d.reverse_recovery, 0.0);
        json!({ "conduction_w": d.conduction, "switching_w": d.switching, "t_j_c": d.t_j })
    };
    assert_eq!(r.devices.len(), 2);
    assert_eq!(r.t_sink, None);
    json!({ "high_side": side(0), "low_side": side(1), "total_w": r.total_loss })
}

fn check_two_switch(project: Project, case_text: &str, tool: &str) {
    let c = case(case_text);
    assert_eq!(c["tool"], tool);
    let r = evaluate(&project).unwrap();
    assert_eq!(r.devices[0].part, "high_side");
    assert_eq!(r.devices[1].part, "low_side");
    let got = two_switch_view(&r);
    // η from the case's own inputs and total (P_out = V_out · I, I = i_out or the signed
    // i_l_avg); rel 1e-6 is the tolerance of the case's total_w.
    let i = &c["input"];
    let current = i.get("i_out").or_else(|| i.get("i_l_avg")).unwrap();
    let p_out = i["v_out"].as_f64().unwrap() * current.as_f64().unwrap();
    assert!(close(
        r.efficiency.unwrap(),
        eta_by_hand(p_out, case_total(&c)),
        1e-6
    ));
    let tool_out = jouleon_ai::tools::call(tool, &c["input"]).unwrap();
    for path in [
        "/high_side/conduction_w",
        "/high_side/switching_w",
        "/high_side/t_j_c",
        "/low_side/conduction_w",
        "/low_side/switching_w",
        "/low_side/t_j_c",
        "/total_w",
    ] {
        assert_close_1e12(&got, &tool_out, path);
    }
    // Independent values of the reference case (only the paths `evaluate` reports).
    let mut c2 = c.clone();
    c2["expected"]
        .as_array_mut()
        .unwrap()
        .retain(|e| got.pointer(e["path"].as_str().unwrap()).is_some());
    assert!(c2["expected"].as_array().unwrap().len() >= 6);
    check_case_expected(&c2, &got);
}

#[test]
fn buck_project_matches_tool_and_reference_case() {
    // The project uses the case's inputs.
    let c = case(CASE_BUCK);
    let Study::Buck {
        operating_point: op,
        ..
    } = &buck().study
    else {
        unreachable!()
    };
    let i = &c["input"];
    assert_eq!(
        (op.v_in, op.v_out, op.i_out, op.i_ripple, op.f_sw),
        (
            i["v_in"].as_f64().unwrap(),
            i["v_out"].as_f64().unwrap(),
            i["i_out"].as_f64().unwrap(),
            i["i_ripple"].as_f64(),
            i["f_sw"].as_f64().unwrap()
        )
    );
    check_two_switch(buck(), CASE_BUCK, "buck_losses");
}

#[test]
fn half_bridge_project_matches_tool_and_reference_case() {
    let c = case(CASE_HALF_BRIDGE);
    let Study::HalfBridge {
        operating_point: op,
        ..
    } = &half_bridge().study
    else {
        unreachable!()
    };
    let i = &c["input"];
    assert_eq!(
        (op.v_dc, op.v_out, op.i_l_avg, op.i_ripple, op.f_sw),
        (
            i["v_dc"].as_f64().unwrap(),
            i["v_out"].as_f64().unwrap(),
            i["i_l_avg"].as_f64().unwrap(),
            i["i_ripple"].as_f64().unwrap(),
            i["f_sw"].as_f64().unwrap()
        )
    );
    check_two_switch(half_bridge(), CASE_HALF_BRIDGE, "half_bridge_losses");
}

#[test]
fn b6_project_matches_tool_and_reference_case() {
    let c = case(CASE_B6);
    assert_eq!(c["tool"], "b6_thermal");
    let r = evaluate(&b6()).unwrap();
    assert_eq!(r.devices.len(), 12);
    // P_out = 3/2 · (m·V_dc/2) · Î · cos φ from the case inputs (600 V, 0.9, 100 A, 0.85:
    // 34 425 W), η against the case's independent total loss.
    let i = &c["input"];
    let f = |k: &str| i[k].as_f64().unwrap();
    let p_out = 1.5 * (f("m") * f("v_dc") / 2.0) * f("i_peak") * f("cos_phi");
    assert!(close(p_out, 34425.0, 1e-12));
    assert!(close(
        r.efficiency.unwrap(),
        eta_by_hand(p_out, case_total(&c)),
        1e-9
    ));
    // Same view as the tool output: IGBTs `switching_w` and `reverse_recovery_w` = 0; diodes
    // `reverse_recovery_w`, repeated as the deprecated alias `switching_w` (P4-AI-01).
    let devices: Vec<Value> = r
        .devices
        .iter()
        .enumerate()
        .map(|(k, d)| {
            if k < 6 {
                assert_eq!(d.reverse_recovery, 0.0);
            } else {
                assert_eq!(d.switching, 0.0);
            }
            json!({
                "conduction_w": d.conduction,
                "switching_w": d.switching + d.reverse_recovery,
                "reverse_recovery_w": d.reverse_recovery,
                "t_j_c": d.t_j,
            })
        })
        .collect();
    let max = |s: &[jouleon_io::DeviceResult]| s.iter().map(|d| d.t_j).fold(f64::MIN, f64::max);
    let got = json!({
        "devices": devices,
        "total_w": r.total_loss,
        "t_sink_c": r.t_sink.unwrap(),
        "t_j_max_igbt_c": max(&r.devices[..6]),
        "t_j_max_diode_c": max(&r.devices[6..]),
    });

    // The tool with the same library part (instead of the case's inline copy of its values).
    let mut args = c["input"].clone();
    args.as_object_mut().unwrap().remove("device");
    args["device_id"] = "example-igbt-1200v".into();
    let tool_out = jouleon_ai::tools::call("b6_thermal", &args).unwrap();
    let mut paths = vec![
        "/total_w".to_string(),
        "/t_sink_c".into(),
        "/t_j_max_igbt_c".into(),
        "/t_j_max_diode_c".into(),
    ];
    for k in 0..12 {
        for f in ["conduction_w", "switching_w", "reverse_recovery_w", "t_j_c"] {
            paths.push(format!("/devices/{k}/{f}"));
        }
    }
    for p in &paths {
        assert_close_1e12(&got, &tool_out, p);
    }
    // Independent closed-form values (t_case is not part of `ProjectResult`).
    let mut c2 = c.clone();
    c2["expected"]
        .as_array_mut()
        .unwrap()
        .retain(|e| !e["path"].as_str().unwrap().ends_with("t_case_c"));
    assert!(c2["expected"].as_array().unwrap().len() >= 10);
    check_case_expected(&c2, &got);
}
