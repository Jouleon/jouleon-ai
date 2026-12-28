//! `signal_analysis` through `tools::call` against closed forms (jouleon/jouleon#419, #420, #449).

use std::f64::consts::{PI, SQRT_2};

use jouleon_ai::tools::{self, ToolContext};
use serde_json::{json, Value};

/// Direct current of the rectifier in A.
const I_D: f64 = 10.0;

/// Bridge rectifier with a smooth direct current at 325 V, 50 Hz.
fn rectifier() -> Value {
    let spice = "rectifier\nV1 a 0 SIN(0 325 50)\nD1 a p DI\nD2 0 p DI\nD3 m a DI\nD4 m 0 DI\n\
                 I1 p m 10\n.model DI D(RON=1m)\n.end\n";
    tools::call("schematic_create", &json!({ "spice": spice })).unwrap()["schematic"].clone()
}

fn call(args: Value) -> Result<Value, String> {
    tools::call("signal_analysis", &args)
}

fn with(more: Value) -> Value {
    let mut a = json!({ "schematic": rectifier(), "t_stop": 0.06, "dt_max": 2e-5 });
    let (a_map, Value::Object(more)) = (a.as_object_mut().unwrap(), more) else {
        panic!("no object")
    };
    a_map.extend(more);
    a
}

fn near(got: &Value, want: f64, tolerance: f64) {
    let got = got.as_f64().unwrap_or_else(|| panic!("no number: {got}"));
    assert!((got / want - 1.0).abs() < tolerance, "{got} {want}");
}

/// The line current is a square wave of ±I_d (Mohan, Undeland, Robbins, *Power Electronics*, 3rd ed.,
/// section 5-3): I_h = 2·√2/π·I_d/h for odd h, cos φ_1 = 1, λ = 2·√2/π, P = 2/π·V̂·I_d.
#[test]
fn a_rectifier_at_the_mains() {
    let r = call(with(json!({
        "signals": ["-I(V1)", "V(p) - V(m)"],
        "phases": [{ "v": "V(a)", "i": "-I(V1)" }],
        "limit": "iec61000-3-2-class-a"
    })))
    .unwrap();
    near(&r["f_1"], 50.0, 1e-9);
    let current = &r["signals"][0]["spectrum"];
    assert_eq!(r["signals"][0]["unit"], "A");
    assert_eq!(current["periods"], 2);
    assert_eq!(current["harmonics"].as_array().unwrap().len(), 40);
    let fundamental = 2.0 * SQRT_2 / PI * I_D;
    near(&current["harmonics"][0], fundamental, 3e-3);
    near(&current["harmonics"][4], fundamental / 5.0, 5e-3);
    let sum: f64 = (3..=39).step_by(2).map(|n| 1.0 / (n * n) as f64).sum();
    near(&current["thd_f"], sum.sqrt(), 3e-3);
    // Rectified sine: mean 2/π·V̂.
    near(&r["signals"][1]["spectrum"]["mean"], 2.0 / PI * 325.0, 1e-2);

    let power = &r["phases"][0]["power"];
    near(&power["power_factor"], 2.0 * SQRT_2 / PI, 5e-3);
    near(&power["cos_phi_1"], 1.0, 3e-3);
    near(&r["total"]["p"], 2.0 / PI * 325.0 * I_D, 1e-2);
    // Order 3: 3.00 A against 2.30 A.
    let third = &r["phases"][0]["comparison"]["orders"][1];
    assert_eq!(third["order"], 3);
    assert_eq!(third["limit"], 2.30);
    near(&third["margin"], 2.30 - fundamental / 3.0, 2e-2);
    assert_eq!(r["limit"]["id"], "iec61000-3-2-class-a");
    assert!(r["limit"]["source"]["document"].is_string());
    let notes = r["notes"].to_string();
    assert!(notes.contains("not measured"), "{notes}");
    assert!(!notes.contains("negative"), "{notes}");
}

/// The current of the source itself has the other sign: the tool says so.
#[test]
fn a_current_in_the_other_direction_is_noted() {
    let r = call(with(
        json!({ "phases": [{ "v": "V(a)", "i": "I(V1)" }], "periods": 1 }),
    ))
    .unwrap();
    assert!(r["total"]["p"].as_f64().unwrap() < 0.0);
    assert!(r["notes"].to_string().contains("negative"));
    assert!(r["phases"][0].get("comparison").is_none());
}

/// The open project is used without `schematic`; a square wave of a half bridge needs f_1 or a range.
#[test]
fn the_open_project_of_a_converter() {
    let text = include_str!("shared/jouleon-io/data/v16_emc_half_bridge.jouleon");
    let project: Value = serde_json::from_str(text).unwrap();
    let ctx = ToolContext {
        project: Some(project),
        ..ToolContext::default()
    };
    let args = json!({ "signals": ["I(R1)"], "orders": 5 });
    let e = tools::call_with("signal_analysis", &args, &ctx).unwrap_err();
    assert!(e.contains("f_1"), "{e}");
    let args = json!({ "signals": ["I(R1)"], "orders": 5, "f_1": 1e5 });
    let r = tools::call_with("signal_analysis", &args, &ctx).unwrap();
    let harmonics = r["signals"][0]["spectrum"]["harmonics"].as_array().unwrap();
    assert_eq!(harmonics.len(), 5);
    assert!(harmonics[0].as_f64().unwrap() > harmonics[4].as_f64().unwrap());
}

#[test]
fn wrong_arguments_are_refused() {
    let e = |more: Value| call(with(more)).unwrap_err();
    assert!(e(json!({})).contains("signals or phases"));
    assert!(e(json!({ "signals": ["V(x)"] })).contains('x'));
    assert!(e(json!({ "signals": ["V(a)"], "limit": "iec61000-3-2-class-a" })).contains("phases"));
    let swapped = json!({ "phases": [{ "v": "I(V1)", "i": "V(a)" }] });
    assert!(e(swapped).contains("not in V"));
    let limit = json!({ "phases": [{ "v": "V(a)", "i": "-I(V1)" }], "limit": "x" });
    assert!(e(limit).contains("no built-in limit"));
    assert!(e(json!({ "signals": ["V(a)"], "orders": 0 })).contains("orders"));
    assert!(e(json!({ "signals": ["V(a)"], "f_1": 0 })).contains("f_1"));
    assert!(e(json!({ "signals": ["V(a)"], "typo": 1 })).contains("typo"));
    let missing = call(json!({ "schematic": rectifier(), "signals": ["V(a)"] })).unwrap_err();
    assert!(missing.contains("t_stop"));
}
