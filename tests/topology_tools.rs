//! V23-AI-01: the v2.3.0 topology tools through `tools::call`: schema contract, mode-3 templates
//! against closed forms (independent of the code under test), error paths. Mode-1 numbers are
//! covered by the reference cases in `tests/reference/topology/`.

use jouleon_ai::tools::{call, specs};
use serde_json::{json, Value};

const NEW_TOOLS: [&str; 5] = [
    "boost_losses",
    "dab_losses",
    "full_bridge_losses",
    "flyback_losses",
    "push_pull_losses",
];

fn fet(r: f64) -> Value {
    json!({ "r_ds_on_25": r, "e_on_ref": 1e-5, "e_off_ref": 5e-6, "i_ref": 20.0, "v_ref": 400.0 })
}

#[test]
fn new_tools_are_listed_once_with_units_and_object_schemas() {
    let all = specs();
    for name in NEW_TOOLS {
        let n = all.iter().filter(|s| s.name == name).count();
        assert_eq!(n, 1, "{name}");
        let s = all.iter().find(|s| s.name == name).unwrap();
        assert_eq!(s.input_schema["type"], "object");
        assert!(s.description.contains("Units"), "{name}");
        assert!(s.input_schema["required"].as_array().unwrap().len() >= 5);
        for (k, p) in s.input_schema["properties"].as_object().unwrap() {
            assert!(
                p.get("description").is_some(),
                "{name}.{k} has no description"
            );
        }
    }
    let p = all
        .iter()
        .find(|s| s.name == "periodic_steady_state")
        .unwrap();
    let e = p.input_schema["properties"]["template"]["enum"]
        .as_array()
        .unwrap();
    for t in ["boost", "dab", "full_bridge", "flyback", "push_pull"] {
        assert!(e.contains(&json!(t)), "{t}");
    }
}

#[test]
fn missing_and_bad_arguments_are_tool_errors() {
    for name in NEW_TOOLS {
        assert!(call(name, &json!({})).is_err(), "{name}");
    }
    let bad = json!({ "v_in": 48.0, "v_out": 12.0, "i_out": 5.0, "i_ripple": 1.0, "f_sw": 1e5,
                      "high_side_device": fet(0.01), "low_side_device": fet(0.01) });
    // boost needs v_out > v_in: the core's message passes through.
    assert!(call("boost_losses", &bad).unwrap_err().contains("v_out"));
}

/// Mode 3 of the DAB against P = n·V1·V2·φ(π − φ)/(2π²·f·L) (Kheraluwala et al. 1992).
#[test]
fn dab_template_power_matches_the_closed_form() {
    let phi = std::f64::consts::FRAC_PI_6;
    let (n, v1, v2, f, l) = (2.0, 800.0, 400.0, 1e5, 6e-5);
    let p = n * v1 * v2 * phi * (std::f64::consts::PI - phi)
        / (2.0 * std::f64::consts::PI.powi(2) * f * l);
    let r = call(
        "periodic_steady_state",
        &json!({ "template": "dab", "v_in": v1, "v_out": v2, "n": n, "l_s": l, "phase_shift": phi,
                 "f_sw": f, "primary_device": fet(1e-6), "secondary_device": fet(1e-6),
                 "dt_max": 1e-8, "ss_tol": 1e-7 }),
    )
    .unwrap();
    let got = r["power"]["p_out_w"].as_f64().unwrap();
    assert!((got - p).abs() < 0.01 * p, "got {got}, closed form {p}");
    assert_eq!(r["template"], "dab");
    assert_eq!(r["losses"]["devices"].as_array().unwrap().len(), 8);
}

/// Mode 3 of the boost against V_out·I_out with the sink current I_out.
#[test]
fn boost_template_delivers_the_sink_power() {
    let r = call(
        "periodic_steady_state",
        &json!({ "template": "boost", "v_in": 12.0, "v_out": 48.0, "i_out": 5.0, "i_ripple": 4.0,
                 "f_sw": 2e5, "c_out": 100e-6, "high_side_device": fet(1e-3),
                 "low_side_device": fet(1e-3), "dt_max": 1e-7 }),
    )
    .unwrap();
    // Duty D = 0.75 on a lossless inductor: V_out = V_in/(1 − D) = 48 V.
    let p = r["power"]["p_out_w"].as_f64().unwrap();
    assert!((p - 240.0).abs() < 0.03 * 240.0, "p_out {p}");
    assert!(r["signals"]["L"]["avg"].as_f64().unwrap() > 15.0);
}

#[test]
fn push_pull_template_runs_in_mode_3() {
    let r = call(
        "periodic_steady_state",
        &json!({ "template": "push_pull", "v_in": 48.0, "v_out": 5.0, "i_out": 20.0, "n": 4.0,
                 "i_ripple": 6.0, "f_sw": 2e5, "switches_device": fet(0.01),
                 "rectifier_diode": { "v_f0": 0.4, "r_f": 0.01 }, "c_out": 10e-6, "dt_max": 5e-8 }),
    )
    .unwrap();
    // The constant-current load I_out = 20 A at the regulated V_out = 5 V (the template sets
    // the duty from the operating point): P_out = V_out·I_out = 100 W, within the output
    // ripple and the duty set from ideal devices.
    let p = r["power"]["p_out_w"].as_f64().unwrap();
    assert!((p - 100.0).abs() < 0.05 * 100.0, "p_out {p}");
    assert!(r["losses"]["clamp_w"].as_f64().unwrap() >= 0.0);
}
