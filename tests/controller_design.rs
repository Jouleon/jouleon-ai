//! `controller_design` through `tools::call` and `controller.steps` of a simulated run.
//!
//! Expected figures: `tests/oracle/v38_control_design.py` of the umbrella repo (eigenvalues of the
//! closed loop and finite differences, independent of jouleon-core).

use jouleon_ai::app_actions::{AppAction, AppHost, HeadlessApp};
use jouleon_ai::tools::call;
use serde_json::{json, Value};

fn close(got: &Value, want: f64, rel: f64) {
    let got = got.as_f64().unwrap_or_else(|| panic!("number: {got}"));
    assert!((got - want).abs() <= rel * want.abs(), "{got} != {want}");
}

/// 48 V to 12 V, 20 A, 200 kHz, 4.7 µH, 200 µF.
fn buck() -> Value {
    json!({
        "topology": "buck", "v_in": 48, "v_out": 12, "i_out": 20, "l": 4.7e-6, "c_out": 200e-6,
        "r_l": 5e-3, "r_esr": 2e-3, "f_sw": 200e3
    })
}

fn with(mut a: Value, more: Value) -> Value {
    for (k, v) in more.as_object().unwrap() {
        a[k] = v.clone();
    }
    a
}

#[test]
fn figures_of_given_gains_match_the_oracle() {
    let r = call(
        "controller_design",
        &with(
            buck(),
            json!({ "kp": 4e-3, "ki": 300, "kd": 6e-7, "t_f": 2.5e-6 }),
        ),
    )
    .unwrap();
    close(&r["duty"], 0.252083333, 1e-8);
    let f = &r["full_load"];
    close(&f["f_crossover_hz"], 7352.831, 1e-6);
    close(&f["phase_margin_deg"], 68.90014, 1e-6);
    close(&f["gain_margin"], 5.710268, 1e-6);
    close(&f["m_s"], 1.348909, 1e-6);
    close(&f["deviation_v_per_a"], 0.08574275, 1e-6);
    close(&f["t_recovery_s"], 1.85e-4, 1e-9);
    assert_eq!(r["law"], "pid");
    // PI at the smaller load.
    let r = call(
        "controller_design",
        &with(buck(), json!({ "i_out_min": 10, "kp": 1e-3, "ki": 40 })),
    )
    .unwrap();
    assert_eq!(r["law"], "pi");
    close(&r["min_load"]["gain_margin"], 2.81871, 1e-6);
    close(&r["min_load"]["phase_margin_deg"], 91.794, 1e-6);
    assert_eq!(r["full_load"]["i_out_a"], json!(20.0));
    assert_eq!(r["min_load"]["i_out_a"], json!(10.0));
}

#[test]
fn a_design_keeps_the_asked_margins() {
    let r = call(
        "controller_design",
        &with(buck(), json!({ "i_out_min": 5, "phase_margin_deg": 50 })),
    )
    .unwrap();
    for f in [&r["full_load"], &r["min_load"]] {
        assert_eq!(f["stable"], json!(true));
        assert!(f["phase_margin_deg"].as_f64().unwrap() > 49.9, "{r}");
        assert!(f["gain_margin"].as_f64().unwrap() > 1.99, "{r}");
    }
    let names: Vec<&str> = r["changes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["parameter"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "controller",
            "controller.v_ref",
            "controller.kp",
            "controller.ki",
            "controller.kd",
            "controller.t_f"
        ]
    );
    assert_eq!(r["changes"][2]["value"], r["gains"]["kp"]);
    // Given times go into the controller as well.
    let r = call(
        "controller_design",
        &with(
            buck(),
            json!({ "law": "pi", "t_sample": 1e-5, "t_delay": 5e-6 }),
        ),
    )
    .unwrap();
    let changes = r["changes"].to_string();
    assert!(changes.contains("controller.t_sample") && changes.contains("controller.t_delay"));
    assert!(!changes.contains("controller.kd"));
}

#[test]
fn warnings_and_errors() {
    // The CCM boundary is 9/1.88 = 4.79 A.
    let r = call(
        "controller_design",
        &with(buck(), json!({ "i_out_min": 4 })),
    )
    .unwrap();
    assert!(r["warnings"].to_string().contains("4.787"), "{r}");
    let r = call("controller_design", &buck()).unwrap();
    assert!(!r["warnings"].to_string().contains("conduction"), "{r}");
    // 48 V to 45 V: the template limits the duty cycle to 0.9.
    let r = call("controller_design", &with(buck(), json!({ "v_out": 45 }))).unwrap();
    assert!(r["warnings"].to_string().contains("d_max"), "{r}");
    for (more, text) in [
        (json!({ "topology": "sepic" }), "topology"),
        (json!({ "law": "pd" }), "law"),
        (json!({ "kp": 0.01 }), "kp and ki"),
        (json!({ "kd": 1e-6 }), "kp and ki"),
        (json!({ "v_out": 50 }), "v_out < v_in"),
        (json!({ "l": 0 }), "l must be > 0"),
        (json!({ "r_l": "5m" }), "r_l must be a number"),
        (json!({ "i_out_min": 30 }), "i_out_min"),
        (json!({ "i_out_min": 30, "kp": 1e-3, "ki": 1 }), "i_out_min"),
        (json!({ "t_sample": 7e-6 }), "t_sample"),
        (
            json!({ "law": "pi", "r_l": 0, "r_esr": 0, "i_out_min": 0 }),
            "PID",
        ),
    ] {
        let e = call("controller_design", &with(buck(), more.clone())).unwrap_err();
        assert!(e.contains(text), "{more}: {e}");
    }
}

/// The way of the assistant: design, put the changes into the open circuit unchanged, read the
/// answer to the load step from the result. The deviation agrees with the design's prediction
/// (loads 10 A and 20 A bracket it).
#[test]
fn a_designed_controller_goes_into_the_open_circuit() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shared/examples/projects/controlled-buck.jouleon"
    );
    let doc =
        jouleon_io::ProjectDocument::from_json(&std::fs::read_to_string(path).unwrap()).unwrap();
    let app = HeadlessApp::new(Some(doc));
    let run = |name: &str, args: Value| AppAction::parse(name, &args).and_then(|a| app.run(a));
    let design = call(
        "controller_design",
        &with(buck(), json!({ "i_out_min": 10, "r_l": 4e-3, "r_esr": 0 })),
    )
    .unwrap();
    run(
        "app_change_project",
        json!({ "changes": design["changes"] }),
    )
    .unwrap();
    let r = run("app_calculate", json!({})).unwrap();
    let steps = r["controller"]["steps"].as_array().unwrap();
    let load = steps.last().unwrap();
    assert_eq!(load["caused_by"], json!(["S_step"]), "{r}");
    close(&load["t_s"], 2e-3, 1e-9);
    close(&load["reference"], 12.0, 0.0);
    let per_ampere = load["undershoot"].as_f64().unwrap() / 10.0;
    let expect = |l: &str| design[l]["deviation_v_per_a"].as_f64().unwrap();
    assert!(
        per_ampere > 0.93 * expect("full_load") && per_ampere < 1.07 * expect("min_load"),
        "{per_ampere}: {design}"
    );
    assert!(load["t_settling_s"].as_f64().unwrap() < 0.5e-3, "{load}");
    assert!(load["final_ripple"].as_f64().unwrap() < 1e-3);
}
