//! `circuit_frequency_response`, the thyristor in `transient_simulate`, `circuit_losses` and the
//! library tools, and a controller with comparators in `schematic_simulate` (jouleon/jouleon#425 to #427).
//!
//! The expected values are closed forms; the models are checked in `jouleon-core` and `jouleon-io`.

use std::f64::consts::{PI, TAU};

use jouleon_ai::tools::{call, call_with, ToolContext};
use serde_json::{json, Value};

fn example(name: &str) -> Value {
    let dir = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/shared/examples/projects/"
    );
    let text = std::fs::read_to_string(format!("{dir}{name}.jouleon")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

fn close(got: f64, want: f64, tolerance: f64) {
    assert!(
        (got / want - 1.0).abs() < tolerance,
        "{got} instead of {want}"
    );
}

/// The controlled buck without its load step (whose 500 Hz would be the period of the steady state).
fn buck() -> Value {
    let mut p = example("controlled-buck");
    let symbols = p["study"]["schematic"]["symbols"].as_array_mut().unwrap();
    for s in symbols {
        if s["name"] == "S_step" {
            s["params"]["gate"]["f_sw"] = json!(200e3);
            s["params"]["gate"]["duty"] = json!(1e-3);
        }
    }
    p
}

/// Control to output of the buck at low frequency: V_in, in dB re 1 V, less the drop in the
/// 4 mΩ switches (about 0.5 %); far above the resonance −40 dB per decade.
#[test]
fn response_of_the_open_project() {
    let project = buck();
    let ctx = ToolContext {
        project: Some(project.clone()),
        ..ToolContext::default()
    };
    let args = json!({ "f_min": 100.0, "f_max": 2e4, "points": 12 });
    let r = call_with("circuit_frequency_response", &args, &ctx).unwrap();
    assert_eq!(r["quantity"]["type"], "response");
    assert_eq!(r["quantity"]["input"]["type"], "duty");
    let c = &r["curves"][0];
    assert_eq!(
        (c["unit"].as_str(), c["name"].as_str()),
        (Some("V"), Some("v(out)"))
    );
    assert!(
        (num(&c["db"][0]) - 20.0 * 48f64.log10()).abs() < 0.15,
        "{c}"
    );
    assert_eq!(r["f_hz"].as_array().unwrap().len(), 12);
    assert_eq!(r["margins"], Value::Null);
    assert!(r["notes"][0].as_str().unwrap().contains("controller"));

    // The same with every argument given; null counts as not given.
    let args = json!({ "project": project, "f_min": 100.0, "f_max": 2e4, "points": 12,
        "quantity": "response", "input": r["quantity"]["input"], "outputs": ["v(out)"], "source": null });
    assert_eq!(call("circuit_frequency_response", &args).unwrap(), r);
}

#[test]
fn loop_gain_and_its_margins() {
    let args = json!({ "project": buck(), "quantity": "loop_gain", "output": "duty", "amplitude": 0.002,
                       "f_min": 500.0, "f_max": 6e4, "points": 15 });
    let r = call("circuit_frequency_response", &args).unwrap();
    let (m, c) = (&r["margins"], &r["curves"][0]);
    assert_eq!(c["name"], "L");
    // The margins belong to the curve: at the crossover it goes through 0 dB.
    let f_c = num(&m["f_crossover_hz"]);
    let k = (r["f_hz"].as_array().unwrap().iter())
        .position(|f| num(f) > f_c)
        .unwrap();
    assert!(num(&c["db"][k - 1]) >= 0.0 && num(&c["db"][k]) < 0.0, "{r}");
    assert!(
        num(&m["phase_margin_deg"]) > 30.0 && num(&m["m_s"]) < 2.5,
        "{m}"
    );
}

#[test]
fn frequency_arguments_are_checked() {
    let e = |extra: Value| {
        let mut args = json!({ "project": buck() });
        args.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        call("circuit_frequency_response", &args).unwrap_err()
    };
    for (args, message) in [
        (
            json!({ "source": "V_in" }),
            "source belongs to quantity input_impedance",
        ),
        (
            json!({ "quantity": "input_impedance" }),
            "missing field `source`",
        ),
        (
            json!({ "quantity": "input_impedance", "source": "L" }),
            "no voltage source",
        ),
        (json!({ "f_min": 10.0, "f_max": 5.0 }), "f_min < f_max"),
        (
            json!({ "quantity": "response", "outputs": ["v(out)"], "input": { "type": "duty", "gate": ["HS"] } }),
            "gate",
        ),
    ] {
        let e = e(args);
        assert!(e.contains(message), "{e}");
    }
}

/// Half-wave rectifier with resistor: mean voltage V̂/(2π)·(1 + cos α); hold-off time half a period.
#[test]
fn thyristor_in_a_transient() {
    let alpha = PI / 3.0;
    let circuit = json!({ "elements": [
        { "kind": "voltage_source", "name": "V1", "nodes": ["a", "0"],
          "waveform": { "kind": "sine", "amplitude": 325.0, "f": 50.0 } },
        { "kind": "thyristor", "name": "T1", "nodes": ["a", "b"], "t_q": 1.5e-4,
          "firing": { "f_line": 50.0, "alpha": alpha } },
        { "kind": "resistor", "name": "R1", "nodes": ["b", "0"], "r": 10.0 }
    ] });
    let args = json!({ "circuit": circuit, "t_stop": 0.04, "dt_max": 2e-5,
        "probes": [{ "name": "v", "kind": "voltage", "nodes": ["b", "0"] }],
        "sample_grid": { "t_start": 0.0, "t_stop": 0.02, "n": 20001 } });
    let r = call("transient_simulate", &args).unwrap();
    let v = r["samples"]["v"].as_array().unwrap();
    let mean = v.iter().map(num).sum::<f64>() / 20001.0;
    close(mean, 325.0 / TAU * (1.0 + alpha.cos()), 1e-3);
    let t = &r["thyristors"][0];
    assert_eq!((&t["name"], &t["violations"]), (&json!("T1"), &json!(0)));
    close(num(&t["hold_off_s"]), 0.01, 1e-3);

    // The schematic of the same circuit gives the same result, with the angle in one symbol.
    let s = call(
        "schematic_create",
        &json!({ "circuit": circuit, "probes": ["b"] }),
    )
    .unwrap();
    assert_eq!(s["elements"][1]["kind"], "thyristor");
    let t1 = &s["schematic"]["symbols"].as_array().unwrap()[1];
    assert_eq!(t1["name"], "T1");
    let firing = &t1["params"]["firing"];
    assert_eq!(
        (num(&firing["natural"]), num(&firing["alpha"])),
        (0.0, alpha)
    );
    let args = json!({ "schematic": s["schematic"], "t_stop": 0.04, "dt_max": 2e-5 });
    let again = call("schematic_simulate", &args).unwrap();
    assert_eq!(again["thyristors"][0]["t_q_s"], t["t_q_s"]);
    let mut wrong = circuit.clone();
    wrong["elements"][1]["firing"] = json!({ "f_line": 50.0, "alpha": 1.0, "width": 7.0 });
    let args = json!({ "circuit": wrong, "t_stop": 0.04, "dt_max": 2e-5 });
    let e = call("transient_simulate", &args).unwrap_err();
    assert!(e.contains("T1") && e.contains("width"), "{e}");
}

/// Two of the four thyristors carry the smooth current at a time: P = V_T0·I/2 + r_T·I²/2 each
/// (example part: 0.85 V, 6 mΩ).
#[test]
fn losses_of_a_thyristor_bridge() {
    let args = json!({ "project": example("thyristor-bridge"), "signals": ["I(L_d)"] });
    let r = call("circuit_losses", &args).unwrap();
    let i = r["series"]["signals"]["I(L_d)"]["values"]
        .as_array()
        .unwrap();
    let i = i.iter().map(num).sum::<f64>() / i.len() as f64;
    let devices = r["devices"].as_array().unwrap();
    assert_eq!(devices.len(), 4);
    for d in devices {
        close(num(&d["conduction_w"]), 0.5 * i * (0.85 + 6e-3 * i), 0.02);
    }
    assert_eq!(r["thyristors"].as_array().unwrap().len(), 4);
    assert_eq!(r["thyristors"][0]["violations"], 0);
}

#[test]
fn thyristors_of_the_library() {
    let id = "example-thyristor-1200v-50a";
    let all = call("list_components", &json!({})).unwrap();
    let t = all
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"] == id)
        .unwrap();
    assert_eq!(
        (&t["kind"], &t["t_q"]),
        (&json!("thyristor"), &json!(1.5e-4))
    );
    let r = call("get_component", &json!({ "id": id })).unwrap();
    assert_eq!(r["kind"], "thyristor");
    assert_eq!(
        (&r["units"]["t_q"], &r["units"]["v_drm"]),
        (&json!("s"), &json!("V"))
    );
}

/// The controller of the hysteresis example: f = (V_in − V_out)·V_out/(L·ΔI·V_in) = 239 kHz for the band of
/// 8 A, counted by the calls of its two comparators.
#[test]
fn hysteresis_control_of_a_schematic() {
    let p = example("hysteresis-buck");
    let study = &p["study"];
    let mut schematic = study["schematic"].clone();
    schematic["format_version"] = json!(1);
    let args = json!({ "schematic": schematic, "controller": study["analysis"]["controller"],
                       "t_stop": 9e-4, "dt_max": 1e-7 });
    let r = call("schematic_simulate", &args).unwrap();
    let c = &r["controller"];
    let f = (48.0 - 12.0) * 12.0 / (4.7e-6 * 8.0 * 48.0);
    close(num(&c["comparator_calls"]) / 2.0 / 9e-4, f, 0.03);
    assert_eq!(c["outputs"]["i_max"]["unit"], "A");
    assert_eq!(c["outputs"]["on"]["max"], 1.0);
}
