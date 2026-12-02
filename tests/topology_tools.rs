//! V23-AI-01: the v2.3.0 topology tools through `tools::call`: schema contract, mode-3 templates
//! against closed forms (independent of the code under test), error paths. Mode-1 numbers are
//! covered by the reference cases in `tests/reference/topology/`.

use jouleon_ai::tools::{call, specs};
use serde_json::{json, Value};

const NEW_TOOLS: [&str; 7] = [
    "boost_losses",
    "dab_losses",
    "full_bridge_losses",
    "flyback_losses",
    "push_pull_losses",
    "cllc_losses",
    "bidirectional_cll_losses",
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
    for t in [
        "boost",
        "dab",
        "full_bridge",
        "flyback",
        "push_pull",
        "cllc",
        "bidirectional_cll",
    ] {
        assert!(e.contains(&json!(t)), "{t}");
    }
    for k in ["direction", "k_snubber", "secondary_leakage_rel"] {
        assert!(p.input_schema["properties"].get(k).is_some(), "{k}");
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

/// Mode 3 of the push-pull with the default (template-recommended) steady-state tolerances
/// (`PeriodicTemplate::recommended_options`: ss_tol 1e-7, loss_tol 1e-4) against the output
/// power V_out·I_out of the constant-current load.
///
/// The template sets the duty D = n·V_out/(2·V_in) = 4·5/96 from the ideal converter and
/// loads the output with a current sink of I_out = 20 A, so the output voltage is not
/// regulated: the device drops lower it. Averaged model with the conduction drops
/// (Erickson & Maksimović, *Fundamentals of Power Electronics*, 3rd ed., ch. 3, loss elements
/// in the averaged model, applied to the push-pull isolated buck of ch. 6, M = 2·D/n):
/// volt-second balance of the output inductor (mean current I_out in every interval) gives
///
///   V_out = 2D·(V_in/n − R_on·I_out/n² − V_F0 − r_F·I_out) + (1 − 2D)·(−V_F0 − r_F·I_out/2)
///
/// (on-time: one switch carries I_out/n, one diode I_out; freewheeling: both diodes share
/// I_out) = 0.416667·11.3875 − 0.583333·0.5 = 4.453125 V, P_out = 89.0625 W.
/// Tolerance 1 %: the averaged model neglects the leakage commutation at each turn-on
/// (secondary loop ≈ 1.5·l_lk/n² = 1.8 nH, t_c ≈ 1.8 nH·7 A/12 V ≈ 1 ns, about 1e-3 of the
/// on-time volt-seconds), the magnetizing current (L_m = 100·n²·L_out) and the snubber.
#[test]
fn push_pull_template_runs_in_mode_3() {
    let r = call(
        "periodic_steady_state",
        &json!({ "template": "push_pull", "v_in": 48.0, "v_out": 5.0, "i_out": 20.0, "n": 4.0,
                 "i_ripple": 6.0, "f_sw": 2e5, "switches_device": fet(0.01),
                 "rectifier_diode": { "v_f0": 0.4, "r_f": 0.01 }, "c_out": 10e-6, "dt_max": 5e-8 }),
    )
    .unwrap();
    let (v_in, n, i_out, r_on, v_f0, r_f): (f64, f64, f64, f64, f64, f64) =
        (48.0, 4.0, 20.0, 0.01, 0.4, 0.01);
    let d = n * 5.0 / (2.0 * v_in);
    let v_out = 2.0 * d * (v_in / n - r_on * i_out / (n * n) - v_f0 - r_f * i_out)
        + (1.0 - 2.0 * d) * (-v_f0 - r_f * i_out / 2.0);
    assert!((v_out - 4.453125).abs() < 1e-12, "hand number {v_out}");
    let p = r["power"]["p_out_w"].as_f64().unwrap();
    assert!(
        (p - v_out * i_out).abs() < 0.01 * v_out * i_out,
        "p_out {p}, averaged model {}",
        v_out * i_out
    );
    // The clamp absorbs the leakage energy of every turn-off: positive.
    assert!(r["losses"]["clamp_w"].as_f64().unwrap() > 0.0);
}
