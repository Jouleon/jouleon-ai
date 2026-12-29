//! V23-AI-03: `cllc_losses`, `bidirectional_cll_losses` and the `cllc` / `bidirectional_cll`
//! templates of `periodic_steady_state` through `tools::call`. The numbers of the reference
//! cases (`tests/reference/topology/{cllc,bidirectional-cll}*`) are covered by
//! `reference_cases.rs`; these tests check the schema contract, the translation of the core
//! results (against closed forms and symmetries, not against the code under test), the
//! direction handling and the error paths.

use std::f64::consts::PI;

use jouleon_ai::tools::{call, specs};
use serde_json::{json, Value};

fn fet(r: f64) -> Value {
    json!({ "r_ds_on_25": r, "e_on_ref": 1.5e-5, "e_off_ref": 5e-6, "i_ref": 15.0, "v_ref": 400.0 })
}

/// The template tank of `topology/cllc-fha` (symmetric, n = 1), forward 400 V → `v_out`.
fn cllc(v_out: f64, f_sw: f64, direction: &str) -> Value {
    json!({ "v_in": 400.0, "v_out": v_out, "n": 1.0, "l_r1": 30e-6, "c_r1": 37.5e-9,
            "l_r2": 30e-6, "c_r2": 37.5e-9, "l_m": 150e-6, "f_sw": f_sw, "direction": direction,
            "primary_device": fet(0.05), "secondary_device": fet(0.05), "t_j": 25.0 })
}

/// The tank of Hillers, Christen, Biela 2012 (`topology/bidirectional-cll-fha`).
fn cll(v_out: f64, f_sw: f64, direction: &str) -> Value {
    json!({ "v_in": 450.0, "v_out": v_out, "n": 12.5, "c_s": 7.5e-9, "l_s": 172e-6,
            "l_p": 172e-6, "f_sw": f_sw, "direction": direction,
            "primary_device": fet(0.05), "secondary_device": fet(0.004), "t_j": 25.0 })
}

/// The same input for the first-harmonic approximation.
fn fha(mut a: Value) -> Value {
    a["method"] = json!("fha");
    a
}

fn f(v: &Value, path: &str) -> f64 {
    v.pointer(path)
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("{path} missing in {v}"))
}

#[test]
fn resonant_tools_are_listed_once_with_units_and_a_direction_enum() {
    let all = specs();
    for (name, required) in [("cllc_losses", 11), ("bidirectional_cll_losses", 9)] {
        assert_eq!(all.iter().filter(|s| s.name == name).count(), 1, "{name}");
        let s = all.iter().find(|s| s.name == name).unwrap();
        assert!(s.description.contains("Units") && s.description.contains("direction"));
        assert_eq!(
            s.input_schema["required"].as_array().unwrap().len(),
            required
        );
        assert_eq!(
            s.input_schema["properties"]["direction"]["enum"],
            json!(["forward", "reverse"])
        );
        for (k, p) in s.input_schema["properties"].as_object().unwrap() {
            let d = p["description"]
                .as_str()
                .unwrap_or_else(|| panic!("{name}.{k}"));
            // Every numeric input names its unit (V, A, Ω, H, F, J, s, Hz, in 1, °C). " in s"
            // added in v2.11.0 for the dead time t_dead (the first time input of these tools).
            if p["type"] == "number" {
                assert!(
                    [" V", " A", " Ω", " H", " F", " Hz", " in 1", " in s", " °C"]
                        .iter()
                        .any(|u| d.contains(u)),
                    "{name}.{k} has no unit: {d}"
                );
            }
        }
    }
}

/// Translation of the CLLC FHA result: the closed forms below are those of
/// `topology/cllc-fha` (half-wave RMS of a sinusoid, conduction I²R) applied to the tool's own
/// numbers, and the reverse direction of the symmetric tank mirrors the forward power.
#[test]
fn cllc_losses_translate_the_core_result_in_both_directions() {
    let fwd = call("cllc_losses", &fha(cllc(380.0, 162e3, "forward"))).unwrap();
    assert_eq!(fwd["method"], "fha");
    assert_eq!(fwd["direction"], "forward");
    assert!(f(&fwd, "/p_out_w") > 0.0);
    assert_eq!(fwd["zvs"], true);
    // Switch RMS = winding RMS/√2 (primary and secondary bridge); conduction = I²·R_DS(on).
    for (bridge, tank) in [
        ("primary", "/primary_tank_rms_a"),
        ("secondary", "/secondary_tank_rms_a"),
    ] {
        let i = f(&fwd, &format!("/{bridge}/a_upper/i_rms_a"));
        assert!(
            (i - f(&fwd, tank) / 2f64.sqrt()).abs() < 1e-12 * i,
            "{bridge}"
        );
        let p = f(&fwd, &format!("/{bridge}/a_upper/conduction_w"));
        assert!((p - i * i * 0.05).abs() < 1e-12 * p, "{bridge}");
    }
    // Driving bridge: ZVS turn-on and hard turn-off at the FHA tank current at the switching
    // instant, ±Î_d·sin φ = ∓5.803667 A (hand value of tests/reference/topology/cllc-fha,
    // README step 4, same operating point); the receiving bridge switches at zero current
    // without switching loss.
    let i_switched = 5.803667;
    assert!((f(&fwd, "/primary/a_upper/i_on_a") + i_switched).abs() < 1e-6 * i_switched);
    assert!((f(&fwd, "/primary/a_upper/i_off_a") - i_switched).abs() < 1e-6 * i_switched);
    assert_eq!(f(&fwd, "/secondary/a_upper/i_on_a"), 0.0);
    assert_eq!(f(&fwd, "/secondary/a_upper/switching_w"), 0.0);
    assert_eq!(f(&fwd, "/primary/a_upper/v_block_v"), 400.0);
    assert_eq!(f(&fwd, "/secondary/a_upper/v_block_v"), 380.0);
    let total: f64 = ["primary", "secondary"]
        .iter()
        .flat_map(|b| ["a_upper", "a_lower", "b_upper", "b_lower"].map(|p| format!("/{b}/{p}")))
        .map(|p| f(&fwd, &format!("{p}/conduction_w")) + f(&fwd, &format!("{p}/switching_w")))
        .sum();
    assert!((total - f(&fwd, "/total_w")).abs() < 1e-9 * total);
    // f_r = 1/(2π√(L·C)) = 150052.72 Hz for both tanks.
    let f_r = 1.0 / (2.0 * PI * (30e-6_f64 * 37.5e-9).sqrt());
    assert!((f(&fwd, "/f_r_hz") - f_r).abs() < 1e-9 * f_r);
    assert!((f(&fwd, "/f_r2_hz") - f_r).abs() < 1e-9 * f_r);

    // Reverse with swapped voltages: the symmetric tank delivers the same power backwards.
    let mut rev_in = fha(cllc(400.0, 162e3, "reverse"));
    rev_in["v_in"] = json!(380.0);
    let rev = call("cllc_losses", &rev_in).unwrap();
    assert_eq!(rev["direction"], "reverse");
    let (p_f, p_r) = (f(&fwd, "/p_out_w"), f(&rev, "/p_out_w"));
    assert!((p_r + p_f).abs() < 1e-9 * p_f, "{p_r} vs {p_f}");
    // The secondary bridge drives now: it turns off hard and the primary bridge switches at
    // zero current.
    assert!(f(&rev, "/secondary/a_upper/i_off_a") > 0.0);
    assert_eq!(f(&rev, "/primary/a_upper/i_off_a"), 0.0);
    assert_eq!(f(&rev, "/primary/a_upper/i_on_a"), 0.0);
    assert!(rev["efficiency_switches_only"].as_f64().unwrap() < 1.0);
}

/// The CLL keys of the result; the reverse gain M_rev = V_1/(n·V_2) < 1 (Hillers et al. 2012,
/// eq. 6) has an FHA point, forward M > 1 beyond the no-load gain has none.
#[test]
fn bidirectional_cll_losses_use_the_cll_keys_and_both_directions() {
    let fwd = call(
        "bidirectional_cll_losses",
        &fha(cll(30.0, 150e3, "forward")),
    )
    .unwrap();
    assert!(fwd.get("tank_rms_a").is_some() && fwd.get("transformer_secondary_rms_a").is_some());
    assert!(fwd.get("primary_tank_rms_a").is_none() && fwd.get("f_r2_hz").is_none());
    let f_r = 1.0 / (2.0 * PI * (172e-6_f64 * 7.5e-9).sqrt());
    assert!((f(&fwd, "/f_r_hz") - f_r).abs() < 1e-9 * f_r);
    // Reverse at M_rev = 450/(12.5·40) = 0.9, 145 kHz.
    let rev = call(
        "bidirectional_cll_losses",
        &fha(cll(40.0, 145e3, "reverse")),
    )
    .unwrap();
    assert!(f(&rev, "/p_out_w") < 0.0 && f(&rev, "/i_in_avg_a") < 0.0);
    assert!((f(&rev, "/gain") - 450.0 / (12.5 * 40.0)).abs() < 1e-12);
    // 1.28 > no-load gain at 140 kHz: no operating point, the core's message passes through.
    let e = call(
        "bidirectional_cll_losses",
        &fha(cll(55.0, 150e3, "forward")),
    )
    .unwrap_err();
    assert!(e.contains("first-harmonic"), "{e}");
}

#[test]
fn resonant_tools_reject_bad_input() {
    for name in ["cllc_losses", "bidirectional_cll_losses"] {
        assert!(call(name, &json!({})).is_err(), "{name}");
    }
    let mut a = cllc(380.0, 162e3, "sideways");
    assert!(call("cllc_losses", &a).unwrap_err().contains("direction"));
    a["direction"] = json!("forward");
    a["l_m"] = json!(-1e-6);
    assert!(call("cllc_losses", &a).unwrap_err().contains("l_m"));
    a["l_m"] = json!(150e-6);
    a.as_object_mut().unwrap().remove("secondary_device");
    assert!(call("cllc_losses", &a)
        .unwrap_err()
        .contains("secondary_device"));
    // Far above resonance the no-load gain is below 1: no FHA point at M = 1.
    let e = call("cllc_losses", &fha(cllc(400.0, 400e3, "forward"))).unwrap_err();
    assert!(e.contains("first-harmonic"), "{e}");
    let e = call("cllc_losses", &cllc(400.0, 400e3, "forward")).unwrap_err();
    assert!(e.contains("no power"), "{e}");
    let mut a = cllc(380.0, 162e3, "forward");
    a["method"] = json!("guess");
    assert!(call("cllc_losses", &a).unwrap_err().contains("method"));
}

fn periodic(template: &str, mut a: Value, dt_max: f64) -> Value {
    a["template"] = json!(template);
    a["dt_max"] = json!(dt_max);
    // Near-ideal switches: the energy balance is then the converter power.
    a["primary_device"] = fet(1e-6);
    a["secondary_device"] = fet(1e-6);
    a
}

/// Mode 3 of the CLLC in reverse and of the CLL forward: the power flows the right way, the
/// sources balance the dissipation (the snubber and the devices), the result carries the case
/// convention keys of the mode-1 tools and k_snubber / secondary_leakage_rel are optional.
#[test]
fn resonant_templates_run_in_both_directions() {
    // 410 V → 400 V reverse at 145 kHz (M_rev = 400/410), near resonance.
    let mut a = cllc(410.0, 145e3, "reverse");
    a["v_in"] = json!(400.0);
    let r = call("periodic_steady_state", &periodic("cllc", a, 1e-8)).unwrap();
    assert_eq!(r["template"], "cllc");
    assert_eq!(r["direction"], "reverse");
    // Reverse: V_2 delivers (p_out_w < 0, i_out_a < 0), V_1 absorbs (i_in_avg_a < 0).
    assert!(f(&r, "/p_out_w") < 0.0 && f(&r, "/i_out_a") < 0.0 && f(&r, "/i_in_avg_a") < 0.0);
    // Lossless but for the 1 µΩ switches and the numerical snubber: |P_in| ≈ |P_out|.
    let resid = f(&r, "/power/energy_residual_w").abs();
    assert!(
        resid < 0.01 * f(&r, "/power/p_out_w").abs(),
        "residual {resid} W"
    );
    assert!(f(&r, "/losses/snubber_w") >= 0.0);
    for k in ["primary", "secondary"] {
        for p in ["a_upper", "a_lower", "b_upper", "b_lower"] {
            assert!(f(&r, &format!("/{k}/{p}/i_rms_a")) > 0.0, "{k}/{p}");
        }
    }
    // The receiving (primary) bridge turns off at the commutation of the rectifier current.
    assert!(r["primary"]["a_upper"]["i_on_a"].is_number());

    let r = call(
        "periodic_steady_state",
        &periodic("bidirectional_cll", cll(33.0, 145e3, "forward"), 1e-8),
    )
    .unwrap();
    assert!(f(&r, "/p_out_w") > 0.0 && f(&r, "/tank_rms_a") > 0.0);
    assert!(r.get("magnetizing_rms_a").is_some() && r.get("primary_tank_rms_a").is_none());
    // P_in = V_in·I_in = P_out + losses to the numerical-snubber and 1 µΩ conduction budget.
    let (p_out, i_in) = (f(&r, "/p_out_w"), f(&r, "/i_in_avg_a"));
    assert!((450.0 * i_in - p_out).abs() < 0.01 * p_out);
}

/// k_snubber and secondary_leakage_rel are validated by the core and change the result in the
/// documented direction: the snubber delays the rectifier commutation and raises the power of
/// the tank-sensitive point of `topology/cllc-time-domain` (core docs: +21 %, +7 %, +3.7 % for
/// k = 1e-3, 1e-4, 3e-5 against the snubber-free 1721.53 W).
#[test]
fn k_snubber_and_secondary_leakage_are_optional_and_validated() {
    let base = periodic("cllc", cllc(380.0, 162e3, "forward"), 6.5e-9);
    let p = |k: Option<f64>| {
        let mut a = base.clone();
        if let Some(k) = k {
            a["k_snubber"] = json!(k);
        }
        f(&call("periodic_steady_state", &a).unwrap(), "/p_out_w")
    };
    let (p_default, p_small) = (p(None), p(Some(1e-6)));
    // The default is k = 1e-4 (core RESONANT_SNUBBER_REL).
    assert!((p_default - p(Some(1e-4))).abs() < 1e-9 * p_default);
    assert!(
        p_default > p_small && p_small > 1721.5341460581587,
        "{p_default} {p_small}"
    );
    for bad in [json!(0.0), json!(-1e-4), json!("small")] {
        let mut a = base.clone();
        a["k_snubber"] = bad.clone();
        assert!(
            call("periodic_steady_state", &a)
                .unwrap_err()
                .contains("k_snubber"),
            "{bad}"
        );
    }
    let mut b = periodic("bidirectional_cll", cll(30.0, 150e3, "forward"), 7e-9);
    for bad in [json!(0.0), json!(1.0), json!("x")] {
        b["secondary_leakage_rel"] = bad.clone();
        assert!(
            call("periodic_steady_state", &b)
                .unwrap_err()
                .contains("secondary_leakage_rel"),
            "{bad}"
        );
    }
    let mut t = base.clone();
    t["t_dead"] = json!(1e-8);
    assert!(call("periodic_steady_state", &t)
        .unwrap_err()
        .contains("t_dead"));
}

/// v2.11.0 (#246): optional `c_oss` / `t_dead` add the ZVS transition of the driving bridge.
/// The expected charge and residual voltage follow the closed form of the plan (sinusoidal
/// FHA tank current Î·sin(φ − ωt) after the turn-off, two C_oss per leg), evaluated here from
/// the tool's own φ and tank RMS, not from the core function under test.
#[test]
fn resonant_tools_report_the_zvs_transition_with_c_oss_and_dead_time() {
    let ideal = call("cllc_losses", &fha(cllc(380.0, 170e3, "forward"))).unwrap();
    assert!(ideal.get("zvs_transition").is_none(), "{ideal}");

    let (c, t_d, f_sw, v) = (500e-12, 50e-9, 170e3, 400.0);
    let mut a = fha(cllc(380.0, f_sw, "forward"));
    a["c_oss"] = json!(c);
    a["t_dead"] = json!(t_d);
    let r = call("cllc_losses", &a).unwrap();
    let phi = f(&r, "/phi_rad");
    assert!(phi > 0.0, "{r}");
    let i_hat = f(&r, "/primary_tank_rms_a") * 2f64.sqrt();
    let w = 2.0 * PI * f_sw;
    let t_0 = phi / w;
    assert!(
        t_d < t_0,
        "test assumes the swing ends inside the positive current"
    );
    let q = i_hat / w * ((phi - w * t_d).cos() - phi.cos());
    let v_r = (v - q / (2.0 * c)).max(0.0);
    let rel = |x: f64, y: f64| ((x - y) / y.abs().max(1e-30)).abs();
    assert!(rel(f(&r, "/zvs_transition/q_required_c"), 2.0 * c * v) < 1e-9);
    assert!(rel(f(&r, "/zvs_transition/q_available_c"), q.min(2.0 * c * v)) < 1e-6);
    assert!(
        v_r > 0.0,
        "test case is meant to be an incomplete swing: {r}"
    );
    {
        assert!(rel(f(&r, "/zvs_transition/v_residual_v"), v_r) < 1e-6);
        assert!(rel(f(&r, "/zvs_transition/e_on_j"), c * v_r * v_r) < 1e-6);
        // Each primary (driving) switch gains f·C_oss·V_r² of switching loss.
        let d = f(&r, "/primary/a_upper/switching_w") - f(&ideal, "/primary/a_upper/switching_w");
        assert!(rel(d, f_sw * c * v_r * v_r) < 1e-6, "{d}");
    }
}

/// Review v2.11.0: a dead time of half the period or more is rejected.
#[test]
fn resonant_tools_reject_a_dead_time_of_half_a_period() {
    let mut a = cllc(380.0, 170e3, "forward");
    a["c_oss"] = json!(100e-12);
    a["t_dead"] = json!(0.5 / 170e3);
    assert!(call("cllc_losses", &a).is_err());
    let mut b = cll(36.0, 102e3, "forward");
    b["c_oss"] = json!(100e-12);
    b["t_dead"] = json!(0.6 / 102e3);
    assert!(call("bidirectional_cll_losses", &b).is_err());
}

/// Method `exact` (default) with negligible resistances gives the exact ideal circuit: the values of the
/// reference cases `topology/cllc-time-domain` and `topology/bidirectional-cll-time-domain` (oracle
/// `tests/oracle/v23_resonant.py`).
#[test]
fn the_default_method_is_the_exact_circuit() {
    let small = |mut a: Value| {
        a["primary_device"] = fet(1e-9);
        a["secondary_device"] = fet(1e-9);
        a
    };
    let r = call("cllc_losses", &small(cllc(380.0, 162e3, "forward"))).unwrap();
    assert_eq!((&r["method"], &r["zvs"]), (&json!("exact"), &json!(true)));
    assert_eq!(r["warnings"], json!([]));
    assert!(r.get("phi_rad").is_none() && r.get("r_ac_ohm").is_none());
    let close = |x: f64, y: f64| assert!((x - y).abs() < 1e-6 * y.abs(), "{x} vs {y}");
    close(f(&r, "/p_out_w"), 1721.534146);
    close(f(&r, "/primary_tank_rms_a"), 5.829950834);
    close(f(&r, "/secondary_tank_rms_a"), 4.9554241);
    close(f(&r, "/magnetizing_rms_a"), 2.277057463);
    close(f(&r, "/primary/a_upper/i_on_a"), -6.022234416);
    let r = call(
        "bidirectional_cll_losses",
        &small(cll(30.0, 150e3, "forward")),
    )
    .unwrap();
    close(f(&r, "/p_out_w"), 1421.478626);
    close(f(&r, "/tank_rms_a"), 5.006470484);
}

/// `l_lk` of the push-pull lowers the turn-on energy. Hand numbers at 24 V, 6 A, 100 kHz with 60 µJ and 40 µJ
/// at 50 A, 50 V: di/dt = 0.721688 A/ns; assumed leakage 16.875 nH (loop 0.75 of it):
/// 0.813530 W, 100 nH: 0.669366 W.
/// The simulation has the same loss within 2 %.
#[test]
fn push_pull_losses_depend_on_the_leakage() {
    let fet = json!({ "r_ds_on_25": 0.004, "e_on_ref": 6e-5, "e_off_ref": 4e-5, "i_ref": 50.0, "v_ref": 50.0 });
    let mut a = json!({ "v_in": 24.0, "v_out": 12.0, "i_out": 10.0, "n": 1.5, "i_ripple": 2.0, "f_sw": 1e5,
                        "switches_device": fet, "rectifier_device": fet, "t_j": 25.0 });
    for (l_lk, used, want, clamp) in [
        (None, 16.875e-9, 0.813_530, 0.102_093_75),
        (Some(100e-9), 100e-9, 0.669_366, 0.605),
    ] {
        if let Some(l) = l_lk {
            a["l_lk"] = json!(l);
        }
        let r = call("push_pull_losses", &a).unwrap();
        assert!((f(&r, "/l_lk_h") - used).abs() < 1e-15);
        assert!((f(&r, "/clamp_w") - clamp).abs() < 1e-9);
        let p = f(&r, "/switches/a/switching_w");
        assert!((p - want).abs() < 2e-6, "{p}");
        let mut s = a.clone();
        s["template"] = json!("push_pull");
        s["dt_max"] = json!(5e-8);
        let r = call("periodic_steady_state", &s).unwrap();
        let p = f(&r, "/losses/devices/0/switching_w");
        assert!((p - want).abs() < 0.02 * want, "{r}");
    }
    a["l_lk"] = json!(0.0);
    assert!(call("push_pull_losses", &a).unwrap_err().contains("l_lk"));
}
