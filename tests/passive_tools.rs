//! `lc_from_parameters` and `converter_filter_design` through `tools::call`, against closed
//! forms worked out by hand from the textbook formulas (not from the code under test):
//!
//! - A_L: L = A_L·N²; core with gap, no fringing: L = N²/(l_core/(μ0·μr·A_e) + l_g/(μ0·A_e)).
//! - Plate capacitor C = ε0·εr·k·A/d, ESR = tan δ/(2π·f·C); coax L' = μ0/(2π)·ln(b/a)
//!   (+ μ0/(8π) with uniform current), C' = 2π·ε0·εr/ln(b/a).
//! - CCM ripple formulas (Erickson & Maksimović, 3rd ed., ch. 2, 5, 6): buck L = (V_in −
//!   V_out)·D/(ΔI·f), C = ΔI/(8·f·ΔV); boost L = V_in·D/(ΔI·f), C = I_out·D/(f·ΔV); flyback
//!   L_m = V_in·D/(f·ΔI), L_m,crit = n²·(1 − D)²·V_out/(2·I_out·f); push-pull L = (V_in/n −
//!   V_out)·D/(ΔI·f), C = ΔI/(16·f·ΔV); full bridge L = V_out·(1 − D)/(2·f·ΔI).

use jouleon_ai::tools::call;
use serde_json::{json, Value};

const MU_0: f64 = 1.256_637_062_12e-6;
const EPS_0: f64 = 8.854_187_812_8e-12;

fn get(v: &Value, key: &str) -> f64 {
    v[key]
        .as_f64()
        .unwrap_or_else(|| panic!("{key} missing in {v}"))
}

fn close(actual: f64, expected: f64, rel: f64) {
    assert!(
        (actual - expected).abs() <= rel * expected.abs(),
        "{actual} vs {expected} (rel {rel})"
    );
}

fn lc(args: Value) -> Value {
    call("lc_from_parameters", &args).unwrap()
}

fn filter(args: Value) -> Value {
    call("converter_filter_design", &args).unwrap()
}

#[test]
fn inductance_factor_and_turns() {
    let v = lc(json!({ "model": "inductance_factor", "a_l": 100e-9, "turns": 20 }));
    close(get(&v, "l_h"), 40e-6, 1e-12);
    // √(50 µH / 100 nH) = 22.36 → 23 turns, 100 nH·23² = 52.9 µH.
    let v = lc(json!({ "model": "inductance_factor", "a_l": 100e-9, "target_l": 50e-6 }));
    assert_eq!(v["turns"], 23);
    close(get(&v, "turns_exact"), 500f64.sqrt(), 1e-12);
    close(get(&v, "l_h"), 52.9e-6, 1e-12);
}

#[test]
fn gapped_core_without_fringing() {
    let (a_e, l_e, mu_r, l_g, n) = (1e-4, 0.1, 2000.0, 1e-3, 30.0);
    let r = (l_e - l_g) / (MU_0 * mu_r * a_e) + l_g / (MU_0 * a_e);
    let base = json!({ "model": "core", "a_e": a_e, "l_e": l_e, "mu_r": mu_r, "l_g": l_g });
    let mut args = base.clone();
    args["turns"] = json!(30);
    let v = lc(args);
    close(get(&v, "l_h"), n * n / r, 1e-9);
    close(get(&v, "a_l_h"), 1.0 / r, 1e-9);
    assert_eq!(get(&v, "fringing_factor"), 1.0);
    // Turns for 1 mH: N = √(L·R), rounded up.
    let mut args = base.clone();
    args["target_l"] = json!(1e-3);
    let v = lc(args);
    let exact = (1e-3 * r).sqrt();
    close(get(&v, "turns_exact"), exact, 1e-9);
    assert_eq!(v["turns"].as_f64().unwrap(), exact.ceil());
    // Gap for 500 µH with 30 turns: R = N²/L = l_core/(μ0·μr·A_e) + l_g/(μ0·A_e) solved for
    // l_g, with l_core = l_e − l_g.
    let mut args = base;
    args["turns"] = json!(30);
    args["target_l"] = json!(500e-6);
    let v = lc(args);
    let r_target = n * n / 500e-6;
    let gap = (r_target - l_e / (MU_0 * mu_r * a_e)) * MU_0 * a_e / (1.0 - 1.0 / mu_r);
    close(get(&v, "l_g_m"), gap, 1e-9);
}

#[test]
fn plate_capacitor_with_esr() {
    let v = lc(json!({
        "model": "plate", "area": 1e-4, "gap": 1e-5, "eps_r": 4.0, "layers": 3,
        "tan_delta": 0.01, "f": 1e5
    }));
    let c = EPS_0 * 4.0 * 3.0 * 1e-4 / 1e-5;
    close(get(&v, "c_f"), c, 1e-12);
    close(
        get(&v, "esr_ohm"),
        0.01 / (2.0 * std::f64::consts::PI * 1e5 * c),
        1e-12,
    );
}

#[test]
fn coax_inductance_and_capacitance() {
    let (len, a, b): (f64, f64, f64) = (2.0, 0.5e-3, 2e-3);
    let ln = (b / a).ln();
    let pi = std::f64::consts::PI;
    let v = lc(
        json!({ "model": "coax", "length": len, "r_inner": a, "r_outer": b, "current": "surface", "eps_r": 2.25 }),
    );
    close(get(&v, "l_h"), MU_0 / (2.0 * pi) * ln * len, 1e-9);
    close(get(&v, "c_f"), 2.0 * pi * EPS_0 * 2.25 * len / ln, 1e-9);
    let v = lc(json!({ "model": "coax", "length": len, "r_inner": a, "r_outer": b }));
    close(
        get(&v, "l_h"),
        (MU_0 / (2.0 * pi) * ln + MU_0 / (8.0 * pi)) * len,
        1e-9,
    );
    assert!(v.get("c_f").is_none());
}

#[test]
fn other_models_return_their_values() {
    let v = lc(json!({ "model": "round_wire", "length": 0.1, "radius": 1e-3 }));
    assert!(get(&v, "l_h") > 0.0);
    let v = lc(json!({ "model": "wire_pair", "length": 1.0, "radius": 1e-3, "spacing": 1e-2 }));
    assert!(get(&v, "l_h") > 0.0);
    let v = lc(
        json!({ "model": "microstrip", "width": 3e-3, "height": 1.6e-3, "eps_r": 4.4, "length": 0.05 }),
    );
    for key in ["l_h", "c_f", "z0_ohm", "eps_eff"] {
        assert!(get(&v, key) > 0.0, "{key}");
    }
    // Half the capacitance at 25 V by the table: 10 µF → 5 µF.
    let v = lc(json!({
        "model": "dc_bias", "c_nominal": 10e-6, "v_dc": 25.0,
        "derating_v": [0.0, 50.0], "derating_ratio": [1.0, 0.0001]
    }));
    assert!(get(&v, "c_f") < 10e-6);
}

#[test]
fn lc_errors_are_tool_errors() {
    assert!(call("lc_from_parameters", &json!({ "model": "toroid" }))
        .unwrap_err()
        .contains("unknown model"));
    assert!(call(
        "lc_from_parameters",
        &json!({ "model": "inductance_factor", "a_l": 1e-7 })
    )
    .unwrap_err()
    .contains("turns"));
    assert!(call(
        "lc_from_parameters",
        &json!({ "model": "plate", "area": -1.0, "gap": 1e-5, "eps_r": 4.0 })
    )
    .is_err());
}

#[test]
fn buck_inductor_and_output_capacitor() {
    // 48 V → 12 V: D = 0.25; L = 36·0.25/(4·200e3) = 11.25 µH; C = 4/(8·200e3·0.05) = 50 µF;
    // CCM boundary ΔI = 2·20 A: L_crit = 1.125 µH.
    let op = json!({ "topology": "buck", "v_in": 48, "v_out": 12, "i_out": 20, "f_sw": 200e3 });
    let mut args = op.clone();
    args["i_ripple"] = json!(4.0);
    args["delta_v"] = json!(0.05);
    let v = filter(args);
    close(get(&v, "duty"), 0.25, 1e-12);
    close(get(&v, "l_h"), 11.25e-6, 1e-9);
    close(get(&v, "c_out_f"), 50e-6, 1e-9);
    close(get(&v, "l_crit_h"), 1.125e-6, 1e-9);
    assert_eq!(v["ccm"], true);
    // The same with ripple_ratio 0.2 of 20 A, and the inverse from L and C.
    let mut args = op.clone();
    args["ripple_ratio"] = json!(0.2);
    close(get(&filter(args), "l_h"), 11.25e-6, 1e-9);
    let mut args = op;
    args["l"] = json!(11.25e-6);
    args["c_out"] = json!(50e-6);
    let v = filter(args);
    close(get(&v, "i_ripple_a"), 4.0, 1e-9);
    close(get(&v, "delta_v_v"), 0.05, 1e-9);
}

#[test]
fn boost_inductor_and_output_capacitor() {
    // 12 V → 48 V, 5 A: D = 0.75, I_L = 20 A; L = 12·0.75/(2·100e3) = 45 µH; valley 19 A ≥
    // I_out: C = 5·0.75/(100e3·0.1) = 375 µF.
    let v = filter(json!({
        "topology": "boost", "v_in": 12, "v_out": 48, "i_out": 5, "f_sw": 100e3,
        "i_ripple": 2.0, "delta_v": 0.1
    }));
    close(get(&v, "l_h"), 45e-6, 1e-9);
    close(get(&v, "i_l_avg_a"), 20.0, 1e-12);
    close(get(&v, "c_out_f"), 375e-6, 1e-9);
}

#[test]
fn flyback_magnetizing_inductance() {
    // 48 V → 12 V, n = 2: D = 24/72 = 1/3; L_m = 48·(1/3)/(100e3·1) = 160 µH;
    // L_m,crit = 4·(2/3)²·12/(2·2·100e3) = 53.33 µH.
    let v = filter(json!({
        "topology": "flyback", "v_in": 48, "v_out": 12, "i_out": 2, "f_sw": 100e3, "n": 2,
        "i_ripple": 1.0
    }));
    close(get(&v, "l_m_h"), 160e-6, 1e-9);
    close(get(&v, "l_crit_h"), 4.0 * (4.0 / 9.0) * 12.0 / 4e5, 1e-9);
    close(get(&v, "duty"), 1.0 / 3.0, 1e-9);
    assert_eq!(v["mode"], "ccm");
    close(get(&v, "i_ripple_a"), 1.0, 1e-9);
    assert!(call(
        "converter_filter_design",
        &json!({ "topology": "flyback", "v_in": 48, "v_out": 12, "i_out": 2, "f_sw": 100e3, "n": 2, "ripple_ratio": 0.3 })
    )
    .unwrap_err()
    .contains("ripple_ratio"));
}

#[test]
fn push_pull_and_full_bridge_output_filter() {
    // Push-pull 48 V, n = 2, 12 V: D = 0.25; L = (24 − 12)·0.25/(2·100e3) = 15 µH;
    // C = 2/(16·100e3·0.01) = 125 µF.
    let v = filter(json!({
        "topology": "push_pull", "v_in": 48, "v_out": 12, "i_out": 10, "f_sw": 100e3, "n": 2,
        "i_ripple": 2.0, "delta_v": 0.01
    }));
    close(get(&v, "l_h"), 15e-6, 1e-9);
    close(get(&v, "c_out_f"), 125e-6, 1e-9);
    // Full bridge 400 V, n = 10, 20 V, no leakage: D = 0.5; L = 20·0.5/(2·100e3·4) = 12.5 µH;
    // C = 4/(16·100e3·0.02) = 125 µF.
    let v = filter(json!({
        "topology": "full_bridge", "v_in": 400, "v_out": 20, "i_out": 50, "f_sw": 100e3,
        "n": 10, "i_ripple": 4.0, "delta_v": 0.02
    }));
    close(get(&v, "l_h"), 12.5e-6, 1e-9);
    close(get(&v, "c_out_f"), 125e-6, 1e-9);
    // Inverse: the given L gives back the ripple.
    let v = filter(json!({
        "topology": "full_bridge", "v_in": 400, "v_out": 20, "i_out": 50, "f_sw": 100e3,
        "n": 10, "l": 12.5e-6
    }));
    close(get(&v, "i_ripple_a"), 4.0, 1e-6);
}

#[test]
fn filter_errors_are_tool_errors() {
    let op = json!({ "topology": "buck", "v_in": 48, "v_out": 12, "i_out": 20, "f_sw": 200e3 });
    assert!(call("converter_filter_design", &op)
        .unwrap_err()
        .contains("ripple"));
    let mut both = op.clone();
    both["i_ripple"] = json!(4.0);
    both["l"] = json!(11e-6);
    assert!(call("converter_filter_design", &both).is_err());
    let mut bad = op;
    bad["topology"] = json!("sepic");
    assert!(call("converter_filter_design", &bad)
        .unwrap_err()
        .contains("unknown topology"));
}
