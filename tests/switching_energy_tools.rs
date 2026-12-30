//! Temperature coefficients of the switching energies and the output capacitance of the flyback in the tools,
//! against hand values.

use jouleon_ai::tools;
use serde_json::{json, Value};

/// Switching loss in W of the flyback switch: 48 V to 12 V, n = 2, CCM, 100 kHz, no leakage.
fn switching(device: Value, extra: Value) -> f64 {
    let mut args = json!({
        "v_in": 48.0, "v_out": 12.0, "i_out": 5.0, "n": 2.0, "l_m": 1e-4, "f_sw": 1e5,
        "switch_device": device,
        "rectifier_diode": { "v_f0": 0.5, "r_f": 0.01 }
    });
    for (k, v) in extra.as_object().unwrap() {
        args[k] = v.clone();
    }
    let r = tools::call("flyback_losses", &args).unwrap();
    assert_eq!(r["mode"], "ccm", "{r}");
    r["switch"]["switching_w"].as_f64().unwrap()
}

/// E(T_j) = E_ref·(1 + TC·(T_j − 25 °C)): 1 + 0.004·100 K = 1.4 for both energies at 125 °C. The currents
/// of the flyback do not depend on the temperature.
#[test]
fn switching_loss_follows_the_temperature_coefficients() {
    let device = |tc: f64| {
        json!({ "r_ds_on_25": 0.01, "e_on_ref": 6e-5, "e_off_ref": 4e-5, "i_ref": 50.0,
                "v_ref": 50.0, "e_on_tc": tc, "e_off_tc": tc })
    };
    let at = |tc: f64, t_j: f64| switching(device(tc), json!({ "t_j": t_j }));
    let cold = at(0.004, 25.0);
    assert!(cold > 0.1);
    assert!((at(0.004, 125.0) / cold - 1.4).abs() < 1e-12);
    assert!((at(0.0, 125.0) / cold - 1.0).abs() < 1e-12);
}

/// Without switching energies the loss is ½·C_oss·V²·f with V = V_in + n·V_out = 72 V:
/// 0.5·10 nF·(72 V)²·100 kHz = 2.592 W.
#[test]
fn output_capacitance_of_the_flyback() {
    let device = json!({ "r_ds_on_25": 0.01, "e_on_ref": 0.0, "e_off_ref": 0.0, "i_ref": 50.0, "v_ref": 50.0 });
    assert_eq!(switching(device.clone(), json!({})), 0.0);
    let p = switching(device, json!({ "c_oss": 1e-8 }));
    assert!((p - 2.592).abs() < 1e-9, "{p}");
}

/// Boost 400 V to 800 V, 10 A, no ripple, 50 kHz: the switch turns on and off at 20 A, half of the test current,
/// and the test voltage.
fn boost(freewheel: Value, rectifier: (&str, Value)) -> Value {
    let mut args = json!({
        "v_in": 400.0, "v_out": 800.0, "i_out": 10.0, "i_ripple": 0.0, "f_sw": 5e4,
        "low_side_device": { "r_ds_on_25": 0.04, "e_on_ref": 4e-4, "e_off_ref": 1e-4, "i_ref": 40.0,
                             "v_ref": 800.0, "freewheel": freewheel }
    });
    args[rectifier.0] = rectifier.1;
    tools::call("boost_losses", &args).unwrap()
}

fn schottky() -> (&'static str, Value) {
    let d = json!({ "v_f0": 0.8, "r_f": 0.02, "recovery": "without_recovery" });
    ("high_side_diode", d)
}

/// (E_on + E_off)·20 A/40 A·50 kHz: 12.5 W with 400 µJ, 7.5 W with the second energy of 200 µJ (jouleon/jouleon#466).
#[test]
fn turn_on_energy_follows_the_freewheeling_diode() {
    let both = json!({ "e_on_diode": "with_recovery", "e_on_other": { "e_ref": 2e-4 } });
    let one = json!({ "e_on_diode": "with_recovery" });
    let pn = json!({ "v_f0": 0.8, "r_f": 0.02, "recovery": "with_recovery" });
    for (data, diode, watts, basis, code) in [
        (&both, schottky(), 7.5, "no_recovery", None),
        (
            &both,
            ("high_side_diode", pn),
            12.5,
            "includes_recovery",
            None,
        ),
        (
            &one,
            schottky(),
            12.5,
            "too_high",
            Some("turn_on_energy_mismatch"),
        ),
    ] {
        let r = boost(data.clone(), diode);
        let p = r["low_side"]["switching_w"].as_f64().unwrap();
        assert!((p - watts).abs() < 1e-9, "{r}");
        assert_eq!(r["low_side"]["turn_on"], basis, "{r}");
        assert_eq!(r["high_side"]["turn_on"], Value::Null);
        assert_eq!(r["warning_details"][0]["code"].as_str(), code, "{r}");
        assert_eq!(
            r["warnings"].as_array().unwrap().len(),
            usize::from(code.is_some())
        );
    }
}

/// The simulation of the same converter gives the same basis, and a wrong statement is an error.
#[test]
fn simulation_and_wrong_values() {
    let r = tools::call(
        "periodic_steady_state",
        &json!({
            "template": "boost", "v_in": 400.0, "v_out": 800.0, "i_out": 10.0, "l": 1e-3, "f_sw": 5e4,
            "c_out": 2e-5, "dt_max": 2e-7,
            "low_side_device": { "r_ds_on_25": 0.04, "e_on_ref": 4e-4, "e_off_ref": 1e-4, "i_ref": 40.0,
                                 "v_ref": 800.0, "freewheel": { "e_on_diode": "with_recovery" } },
            "high_side_diode": schottky().1
        }),
    )
    .unwrap();
    let basis: Vec<&Value> = (r["losses"]["devices"].as_array().unwrap().iter())
        .map(|d| &d["turn_on"])
        .collect();
    assert_eq!(basis, [&Value::Null, &json!("too_high")], "{r}");
    assert_eq!(
        r["warning_details"][0]["code"], "turn_on_energy_mismatch",
        "{r}"
    );

    for wrong in [
        json!({ "e_on_diode": "schottky" }),
        json!({ "e_on_other": { "e_ref": 2e-4 } }),
        json!({ "e_on_diode": "with_recovery", "e_on_other": { "e_ref": -2e-4 } }),
    ] {
        let device = json!({ "r_ds_on_25": 0.04, "e_on_ref": 4e-4, "e_off_ref": 1e-4, "i_ref": 40.0,
                             "v_ref": 800.0, "freewheel": wrong });
        let e = tools::call(
            "buck_thermal",
            &json!({
                "v_in": 400.0, "v_out": 200.0, "i_out": 10.0, "i_ripple": 0.0, "f_sw": 5e4, "device": device,
                "high_side_thermal": { "r_th_jc": 0.5, "r_th_case_sink": 0.2 },
                "low_side_thermal": { "r_th_jc": 0.5, "r_th_case_sink": 0.2 },
                "r_th_sink_ambient": 0.5
            }),
        )
        .unwrap_err();
        assert!(e.contains("freewheel"), "{e}");
    }
}

/// A misspelled name inside `freewheel` is an error that names it, not a calculation without the value; `null` counts
/// as not given.
#[test]
fn names_inside_freewheel_are_checked() {
    let call = |freewheel: Value| {
        let (key, diode) = schottky();
        let mut args = json!({
            "v_in": 400.0, "v_out": 800.0, "i_out": 10.0, "i_ripple": 0.0, "f_sw": 5e4,
            "low_side_device": { "r_ds_on_25": 0.04, "e_on_ref": 4e-4, "e_off_ref": 1e-4, "i_ref": 40.0,
                                 "v_ref": 800.0, "freewheel": freewheel }
        });
        args[key] = diode;
        tools::call("boost_losses", &args)
    };
    for (data, name) in [
        (
            json!({ "e_on_diode": "with_recovery", "e_on_without_recovery": 2e-4 }),
            "e_on_without_recovery",
        ),
        (
            json!({ "e_on_diode": "with_recovery", "e_on_other": { "e_ref": 2e-4, "e_on_tc": 0.01 } }),
            "e_on_tc",
        ),
        (json!({ "e_on_diode": "body" }), "body"),
    ] {
        let e = call(data).unwrap_err();
        assert!(e.contains(name) && e.contains("freewheel"), "{e}");
    }
    let nulls = json!({ "e_on_diode": "with_recovery", "e_on_other": { "e_ref": 2e-4, "tc": null }, "recovery_free": null });
    let w = call(nulls).unwrap()["low_side"]["switching_w"]
        .as_f64()
        .unwrap();
    assert!((w - 7.5).abs() < 1e-9, "{w}");
}
