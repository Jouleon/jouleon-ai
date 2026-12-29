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
