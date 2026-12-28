//! `field2d_stray_field` through `tools::call` against closed forms (jouleon/jouleon#450).

use std::f64::consts::PI;

use jouleon_ai::tools;
use serde_json::{json, Value};

/// μ0 in H/m (CODATA 2018).
const MU0: f64 = 1.256_637_062_12e-6;

/// Two wires of 1 mm radius, 10 mm apart, 10 A direct current.
fn wires(more: Value) -> Value {
    let mut a = json!({
        "template": "two_wire", "geometry": { "radius": 1e-3, "distance": 10e-3 },
        "materials": { "sigma": 5.8e7 }, "frequency": 0.0, "current_peak": 10.0,
        "from": [10e-3, 0.0], "to": [60e-3, 0.0], "line_points": 6
    });
    let Value::Object(more) = more else {
        panic!("no object")
    };
    a.as_object_mut().unwrap().extend(more);
    a
}

fn call(args: Value) -> Result<Value, String> {
    tools::call("field2d_stray_field", &args)
}

fn near(got: &Value, want: f64, tolerance: f64) {
    let got = got.as_f64().unwrap_or_else(|| panic!("no number: {got}"));
    assert!((got / want - 1.0).abs() < tolerance, "{got} {want}");
}

/// |B| of the two line currents of 10 A at (x, 0): μ0·I/(2π)·(1/(x − d/2) − 1/(x + d/2)).
fn b(x: f64) -> f64 {
    MU0 * 10.0 / (2.0 * PI) * (1.0 / (x - 5e-3) - 1.0 / (x + 5e-3))
}

/// The victim lies on the same line: M = μ0·l/(2π)·ln(r_a⁻·r_b⁺/(r_a⁺·r_b⁻)).
#[test]
fn two_wires_follow_the_line_currents() {
    let x_limit = 35e-3;
    let victim =
        json!({ "name": "sense", "go": [20e-3, 0.0], "back": [22e-3, 0.0], "length": 0.1 });
    let r = call(wires(json!({ "b_limit": b(x_limit), "victims": [victim] }))).unwrap();
    let line = r["line"].as_array().unwrap();
    assert_eq!(line.len(), 6);
    for p in line {
        let x = p["x_m"].as_f64().unwrap();
        near(&p["distance_m"], (x - 10e-3).max(1e-30), 1e9);
        near(&p["b_abs_t"], b(x), 0.02);
    }
    near(&r["below"]["distance_m"], x_limit - 10e-3, 0.02);
    let v = &r["victims"][0];
    assert_eq!(v["name"], "sense");
    let m = MU0 * 0.1 / (2.0 * PI)
        * ((22e-3f64 - 5e-3) * (20e-3 + 5e-3) / ((20e-3 - 5e-3) * (22e-3 + 5e-3))).ln();
    near(&json!(v["mutual_h"].as_f64().unwrap().abs()), m, 0.02);
    assert_eq!(v["voltage_v"], 0.0);
    assert!(r["notes"].to_string().contains("endless"));

    // At 100 kHz the voltage is ω·M·Î; the wires are thin against the distance.
    let victim = json!({ "go": [20e-3, 0.0], "back": [22e-3, 0.0], "length": 0.1 });
    let r = call(wires(json!({ "frequency": 1e5, "victims": [victim] }))).unwrap();
    let v = r["victims"][0]["voltage_v"].clone();
    near(&v, 2.0 * PI * 1e5 * m * 10.0, 0.05);
}

/// A flat turn far away from a flat coil on the same axis: M = μ0·π·N·a²·b²/(2·(a² + z²)^(3/2)) (dipole).
#[test]
fn a_coil_couples_into_a_coaxial_turn() {
    let coil = json!({ "r_min": 9.5e-3, "r_max": 10.5e-3, "z_min": -0.5e-3, "z_max": 0.5e-3, "turns": 5.0 });
    let args = json!({
        "template": "coaxial_coils", "coils": [coil], "frequency": 1e4, "current_peak": 2.0, "fineness": 0.5,
        "victims": [{ "at": [5e-3, 80e-3] }]
    });
    let r = call(args).unwrap();
    let (a, b, z) = (10e-3f64, 5e-3, 80e-3);
    let m = MU0 * PI * 5.0 * a * a * b * b / (2.0 * (a * a + z * z).powf(1.5));
    near(&r["victims"][0]["mutual_h"], m, 0.03);
    near(
        &r["victims"][0]["voltage_v"],
        2.0 * PI * 1e4 * m * 2.0,
        0.03,
    );
    assert_eq!(r["axisymmetric"], true);
    assert!(r.get("line").is_none());
}

/// A coax carries no field outside, and between its conductors that of the inner one.
#[test]
fn a_free_model() {
    let circle = |name: &str, material: &str, radius: f64| json!({ "name": name, "material": material, "type": "circle", "center": [0.0, 0.0], "radius": radius });
    let model = json!({
        "version": 1, "model_kind": { "kind": "planar", "length_z": 1.0 },
        "materials": [{ "name": "copper", "sigma": 5.8e7 }, { "name": "air" }],
        "shapes": [circle("inner", "copper", 1e-3), circle("gap", "air", 3e-3),
                   circle("shield", "copper", 4e-3), circle("outside", "air", 10e-3)],
        "boundary_conditions": [{ "name": "far", "on": { "shape": "outside" },
                                  "condition": { "type": "dirichlet", "value": 0.0 } }],
        "conductors": [
            { "name": "go", "coil": "coax", "shapes": ["inner"], "direction": "positive", "kind": "solid" },
            { "name": "back", "coil": "coax", "shapes": ["shield"], "direction": "negative", "kind": "solid" }
        ]
    });
    for f in [0.0, 1e4] {
        let args = |more: [f64; 2], to: [f64; 2]| {
            json!({ "template": "custom", "model": model, "frequency": f, "current_peak": 3.0,
                    "from": more, "to": to, "line_points": 3 })
        };
        let r = call(args([1.5e-3, 0.0], [2.5e-3, 0.0])).unwrap();
        near(
            &r["line"][1]["b_abs_t"],
            MU0 * 3.0 / (2.0 * PI * 2e-3),
            0.02,
        );
        let inside = r["line"][1]["b_abs_t"].as_f64().unwrap();
        let r = call(args([6e-3, 0.0], [8e-3, 0.0])).unwrap();
        assert!(r["line"][1]["b_abs_t"].as_f64().unwrap() < 5e-3 * inside);
    }
}

#[test]
fn wrong_arguments_are_refused() {
    let e = |more: Value| call(wires(more)).unwrap_err();
    assert!(e(json!({ "to": null })).contains("from and to"));
    assert!(e(json!({ "from": null, "to": null })).contains("victims"));
    assert!(e(json!({ "from": null, "to": null, "b_limit": 1e-4 })).contains("b_limit"));
    assert!(e(json!({ "template": "round_wire" })).contains("unknown template"));
    assert!(e(json!({ "line_points": 1 })).contains("line_points"));
    assert!(e(json!({ "victims": [{ "at": [0.01, 0.0] }] })).contains("go, back and length"));
    assert!(e(json!({ "frequency": -1.0 })).contains("frequency"));
    assert!(e(json!({ "current_peak": 0.0 })).contains("current_peak"));
    assert!(e(json!({ "geometry": { "radius": 1e-3 } })).contains("distance"));
}
