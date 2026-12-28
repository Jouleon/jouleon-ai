//! Field values at points (`points` of `field2d_extract_rl`, `field2d_capacitance` and
//! `field2d_field_map`): JSON layout of the probes of [`jouleon_fem2d::probe`].
//!
//! Only mapping; every number comes from jouleon-fem2d.

use jouleon_fem2d::probe::{ElectricProbe, HarmonicMagneticProbe, MagneticProbe};
use serde_json::{json, Value};

/// Adds `shape` (name of the model shape of the region) where `name` knows the region.
fn with_shape(mut v: Value, region: u32, name: &dyn Fn(u32) -> Option<String>) -> Value {
    if let Some(n) = name(region) {
        v["shape"] = json!(n);
    }
    v
}

/// Static magnetic points: x_m, y_m, region, a_z_wb_per_m, b_x_t, b_y_t, b_abs_t.
pub(super) fn magnetic_json(
    probes: &[MagneticProbe],
    name: &dyn Fn(u32) -> Option<String>,
) -> Value {
    probes
        .iter()
        .map(|p| {
            let v = json!({
                "x_m": p.point.x,
                "y_m": p.point.y,
                "region": p.region.0,
                "a_z_wb_per_m": p.a_wb_per_m,
                "b_x_t": p.b_t[0],
                "b_y_t": p.b_t[1],
                "b_abs_t": p.b_abs_t,
            });
            with_shape(v, p.region.0, name)
        })
        .collect()
}

/// Time-harmonic magnetic points (peak phasors): x_m, y_m, region, a_z_re_wb_per_m,
/// a_z_im_wb_per_m, b_x_re_t, b_x_im_t, b_y_re_t, b_y_im_t, b_abs_t.
pub(super) fn harmonic_json(
    probes: &[HarmonicMagneticProbe],
    name: &dyn Fn(u32) -> Option<String>,
) -> Value {
    probes
        .iter()
        .map(|p| {
            let v = json!({
                "x_m": p.point.x,
                "y_m": p.point.y,
                "region": p.region.0,
                "a_z_re_wb_per_m": p.a_wb_per_m.re,
                "a_z_im_wb_per_m": p.a_wb_per_m.im,
                "b_x_re_t": p.b_t[0].re,
                "b_x_im_t": p.b_t[0].im,
                "b_y_re_t": p.b_t[1].re,
                "b_y_im_t": p.b_t[1].im,
                "b_abs_t": p.b_abs_t,
            });
            with_shape(v, p.region.0, name)
        })
        .collect()
}

/// Electrostatic points: x_m, y_m, region, phi_v, e_x_v_per_m, e_y_v_per_m, e_abs_v_per_m.
pub(super) fn electric_json(
    probes: &[ElectricProbe],
    name: &dyn Fn(u32) -> Option<String>,
) -> Value {
    probes
        .iter()
        .map(|p| {
            let v = json!({
                "x_m": p.point.x,
                "y_m": p.point.y,
                "region": p.region.0,
                "phi_v": p.phi_v,
                "e_x_v_per_m": p.e_v_per_m[0],
                "e_y_v_per_m": p.e_v_per_m[1],
                "e_abs_v_per_m": p.e_abs_v_per_m,
            });
            with_shape(v, p.region.0, name)
        })
        .collect()
}

/// Electric points of an axisymmetric model: r_m, z_m, region, phi_v, e_r_v_per_m,
/// e_z_v_per_m (E = −grad φ in the r–z plane), e_abs_v_per_m.
pub(super) fn electric_axisymmetric_json(
    probes: &[ElectricProbe],
    name: &dyn Fn(u32) -> Option<String>,
) -> Value {
    probes
        .iter()
        .map(|p| {
            let v = json!({
                "r_m": p.point.x,
                "z_m": p.point.y,
                "region": p.region.0,
                "phi_v": p.phi_v,
                "e_r_v_per_m": p.e_v_per_m[0],
                "e_z_v_per_m": p.e_v_per_m[1],
                "e_abs_v_per_m": p.e_abs_v_per_m,
            });
            with_shape(v, p.region.0, name)
        })
        .collect()
}

/// No shape names (templates).
pub(super) fn no_names(_: u32) -> Option<String> {
    None
}

/// The `voltages` argument for the electrostatic points: one finite value in V per conductor
/// (`n` conductors, matrix order), not all zero. Absent: `default`.
pub(super) fn voltages(args: &Value, n: usize, default: Vec<f64>) -> Result<Vec<f64>, String> {
    let v = match args.get("voltages") {
        None => default,
        Some(list) => list
            .as_array()
            .ok_or("voltages must be an array of numbers in V")?
            .iter()
            .map(|x| x.as_f64().filter(|x| x.is_finite()))
            .collect::<Option<Vec<f64>>>()
            .ok_or("voltages: every entry must be a finite number in V")?,
    };
    if v.len() != n {
        return Err(format!(
            "voltages: need one value in V per conductor ({n}), got {}",
            v.len()
        ));
    }
    if v.iter().all(|&x| x == 0.0) {
        return Err(
            "points: all conductor voltages are 0 V, so the field is zero; pass voltages (V per \
             conductor in matrix order) or set voltage in the model's electrodes"
                .into(),
        );
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use crate::tools::call;
    use serde_json::{json, Value};

    /// μ0 in H/m (CODATA 2018).
    const MU0: f64 = 1.256_637_062_12e-6;

    fn f(v: &Value) -> f64 {
        v.as_f64().unwrap_or_else(|| panic!("no number: {v}"))
    }

    fn close(got: f64, want: f64, rel: f64) -> bool {
        (got - want).abs() <= rel * want.abs()
    }

    fn wire() -> Value {
        json!({
            "template": "round_wire",
            "geometry": { "radius": 1e-3, "r_return": 1e-2 },
            "materials": { "sigma": 5.8e7 }
        })
    }

    /// Coax as a free geometry model: inner 1 mm, dielectric to 3.3 mm, shield to 3.8 mm.
    fn coax_model() -> Value {
        json!({
            "version": 1,
            "model_kind": { "kind": "planar", "length_z": 1.0 },
            "materials": [ { "name": "copper", "sigma": 5.8e7 }, { "name": "ptfe", "eps_r": 2.1 } ],
            "shapes": [
                { "name": "inner", "material": "copper", "type": "circle", "center": [0.0, 0.0], "radius": 1e-3 },
                { "name": "dielectric", "material": "ptfe", "type": "circle", "center": [0.0, 0.0], "radius": 3.3e-3 },
                { "name": "shield", "material": "copper", "type": "circle", "center": [0.0, 0.0], "radius": 3.8e-3 }
            ],
            "boundary_conditions": [ { "name": "outer", "on": { "shape": "shield" }, "condition": { "type": "dirichlet", "value": 0.0 } } ],
            "conductors": [
                { "name": "go", "coil": "coax", "shapes": ["inner"], "direction": "positive", "kind": "solid" },
                { "name": "return", "coil": "coax", "shapes": ["shield"], "direction": "negative", "kind": "solid" }
            ],
            "electrodes": [
                { "name": "core", "shapes": ["inner"], "voltage": 5.0 },
                { "name": "gnd", "shapes": ["shield"], "ground": true }
            ]
        })
    }

    /// Ampère's law around the wire, per ampere: |B| = μ0/(2πr), B along φ̂ for a current in
    /// +z, in phase with the current outside the conductor.
    #[test]
    fn extract_rl_points_follow_amperes_law() {
        let mut a = wire();
        a["frequencies"] = json!([0.0, 2e4]);
        a["points"] = json!([[4e-3, 0.0], [0.0, -6e-3]]);
        let r = call("field2d_extract_rl", &a).unwrap();
        for entry in r["results"].as_array().unwrap() {
            let p = entry["points"].as_array().unwrap();
            assert_eq!(p.len(), 2);
            let (b0, b1) = (
                MU0 / (2.0 * std::f64::consts::PI * 4e-3),
                MU0 / (2.0 * std::f64::consts::PI * 6e-3),
            );
            assert!(close(f(&p[0]["b_abs_t"]), b0, 0.015), "{}", p[0]);
            assert!(close(f(&p[0]["b_y_re_t"]), b0, 0.015), "{}", p[0]);
            assert!(f(&p[0]["b_x_re_t"]).abs() < 0.015 * b0);
            // φ̂ at (0, −r) is (+1, 0).
            assert!(close(f(&p[1]["b_x_re_t"]), b1, 0.015), "{}", p[1]);
            assert!(f(&p[1]["b_y_re_t"]).abs() < 0.015 * b1);
            for k in ["b_x_im_t", "b_y_im_t"] {
                assert!(f(&p[0][k]).abs() < 0.015 * b0, "{k}: {}", p[0]);
            }
            assert_eq!(p[0]["x_m"], json!(4e-3));
            assert_eq!(p[1]["y_m"], json!(-6e-3));
            assert!(p[0]["region"].is_u64());
            assert!(p[0].get("shape").is_none());
        }
        // No points asked: no key.
        let mut a = wire();
        a["frequencies"] = json!([0.0]);
        let r = call("field2d_extract_rl", &a).unwrap();
        assert!(r["results"][0].get("points").is_none());
    }

    /// The field map scales the same solve by its current: 3 A give three times the
    /// per-ampere point values of `field2d_extract_rl`.
    #[test]
    fn field_map_points_scale_with_the_current() {
        let pts = json!([[4e-3, 1e-3], [5e-4, 0.0]]);
        let mut a = wire();
        a["frequencies"] = json!([2e4]);
        a["points"] = pts.clone();
        let per_amp = call("field2d_extract_rl", &a).unwrap();
        let mut m = wire();
        m["physics"] = json!("eddy_current");
        m["frequency"] = json!(2e4);
        m["current_peak"] = json!(3.0);
        m["points"] = pts;
        let map = call("field2d_field_map", &m).unwrap();
        for i in 0..2 {
            let (one, three) = (&per_amp["results"][0]["points"][i], &map["points"][i]);
            for k in [
                "b_x_re_t",
                "b_x_im_t",
                "b_y_re_t",
                "b_y_im_t",
                "b_abs_t",
                "a_z_re_wb_per_m",
            ] {
                let (x, y) = (f(&one[k]), f(&three[k]));
                assert!(
                    (y - 3.0 * x).abs() <= 1e-9 * f(&three["b_abs_t"]).max(y.abs()),
                    "{k}: {x} {y}"
                );
            }
            assert_eq!(one["region"], three["region"]);
        }
    }

    /// Coaxial capacitor: E_r = V/(r ln(b/a)), φ = V ln(b/r)/ln(b/a); default 1 V on the
    /// inner conductor.
    #[test]
    fn capacitance_points_follow_gauss_law() {
        let base = json!({
            "template": "coax",
            "geometry": { "r_inner": 1e-3, "r_outer": 4e-3 },
            "materials": { "eps_r": 3.0 },
            "points": [[0.0, 2.5e-3]]
        });
        let check = |a: &Value, v: f64| {
            let r = call("field2d_capacitance", a).unwrap();
            assert_eq!(r["voltages_v"], json!([v]));
            let p = &r["points"][0];
            let e = v / (2.5e-3 * 4f64.ln());
            assert!(close(f(&p["e_abs_v_per_m"]), e.abs(), 0.015), "{p}");
            assert!(close(f(&p["e_y_v_per_m"]), e, 0.015), "{p}");
            assert!(f(&p["e_x_v_per_m"]).abs() < 0.015 * e.abs());
            let phi = v * (4e-3f64 / 2.5e-3).ln() / 4f64.ln();
            assert!((f(&p["phi_v"]) - phi).abs() < 0.003 * v.abs(), "{p}");
            assert!(p.get("shape").is_none());
        };
        check(&base, 1.0);
        let mut a = base.clone();
        a["voltages"] = json!([-7.5]);
        check(&a, -7.5);
        // Without points the result is as before.
        let mut a = base.clone();
        a.as_object_mut().unwrap().remove("points");
        let r = call("field2d_capacitance", &a).unwrap();
        assert!(r.get("points").is_none() && r.get("voltages_v").is_none());
    }

    /// Free geometry model: the electrodes' voltages are the default, the points name their
    /// shape, and the field in the conductor is zero.
    #[test]
    fn custom_capacitance_points_use_the_electrode_voltages() {
        let a = json!({
            "template": "custom", "geometry": {}, "model": coax_model(),
            "points": [[2e-3, 0.0], [3e-4, 2e-4]]
        });
        let r = call("field2d_capacitance", &a).unwrap();
        assert_eq!(r["voltages_v"], json!([5.0]));
        let p = &r["points"][0];
        assert_eq!(p["shape"], json!("dielectric"));
        let e = 5.0 / (2e-3 * 3.3f64.ln());
        assert!(close(f(&p["e_x_v_per_m"]), e, 0.015), "{p}");
        let inner = &r["points"][1];
        assert_eq!(inner["shape"], json!("inner"));
        assert_eq!(f(&inner["phi_v"]), 5.0);
        // Constant potential in the conductor: zero up to rounding (the field scale is 1e3 V/m).
        assert!(f(&inner["e_abs_v_per_m"]) < 1e-6, "{inner}");
        // voltages overrides the model.
        let mut b = a.clone();
        b["voltages"] = json!([2.0]);
        let r2 = call("field2d_capacitance", &b).unwrap();
        assert!(close(
            f(&r2["points"][0]["e_x_v_per_m"]),
            0.4 * f(&p["e_x_v_per_m"]),
            1e-9
        ));
    }

    /// Free geometry model, magnetic: between the conductors of the coax B = μ0·I/(2πr) per
    /// ampere, static and time-harmonic; the points sit in the coil entry and, for the first
    /// coil, at the top level.
    #[test]
    fn custom_extract_rl_points_per_coil() {
        let a = json!({
            "template": "custom", "model": coax_model(),
            "frequencies": [0.0, 1e3], "points": [[0.0, 2e-3]]
        });
        let r = call("field2d_extract_rl", &a).unwrap();
        let b = MU0 / (2.0 * std::f64::consts::PI * 2e-3);
        let dc = &r["results"][0];
        assert_eq!(dc["points"], dc["coils"][0]["points"]);
        let p = &dc["points"][0];
        assert_eq!(p["shape"], json!("dielectric"));
        // φ̂ at (0, r) is (−1, 0).
        assert!(close(f(&p["b_x_t"]), -b, 0.015), "{p}");
        assert!(close(f(&p["b_abs_t"]), b, 0.015), "{p}");
        let ac = &r["results"][1];
        assert_eq!(ac["points"], ac["coils"][0]["points"]);
        let p = &ac["points"][0];
        assert_eq!(p["shape"], json!("dielectric"));
        assert!(close(f(&p["b_x_re_t"]), -b, 0.015), "{p}");
        assert!(f(&p["b_x_im_t"]).abs() < 0.015 * b, "{p}");
        assert!(close(f(&p["b_abs_t"]), b, 0.015), "{p}");
    }

    /// Microstrip through the field map: the potential lies between ground and the strip
    /// voltage, and under the strip centre E points from the strip down to the ground plane
    /// with about V/h (wide strip, w/h = 8).
    #[test]
    fn field_map_points_microstrip() {
        let a = json!({
            "template": "microstrip", "physics": "electrostatic",
            "geometry": { "width": 8e-3, "height": 1e-3 },
            "materials": { "eps_r": 4.4 },
            "voltage": 10.0,
            "points": [[0.0, 5e-4], [2e-3, 2.5e-4]]
        });
        let r = call("field2d_field_map", &a).unwrap();
        let p = r["points"].as_array().unwrap();
        assert!(close(f(&p[0]["phi_v"]), 5.0, 0.02), "{}", p[0]);
        assert!(close(f(&p[1]["phi_v"]), 2.5, 0.02), "{}", p[1]);
        for q in p {
            assert!(close(f(&q["e_y_v_per_m"]), -1e4, 0.02), "{q}");
            assert!(f(&q["e_x_v_per_m"]).abs() < 0.02 * 1e4, "{q}");
        }
    }

    #[test]
    fn points_reject_bad_input() {
        let coax_c = |k: &str, v: Value| {
            let mut a = json!({
                "template": "coax",
                "geometry": { "r_inner": 1e-3, "r_outer": 4e-3 },
                "materials": { "eps_r": 3.0 },
                "points": [[0.0, 2.5e-3]]
            });
            a[k] = v;
            ("field2d_capacitance", a)
        };
        let rl = |k: &str, v: Value| {
            let mut a = wire();
            a["frequencies"] = json!([0.0]);
            a["points"] = json!([[4e-3, 0.0]]);
            a[k] = v;
            ("field2d_extract_rl", a)
        };
        let cases: Vec<((&str, Value), &str)> = vec![
            (
                coax_c("voltages", json!([1.0, 2.0])),
                "one value in V per conductor (1), got 2",
            ),
            (
                coax_c("voltages", json!([0.0])),
                "all conductor voltages are 0 V",
            ),
            (
                coax_c("voltages", json!(["a"])),
                "voltages[0] must be a number",
            ),
            (coax_c("voltages", json!(3.0)), "array"),
            (coax_c("points", json!([[0.0, 5e-3]])), "outside the mesh"),
            (coax_c("points", json!([[0.0]])), "points[0]"),
            (coax_c("points", json!("x")), "array"),
            (rl("points", json!([[0.02, 0.0]])), "outside the mesh"),
            (
                (
                    "field2d_extract_rl",
                    json!({ "template": "coax", "geometry": { "r_inner": 1e-3, "r_outer_inner": 3e-3, "r_outer_outer": 3.5e-3 },
                        "materials": { "sigma": 5.8e7 }, "points": [[2e-3, 0.0]] }),
                ),
                "points: not available for template coax",
            ),
            (
                (
                    "field2d_capacitance",
                    json!({ "template": "microstrip", "geometry": { "width": 1e-3, "height": 1e-3 },
                        "materials": { "eps_r": 4.4 }, "points": [[0.0, 5e-4]] }),
                ),
                "field2d_field_map",
            ),
        ];
        for ((tool, a), msg) in cases {
            let e = call(tool, &a).unwrap_err();
            assert!(e.contains(msg), "{tool} {a}: {e}");
        }
    }
}
