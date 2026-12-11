//! `template: "custom"` of `field2d_capacitance` and `field2d_extract_rl`: the free geometry
//! model (`model`) through the jouleon-fem2d builders (V12-AI-01). Only mapping: the
//! capacitance and inductance matrices, R' and Z' come from jouleon-fem2d.

use jouleon_fem2d::axisymmetric::axisymmetric_inductance_matrix;
use jouleon_fem2d::custom::MaterialProperty;
use jouleon_fem2d::eddy::solve_eddy_current;
use jouleon_fem2d::electrostatics::{capacitance_matrix, potential};
use jouleon_fem2d::magnetostatics::{coil_dc_resistance, inductance_matrix, vector_potential};
use jouleon_fem2d::nonlinear::{inductance_curve, inductance_curve_axisymmetric, NewtonOptions};
use jouleon_fem2d::probe::{probe_eddy, probe_electrostatic, probe_magnetostatic};
use jouleon_fem2d::ModelKind;
use serde_json::{json, Value};

use super::array;
use super::fem_input::{custom_model, points, shape_name};
use super::probe;

fn fem(e: jouleon_core::Error) -> String {
    format!("model: {e}")
}

/// `field2d_capacitance` with template custom: Maxwell capacitance matrix of the model's
/// non-ground electrodes (F/m), in electrode order.
pub(super) fn capacitance(args: &Value) -> Result<Value, String> {
    let pts = points(args)?;
    let built = custom_model(args)?;
    let problem = built.electrostatic_problem().map_err(fem)?;
    let c = capacitance_matrix(&problem).map_err(fem)?;
    let names: Vec<&str> = built
        .model()
        .electrodes
        .iter()
        .filter(|e| !e.ground)
        .map(|e| e.name.as_str())
        .collect();
    let mut out = json!({
        "c_matrix_f_per_m": c.c,
        "energy_j_per_m": c.energy_j_per_m,
        "electrodes": names,
        "vertices": c.vertices,
        "triangles": c.triangles,
    });
    if !pts.is_empty() {
        let v = probe::voltages(args, names.len(), built.electrode_voltages().to_vec())?;
        let phi = potential(&problem, &v).map_err(fem)?;
        let probes = probe_electrostatic(&problem, &phi, &pts).map_err(fem)?;
        out["voltages_v"] = json!(v);
        out["points"] = probe::electric_json(&probes, &|id| shape_name(&built, id));
    }
    Ok(out)
}

/// `field2d_extract_rl` with template custom. Planar models: at f = 0 the inductance matrix
/// of all coils (H/m) and R'_dc per coil; at f > 0 the F3 R', L' and Z' of every coil (other
/// conducting regions float). Axisymmetric models: the inductance matrix in H (f = 0 only).
pub(super) fn extract_rl(args: &Value) -> Result<Value, String> {
    let frequencies = match args.get("frequencies") {
        None => vec![0.0],
        Some(_) => array(args, "frequencies")?
            .iter()
            .map(|v| {
                v.as_f64()
                    .ok_or("frequencies: every entry must be a number in Hz")
            })
            .collect::<Result<Vec<f64>, _>>()?,
    };
    if frequencies.is_empty() || frequencies.len() > 64 {
        return Err(format!(
            "frequencies: 1 to 64 entries, got {}",
            frequencies.len()
        ));
    }
    if let Some(f) = frequencies.iter().find(|&&f| !(f >= 0.0 && f.is_finite())) {
        return Err(format!("frequency {f} Hz: must be finite and >= 0"));
    }
    let pts = points(args)?;
    let built = custom_model(args)?;
    let names = built.coil_names().to_vec();
    let formulation = args.get("formulation").and_then(Value::as_str);
    if let ModelKind::Axisymmetric = built.kind() {
        if !pts.is_empty() {
            return Err("points: only planar models (B = curl of A_z in x, y)".into());
        }
        if formulation == Some("planar") {
            return Err("the model is axisymmetric; formulation must be axisymmetric".into());
        }
        if let Some(f) = frequencies.iter().find(|&&f| f != 0.0) {
            return Err(format!(
                "frequency {f} Hz: axisymmetric models support only f = 0 (static)"
            ));
        }
        let r = axisymmetric_inductance_matrix(&built.axisymmetric_problem().map_err(fem)?)
            .map_err(fem)?;
        let entry = json!({ "f_hz": 0.0, "l_matrix_h": r.l_h });
        let mut out = json!({
            "results": vec![entry; frequencies.len()],
            "coils": names,
            "length_z_m": Value::Null,
            "vertices": r.vertices,
            "triangles": r.triangles,
        });
        if let Some(currents) = bh_currents(args)? {
            // Whole-body values (Wb, H) of the axisymmetric solver (v2.9.0).
            let problem = built.axisymmetric_nonlinear_problem().map_err(fem)?;
            let curves = names
                .iter()
                .enumerate()
                .map(|(k, n)| {
                    let c = inductance_curve_axisymmetric(
                        &problem,
                        k,
                        &currents,
                        &NewtonOptions::default(),
                    )
                    .map_err(fem)?;
                    Ok(json!({
                        "coil": n,
                        "points": c.points.iter().map(|p| json!({
                            "current_a": p.current_a,
                            "flux_linkage_wb": p.flux_linkage_wb_per_m,
                            "l_apparent_h": p.l_apparent_h_per_m,
                            "l_differential_h": p.l_differential_h_per_m,
                        })).collect::<Vec<_>>(),
                        "newton_iterations": c.newton_iterations,
                    }))
                })
                .collect::<Result<Vec<Value>, String>>()?;
            out["inductance_curves"] = json!(curves);
            out["nonlinear_materials"] = json!(built
                .bh_curves()
                .iter()
                .map(|(m, _)| built.model().materials[m.0 as usize].name.clone())
                .collect::<Vec<_>>());
        }
        return Ok(out);
    }
    if formulation == Some("axisymmetric") {
        return Err("the model is planar; formulation must be planar".into());
    }
    let ModelKind::Planar { length_z } = built.kind() else {
        return Err("model: expected a planar model".into());
    };
    let sigma = built.material_table(MaterialProperty::Sigma).map_err(fem)?;
    let mut static_entry: Option<Value> = None;
    let mut results = Vec::with_capacity(frequencies.len());
    for &f in &frequencies {
        if f == 0.0 {
            if static_entry.is_none() {
                let problem = built.magnetostatic_problem().map_err(fem)?;
                let l = inductance_matrix(&problem).map_err(fem)?;
                let coils = built
                    .coils()
                    .iter()
                    .zip(&names)
                    .enumerate()
                    .map(|(k, (c, n))| {
                        let r = coil_dc_resistance(built.mesh(), c, &sigma).ok();
                        let mut coil =
                            json!({ "name": n, "r_ohm_per_m": r, "l_h_per_m": l.l[k][k] });
                        if !pts.is_empty() {
                            // The field of 1 A in this coil alone.
                            let mut currents = vec![0.0; names.len()];
                            currents[k] = 1.0;
                            let a = vector_potential(&problem, &currents).map_err(fem)?;
                            let probes =
                                probe_magnetostatic(built.mesh(), &a, &pts).map_err(fem)?;
                            coil["points"] =
                                probe::magnetic_json(&probes, &|id| shape_name(&built, id));
                        }
                        Ok(coil)
                    })
                    .collect::<Result<Vec<Value>, String>>()?;
                let mut entry = json!({
                    "f_hz": 0.0,
                    "l_matrix_h_per_m": l.l,
                    "r_ohm_per_m": coils[0]["r_ohm_per_m"],
                    "l_h_per_m": l.l[0][0],
                    "coils": coils,
                });
                if !pts.is_empty() {
                    entry["points"] = entry["coils"][0]["points"].clone();
                }
                static_entry = Some(entry);
            }
            results.push(static_entry.clone().unwrap_or(Value::Null));
            continue;
        }
        let coils = names
            .iter()
            .map(|n| {
                let s = solve_eddy_current(&built.eddy_problem(n, f).map_err(fem)?).map_err(fem)?;
                let mut coil = json!({
                    "name": n,
                    "r_ohm_per_m": s.r_ohm_per_m,
                    "l_h_per_m": s.l_h_per_m,
                    "z_re_ohm_per_m": s.z_ohm_per_m.re,
                    "z_im_ohm_per_m": s.z_ohm_per_m.im,
                });
                if !pts.is_empty() {
                    let probes = probe_eddy(built.mesh(), &s.a, 1.0, &pts).map_err(fem)?;
                    coil["points"] = probe::harmonic_json(&probes, &|id| shape_name(&built, id));
                }
                Ok(coil)
            })
            .collect::<Result<Vec<Value>, String>>()?;
        if coils.is_empty() {
            return Err("model: the model has no conductors".into());
        }
        let mut entry = json!({
            "f_hz": f,
            "r_ohm_per_m": coils[0]["r_ohm_per_m"],
            "l_h_per_m": coils[0]["l_h_per_m"],
            "z_re_ohm_per_m": coils[0]["z_re_ohm_per_m"],
            "z_im_ohm_per_m": coils[0]["z_im_ohm_per_m"],
            "coils": coils,
        });
        if !pts.is_empty() {
            entry["points"] = entry["coils"][0]["points"].clone();
        }
        results.push(entry);
    }
    let mut out = json!({
        "results": results,
        "coils": names,
        "length_z_m": length_z,
        "vertices": built.mesh().vertices.len(),
        "triangles": built.mesh().triangles.len(),
    });
    if let Some(currents) = bh_currents(args)? {
        let problem = built.nonlinear_magnetostatic_problem().map_err(fem)?;
        let curves = names
            .iter()
            .enumerate()
            .map(|(k, n)| {
                let c = inductance_curve(&problem, k, &currents, &NewtonOptions::default())
                    .map_err(fem)?;
                Ok(json!({
                    "coil": n,
                    // The per-length values times the model depth l_z (unit conversion to
                    // the whole model, as length_z_m states).
                    "points": c.points.iter().map(|p| json!({
                        "current_a": p.current_a,
                        "flux_linkage_wb_per_m": p.flux_linkage_wb_per_m,
                        "l_apparent_h_per_m": p.l_apparent_h_per_m,
                        "l_differential_h_per_m": p.l_differential_h_per_m,
                        "flux_linkage_wb": p.flux_linkage_wb_per_m * length_z,
                        "l_apparent_h": p.l_apparent_h_per_m * length_z,
                        "l_differential_h": p.l_differential_h_per_m * length_z,
                    })).collect::<Vec<_>>(),
                    "newton_iterations": c.newton_iterations,
                }))
            })
            .collect::<Result<Vec<Value>, String>>()?;
        out["inductance_curves"] = json!(curves);
        out["nonlinear_materials"] = json!(built
            .bh_curves()
            .iter()
            .map(|(m, _)| built.model().materials[m.0 as usize].name.clone())
            .collect::<Vec<_>>());
    }
    Ok(out)
}

/// The `bh_currents` argument (A, 1 to 64 finite values), `None` when absent.
fn bh_currents(args: &Value) -> Result<Option<Vec<f64>>, String> {
    if args.get("bh_currents").is_none() {
        return Ok(None);
    }
    let list = array(args, "bh_currents")?
        .iter()
        .map(|v| {
            v.as_f64()
                .filter(|x| x.is_finite())
                .ok_or("bh_currents: every entry must be a finite current in A")
        })
        .collect::<Result<Vec<f64>, _>>()?;
    if list.is_empty() || list.len() > 64 {
        return Err(format!("bh_currents: 1 to 64 entries, got {}", list.len()));
    }
    Ok(Some(list))
}

#[cfg(test)]
mod tests {
    use crate::tools::call;
    use jouleon_fem2d::custom::CustomModel;
    use jouleon_fem2d::eddy::solve_eddy_current;
    use jouleon_fem2d::electrostatics::capacitance_matrix;
    use jouleon_fem2d::magnetostatics::inductance_matrix;
    use serde_json::{json, Value};

    /// Coax (1 mm inner, dielectric to 3.3 mm, shield to 3.8 mm) with electrodes, one coil and
    /// the A = 0 wall, coarse mesh.
    fn coax() -> Value {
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
                { "name": "core", "shapes": ["inner"], "voltage": 1.0 },
                { "name": "gnd", "shapes": ["shield"], "ground": true }
            ],
            "mesh": { "fineness": 0.3 }
        })
    }

    fn built(model: Value) -> jouleon_fem2d::custom::BuiltModel {
        serde_json::from_value::<CustomModel>(model)
            .unwrap()
            .build()
            .unwrap()
    }

    #[test]
    fn custom_capacitance_passes_fem2d_values_through() {
        let r = call(
            "field2d_capacitance",
            &json!({ "template": "custom", "geometry": {}, "model": coax() }),
        )
        .unwrap();
        let b = built(coax());
        let c = capacitance_matrix(&b.electrostatic_problem().unwrap()).unwrap();
        assert_eq!(r["c_matrix_f_per_m"], json!(c.c));
        assert_eq!(r["electrodes"], json!(["core"]));
        assert_eq!(r["triangles"], json!(c.triangles));
        // Refinement refines the model mesh (mesh-convergence studies).
        let r1 = call(
            "field2d_capacitance",
            &json!({ "template": "custom", "geometry": {}, "model": coax(), "refinement": 1 }),
        )
        .unwrap();
        assert_eq!(r1["triangles"], json!(4 * c.triangles));
    }

    #[test]
    fn custom_extract_rl_passes_fem2d_values_through() {
        let r = call(
            "field2d_extract_rl",
            &json!({ "template": "custom", "model": coax(), "frequencies": [0.0, 1e4] }),
        )
        .unwrap();
        let b = built(coax());
        let l = inductance_matrix(&b.magnetostatic_problem().unwrap()).unwrap();
        assert_eq!(r["results"][0]["l_matrix_h_per_m"], json!(l.l));
        assert_eq!(r["results"][0]["l_h_per_m"], json!(l.l[0][0]));
        assert!(r["results"][0]["r_ohm_per_m"].as_f64().unwrap() > 0.0);
        let s = solve_eddy_current(&b.eddy_problem("coax", 1e4).unwrap()).unwrap();
        assert_eq!(r["results"][1]["r_ohm_per_m"], json!(s.r_ohm_per_m));
        assert_eq!(
            r["results"][1]["coils"][0]["z_im_ohm_per_m"],
            json!(s.z_ohm_per_m.im)
        );
        assert_eq!(r["coils"], json!(["coax"]));
        assert_eq!(r["length_z_m"], json!(1.0));
    }

    #[test]
    fn custom_bh_currents_give_the_nonlinear_inductance_curve() {
        // A B-H curve that is the vacuum line B = mu0·H on the dielectric: the non-linear L(I)
        // must equal the linear inductance (independent solver path) at every current.
        let mu0 = 4e-7 * std::f64::consts::PI;
        let mut m = coax();
        m["materials"][1]["bh_curve"] = json!([[0.0, 0.0], [1e6, mu0 * 1e6], [2e6, mu0 * 2e6]]);
        let r = call(
            "field2d_extract_rl",
            &json!({ "template": "custom", "model": m.clone(), "bh_currents": [1.0, 100.0] }),
        )
        .unwrap();
        let b = built(m);
        let l = inductance_matrix(&b.magnetostatic_problem().unwrap()).unwrap();
        let c = &r["inductance_curves"][0];
        assert_eq!(c["coil"], json!("coax"));
        for p in c["points"].as_array().unwrap() {
            let ld = p["l_differential_h_per_m"].as_f64().unwrap();
            assert!(
                (ld - l.l[0][0]).abs() <= 1e-6 * l.l[0][0],
                "{ld} vs {}",
                l.l[0][0]
            );
        }
        assert_eq!(r["nonlinear_materials"], json!(["ptfe"]));
        // Pass-through of the fem2d table.
        let want = jouleon_fem2d::nonlinear::inductance_curve(
            &b.nonlinear_magnetostatic_problem().unwrap(),
            0,
            &[1.0, 100.0],
            &jouleon_fem2d::nonlinear::NewtonOptions::default(),
        )
        .unwrap();
        assert_eq!(
            c["points"][1]["flux_linkage_wb_per_m"],
            json!(want.points[1].flux_linkage_wb_per_m)
        );
        // The whole-model values are the per-length values times the depth l_z.
        let l_z = r["length_z_m"].as_f64().unwrap();
        for (p, w) in c["points"].as_array().unwrap().iter().zip(&want.points) {
            assert_eq!(p["flux_linkage_wb"], json!(w.flux_linkage_wb_per_m * l_z));
            assert_eq!(p["l_apparent_h"], json!(w.l_apparent_h_per_m * l_z));
            assert_eq!(p["l_differential_h"], json!(w.l_differential_h_per_m * l_z));
        }
        let e = call(
            "field2d_extract_rl",
            &json!({ "template": "custom", "model": coax(), "bh_currents": [] }),
        )
        .unwrap_err();
        assert!(e.contains("bh_currents"), "{e}");
    }

    #[test]
    fn axisymmetric_bh_currents_give_whole_body_values() {
        // Vacuum-line B-H on the air of a one-turn loop: L(I) equals the linear axisymmetric
        // inductance (independent solver path), in H of the whole body.
        let mu0 = 4e-7 * std::f64::consts::PI;
        let m = json!({
            "version": 1,
            "model_kind": { "kind": "axisymmetric" },
            "materials": [
                { "name": "air", "bh_curve": [[0.0, 0.0], [1e6, mu0 * 1e6], [2e6, mu0 * 2e6]] },
                { "name": "copper", "sigma": 5.8e7 }
            ],
            "shapes": [
                { "name": "box", "material": "air", "type": "rectangle", "x0": 0.0, "y0": -0.06, "x1": 0.06, "y1": 0.06 },
                { "name": "wire", "material": "copper", "type": "circle", "center": [0.02, 0.0], "radius": 0.002 }
            ],
            "boundary_conditions": [ { "name": "wall", "on": { "shape": "box" }, "condition": { "type": "dirichlet", "value": 0.0 } } ],
            "conductors": [
                { "name": "loop", "coil": "loop", "shapes": ["wire"], "direction": "positive", "kind": "stranded", "turns": 1 }
            ],
            "mesh": { "max_element_size": 0.004 }
        });
        let r = call(
            "field2d_extract_rl",
            &json!({ "template": "custom", "model": m.clone(), "bh_currents": [1.0, 10.0] }),
        )
        .unwrap();
        let b = built(m);
        let l = jouleon_fem2d::axisymmetric::axisymmetric_inductance_matrix(
            &b.axisymmetric_problem().unwrap(),
        )
        .unwrap()
        .l_h[0][0];
        let c = &r["inductance_curves"][0];
        for p in c["points"].as_array().unwrap() {
            for key in ["l_apparent_h", "l_differential_h"] {
                let v = p[key].as_f64().unwrap();
                assert!((v - l).abs() <= 1e-6 * l, "{key} {v} vs {l}");
            }
        }
    }

    #[test]
    fn custom_templates_reject_bad_input() {
        let err = |tool: &str, a: Value| call(tool, &a).unwrap_err();
        let e = err("field2d_extract_rl", json!({ "template": "custom" }));
        assert!(e.contains("model"), "{e}");
        let mut m = coax();
        m["shapes"][0]["radius"] = json!(5e-3);
        let e = err(
            "field2d_capacitance",
            json!({ "template": "custom", "geometry": {}, "model": m }),
        );
        assert!(e.starts_with("model:"), "{e}");
        let e = err(
            "field2d_extract_rl",
            json!({ "template": "custom", "model": coax(), "frequencies": [-1.0] }),
        );
        assert!(e.contains("frequency"), "{e}");
        let e = err(
            "field2d_extract_rl",
            json!({ "template": "custom", "model": coax(), "formulation": "axisymmetric" }),
        );
        assert!(e.contains("planar"), "{e}");
        let mut m = coax();
        m["electrodes"] = json!([]);
        let e = err(
            "field2d_capacitance",
            json!({ "template": "custom", "geometry": {}, "model": m }),
        );
        assert!(e.contains("electrode"), "{e}");
    }
}
