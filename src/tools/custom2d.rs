//! `template: "custom"` of `field2d_capacitance` and `field2d_extract_rl`: the free geometry
//! model (`model`) through the jouleon-fem2d builders (V12-AI-01). Only mapping: the
//! capacitance and inductance matrices, R' and Z' come from jouleon-fem2d.

use std::sync::OnceLock;

use jouleon_core::circuit::Control;
use jouleon_fem2d::axisymmetric::axisymmetric_inductance_matrix;
use jouleon_fem2d::custom::MaterialProperty;
use jouleon_fem2d::eddy::solve_eddy_current_observed;
use jouleon_fem2d::electrostatics::{
    axisymmetric_capacitance_matrix, axisymmetric_potential, capacitance_matrix, potential,
};
use jouleon_fem2d::magnetostatics::{coil_dc_resistance, inductance_matrix, vector_potential};
use jouleon_fem2d::nonlinear::{inductance_curve, inductance_curve_axisymmetric, NewtonOptions};
use jouleon_fem2d::probe::{
    probe_eddy, probe_electrostatic, probe_electrostatic_axisymmetric, probe_magnetostatic,
};
use jouleon_fem2d::{ModelKind, SolveProgress};
use serde_json::{json, Value};

use super::array;
use super::cancel;
use super::fem_input::{custom_model, points, shape_name};
use super::probe;

fn fem(e: jouleon_core::Error) -> String {
    format!("model: {e}")
}

/// Runs independent field solves side by side ([`jouleon_io::field::solve_all`]) and returns their
/// results in the order of `items`. The first error ends the other solves and is returned. Ends when
/// the tool call is cancelled.
fn solve_all<T: Sync>(
    items: &[T],
    solve: impl Fn(&T, &mut dyn FnMut(SolveProgress) -> Control) -> Result<Value, String> + Sync,
) -> Result<Vec<Value>, String> {
    let first_error = OnceLock::new();
    let solve_unless_failed = |item: &T, observer: &mut dyn FnMut(SolveProgress) -> Control| {
        if first_error.get().is_some() {
            return None;
        }
        let r = solve(item, &mut |p| match first_error.get() {
            Some(_) => Control::Stop,
            None => observer(p),
        });
        // Only the first one is kept: the next ones may come from the stop above.
        r.map_err(|e| first_error.set(e)).ok()
    };
    let results = jouleon_io::field::solve_all(items, solve_unless_failed, &mut cancel::observer())
        .ok_or_else(|| jouleon_core::Error::Cancelled.to_string())?;
    match first_error.into_inner() {
        Some(e) => Err(e),
        None => Ok(results.into_iter().flatten().collect()),
    }
}

/// `field2d_capacitance` with template custom: Maxwell capacitance matrix of the model's
/// non-ground electrodes, in electrode order. Planar models: per unit length
/// (c_matrix_f_per_m in F/m, energy_j_per_m in J/m). Axisymmetric models: whole bodies of
/// revolution (c_matrix_f in F, energy_j in J), points as r, z.
pub(super) fn capacitance(args: &Value) -> Result<Value, String> {
    let pts = points(args)?;
    let built = custom_model(args)?;
    let axisymmetric = matches!(built.kind(), ModelKind::Axisymmetric);
    let problem = if axisymmetric {
        built.axisymmetric_electrostatic_problem()
    } else {
        built.electrostatic_problem()
    }
    .map_err(fem)?;
    let c = if axisymmetric {
        axisymmetric_capacitance_matrix(&problem)
    } else {
        capacitance_matrix(&problem)
    }
    .map_err(fem)?;
    let names: Vec<&str> = built
        .model()
        .electrodes
        .iter()
        .filter(|e| !e.ground)
        .map(|e| e.name.as_str())
        .collect();
    let mut out = if axisymmetric {
        // Whole-body values: the solver integrates over 2π·r.
        json!({
            "model_kind": "axisymmetric",
            "c_matrix_f": c.c,
            "energy_j": c.energy_j_per_m,
        })
    } else {
        json!({
            "c_matrix_f_per_m": c.c,
            "energy_j_per_m": c.energy_j_per_m,
        })
    };
    out["electrodes"] = json!(names);
    out["vertices"] = json!(c.vertices);
    out["triangles"] = json!(c.triangles);
    if !pts.is_empty() {
        let v = probe::voltages(args, names.len(), built.electrode_voltages().to_vec())?;
        let name = |id| shape_name(&built, id);
        if axisymmetric {
            let phi = axisymmetric_potential(&problem, &v).map_err(fem)?;
            let probes = probe_electrostatic_axisymmetric(&problem, &phi, &pts).map_err(fem)?;
            out["points"] = probe::electric_axisymmetric_json(&probes, &name);
        } else {
            let phi = potential(&problem, &v).map_err(fem)?;
            let probes = probe_electrostatic(&problem, &phi, &pts).map_err(fem)?;
            out["points"] = probe::electric_json(&probes, &name);
        }
        out["voltages_v"] = json!(v);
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
            let curves = solve_all(
                &names.iter().enumerate().collect::<Vec<_>>(),
                |&(k, n), _| {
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
                },
            )?;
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
    // One eddy-current solve per frequency and coil, independent of each other.
    let solves: Vec<(f64, &String)> = frequencies
        .iter()
        .filter(|&&f| f > 0.0)
        .flat_map(|&f| names.iter().map(move |n| (f, n)))
        .collect();
    let mut harmonic = solve_all(&solves, |&(f, n), observer| {
        let problem = built.eddy_problem(n, f).map_err(fem)?;
        let s = solve_eddy_current_observed(&problem, observer).map_err(fem)?;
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
    })?
    .into_iter();
    let mut static_entry: Option<Value> = None;
    let mut results = Vec::with_capacity(frequencies.len());
    for &f in &frequencies {
        cancel::check()?;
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
        let coils: Vec<Value> = harmonic.by_ref().take(names.len()).collect();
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
        let curves = solve_all(
            &names.iter().enumerate().collect::<Vec<_>>(),
            |&(k, n), _| {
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
            },
        )?;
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
    use super::solve_all;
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
    fn the_first_error_ends_the_other_solves() {
        let started = std::sync::atomic::AtomicUsize::new(0);
        let items: Vec<usize> = (0..200).collect();
        let r = solve_all(&items, |&k, _| {
            started.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            std::thread::sleep(std::time::Duration::from_millis(1));
            if k == 3 {
                Err("model: k = 3".to_string())
            } else {
                Ok(json!(k))
            }
        });
        assert_eq!(r, Err("model: k = 3".to_string()));
        assert!(started.into_inner() < 100);
        let r = solve_all(&items, |&k, _| Ok(json!(k))).unwrap();
        assert_eq!(json!(r), json!(items));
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

    /// Half disc of radius ρ in the r–z plane (r ≥ 0, counter-clockwise, r = 0 exactly at the
    /// poles), 128 segments: a sphere of the axisymmetric model.
    fn half_disc(rho: f64) -> Value {
        let n = 128;
        let v: Vec<[f64; 2]> = (0..=n)
            .map(|k| {
                let th = std::f64::consts::PI * k as f64 / n as f64;
                let r = if k == 0 || k == n {
                    0.0
                } else {
                    rho * th.sin()
                };
                // From the south pole through r > 0 to the north pole.
                [r, -rho * th.cos()]
            })
            .collect();
        json!(v)
    }

    /// Concentric spheres a = 10 mm (electrode), b = 20 mm (ground), ε_r = 2 between them.
    fn spheres() -> Value {
        json!({
            "version": 1,
            "model_kind": { "kind": "axisymmetric" },
            "materials": [ { "name": "copper", "sigma": 5.8e7 }, { "name": "oil", "eps_r": 2.0 } ],
            "shapes": [
                { "name": "inner", "material": "copper", "type": "polygon", "vertices": half_disc(10e-3) },
                { "name": "gap", "material": "oil", "type": "polygon", "vertices": half_disc(20e-3) },
                { "name": "outer", "material": "copper", "type": "polygon", "vertices": half_disc(22e-3) }
            ],
            "electrodes": [
                { "name": "ball", "shapes": ["inner"], "voltage": 1.0 },
                { "name": "gnd", "shapes": ["outer"], "ground": true }
            ],
            "mesh": { "max_element_size": 1e-3 }
        })
    }

    #[test]
    fn custom_capacitance_of_an_axisymmetric_model_is_whole_body() {
        let r = call(
            "field2d_capacitance",
            &json!({ "template": "custom", "geometry": {}, "model": spheres(),
                     "points": [[0.0, 15e-3], [15e-3, 0.0]] }),
        )
        .unwrap();
        let b = built(spheres());
        let p = b.axisymmetric_electrostatic_problem().unwrap();
        let c = jouleon_fem2d::electrostatics::axisymmetric_capacitance_matrix(&p).unwrap();
        assert_eq!(r["model_kind"], json!("axisymmetric"));
        assert_eq!(r["c_matrix_f"], json!(c.c));
        assert_eq!(r["energy_j"], json!(c.energy_j_per_m));
        assert!(r.get("c_matrix_f_per_m").is_none());
        // Plausibility only (the convergence checks are in jouleon-fem2d): 4π·ε·a·b/(b − a).
        let exact = 4.0 * std::f64::consts::PI * 8.8541878128e-12 * 2.0 * 10e-3 * 20e-3 / 10e-3;
        assert!(
            (c.c[0][0] / exact - 1.0).abs() < 1e-2,
            "{} vs {exact}",
            c.c[0][0]
        );
        // Points as r, z; E_r vanishes on the axis, E is radial with V·a·b/((b − a)·ρ²).
        let pts = r["points"].as_array().unwrap();
        assert_eq!(pts[0]["r_m"], json!(0.0));
        assert_eq!(pts[0]["e_r_v_per_m"], json!(0.0));
        assert!(pts[0].get("x_m").is_none());
        let e = 10e-3 * 20e-3 / (10e-3 * 15e-3 * 15e-3);
        assert!((pts[0]["e_z_v_per_m"].as_f64().unwrap() / e - 1.0).abs() < 2e-2);
        assert!((pts[1]["e_r_v_per_m"].as_f64().unwrap() / e - 1.0).abs() < 2e-2);
        assert_eq!(pts[1]["shape"], json!("gap"));
        assert_eq!(r["voltages_v"], json!([1.0]));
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
