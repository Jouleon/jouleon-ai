//! `template: "custom"` of `field2d_capacitance` and `field2d_extract_rl`: the free geometry
//! model (`model`) through the jouleon-fem2d builders (V12-AI-01). Only mapping: the
//! capacitance and inductance matrices, R' and Z' come from jouleon-fem2d.

use jouleon_fem2d::axisymmetric::axisymmetric_inductance_matrix;
use jouleon_fem2d::custom::MaterialProperty;
use jouleon_fem2d::eddy::solve_eddy_current;
use jouleon_fem2d::electrostatics::capacitance_matrix;
use jouleon_fem2d::magnetostatics::{coil_dc_resistance, inductance_matrix};
use jouleon_fem2d::ModelKind;
use serde_json::{json, Value};

use super::array;
use super::fem_input::custom_model;

fn fem(e: jouleon_core::Error) -> String {
    format!("model: {e}")
}

/// `field2d_capacitance` with template custom: Maxwell capacitance matrix of the model's
/// non-ground electrodes (F/m), in electrode order.
pub(super) fn capacitance(args: &Value) -> Result<Value, String> {
    let built = custom_model(args)?;
    let c = capacitance_matrix(&built.electrostatic_problem().map_err(fem)?).map_err(fem)?;
    let names: Vec<&str> = built
        .model()
        .electrodes
        .iter()
        .filter(|e| !e.ground)
        .map(|e| e.name.as_str())
        .collect();
    Ok(json!({
        "c_matrix_f_per_m": c.c,
        "energy_j_per_m": c.energy_j_per_m,
        "electrodes": names,
        "vertices": c.vertices,
        "triangles": c.triangles,
    }))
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
    let built = custom_model(args)?;
    let names = built.coil_names().to_vec();
    let formulation = args.get("formulation").and_then(Value::as_str);
    if let ModelKind::Axisymmetric = built.kind() {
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
        return Ok(json!({
            "results": vec![entry; frequencies.len()],
            "coils": names,
            "length_z_m": Value::Null,
            "vertices": r.vertices,
            "triangles": r.triangles,
        }));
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
                let l =
                    inductance_matrix(&built.magnetostatic_problem().map_err(fem)?).map_err(fem)?;
                let coils: Vec<Value> = built
                    .coils()
                    .iter()
                    .zip(&names)
                    .enumerate()
                    .map(|(k, (c, n))| {
                        let r = coil_dc_resistance(built.mesh(), c, &sigma).ok();
                        json!({ "name": n, "r_ohm_per_m": r, "l_h_per_m": l.l[k][k] })
                    })
                    .collect();
                static_entry = Some(json!({
                    "f_hz": 0.0,
                    "l_matrix_h_per_m": l.l,
                    "r_ohm_per_m": coils[0]["r_ohm_per_m"],
                    "l_h_per_m": l.l[0][0],
                    "coils": coils,
                }));
            }
            results.push(static_entry.clone().unwrap_or(Value::Null));
            continue;
        }
        let coils = names
            .iter()
            .map(|n| {
                let s = solve_eddy_current(&built.eddy_problem(n, f).map_err(fem)?).map_err(fem)?;
                Ok(json!({
                    "name": n,
                    "r_ohm_per_m": s.r_ohm_per_m,
                    "l_h_per_m": s.l_h_per_m,
                    "z_re_ohm_per_m": s.z_ohm_per_m.re,
                    "z_im_ohm_per_m": s.z_ohm_per_m.im,
                }))
            })
            .collect::<Result<Vec<Value>, String>>()?;
        if coils.is_empty() {
            return Err("model: the model has no conductors".into());
        }
        results.push(json!({
            "f_hz": f,
            "r_ohm_per_m": coils[0]["r_ohm_per_m"],
            "l_h_per_m": coils[0]["l_h_per_m"],
            "z_re_ohm_per_m": coils[0]["z_re_ohm_per_m"],
            "z_im_ohm_per_m": coils[0]["z_im_ohm_per_m"],
            "coils": coils,
        }));
    }
    Ok(json!({
        "results": results,
        "coils": names,
        "length_z_m": length_z,
        "vertices": built.mesh().vertices.len(),
        "triangles": built.mesh().triangles.len(),
    }))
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
