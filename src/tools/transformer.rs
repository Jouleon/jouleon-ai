//! `transformer_design`: the multi-winding transformer designer (v2.10.0, #283), JSON ↔
//! `jouleon_io::evaluate_transformer`.
//!
//! Only mapping: the transformer section (the layout of a project file's `transformer`) is
//! read by `jouleon-io`, which resolves the library core and material; the design is
//! evaluated by `jouleon_core::losses::TransformerDesign::evaluate`.

use serde_json::{json, Value};

use super::project_arg;

/// Description of `transformer_design`.
pub(super) const DESCRIPTION: &str = "Evaluates a multi-winding transformer on a library core \
     and material: magnetising inductance l_m (H), leakage inductance l_leak (H, energy \
     integral over the winding build, or the override), peak flux density b_peak (T) and \
     saturation margin, core loss p_core (W, Steinmetz/iGSE with the c_T temperature factor), \
     winding loss per winding (W, Dowell per layer with the MMF ratio of the build, so \
     interleaving lowers it), total loss, temperature rise delta_t (K) and temperature t (°C) \
     from the core's thermal model, the layer MMFs and warnings. Input: transformer (the \
     layout of a project file's transformer section, see the schema) or a project that has \
     one; example: true returns the built-in example design (8:4 turns on example-ee-core, \
     100 kHz full bridge) evaluated. Current ratios are ideal and in phase (forward-type \
     converters, full and half bridge, push-pull); flyback transformers and litz wire are \
     not modelled (give an F_R table in overrides.ac_factor instead). Units: SI (m, H, T, W, \
     K, °C, A, V, Hz).";

/// Input schema of `transformer_design`.
pub(super) fn input_schema() -> Value {
    let conductor = json!({
        "type": "object",
        "description": "Conductor: round {d, d_outer} (m) or foil {thickness, width, insulation} (m)",
        "properties": {
            "type": { "type": "string", "enum": ["round", "foil"], "description": "Conductor form" },
            "d": { "type": "number", "description": "round: copper diameter in m" },
            "d_outer": { "type": "number", "description": "round: outer diameter with insulation in m" },
            "thickness": { "type": "number", "description": "foil: thickness in m" },
            "width": { "type": "number", "description": "foil: width in m" },
            "insulation": { "type": "number", "description": "foil: insulation between turns in m" }
        },
        "required": ["type"]
    });
    json!({
        "type": "object",
        "properties": {
            "transformer": {
                "type": "object",
                "description": "Transformer design (layout of the project file's transformer section)",
                "properties": {
                    "core": { "type": "string", "description": "Library core id (e.g. example-ee-core)" },
                    "material": { "type": "string", "description": "Library material id (e.g. example-ferrite)" },
                    "gap": { "type": "number", "description": "Total air gap in m, >= 0", "default": 0.0 },
                    "fringing": { "type": "boolean", "description": "McLyman fringing factor on the gap", "default": false },
                    "windings": { "type": "array", "description": "Windings; winding 0 is the primary", "items": { "type": "object", "properties": {
                        "turns": { "type": "integer", "description": "Turns (count), >= 1", "minimum": 1 },
                        "conductor": conductor,
                        "rho_20": { "type": "number", "description": "Resistivity at 20 °C in Ω·m (copper 1.724e-8)" },
                        "alpha_t": { "type": "number", "description": "Temperature coefficient in K^-1 (copper 0.00393)" },
                        "current_ratio": { "type": "number", "description": "Signed current I_k/I_0 in 1 (winding 0: 1); the ampere-turns must balance: sum turns·ratio = 0" }
                    }, "required": ["turns", "conductor", "rho_20", "alpha_t", "current_ratio"] } },
                    "sections": { "type": "array", "description": "Winding build from the core outwards (interleaving: P S P …)", "items": { "type": "object", "properties": {
                        "winding": { "type": "integer", "description": "Index into windings (count)", "minimum": 0 },
                        "turns": { "type": "integer", "description": "Turns of this section (count); the sections of a winding add up to its turns", "minimum": 1 },
                        "layers": { "type": "integer", "description": "Layers of this section (count)", "minimum": 1 },
                        "insulation": { "type": "number", "description": "Insulation after this section in m, >= 0" }
                    }, "required": ["winding", "turns", "layers", "insulation"] } },
                    "excitation": { "type": "object", "description": "sine {f Hz, v_rms V, i_rms A} or rectangular {f Hz, v V, i A, duty in (0, 1]} on winding 0", "properties": {
                        "type": { "type": "string", "enum": ["sine", "rectangular"], "description": "Waveform" },
                        "f": { "type": "number", "description": "Frequency in Hz, > 0" },
                        "v_rms": { "type": "number", "description": "sine: RMS voltage in V" },
                        "i_rms": { "type": "number", "description": "sine: RMS current of winding 0 in A" },
                        "v": { "type": "number", "description": "rectangular: voltage amplitude in V" },
                        "i": { "type": "number", "description": "rectangular: current amplitude of winding 0 in A" },
                        "duty": { "type": "number", "description": "rectangular: total on-fraction of the period in 1" }
                    }, "required": ["type", "f"] },
                    "overrides": { "type": "object", "description": "Values that replace the analytic models (e.g. from a 2D field simulation)", "properties": {
                        "ac_factor": { "type": "array", "description": "Per winding: null or an F_R table {frequencies in Hz, factors in 1}", "items": { "type": ["object", "null"] } },
                        "l_leak": { "type": "number", "description": "Leakage inductance in H referred to winding 0" }
                    } },
                    "t_ambient": { "type": "number", "description": "Ambient temperature in °C (default 25)" },
                    "steinmetz_t": { "type": "object", "description": "Core-loss temperature factor c_T = ct0 - ct1*T + ct2*T^2 (T in °C), overrides the material's", "properties": {
                        "ct0": { "type": "number", "description": "Constant term in 1" },
                        "ct1": { "type": "number", "description": "Linear coefficient in K^-1" },
                        "ct2": { "type": "number", "description": "Quadratic coefficient in K^-2" }
                    } }
                },
                "required": ["core", "material", "windings", "sections", "excitation"]
            },
            "project": super::project_schema(),
            "example": { "type": "boolean", "description": "Evaluate the built-in example design (returned as design)", "default": false }
        }
    })
}

/// `transformer_design`.
pub(super) fn transformer_design(args: &Value) -> Result<Value, String> {
    let example = args
        .get("example")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let given = [
        args.get("transformer").is_some(),
        args.get("project").is_some(),
        example,
    ]
    .iter()
    .filter(|&&b| b)
    .count();
    if given != 1 {
        return Err("give exactly one of transformer, project or example: true".into());
    }
    let doc = if args.get("project").is_some() {
        project_arg(args)?
    } else {
        let t = if example {
            jouleon_io::example_transformer()
        } else {
            serde_json::from_value::<jouleon_io::ProjectTransformer>(args["transformer"].clone())
                .map_err(|e| format!("transformer: {e}"))?
        };
        let mut t = t;
        if t.t_ambient.is_none() {
            t.t_ambient = Some(25.0);
        }
        let mut p = jouleon_io::template_default_project(jouleon_io::TemplateTopology::Buck);
        p.transformer = Some(t);
        jouleon_io::ProjectDocument::from(p)
    };
    let r = jouleon_io::evaluate_transformer(&doc).map_err(|e| e.to_string())?;
    let mut out = serde_json::to_value(&r).map_err(|e| format!("result: {e}"))?;
    if example {
        out["design"] =
            serde_json::to_value(&doc.project.transformer).map_err(|e| format!("design: {e}"))?;
    }
    out["units"] = json!({
        "l_m": "H", "l_leak": "H", "b_peak": "T", "b_sat": "T", "saturation_margin": "1",
        "p_v_core": "W/m³", "p_core": "W", "c_t": "1", "r_dc": "Ω", "i_rms": "A",
        "f_r_fundamental": "1", "p": "W", "p_winding": "W", "p_total": "W", "delta_t": "K",
        "t": "°C", "x": "m", "thickness": "m", "mmf_inner": "A", "mmf_outer": "A", "m": "1"
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use crate::tools::call;
    use serde_json::json;

    /// v2.12.0 review finding 3: `l_m`, `l_leak`, `c_t`, `delta_t` keep their table units in
    /// the engineering display.
    #[test]
    fn engineering_display_agrees_with_the_units_table() {
        let r = call("transformer_design", &json!({ "example": true })).unwrap();
        let bad = crate::assistant::units::units_table_disagreements(&r);
        assert!(bad.is_empty(), "{bad:#?}");
    }

    #[test]
    fn example_evaluates_and_its_design_round_trips() {
        let r = call("transformer_design", &json!({ "example": true })).unwrap();
        // L_m = μ0·μ_r·N²·A_e/l_e of the ungapped example (closed form).
        let l_m = 4e-7 * std::f64::consts::PI * 2000.0 * 64.0 * 83e-6 / 74e-3;
        let got = r["l_m"].as_f64().unwrap();
        assert!((got - l_m).abs() < 1e-3 * l_m, "{got} vs {l_m}");
        assert_eq!(r["windings"].as_array().unwrap().len(), 2);
        let again = call("transformer_design", &json!({ "transformer": r["design"] })).unwrap();
        assert_eq!(again["p_total"], r["p_total"]);
    }

    #[test]
    fn bad_input_is_an_error() {
        assert!(call("transformer_design", &json!({})).is_err());
        let r = call("transformer_design", &json!({ "example": true })).unwrap();
        let mut d = r["design"].clone();
        d["windings"][1]["current_ratio"] = json!(-1.0); // ampere-turns do not balance
        let e = call("transformer_design", &json!({ "transformer": d })).unwrap_err();
        assert!(e.contains("ampere") || e.contains("balance"), "{e}");
        let mut d = r["design"].clone();
        d["windings"][0]["conductor"] =
            json!({ "type": "litz", "strands": 10, "d_strand": 1e-4, "d_outer": 2e-3 });
        assert!(call("transformer_design", &json!({ "transformer": d })).is_err());
    }
}
