//! `magnetics_design`: the magnetics designer (V20-AI-01), JSON ↔
//! `jouleon_core::losses::magnetics_design`.
//!
//! Two input forms, both only mapping:
//!
//! - **project**: the buck inductor of a Jouleon project with `study.inductor.design`
//!   (`jouleon_io::evaluate_magnetics_design` / `jouleon_io::propose_magnetics_design`);
//! - **standalone**: a library core and material, a conductor and an excitation, mapped to
//!   `MagneticDesign` the same way `jouleon_io::magnetics_design_inputs` maps a project
//!   (μ_r and B_sat(T) of the library material unless overridden, copper ρ20 and α unless
//!   given), then `MagneticDesign::evaluate` / `propose_design` of the core.
//!
//! The core's result structs are returned as they serialise, with a `units` map.

use jouleon_core::losses::{
    propose_design, AirGap, BsatPoint, Conductor, DesignMaterial, DesignProposal, DesignTarget,
    Excitation, FieldSolverOverrides, MagneticDesign, MagneticDesignResult, WindingDesign,
    COPPER_RHO_20, COPPER_TC,
};
use serde_json::{json, Value};

use super::mission::count;
use super::{num, project_arg, project_schema};

/// Default and largest number of returned proposal candidates (count).
const DEFAULT_MAX_CANDIDATES: usize = 10;
const MAX_CANDIDATES: usize = 1_000;

/// Default saturation factor k of a proposal (B̂ < k·B_sat), dimensionless. A design margin
/// chosen by the user, not a material value.
const DEFAULT_K_SAT: f64 = 0.8;
/// Default gross fill-factor limit of a proposal, dimensionless (design margin).
const DEFAULT_FILL_LIMIT: f64 = 0.5;
/// Default largest number of turns tried by a proposal (count).
const DEFAULT_N_MAX: u32 = 100;

/// Description of `magnetics_design`.
pub(super) const DESCRIPTION: &str = "Magnetics designer for an inductor (gapped or ungapped \
     core, single winding). action evaluate: inductance from the reluctance model with \
     fringing, flux densities (B_peak, B_dc, B_ac), saturation margin against B_sat(T), core \
     loss (iGSE / Steinmetz), winding loss (Dowell F_R or the project's F_R table), McLyman \
     temperature rise. action propose: turns / air-gap proposal for an inductance target \
     l_target (H): every N up to n_max with B_peak < k_sat·B_sat and gross fill < fill_limit, \
     sorted by total loss (a proposal only; nothing is changed). Input forms: project (the buck \
     inductor of a Jouleon project with study.inductor.design; omit project to use the open \
     project; excitation = the buck operating point: triangle with I_dc = i_out, ripple \
     i_ripple, D = v_out/v_in, ambient = thermal.t_ambient) or standalone (core and material: \
     magnetic library ids, e.g. example-ee-core / example-toroid and example-ferrite; \
     conductor; turns and gap for evaluate; excitation: buck {v_in, v_out, i_out, f_sw, \
     i_ripple or l}, triangle or sine; t_ambient). Returns for evaluate \
     result {reluctance {r_core, r_gap, fringing_factor, l, a_l}, layout {layers, \
     turns_per_layer, porosity, a_cu, r_dc_20, fill_cu, fill_outer}, i_peak, i_rms, b_peak, \
     b_dc, b_ac, b_sat, saturation_margin, p_v_core, p_core, p_winding, p_total, r_dc, \
     f_r_fundamental, j_rms, delta_t, t, iterations} and units; for propose smallest_turns, \
     candidates [{turns, l_g, result}] (best first, at most max_candidates), candidates_total \
     and units. Units: H, A, T, W, W/m³, Ω, A/m², K, °C, m, Hz, 1/H.";

/// Input schema of `magnetics_design`.
pub(super) fn input_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "action": { "type": "string", "enum": ["evaluate", "propose"], "description": "evaluate the given design, or propose turns and gap for target.l_target", "default": "evaluate" },
            "project": project_schema(),
            "target": {
                "type": "object",
                "description": "action propose: requirements",
                "properties": {
                    "l_target": { "type": "number", "description": "Target inductance in H, > 0 (e.g. 22 µH = 0.000022)" },
                    "k_sat": { "type": "number", "description": "Saturation factor in 1, (0, 1]: B_peak < k_sat·B_sat(T)", "default": DEFAULT_K_SAT },
                    "fill_limit": { "type": "number", "description": "Limit of the gross window fill factor in 1, (0, 1]", "default": DEFAULT_FILL_LIMIT },
                    "n_max": { "type": "integer", "description": "Largest number of turns tried (count), >= 1", "default": DEFAULT_N_MAX, "minimum": 1 },
                    "gapped": { "type": "boolean", "description": "true: solve the air gap so that L = l_target; false: ungapped core, smallest N with L >= l_target", "default": true },
                    "t_ambient": { "type": "number", "description": "Ambient temperature in °C (default: the project's thermal.t_ambient, standalone: t_ambient)" }
                },
                "required": ["l_target"]
            },
            "core": { "type": "string", "description": "Standalone: magnetic core id of the library (example-ee-core, example-toroid)" },
            "material": { "type": "string", "description": "Standalone: magnetic material id of the library (e.g. example-ferrite)" },
            "mu_r": { "type": "number", "description": "Standalone: relative permeability in 1, >= 1 (overrides the library value)" },
            "b_sat": { "type": "array", "description": "Standalone: saturation flux density table B_sat(T) (overrides the library table)", "items": { "type": "object", "properties": { "t": { "type": "number", "description": "Core temperature in °C" }, "b_sat": { "type": "number", "description": "Saturation flux density in T, > 0" } }, "required": ["t", "b_sat"] } },
            "conductor": {
                "type": "object",
                "description": "Standalone: conductor of every turn, dimensions in m",
                "properties": {
                    "type": { "type": "string", "enum": ["round", "foil", "litz"], "description": "round {d, d_outer}; foil {thickness, width, insulation}; litz {strands, d_strand, d_outer}" },
                    "d": { "type": "number", "description": "round: bare copper diameter in m" },
                    "d_outer": { "type": "number", "description": "round, litz: outer diameter with insulation in m" },
                    "thickness": { "type": "number", "description": "foil: thickness in m" },
                    "width": { "type": "number", "description": "foil: width along the window height in m" },
                    "insulation": { "type": "number", "description": "foil: interlayer insulation thickness in m" },
                    "strands": { "type": "integer", "description": "litz: number of strands (count)" },
                    "d_strand": { "type": "number", "description": "litz: bare strand diameter in m" }
                },
                "required": ["type"]
            },
            "turns": { "type": "integer", "description": "Standalone, evaluate: number of turns (count), >= 1", "minimum": 1 },
            "gap": { "type": "number", "description": "Standalone, evaluate: total air gap l_g in m, >= 0", "default": 0.0 },
            "fringing": { "type": "boolean", "description": "Standalone: fringing factor of the gap on (true) or F = 1 (false)", "default": true },
            "layers": { "type": "integer", "description": "Standalone: number of layers (count); default from the window", "minimum": 1 },
            "porosity": { "type": "number", "description": "Standalone: Dowell porosity in 1, (0, 1]; default from the layout" },
            "rho_20": { "type": "number", "description": "Standalone: conductor resistivity at 20 °C in Ω·m (default copper)" },
            "alpha_t": { "type": "number", "description": "Standalone: temperature coefficient of the resistivity in K^-1 (default copper)" },
            "excitation": {
                "type": "object",
                "description": "Standalone: winding current",
                "properties": {
                    "type": { "type": "string", "enum": ["buck", "triangle", "sine"], "description": "buck {v_in, v_out, i_out, f_sw, i_ripple or l} (the buck inductor current in CCM, as a project's operating point); triangle {f, i_dc, delta_i, duty}; sine {f, i_dc, i_peak_ac}" },
                    "v_in": { "type": "number", "description": "buck: input voltage in V" },
                    "v_out": { "type": "number", "description": "buck: output voltage in V" },
                    "i_out": { "type": "number", "description": "buck: output (inductor DC) current in A" },
                    "f_sw": { "type": "number", "description": "buck: switching frequency in Hz" },
                    "i_ripple": { "type": "number", "description": "buck: peak-to-peak ripple in A (alternative: l)" },
                    "l": { "type": "number", "description": "buck: inductance in H for the ripple (alternative: i_ripple)" },
                    "f": { "type": "number", "description": "Frequency in Hz, > 0" },
                    "i_dc": { "type": "number", "description": "DC (mean) current in A" },
                    "delta_i": { "type": "number", "description": "triangle: peak-to-peak ripple in A, >= 0" },
                    "duty": { "type": "number", "description": "triangle: rise fraction D in 1, 0 < D < 1 (buck: v_out/v_in)" },
                    "i_peak_ac": { "type": "number", "description": "sine: AC peak current in A, >= 0" }
                },
                "required": ["type"]
            },
            "t_ambient": { "type": "number", "description": "Standalone: ambient temperature in °C" },
            "max_candidates": { "type": "integer", "description": "propose: largest number of candidates returned (count)", "default": DEFAULT_MAX_CANDIDATES, "minimum": 0, "maximum": MAX_CANDIDATES }
        }
    })
}

/// Units of the keys of a serialised `MagneticDesignResult`.
fn units() -> Value {
    json!({
        "r_core": "1/H", "r_gap": "1/H", "fringing_factor": "1", "l": "H", "a_l": "H",
        "layers": "1", "turns_per_layer": "1", "porosity": "1", "a_cu": "m²",
        "r_dc_20": "Ω", "fill_cu": "1", "fill_outer": "1", "i_peak": "A", "i_rms": "A",
        "b_peak": "T", "b_dc": "T", "b_ac": "T", "b_sat": "T", "saturation_margin": "1",
        "p_v_core": "W/m³", "p_core": "W", "p_winding": "W", "p_total": "W", "r_dc": "Ω",
        "f_r_fundamental": "1", "j_rms": "A/m²", "delta_t": "K", "t": "°C", "l_g": "m",
        "turns": "1", "iterations": "1"
    })
}

fn to_json<T: serde::Serialize>(v: &T) -> Result<Value, String> {
    serde_json::to_value(v).map_err(|e| format!("result: {e}"))
}

fn from_arg<T: serde::de::DeserializeOwned>(args: &Value, key: &str) -> Result<T, String> {
    let v = args
        .get(key)
        .ok_or_else(|| format!("missing object: {key}"))?;
    serde_json::from_value(v.clone()).map_err(|e| format!("{key}: {e}"))
}

/// The requirements of `action: propose`; `t_ambient` defaults to `t_default` (°C).
fn target(args: &Value, t_default: Option<f64>) -> Result<DesignTarget, String> {
    let t = args
        .get("target")
        .ok_or("action propose needs the object target {l_target in H}")?;
    let n_max = match t.get("n_max") {
        None => DEFAULT_N_MAX,
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("target.n_max must be a positive integer (count), got {v}"))?,
    };
    Ok(DesignTarget {
        l_target: num(t, "l_target", None).map_err(|e| format!("target: {e}"))?,
        k_sat: num(t, "k_sat", Some(DEFAULT_K_SAT))?,
        fill_limit: num(t, "fill_limit", Some(DEFAULT_FILL_LIMIT))?,
        n_max,
        gapped: t.get("gapped").and_then(Value::as_bool).unwrap_or(true),
        t_ambient: num(t, "t_ambient", t_default).map_err(|e| format!("target: {e}"))?,
    })
}

fn evaluate_json(r: &MagneticDesignResult) -> Result<Value, String> {
    Ok(json!({ "action": "evaluate", "result": to_json(r)?, "units": units() }))
}

fn proposal_json(p: &DesignProposal, max: usize) -> Result<Value, String> {
    let list: Vec<Value> = p
        .candidates
        .iter()
        .take(max)
        .map(to_json)
        .collect::<Result<_, _>>()?;
    Ok(json!({
        "action": "propose",
        "smallest_turns": p.smallest_turns,
        "candidates": list,
        "candidates_total": p.candidates.len(),
        "note": "proposal only: the project is not changed",
        "units": units(),
    }))
}

/// The standalone form's design (with `turns`, 1 for a proposal), excitation and ambient.
fn standalone(args: &Value, propose: bool) -> Result<(MagneticDesign, Excitation, f64), String> {
    let core_id = args
        .get("core")
        .and_then(Value::as_str)
        .ok_or("standalone form needs core (library core id)")?;
    let core = jouleon_library::find_magnetic_core(core_id)
        .ok_or_else(|| format!("core: unknown magnetic core \"{core_id}\""))?
        .core_geometry()
        .map_err(|e| format!("library: {e}"))?;
    let mat_id = args
        .get("material")
        .and_then(Value::as_str)
        .ok_or("standalone form needs material (library material id)")?;
    let m = jouleon_library::find_magnetic_material(mat_id)
        .ok_or_else(|| format!("material: unknown magnetic material \"{mat_id}\""))?;
    let b_sat: Vec<BsatPoint> = match args.get("b_sat") {
        Some(_) => from_arg(args, "b_sat")?,
        None if !m.b_sat.is_empty() => m.b_sat.clone(),
        None => {
            return Err(format!(
                "material \"{mat_id}\" has no B_sat table; give b_sat"
            ))
        }
    };
    let material = DesignMaterial {
        mu_r: match args.get("mu_r") {
            Some(_) => num(args, "mu_r", None)?,
            None => m
                .mu_r
                .ok_or_else(|| format!("material \"{mat_id}\" has no mu_r; give mu_r"))?,
        },
        b_sat,
        steinmetz: m.steinmetz_params().map_err(|e| format!("library: {e}"))?,
    };
    let conductor: Conductor = from_arg(args, "conductor")?;
    let int = |key: &str| -> Result<Option<u32>, String> {
        match args.get(key) {
            None => Ok(None),
            Some(v) => v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .map(Some)
                .ok_or_else(|| format!("{key} must be a positive integer (count), got {v}")),
        }
    };
    let turns = if propose {
        1
    } else {
        int("turns")?.ok_or("action evaluate needs turns (count)")?
    };
    let design = MagneticDesign {
        core,
        material,
        gap: AirGap {
            l_g: num(args, "gap", Some(0.0))?,
            fringing: args
                .get("fringing")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        },
        winding: WindingDesign {
            turns,
            conductor,
            layers: int("layers")?,
            porosity: args
                .get("porosity")
                .map(|_| num(args, "porosity", None))
                .transpose()?,
            rho_20: num(args, "rho_20", Some(COPPER_RHO_20))?,
            alpha_t: num(args, "alpha_t", Some(COPPER_TC))?,
        },
        overrides: FieldSolverOverrides::default(),
    };
    let excitation = excitation(args)?;
    let t_ambient = match (args.get("t_ambient"), propose) {
        (Some(_), _) => num(args, "t_ambient", None)?,
        (None, true) => f64::NAN, // taken from target.t_ambient (required then)
        (None, false) => return Err("standalone form needs t_ambient in °C".into()),
    };
    Ok((design, excitation, t_ambient))
}

/// The standalone excitation: `triangle` / `sine` as the core's `Excitation`, or `buck`, the
/// triangle of a buck operating point exactly as `jouleon_io::magnetics_design_inputs` maps a
/// project (`BuckOperatingPoint::from_ripple_or_inductance`, I_dc = i_out, ΔI = its ripple,
/// D = `BuckOperatingPoint::duty`).
fn excitation(args: &Value) -> Result<Excitation, String> {
    let e = args.get("excitation").ok_or("missing object: excitation")?;
    if e.get("type").and_then(Value::as_str) != Some("buck") {
        return from_arg(args, "excitation");
    }
    let n = |k: &str| num(e, k, None).map_err(|err| format!("excitation: {err}"));
    let opt = |k: &str| e.get(k).map(|_| n(k)).transpose();
    let op = jouleon_core::topology::BuckOperatingPoint::from_ripple_or_inductance(
        n("v_in")?,
        n("v_out")?,
        n("i_out")?,
        n("f_sw")?,
        opt("i_ripple")?,
        opt("l")?,
    )
    .map_err(|e| format!("excitation: {e}"))?;
    Ok(Excitation::Triangle {
        f: op.f_sw,
        i_dc: op.i_out,
        delta_i: op.i_ripple,
        duty: op.duty(),
    })
}

/// `magnetics_design`.
pub(super) fn magnetics_design(args: &Value) -> Result<Value, String> {
    let propose = match args.get("action").and_then(Value::as_str) {
        None | Some("evaluate") => false,
        Some("propose") => true,
        Some(other) => return Err(format!("action must be evaluate or propose, got {other:?}")),
    };
    let max = count(
        args,
        "max_candidates",
        DEFAULT_MAX_CANDIDATES,
        MAX_CANDIDATES,
    )?;
    let core_err = |e: jouleon_core::Error| e.to_string();
    if args.get("core").is_some() {
        let (design, excitation, t_a) = standalone(args, propose)?;
        if propose {
            let t_default = Some(t_a).filter(|t| t.is_finite());
            let tgt = target(args, t_default)?;
            let p = propose_design(
                &design.core,
                &design.material,
                &design.winding,
                design.gap.fringing,
                None,
                &excitation,
                &tgt,
            )
            .map_err(core_err)?;
            return proposal_json(&p, max);
        }
        let r = design.evaluate(&excitation, t_a).map_err(core_err)?;
        return evaluate_json(&r);
    }
    let doc = project_arg(args)?;
    if propose {
        let t_default = match &doc.project.thermal {
            jouleon_io::ThermalSetup::PerDevice { t_ambient, .. }
            | jouleon_io::ThermalSetup::SharedHeatsink { t_ambient, .. } => *t_ambient,
        };
        let tgt = target(args, Some(t_default))?;
        let p = jouleon_io::propose_magnetics_design(&doc, &tgt).map_err(|e| e.to_string())?;
        return proposal_json(&p, max);
    }
    let r = jouleon_io::evaluate_magnetics_design(&doc).map_err(|e| e.to_string())?;
    evaluate_json(&r)
}

#[cfg(test)]
mod tests {
    use crate::tools::call;
    use crate::tools::mission::tests::example;
    use jouleon_core::losses::{
        propose_design, AirGap, Conductor, DesignTarget, Excitation, FieldSolverOverrides,
        MagneticDesign, WindingDesign, COPPER_RHO_20, COPPER_TC,
    };
    use serde_json::{json, Value};

    fn standalone(action: &str) -> Value {
        json!({
            "action": action,
            "core": "example-ee-core",
            "material": "example-ferrite",
            "conductor": { "type": "round", "d": 0.0021, "d_outer": 0.0022 },
            "turns": 10, "gap": 0.00133,
            "excitation": { "type": "triangle", "f": 200000.0, "i_dc": 20.0, "delta_i": 4.0, "duty": 0.25 },
            "t_ambient": 40.0,
            "target": { "l_target": 22e-6 }
        })
    }

    fn core_design(turns: u32) -> (MagneticDesign, Excitation) {
        let design = MagneticDesign {
            core: jouleon_library::find_magnetic_core("example-ee-core")
                .unwrap()
                .core_geometry()
                .unwrap(),
            material: jouleon_library::find_magnetic_material("example-ferrite")
                .unwrap()
                .design_material()
                .unwrap(),
            gap: AirGap {
                l_g: 0.00133,
                fringing: true,
            },
            winding: WindingDesign {
                turns,
                conductor: Conductor::Round {
                    d: 0.0021,
                    d_outer: 0.0022,
                },
                layers: None,
                porosity: None,
                rho_20: COPPER_RHO_20,
                alpha_t: COPPER_TC,
            },
            overrides: FieldSolverOverrides::default(),
        };
        let ex = Excitation::Triangle {
            f: 200000.0,
            i_dc: 20.0,
            delta_i: 4.0,
            duty: 0.25,
        };
        (design, ex)
    }

    #[test]
    fn standalone_evaluate_passes_the_core_result_through() {
        let r = call("magnetics_design", &standalone("evaluate")).unwrap();
        let (d, ex) = core_design(10);
        let want = d.evaluate(&ex, 40.0).unwrap();
        assert_eq!(r["result"], serde_json::to_value(&want).unwrap());
        assert_eq!(r["units"]["b_peak"], json!("T"));
    }

    #[test]
    fn buck_excitation_maps_like_the_project_form() {
        // The project buck-inductor-design.jouleon (48 V → 12 V, 20 A, 4 A, 200 kHz, 40 °C)
        // gives the same design result as the standalone form with its buck operating point.
        let mut a = standalone("evaluate");
        a["excitation"] = json!({ "type": "buck", "v_in": 48.0, "v_out": 12.0, "i_out": 20.0, "f_sw": 200000.0, "i_ripple": 4.0 });
        let r = call("magnetics_design", &a).unwrap();
        let p = call(
            "magnetics_design",
            &json!({ "project": example("buck-inductor-design.jouleon") }),
        )
        .unwrap();
        assert_eq!(r["result"], p["result"]);
    }

    #[test]
    fn standalone_propose_passes_the_core_proposal_through() {
        let r = call("magnetics_design", &standalone("propose")).unwrap();
        let (d, ex) = core_design(1);
        let want = propose_design(
            &d.core,
            &d.material,
            &d.winding,
            true,
            None,
            &ex,
            &DesignTarget {
                l_target: 22e-6,
                k_sat: 0.8,
                fill_limit: 0.5,
                n_max: 100,
                gapped: true,
                t_ambient: 40.0,
            },
        )
        .unwrap();
        assert_eq!(r["smallest_turns"], json!(want.smallest_turns));
        assert_eq!(r["candidates_total"], json!(want.candidates.len()));
        assert_eq!(
            r["candidates"][0],
            serde_json::to_value(&want.candidates[0]).unwrap()
        );
    }

    #[test]
    fn project_form_passes_the_io_result_through() {
        let project = example("buck-inductor-design.jouleon");
        let doc = jouleon_io::ProjectDocument::from_json(&project.to_string()).unwrap();
        let r = call("magnetics_design", &json!({ "project": project })).unwrap();
        let want = jouleon_io::evaluate_magnetics_design(&doc).unwrap();
        assert_eq!(r["result"], serde_json::to_value(&want).unwrap());
        let p = call(
            "magnetics_design",
            &json!({ "project": project, "action": "propose", "target": { "l_target": 22e-6 }, "max_candidates": 2 }),
        )
        .unwrap();
        let tgt = DesignTarget {
            l_target: 22e-6,
            k_sat: 0.8,
            fill_limit: 0.5,
            n_max: 100,
            gapped: true,
            t_ambient: 40.0,
        };
        let want = jouleon_io::propose_magnetics_design(&doc, &tgt).unwrap();
        assert_eq!(p["smallest_turns"], json!(want.smallest_turns));
        assert!(p["candidates"].as_array().unwrap().len() <= 2);
        assert_eq!(p["candidates_total"], json!(want.candidates.len()));
    }

    #[test]
    fn magnetics_design_rejects_bad_input() {
        let err = |a: Value| call("magnetics_design", &a).unwrap_err();
        let e = err(json!({}));
        assert!(e.contains("project"), "{e}");
        let mut a = standalone("evaluate");
        a["core"] = json!("no-such-core");
        assert!(err(a).contains("no-such-core"));
        let mut a = standalone("evaluate");
        a.as_object_mut().unwrap().remove("turns");
        assert!(err(a).contains("turns"));
        let mut a = standalone("propose");
        a.as_object_mut().unwrap().remove("target");
        assert!(err(a).contains("target"));
        let mut a = standalone("evaluate");
        a["action"] = json!("design");
        assert!(err(a).contains("action"));
        let mut a = standalone("evaluate");
        a["excitation"]["duty"] = json!(1.5);
        let e = err(a);
        assert!(!e.is_empty());
        // A project without design inputs: the io error passes through.
        let e = err(json!({ "project": example("buck-optimizer.jouleon") }));
        assert!(e.contains("inductor"), "{e}");
    }
}
