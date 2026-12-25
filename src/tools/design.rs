//! `magnetics_design`: the magnetics designer (V20-AI-01), JSON ↔
//! `jouleon_core::losses::magnetics_design`.
//!
//! Two input forms, both only mapping:
//!
//! - **project**: the filter inductor of a Jouleon project (buck, half bridge, boost, full
//!   bridge, push-pull) with `study.inductor.design`
//!   (`jouleon_io::evaluate_magnetics_design` / `jouleon_io::propose_magnetics_design`);
//! - **standalone**: a library core and material, a conductor and an excitation, mapped to
//!   `MagneticDesign` the same way `jouleon_io::magnetics_design_inputs` maps a project
//!   (μ_r and B_sat(T) of the library material unless overridden, copper ρ20 and α unless
//!   given), then `MagneticDesign::evaluate` / `propose_design` of the core.
//!
//! The core's result structs are returned as they serialise, with a `units` map.

use jouleon_core::losses::{
    propose_design_with_limits, AirGap, BsatPoint, Conductor, DesignLimits, DesignMaterial,
    DesignProposal, DesignTarget, DesignWarning, Excitation, FieldSolverOverrides, MagneticDesign,
    MagneticDesignResult, SteinmetzFitRange, WindingDesign, COPPER_RHO_20, COPPER_TC,
};
use jouleon_core::topology::{BoostOperatingPoint, BuckOperatingPoint};
use serde_json::{json, Value};

use super::mission::count;
use super::{num, project_arg, project_schema, ResultWarnings};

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
     sorted by total loss (a proposal only; nothing is changed); limits.t_max (°C) rejects \
     candidates hotter than that. Validity warnings (B_peak above B_sat, DC bias, Steinmetz \
     fit range of the material, B_sat table, McLyman ΔT range) do not stop the calculation: \
     show them to the user. Input forms: project (the \
     filter inductor of a Jouleon project with study.inductor.design, for buck, half_bridge, \
     boost, full_bridge and push_pull; omit project to use the open \
     project; excitation = the triangular inductor current of the operating point, \
     ambient = thermal.t_ambient) or standalone (core and material: \
     magnetic library ids, magnetics-*: real parts, -e- materials for E cores; \
     conductor; turns and gap for evaluate; fringing defaults to off for a toroid core and \
     on otherwise; excitation: buck or boost {v_in, v_out, i_out, f_sw, \
     i_ripple or l}, triangle or sine; t_ambient). Returns library {core, material}: descriptions, tell the user the limits in them; for evaluate \
     result {reluctance {r_core, r_gap, fringing_factor, l, a_l}, layout {layers, \
     turns_per_layer, porosity, a_cu, r_dc_20, fill_cu, fill_outer}, i_peak, i_rms, b_peak, \
     b_dc, b_ac, b_sat, saturation_margin, p_v_core, p_core, p_winding, p_total, r_dc, \
     f_r_fundamental, j_rms, delta_t, t, iterations, warnings (structured)}, warnings (display \
     texts), warning_details (one object per loss-model warning in warnings, same order: code \
     plus the raw values with their unit in the key, e.g. {code: flux_density_above_saturation, \
     b_max_t, b_sat_t}; designer-only warnings have none) and units; for propose smallest_turns, \
     candidates [{turns, l_g, result, warnings, warning_details}] \
     (best first, at most max_candidates), candidates_total and units. Units: H, A, T, W, W/m³, Ω, A/m², K, °C, m, Hz, 1/H.";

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
            "core": { "type": "string", "description": "Standalone: magnetic core id of the library (an unknown id lists them)" },
            "material": { "type": "string", "description": "Standalone: magnetic material id of the library (an unknown id lists them)" },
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
            "mu_bias": {
                "type": "object",
                "description": "Standalone: permeability roll-off with the DC field strength (default: the library material's). rolloff {h_half in A/m, exponent}: mu = mu_r/(1 + (H/h_half)^exponent); table {h in A/m from 0, ratio in (0, 1] non-increasing}",
                "properties": {
                    "type": { "type": "string", "enum": ["rolloff", "table"], "description": "Roll-off form" },
                    "h_half": { "type": "number", "description": "rolloff: field strength in A/m where mu falls to mu_r/2, > 0" },
                    "exponent": { "type": "number", "description": "rolloff: exponent c in 1, > 0" },
                    "h": { "type": "array", "items": { "type": "number", "description": "Field strength in A/m" }, "description": "table: field strengths in A/m, strictly increasing, starting at 0" },
                    "ratio": { "type": "array", "items": { "type": "number", "description": "mu/mu_r in 1" }, "description": "table: mu/mu_r per field strength" }
                },
                "required": ["type"]
            },
            "steinmetz_t": {
                "type": "object",
                "description": "Standalone: core-loss temperature factor c_T = ct0 - ct1*T + ct2*T^2 (T in °C), multiplies the Steinmetz loss (default: the library material's)",
                "properties": {
                    "ct0": { "type": "number", "description": "Constant term in 1" },
                    "ct1": { "type": "number", "description": "Linear coefficient in K^-1" },
                    "ct2": { "type": "number", "description": "Quadratic coefficient in K^-2" }
                },
                "required": ["ct0", "ct1", "ct2"]
            },
            "turns": { "type": "integer", "description": "Standalone, evaluate: number of turns (count), >= 1", "minimum": 1 },
            "gap": { "type": "number", "description": "Standalone, evaluate: total air gap l_g in m, >= 0", "default": 0.0 },
            "fringing": { "type": "boolean", "description": "Standalone: fringing factor of the gap on (true) or F = 1 (false); default false for a toroid core, true otherwise" },
            "limits": {
                "type": "object",
                "description": "Further requirements and model ranges",
                "properties": {
                    "t_max": { "type": "number", "description": "action propose: highest allowed component temperature in °C (insulation class, ferrite limit); hotter candidates are rejected" },
                    "fit_range": {
                        "type": "object",
                        "description": "Standalone: Steinmetz fit range of the material for the warnings, every bound optional (default: the library material's; the project form uses the project's material)",
                        "properties": {
                            "f_min": { "type": "number", "description": "Lowest frequency in Hz" },
                            "f_max": { "type": "number", "description": "Highest frequency in Hz" },
                            "b_peak_min": { "type": "number", "description": "Lowest peak flux density in T" },
                            "b_peak_max": { "type": "number", "description": "Highest peak flux density in T" },
                            "t_min": { "type": "number", "description": "Lowest core temperature in °C" },
                            "t_max": { "type": "number", "description": "Highest core temperature in °C" }
                        }
                    }
                }
            },
            "layers": { "type": "integer", "description": "Standalone: number of layers (count); default from the window", "minimum": 1 },
            "porosity": { "type": "number", "description": "Standalone: Dowell porosity in 1, (0, 1]; default from the layout" },
            "rho_20": { "type": "number", "description": "Standalone: conductor resistivity at 20 °C in Ω·m (default copper)" },
            "alpha_t": { "type": "number", "description": "Standalone: temperature coefficient of the resistivity in K^-1 (default copper)" },
            "excitation": {
                "type": "object",
                "description": "Standalone: winding current",
                "properties": {
                    "type": { "type": "string", "enum": ["buck", "boost", "triangle", "sine", "triangle_dcm"], "description": "buck or boost {v_in, v_out, i_out, f_sw, i_ripple or l} (the inductor current in CCM, as a project's operating point); triangle {f, i_dc, delta_i, duty}; sine {f, i_dc, i_peak_ac}; triangle_dcm {f, i_peak, d_rise, d_fall} (discontinuous conduction: 0 → i_peak during d_rise·T, back to 0 during d_fall·T, then 0)" },
                    "v_in": { "type": "number", "description": "buck, boost: input voltage in V" },
                    "v_out": { "type": "number", "description": "buck, boost: output voltage in V" },
                    "i_out": { "type": "number", "description": "buck, boost: output current in A (boost inductor: i_out·v_out/v_in)" },
                    "f_sw": { "type": "number", "description": "buck, boost: switching frequency in Hz" },
                    "i_ripple": { "type": "number", "description": "buck, boost: peak-to-peak ripple in A (alternative: l)" },
                    "l": { "type": "number", "description": "buck, boost: inductance in H (alternative: i_ripple)" },
                    "f": { "type": "number", "description": "Frequency in Hz, > 0" },
                    "i_dc": { "type": "number", "description": "DC (mean) current in A" },
                    "delta_i": { "type": "number", "description": "triangle: peak-to-peak ripple in A, >= 0" },
                    "duty": { "type": "number", "description": "triangle: rise fraction D in 1, 0 < D < 1 (buck: v_out/v_in)" },
                    "i_peak_ac": { "type": "number", "description": "sine: AC peak current in A, >= 0" },
                    "i_peak": { "type": "number", "description": "triangle_dcm: peak current in A, >= 0" },
                    "d_rise": { "type": "number", "description": "triangle_dcm: rise fraction in 1, > 0" },
                    "d_fall": { "type": "number", "description": "triangle_dcm: fall fraction in 1, > 0, d_rise + d_fall <= 1" }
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
        "turns": "1", "iterations": "1", "l_dc": "H", "l_secant": "H", "h_dc": "A/m",
        "mu_ratio_peak": "1", "k_bias": "1", "c_t": "1"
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

/// A result's validity warnings: display texts (`jouleon_io::design_warning_message`) and the
/// `warning_details` of the wrapped loss-model warnings (`DesignWarning::Loss`, same order;
/// the designer's own warnings are text-only here and structured in `result.warnings`).
fn design_warnings(r: &MagneticDesignResult) -> ResultWarnings {
    let mut out = ResultWarnings::default();
    for w in &r.warnings {
        let loss = match w {
            DesignWarning::Loss { warning } => Some(warning),
            _ => None,
        };
        out.text_with_detail(jouleon_io::design_warning_message(w), loss);
    }
    out
}

fn evaluate_json(r: &MagneticDesignResult) -> Result<Value, String> {
    let mut out = json!({
        "action": "evaluate",
        "result": to_json(r)?,
        "units": units(),
    });
    design_warnings(r).insert_into(&mut out);
    Ok(out)
}

/// `limits` of the call: `t_max` in °C and the standalone `fit_range` (`None`: not given).
fn limits(args: &Value) -> Result<(Option<f64>, Option<SteinmetzFitRange>), String> {
    let Some(l) = args.get("limits") else {
        return Ok((None, None));
    };
    if !l.is_object() {
        return Err("limits must be an object {t_max, fit_range}".into());
    }
    let t_max = l
        .get("t_max")
        .map(|_| num(l, "t_max", None).map_err(|e| format!("limits: {e}")))
        .transpose()?;
    let fit = match l.get("fit_range") {
        None => None,
        Some(v) => {
            Some(serde_json::from_value(v.clone()).map_err(|e| format!("limits.fit_range: {e}"))?)
        }
    };
    Ok((t_max, fit))
}

fn proposal_json(p: &DesignProposal, max: usize) -> Result<Value, String> {
    let list: Vec<Value> = p
        .candidates
        .iter()
        .take(max)
        .map(|c| {
            let mut v = to_json(c)?;
            design_warnings(&c.result).insert_into(&mut v);
            Ok::<_, String>(v)
        })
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
///
/// The fit range is `limits.fit_range` or the library material's.
#[allow(clippy::type_complexity)]
fn standalone(
    args: &Value,
    propose: bool,
) -> Result<(MagneticDesign, Excitation, f64, Option<SteinmetzFitRange>), String> {
    let core_id = args
        .get("core")
        .and_then(Value::as_str)
        .ok_or("standalone form needs core (library core id)")?;
    let lib_core = jouleon_library::find_magnetic_core(core_id).ok_or_else(|| {
        format!(
            "core: unknown magnetic core \"{core_id}\"; library: {}",
            core_ids()
        )
    })?;
    let core = lib_core
        .core_geometry()
        .map_err(|e| format!("library: {e}"))?;
    let mat_id = args
        .get("material")
        .and_then(Value::as_str)
        .ok_or("standalone form needs material (library material id)")?;
    let m = jouleon_library::find_magnetic_material(mat_id).ok_or_else(|| {
        format!(
            "material: unknown magnetic material \"{mat_id}\"; library: {}",
            material_ids()
        )
    })?;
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
        mu_bias: match args.get("mu_bias") {
            Some(_) => Some(from_arg(args, "mu_bias")?),
            None => m.mu_bias.clone(),
        },
        steinmetz_t: match args.get("steinmetz_t") {
            Some(_) => Some(from_arg(args, "steinmetz_t")?),
            None => m.steinmetz_t,
        },
        bias_loss: m.bias_loss.clone(),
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
                .unwrap_or_else(|| lib_core.fringing_by_default()),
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
    let fit = match limits(args)?.1 {
        Some(f) => Some(f),
        None => Some(m.core_fit_range().map_err(|e| format!("library: {e}"))?),
    };
    Ok((design, excitation, t_ambient, fit))
}

/// `v` with the library's descriptions of the core and the material: they say where the data of a
/// real part come from and where the calculation does not fit.
fn with_library_notes(mut v: Value, core: Option<&str>, material: Option<&str>) -> Value {
    let core = core.and_then(jouleon_library::find_magnetic_core);
    let material = material.and_then(jouleon_library::find_magnetic_material);
    v["library"] = json!({
        "core": core.map(|c| c.description),
        "material": material.map(|m| m.description),
    });
    v
}

/// The ids of the library's magnetic cores for an error text.
fn core_ids() -> String {
    let ids: Vec<_> = jouleon_library::builtin_magnetic_cores()
        .into_iter()
        .map(|c| c.id)
        .collect();
    ids.join(", ")
}

/// The ids of the library's magnetic materials for an error text.
pub(super) fn material_ids() -> String {
    let ids: Vec<_> = jouleon_library::builtin_magnetic_materials()
        .into_iter()
        .map(|m| m.id)
        .collect();
    ids.join(", ")
}

/// The standalone excitation: `triangle` / `sine` as the core's `Excitation`, or `buck` /
/// `boost`, the triangle of the operating point exactly as
/// `jouleon_io::magnetics_design_inputs` maps a project (`from_ripple_or_inductance`; buck:
/// I_dc = i_out, ΔI = its ripple, D = `BuckOperatingPoint::duty`; boost:
/// `BoostOperatingPoint::inductor_waveform` in CCM).
fn excitation(args: &Value) -> Result<Excitation, String> {
    let e = args.get("excitation").ok_or("missing object: excitation")?;
    let boost = match e.get("type").and_then(Value::as_str) {
        Some("buck") => false,
        Some("boost") => true,
        _ => return from_arg(args, "excitation"),
    };
    let n = |k: &str| num(e, k, None).map_err(|err| format!("excitation: {err}"));
    let opt = |k: &str| e.get(k).map(|_| n(k)).transpose();
    let core = |e: jouleon_core::Error| format!("excitation: {e}");
    let (v_in, v_out, i_out) = (n("v_in")?, n("v_out")?, n("i_out")?);
    let (f_sw, i_ripple, l) = (n("f_sw")?, opt("i_ripple")?, opt("l")?);
    if boost {
        return BoostOperatingPoint::from_ripple_or_inductance(
            v_in, v_out, i_out, f_sw, i_ripple, l,
        )
        .and_then(|op| op.inductor_waveform(true))
        .map(|w| w.excitation)
        .map_err(core);
    }
    let op = BuckOperatingPoint::from_ripple_or_inductance(v_in, v_out, i_out, f_sw, i_ripple, l)
        .map_err(core)?;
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
    let (t_max, fit_arg) = limits(args)?;
    if t_max.is_some() && !propose {
        return Err("limits.t_max applies to action propose only".into());
    }
    if args.get("core").is_some() {
        let (design, excitation, t_a, fit) = standalone(args, propose)?;
        let id = |key: &str| args.get(key).and_then(Value::as_str);
        let (core, material) = (id("core"), id("material"));
        if propose {
            let t_default = Some(t_a).filter(|t| t.is_finite());
            let tgt = target(args, t_default)?;
            let p = propose_design_with_limits(
                &design.core,
                &design.material,
                &design.winding,
                design.gap.fringing,
                None,
                &excitation,
                &tgt,
                &DesignLimits {
                    t_max,
                    fit_range: fit,
                },
            )
            .map_err(core_err)?;
            return Ok(with_library_notes(proposal_json(&p, max)?, core, material));
        }
        let r = design
            .evaluate_with_fit_range(&excitation, t_a, fit.as_ref())
            .map_err(core_err)?;
        return Ok(with_library_notes(evaluate_json(&r)?, core, material));
    }
    if fit_arg.is_some() {
        return Err(
            "limits.fit_range is for the standalone form; a project uses its material's fit range"
                .into(),
        );
    }
    let doc = project_arg(args)?;
    let inductor = doc.project.study.inductor();
    let core = inductor
        .and_then(|i| i.design.as_ref())
        .map(|d| d.core.as_str());
    let material = inductor.and_then(|i| match &i.core {
        jouleon_io::CoreMaterial::Library { material } => Some(material.as_str()),
        _ => None,
    });
    if propose {
        let t_default = match &doc.project.thermal {
            jouleon_io::ThermalSetup::PerDevice { t_ambient, .. }
            | jouleon_io::ThermalSetup::SharedHeatsink { t_ambient, .. } => *t_ambient,
        };
        let tgt = target(args, Some(t_default))?;
        let p = jouleon_io::propose_magnetics_design_with_t_max(&doc, &tgt, t_max)
            .map_err(|e| e.to_string())?;
        return Ok(with_library_notes(proposal_json(&p, max)?, core, material));
    }
    let r = jouleon_io::evaluate_magnetics_design(&doc).map_err(|e| e.to_string())?;
    Ok(with_library_notes(evaluate_json(&r)?, core, material))
}

#[cfg(test)]
mod tests {
    use super::DesignWarning;
    use crate::tools::call;
    use crate::tools::mission::tests::example;
    use jouleon_core::losses::{
        propose_design_with_limits, AirGap, Conductor, DesignLimits, DesignTarget, Excitation,
        FieldSolverOverrides, MagneticDesign, SteinmetzFitRange, WindingDesign, COPPER_RHO_20,
        COPPER_TC,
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

    /// v2.12.0 review finding 3: the engineering display never shows a designer key with a
    /// unit other than the designer's own `units` table (`c_t`, `delta_t`, `k_bias`, …).
    #[test]
    fn engineering_display_agrees_with_the_units_table() {
        let table = json!({ "units": super::units() });
        let bad = crate::assistant::units::units_table_disagreements(&table);
        assert!(bad.is_empty(), "{bad:#?}");
        let r = call("magnetics_design", &standalone("evaluate")).unwrap();
        let bad = crate::assistant::units::units_table_disagreements(&r);
        assert!(bad.is_empty(), "{bad:#?}");
        // The keys of finding 5 are formatted with the table unit, not left raw.
        let shown = crate::assistant::units::engineering(&r);
        for key in ["b_dc", "b_sat", "b_ac", "p_core", "p_total", "r_dc", "l_dc"] {
            let raw = r["result"][key].as_f64().unwrap();
            let unit = r["units"][key].as_str().unwrap();
            let want = crate::assistant::units::format_engineering(raw, unit)
                .map_or_else(|| r["result"][key].clone(), Value::String);
            assert_eq!(shown["result"][key], want, "{key}");
        }
        assert!(shown["result"]["b_sat"].is_string(), "{}", shown["result"]);
    }

    #[test]
    fn standalone_evaluate_passes_the_core_result_through() {
        let r = call("magnetics_design", &standalone("evaluate")).unwrap();
        let (d, ex) = core_design(10);
        let want = d
            .evaluate_with_fit_range(&ex, 40.0, Some(&ferrite_fit()))
            .unwrap();
        assert_eq!(r["result"], serde_json::to_value(&want).unwrap());
        assert_eq!(r["units"]["b_peak"], json!("T"));
        let texts: Vec<String> = want
            .warnings
            .iter()
            .map(jouleon_io::design_warning_message)
            .collect();
        assert_eq!(r["warnings"], json!(texts));
        // warning_details (#170): the wrapped loss-model warnings, same order.
        let details: Vec<Value> = want
            .warnings
            .iter()
            .filter_map(|w| match w {
                DesignWarning::Loss { warning } => Some(jouleon_io::loss_warning_json(warning)),
                _ => None,
            })
            .collect();
        assert_eq!(r["warning_details"], json!(details));
    }

    /// The designer's own warnings (B_sat table, McLyman ΔT) are text-only; each wrapped
    /// loss-model warning has its structured entry.
    #[test]
    fn warning_details_hold_only_the_loss_warnings() {
        let mut a = standalone("evaluate");
        a["gap"] = json!(0.0);
        a["excitation"]["delta_i"] = json!(0.05);
        let r = call("magnetics_design", &a).unwrap();
        let w = r["result"]["warnings"].as_array().unwrap();
        let n_loss = w.iter().filter(|w| w["type"] == "loss").count();
        let d = r["warning_details"].as_array().unwrap();
        assert_eq!(d.len(), n_loss, "{r}");
        assert_eq!(r["warnings"].as_array().unwrap().len(), w.len());
        let sat = d
            .iter()
            .find(|d| d["code"] == "flux_density_above_saturation")
            .expect("saturation detail");
        // Same quantities as the result's B_peak = |B_dc| + B_ac and B_sat(T) (raw values).
        let close = |a: &Value, b: &Value| {
            let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            (a - b).abs() <= 1e-12 * b.abs()
        };
        assert!(close(&sat["b_max_t"], &r["result"]["b_peak"]), "{r}");
        assert!(close(&sat["b_sat_t"], &r["result"]["b_sat"]), "{r}");
    }

    fn ferrite_fit() -> SteinmetzFitRange {
        jouleon_library::find_magnetic_material("example-ferrite")
            .unwrap()
            .core_fit_range()
            .unwrap()
    }

    /// The library material's Steinmetz fit range is checked by default: at 2 MHz the
    /// operating point is above f_max of example-ferrite, which gives a warning text; an own
    /// fit range replaces it.
    #[test]
    fn standalone_warns_outside_the_fit_range() {
        let f_max = ferrite_fit().f_max.expect("example-ferrite states f_max");
        let mut a = standalone("evaluate");
        a["excitation"]["f"] = json!(2.0 * f_max);
        let r = call("magnetics_design", &a).unwrap();
        let w = r["warnings"].as_array().unwrap();
        assert!(
            w.iter().any(|w| w.as_str().unwrap().contains("fit range")),
            "{w:?}"
        );
        a["limits"] = json!({ "fit_range": { "f_max": 4.0 * f_max } });
        let r = call("magnetics_design", &a).unwrap();
        let w = r["warnings"].as_array().unwrap();
        assert!(
            !w.iter().any(|w| w.as_str().unwrap().contains("frequency")),
            "{w:?}"
        );
    }

    /// B = L·I/(N·A_e) above B_sat: the gapless EE core at 20 A DC saturates (small ripple, so
    /// the core loss stays finite) and the result says so in its warnings.
    #[test]
    fn saturation_is_a_warning_in_the_tool_result() {
        let mut a = standalone("evaluate");
        a["gap"] = json!(0.0);
        a["excitation"]["delta_i"] = json!(0.05);
        let r = call("magnetics_design", &a).unwrap();
        let b_peak = r["result"]["b_peak"].as_f64().unwrap();
        let b_sat = r["result"]["b_sat"].as_f64().unwrap();
        assert!(b_peak > b_sat, "{b_peak} {b_sat}");
        let w = r["warnings"].as_array().unwrap();
        assert!(
            w.iter()
                .any(|w| w.as_str().unwrap().contains("core saturates")),
            "{w:?}"
        );
    }

    #[test]
    fn toroid_fringing_is_off_by_default() {
        let mut a = standalone("evaluate");
        a["core"] = json!("example-toroid");
        a["gap"] = json!(0.0005);
        a["turns"] = json!(10);
        let r = call("magnetics_design", &a).unwrap();
        assert_eq!(r["result"]["reluctance"]["fringing_factor"], json!(1.0));
        a["fringing"] = json!(true);
        let r = call("magnetics_design", &a).unwrap();
        assert!(
            r["result"]["reluctance"]["fringing_factor"]
                .as_f64()
                .unwrap()
                > 1.0
        );
        let r = call("magnetics_design", &standalone("evaluate")).unwrap();
        assert!(
            r["result"]["reluctance"]["fringing_factor"]
                .as_f64()
                .unwrap()
                > 1.0
        );
    }

    /// limits.t_max rejects exactly the candidates hotter than it.
    #[test]
    fn propose_respects_t_max() {
        let all = call("magnetics_design", &standalone("propose")).unwrap();
        let temps: Vec<f64> = all["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["result"]["t"].as_f64().unwrap())
            .collect();
        assert!(temps.len() >= 2, "{temps:?}");
        let mut sorted = temps.clone();
        sorted.sort_by(f64::total_cmp);
        let t_max = (sorted[0] + sorted[sorted.len() - 1]) / 2.0;
        let mut a = standalone("propose");
        a["limits"] = json!({ "t_max": t_max });
        a["max_candidates"] = json!(1000);
        let r = call("magnetics_design", &a).unwrap();
        for c in r["candidates"].as_array().unwrap() {
            assert!(c["result"]["t"].as_f64().unwrap() <= t_max);
        }
        assert!(
            r["candidates_total"].as_u64().unwrap() < all["candidates_total"].as_u64().unwrap()
        );
        // t_max is a proposal requirement only.
        let mut a = standalone("evaluate");
        a["limits"] = json!({ "t_max": 100.0 });
        assert!(call("magnetics_design", &a)
            .unwrap_err()
            .contains("propose"));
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

    /// The boost of 400 V → 850 V, 11.76 A, 5 A ripple, 100 kHz: I_L = I_out·V_out/V_in and
    /// D = 1 − V_in/V_out, the same result as with that triangle.
    #[test]
    fn boost_excitation_is_the_input_inductor_current() {
        let mut a = standalone("evaluate");
        a["excitation"] = json!({ "type": "boost", "v_in": 400.0, "v_out": 850.0, "i_out": 11.76, "f_sw": 100e3, "i_ripple": 5.0 });
        let r = call("magnetics_design", &a).unwrap();
        a["excitation"] = json!({ "type": "triangle", "f": 100e3, "i_dc": 11.76 * 850.0 / 400.0, "delta_i": 5.0, "duty": 1.0 - 400.0 / 850.0 });
        let t = call("magnetics_design", &a).unwrap();
        for k in ["i_peak", "i_rms", "b_peak", "p_total"] {
            let (x, y) = (
                r["result"][k].as_f64().unwrap(),
                t["result"][k].as_f64().unwrap(),
            );
            assert!((x - y).abs() <= 1e-9 * y, "{k}: {x} {y}");
        }
    }

    #[test]
    fn standalone_propose_passes_the_core_proposal_through() {
        let r = call("magnetics_design", &standalone("propose")).unwrap();
        let (d, ex) = core_design(1);
        let want = propose_design_with_limits(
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
            &DesignLimits {
                t_max: None,
                fit_range: Some(ferrite_fit()),
            },
        )
        .unwrap();
        assert_eq!(r["smallest_turns"], json!(want.smallest_turns));
        assert_eq!(r["candidates_total"], json!(want.candidates.len()));
        let c0 = &want.candidates[0];
        assert_eq!(r["candidates"][0]["turns"], json!(c0.turns));
        assert_eq!(r["candidates"][0]["l_g"], json!(c0.l_g));
        assert_eq!(
            r["candidates"][0]["result"],
            serde_json::to_value(&c0.result).unwrap()
        );
        let texts: Vec<String> = c0
            .result
            .warnings
            .iter()
            .map(jouleon_io::design_warning_message)
            .collect();
        assert_eq!(r["candidates"][0]["warnings"], json!(texts));
        let n_loss = c0
            .result
            .warnings
            .iter()
            .filter(|w| matches!(w, DesignWarning::Loss { .. }))
            .count();
        assert_eq!(
            r["candidates"][0]["warning_details"]
                .as_array()
                .unwrap()
                .len(),
            n_loss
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
    fn unknown_library_ids_list_the_real_ones() {
        for (key, id) in [
            ("core", "magnetics-pq-50-50"),
            ("material", "magnetics-kool-mu-60"),
        ] {
            let mut a = standalone("evaluate");
            a[key] = json!("?");
            let e = call("magnetics_design", &a).unwrap_err();
            assert!(e.contains(id) && e.contains("example-"), "{e}");
        }
    }

    /// Powder toroid 0077894A7 (60µ, A_L = 75 nH ± 8 % in the catalogue) with 10 turns, 1 A.
    #[test]
    fn real_powder_core_has_the_catalogue_inductance() {
        let mut a = standalone("evaluate");
        a["core"] = json!("magnetics-toroid-27x15x11");
        a["material"] = json!("magnetics-kool-mu-60");
        a["gap"] = json!(0.0);
        a["excitation"] =
            json!({ "type": "triangle", "f": 100e3, "i_dc": 0.0, "delta_i": 1.0, "duty": 0.5 });
        let r = call("magnetics_design", &a).unwrap();
        let l = r["result"]["reluctance"]["l"].as_f64().unwrap();
        assert!((l / 75e-7 - 1.0).abs() < 0.08, "{l}");
        // The descriptions with the limits of the data reach the caller.
        a["core"] = json!("magnetics-e-8020-powder");
        a["material"] = json!("magnetics-kool-mu-e-60");
        let r = call("magnetics_design", &a).unwrap();
        let note = r["library"]["core"].as_str().unwrap();
        assert!(note.contains("too low"), "{note}");
        assert!(r["library"]["material"].as_str().unwrap().contains("Kool"));
    }

    /// A boost of 24 V → 48 V, 8 A, 4 A ripple: I_L = 16 A, so 18 A peak and √(16² + 4²/12) A
    /// RMS in the design; and the inductor counts in the project's balance.
    #[test]
    fn inductor_of_a_boost_project() {
        let mut project = example("buck-inductor-design.jouleon");
        project["study"]["type"] = json!("boost");
        project["study"]["operating_point"] =
            json!({ "v_in": 24.0, "v_out": 48.0, "i_out": 8.0, "i_ripple": 4.0, "f_sw": 200e3 });
        project["study"]
            .as_object_mut()
            .unwrap()
            .remove("schematic");
        let r = call("magnetics_design", &json!({ "project": project })).unwrap();
        let num = |v: &Value| v.as_f64().unwrap();
        assert!((num(&r["result"]["i_peak"]) - 18.0).abs() < 1e-9);
        assert!((num(&r["result"]["i_rms"]) - (256.0 + 16.0 / 12.0_f64).sqrt()).abs() < 1e-9);

        let with = call("evaluate_project", &json!({ "project": project })).unwrap();
        project["study"].as_object_mut().unwrap().remove("inductor");
        let without = call("evaluate_project", &json!({ "project": project })).unwrap();
        assert!(without["inductor"].is_null());
        let l = num(&with["inductor"]["p_core_w"]) + num(&with["inductor"]["p_winding_w"]);
        assert!(l > 0.0);
        let more = num(&with["total_loss_w"]) - num(&without["total_loss_w"]);
        assert!((more - l).abs() < 1e-9, "{more} {l}");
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
