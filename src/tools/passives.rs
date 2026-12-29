//! `lc_from_parameters` and `converter_filter_design`: inductances and capacitances from model
//! parameters and from converter ripple targets (jouleon-core #4, core 3.1.0). Only mapping:
//! every number comes from `jouleon_core::passives` and the operating-point methods of
//! `jouleon_core::topology` (module `topology::filter`).

use jouleon_core::passives::{
    coax_capacitance, coax_inductance, esr_from_dissipation_factor, inductance_from_al,
    round_wire_inductance, turns_from_al, wire_pair_inductance, CurrentDistribution,
    DcBiasDerating, MagneticPath, Microstrip, PlateCapacitor, TurnsForInductance,
};
use jouleon_core::topology::{
    BoostOperatingPoint, BuckOperatingPoint, FlybackMode, FlybackOperatingPoint,
    FullBridgeOperatingPoint, PushPullOperatingPoint,
};
use serde_json::{json, Map, Value};

use super::{core_error, num};

/// Models of `lc_from_parameters`.
pub(super) const LC_MODELS: &[&str] = &[
    "core",
    "inductance_factor",
    "round_wire",
    "wire_pair",
    "coax",
    "microstrip",
    "plate",
    "dc_bias",
];

/// Topologies of `converter_filter_design`.
pub(super) const FILTER_TOPOLOGIES: &[&str] =
    &["buck", "boost", "flyback", "push_pull", "full_bridge"];

/// Description of `lc_from_parameters`.
pub(super) const LC_DESCRIPTION: &str = "Inductance (H) or capacitance (F) of a component from \
     its physical parameters (closed forms of jouleon-core, each with its range of validity). \
     model: core = winding on a core with an air gap (a_e in m², l_e in m, mu_r, total gap l_g \
     in m, optional fringing_window in m for McLyman's fringing factor; turns gives l_h, \
     target_l alone gives the turns for it, turns and target_l give the gap l_g_m for it); \
     inductance_factor = A_L·N² (a_l in H, turns; or target_l for the turns); round_wire \
     (length, radius in m; partial self-inductance, length ≥ 10·radius); wire_pair (length, \
     radius, centre spacing in m; loop inductance); coax (length, r_inner, r_outer in m; l_h, \
     plus c_f with eps_r); microstrip = PCB trace above a plane (width, height of the \
     substrate, length in m, eps_r; l_h, c_f, z0_ohm, eps_eff); plate = plate or MLCC \
     capacitor (area in m², gap = dielectric thickness in m, eps_r, layers); dc_bias = class-2 \
     ceramic at a DC voltage (c_nominal in F, v_dc in V, table derating_v in V and \
     derating_ratio C/C_nominal). current: uniform (low frequency, default) or surface (skin \
     effect, no internal inductance). For a capacitance, tan_delta with f (Hz) also gives \
     esr_ohm = tan δ/(2π·f·C). Returns the value with its unit in the key: l_h, c_f, l_g_m, \
     turns (integer, rounded up) with turns_exact and the inductance l_h at those turns. \
     Units: m, m², H, F, V, Hz, Ω.";

/// Description of `converter_filter_design`.
pub(super) const FILTER_DESCRIPTION: &str = "Size the filter of a DC-DC converter: the \
     inductance (H) for a current ripple and the output capacitance (F) for a voltage ripple, \
     or the ripples of given L and C (ideal components, CCM ripple formulas of jouleon-core, \
     e.g. buck L = (v_in - v_out)·D/(ΔI·f_sw), C = ΔI/(8·f_sw·ΔV)). topology: buck, boost \
     (synchronous rectifier unless synchronous = false), flyback (l = magnetizing inductance \
     referred to the primary, turns ratio n = N_p/N_s, leakage l_lk with clamp voltage \
     v_clamp), push_pull and full_bridge (l = output inductor; n, full bridge leakage l_lk). \
     Inductor: give the peak-to-peak ripple i_ripple (A) or ripple_ratio (ΔI over the \
     inductor DC current, e.g. 0.3; not for flyback) to get l_h, or the inductance l (H) to \
     get i_ripple_a. Capacitor: give delta_v (peak-to-peak output ripple in V) to get \
     c_out_f, or c_out (F) to get delta_v_v. Also returns duty and, for buck, boost and \
     flyback, l_crit_h (the inductance at the CCM/DCM boundary at this load: below it the \
     converter runs in DCM) and ccm. Units: V, A, H, F, Hz.";

/// Input schema of `lc_from_parameters`.
pub(super) fn lc_schema() -> Value {
    let length = |what: &str| json!({ "type": "number", "description": what });
    json!({
        "type": "object",
        "properties": {
            "model": { "type": "string", "enum": LC_MODELS, "description": "Which closed form (see the tool description)" },
            "turns": { "type": "integer", "minimum": 1, "description": "Number of turns, count (core, inductance_factor)" },
            "target_l": { "type": "number", "description": "Target inductance in H (> 0); core, inductance_factor: turns or gap for it" },
            "a_e": length("Effective core cross-section A_e in m² (core)"),
            "l_e": length("Effective magnetic path length l_e in m (core)"),
            "mu_r": { "type": "number", "description": "Initial relative permeability of the core material, dimensionless (core)" },
            "l_g": length("Total air gap along the path in m (core; default 0)"),
            "fringing_window": length("Window height of the gapped leg in m for the fringing factor (core; default none: no fringing)"),
            "a_l": length("Inductance factor A_L in H per turn squared (inductance_factor)"),
            "length": length("Conductor or line length in m (round_wire, wire_pair, coax, microstrip)"),
            "radius": length("Wire radius in m (round_wire, wire_pair)"),
            "spacing": length("Centre-to-centre spacing in m (wire_pair, > 2·radius)"),
            "r_inner": length("Radius of the inner conductor in m (coax)"),
            "r_outer": length("Inner radius of the shield in m (coax)"),
            "current": { "type": "string", "enum": ["uniform", "surface"], "description": "Current distribution: uniform (default) or surface (skin effect); round_wire, wire_pair, coax" },
            "width": length("Trace width in m (microstrip)"),
            "height": length("Substrate thickness between trace and plane in m (microstrip)"),
            "eps_r": { "type": "number", "description": "Relative permittivity of the dielectric, dimensionless (coax, microstrip, plate)" },
            "area": length("Electrode overlap area in m² (plate)"),
            "gap": length("Dielectric thickness of one layer in m (plate)"),
            "layers": { "type": "integer", "minimum": 1, "description": "Number of dielectric layers in parallel, count (plate, default 1)" },
            "c_nominal": length("Nominal capacitance at 0 V in F (dc_bias)"),
            "v_dc": length("DC voltage across the capacitor in V (dc_bias)"),
            "derating_v": { "type": "array", "description": "DC voltages of the derating table in V, from 0, increasing (dc_bias)", "items": { "type": "number", "description": "Voltage in V" } },
            "derating_ratio": { "type": "array", "description": "C(V)/C_nominal at derating_v, dimensionless (dc_bias)", "items": { "type": "number", "description": "Capacitance ratio, dimensionless" } },
            "tan_delta": { "type": "number", "description": "Dissipation factor tan δ, dimensionless; with f gives esr_ohm (capacitances)" },
            "f": length("Frequency of tan_delta in Hz")
        },
        "required": ["model"]
    })
}

/// Input schema of `converter_filter_design`.
pub(super) fn filter_schema() -> Value {
    let n = |what: &str| json!({ "type": "number", "description": what });
    json!({
        "type": "object",
        "properties": {
            "topology": { "type": "string", "enum": FILTER_TOPOLOGIES, "description": "Converter topology" },
            "v_in": n("Input voltage in V"),
            "v_out": n("Output voltage in V"),
            "i_out": n("Output (load) current in A"),
            "f_sw": n("Switching frequency in Hz (of each switch for push_pull and full_bridge)"),
            "i_ripple": n("Target peak-to-peak inductor ripple in A (> 0); gives l_h"),
            "ripple_ratio": n("Target ripple as ΔI over the inductor DC current, dimensionless (e.g. 0.3); alternative to i_ripple, not for flyback"),
            "l": n("Given inductance in H (flyback: magnetizing inductance referred to the primary); gives i_ripple_a"),
            "delta_v": n("Target peak-to-peak output voltage ripple in V (> 0); gives c_out_f"),
            "c_out": n("Given output capacitance in F; gives delta_v_v"),
            "n": n("Turns ratio N_p/N_s, dimensionless (flyback, push_pull, full_bridge)"),
            "l_lk": n("Leakage inductance referred to the primary in H (flyback, full_bridge; default 0)"),
            "v_clamp": n("Clamp voltage of the RCD clamp in V (flyback with l_lk > 0)"),
            "synchronous": { "type": "boolean", "description": "Boost: synchronous rectifier (default true) or diode" }
        },
        "required": ["topology", "v_in", "v_out", "i_out", "f_sw"]
    })
}

/// Optional number `key`; an error if present but not a number.
fn opt(args: &Value, key: &str) -> Result<Option<f64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("{key} must be a number, got {v}")),
    }
}

/// Optional count `key` (integer ≥ 1).
fn opt_count(args: &Value, key: &str) -> Result<Option<u32>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n >= 1)
            .map(Some)
            .ok_or_else(|| format!("{key} must be an integer ≥ 1, got {v}")),
    }
}

fn current(args: &Value) -> Result<CurrentDistribution, String> {
    match args.get("current").and_then(Value::as_str) {
        None | Some("uniform") => Ok(CurrentDistribution::Uniform),
        Some("surface") => Ok(CurrentDistribution::Surface),
        Some(other) => Err(format!("current must be uniform or surface, got {other}")),
    }
}

fn numbers(args: &Value, key: &str) -> Result<Vec<f64>, String> {
    args.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing array: {key}"))?
        .iter()
        .map(|v| {
            v.as_f64()
                .ok_or_else(|| format!("{key} must hold numbers, got {v}"))
        })
        .collect()
}

fn err(e: jouleon_core::Error) -> String {
    core_error(e, &[])
}

fn turns_json(out: &mut Map<String, Value>, t: &TurnsForInductance) {
    out.insert("turns".into(), json!(t.turns));
    out.insert("turns_exact".into(), json!(t.exact));
    out.insert("l_h".into(), json!(t.inductance));
}

/// `lc_from_parameters` (see [`LC_DESCRIPTION`]).
pub(super) fn lc_from_parameters(args: &Value) -> Result<Value, String> {
    let model = args
        .get("model")
        .and_then(Value::as_str)
        .ok_or("missing string: model")?;
    let mut out = Map::new();
    out.insert("model".into(), json!(model));
    let mut capacitance = None;
    match model {
        "core" => {
            let path = MagneticPath {
                a_e: num(args, "a_e", None)?,
                l_e: num(args, "l_e", None)?,
                mu_r: num(args, "mu_r", None)?,
                l_g: num(args, "l_g", Some(0.0))?,
                fringing_window: opt(args, "fringing_window")?,
            };
            path.validate().map_err(err)?;
            out.insert(
                "fringing_factor".into(),
                json!(path.fringing_factor().map_err(err)?),
            );
            out.insert(
                "a_l_h".into(),
                json!(path.inductance_factor().map_err(err)?),
            );
            match (opt_count(args, "turns")?, opt(args, "target_l")?) {
                (Some(turns), None) => {
                    out.insert("l_h".into(), json!(path.inductance(turns).map_err(err)?));
                }
                (None, Some(l)) => {
                    turns_json(&mut out, &path.turns_for_inductance(l).map_err(err)?)
                }
                (Some(turns), Some(l)) => {
                    out.insert(
                        "l_with_l_g_h".into(),
                        json!(path.inductance(turns).map_err(err)?),
                    );
                    out.insert(
                        "l_g_m".into(),
                        json!(path.gap_for_inductance(turns, l).map_err(err)?),
                    );
                }
                (None, None) => return Err("core: give turns, target_l or both".into()),
            }
        }
        "inductance_factor" => {
            let a_l = num(args, "a_l", None)?;
            match (opt_count(args, "turns")?, opt(args, "target_l")?) {
                (Some(turns), _) => {
                    out.insert(
                        "l_h".into(),
                        json!(inductance_from_al(a_l, turns).map_err(err)?),
                    );
                }
                (None, Some(l)) => turns_json(&mut out, &turns_from_al(a_l, l).map_err(err)?),
                (None, None) => return Err("inductance_factor: give turns or target_l".into()),
            }
        }
        "round_wire" => {
            let l = round_wire_inductance(
                num(args, "length", None)?,
                num(args, "radius", None)?,
                current(args)?,
            )
            .map_err(err)?;
            out.insert("l_h".into(), json!(l));
        }
        "wire_pair" => {
            let l = wire_pair_inductance(
                num(args, "length", None)?,
                num(args, "radius", None)?,
                num(args, "spacing", None)?,
                current(args)?,
            )
            .map_err(err)?;
            out.insert("l_h".into(), json!(l));
        }
        "coax" => {
            let (length, r_i, r_o) = (
                num(args, "length", None)?,
                num(args, "r_inner", None)?,
                num(args, "r_outer", None)?,
            );
            let l = coax_inductance(length, r_i, r_o, current(args)?).map_err(err)?;
            out.insert("l_h".into(), json!(l));
            if let Some(eps_r) = opt(args, "eps_r")? {
                capacitance = Some(coax_capacitance(length, r_i, r_o, eps_r).map_err(err)?);
            }
        }
        "microstrip" => {
            let strip = Microstrip {
                width: num(args, "width", None)?,
                height: num(args, "height", None)?,
                eps_r: num(args, "eps_r", None)?,
            };
            let length = num(args, "length", None)?;
            out.insert("l_h".into(), json!(strip.inductance(length).map_err(err)?));
            out.insert("z0_ohm".into(), json!(strip.z0().map_err(err)?));
            out.insert("eps_eff".into(), json!(strip.eps_eff().map_err(err)?));
            capacitance = Some(strip.capacitance(length).map_err(err)?);
        }
        "plate" => {
            let plate = PlateCapacitor {
                area: num(args, "area", None)?,
                gap: num(args, "gap", None)?,
                eps_r: num(args, "eps_r", None)?,
                layers: opt_count(args, "layers")?.unwrap_or(1),
            };
            capacitance = Some(plate.capacitance().map_err(err)?);
        }
        "dc_bias" => {
            let derating = DcBiasDerating {
                v: numbers(args, "derating_v")?,
                ratio: numbers(args, "derating_ratio")?,
            };
            let v_dc = num(args, "v_dc", None)?;
            out.insert("ratio".into(), json!(derating.ratio_at(v_dc).map_err(err)?));
            capacitance = Some(
                derating
                    .capacitance(num(args, "c_nominal", None)?, v_dc)
                    .map_err(err)?,
            );
        }
        other => {
            return Err(format!(
                "unknown model: {other} (one of {})",
                LC_MODELS.join(", ")
            ))
        }
    }
    if let Some(c) = capacitance {
        out.insert("c_f".into(), json!(c));
        if let Some(tan_delta) = opt(args, "tan_delta")? {
            let f = num(args, "f", None).map_err(|_| "tan_delta needs f (Hz)".to_string())?;
            out.insert(
                "esr_ohm".into(),
                json!(esr_from_dissipation_factor(tan_delta, f, c).map_err(err)?),
            );
        }
    }
    Ok(Value::Object(out))
}

/// The inductor ripple target of `converter_filter_design`: `i_ripple` or `ripple_ratio` times
/// the inductor DC current `i_dc` (A); `None` when neither is given.
fn ripple_target(args: &Value, i_dc: Option<f64>) -> Result<Option<f64>, String> {
    match (opt(args, "i_ripple")?, opt(args, "ripple_ratio")?) {
        (Some(_), Some(_)) => Err("give i_ripple or ripple_ratio, not both".into()),
        (Some(di), None) => Ok(Some(di)),
        (None, Some(r)) => {
            let i_dc =
                i_dc.ok_or("ripple_ratio is not defined for this topology: give i_ripple")?;
            Ok(Some(r * i_dc))
        }
        (None, None) => Ok(None),
    }
}

/// Output capacitor of an operating point: `(C for delta_v, ΔV for c_out)`, each when its
/// input is given.
type CapacitorFn = dyn Fn(Option<f64>, Option<f64>) -> Result<(Option<f64>, Option<f64>), String>;

/// `converter_filter_design` (see [`FILTER_DESCRIPTION`]).
pub(super) fn converter_filter_design(args: &Value) -> Result<Value, String> {
    let topology = args
        .get("topology")
        .and_then(Value::as_str)
        .ok_or("missing string: topology")?;
    let (v_in, v_out, i_out, f_sw) = (
        num(args, "v_in", None)?,
        num(args, "v_out", None)?,
        num(args, "i_out", None)?,
        num(args, "f_sw", None)?,
    );
    let l = opt(args, "l")?;
    let (delta_v, c_out) = (opt(args, "delta_v")?, opt(args, "c_out")?);
    if delta_v.is_some() && c_out.is_some() {
        return Err("give delta_v or c_out, not both".into());
    }
    let mut out = Map::new();
    out.insert("topology".into(), json!(topology));
    // Each arm fills `out` with the inductor values and sets `cap` over its operating point.
    let both = |di: Option<f64>| -> Result<(), String> {
        if di.is_some() && l.is_some() {
            Err("give the ripple (i_ripple or ripple_ratio) or the inductance l, not both".into())
        } else if di.is_none() && l.is_none() {
            Err("give the ripple (i_ripple or ripple_ratio) or the inductance l".into())
        } else {
            Ok(())
        }
    };
    let cap: Box<CapacitorFn>;
    match topology {
        "buck" => {
            let di = ripple_target(args, Some(i_out))?;
            both(di)?;
            let op = BuckOperatingPoint::from_ripple_or_inductance(v_in, v_out, i_out, f_sw, di, l)
                .map_err(err)?;
            out.insert("duty".into(), json!(op.duty()));
            out.insert(
                "l_h".into(),
                json!(l.map_or_else(|| op.inductance().map_err(err), Ok)?),
            );
            out.insert("i_ripple_a".into(), json!(op.i_ripple));
            if i_out > 0.0 {
                let crit = BuckOperatingPoint {
                    i_ripple: 2.0 * i_out,
                    ..op
                };
                out.insert("l_crit_h".into(), json!(crit.inductance().map_err(err)?));
                out.insert("ccm".into(), json!(op.i_ripple <= 2.0 * i_out));
            }
            cap = Box::new(move |dv, c| {
                Ok((
                    dv.map(|dv| op.output_capacitance(dv))
                        .transpose()
                        .map_err(err)?,
                    c.map(|c| op.output_voltage_ripple(c))
                        .transpose()
                        .map_err(err)?,
                ))
            });
        }
        "boost" => {
            let synchronous = args
                .get("synchronous")
                .map(|v| v.as_bool().ok_or("synchronous must be true or false"))
                .transpose()?
                .unwrap_or(true);
            let probe = BoostOperatingPoint {
                v_in,
                v_out,
                i_out,
                i_ripple: 0.0,
                f_sw,
            };
            let di = ripple_target(args, Some(probe.i_l_avg()))?;
            both(di)?;
            let op =
                BoostOperatingPoint::from_ripple_or_inductance(v_in, v_out, i_out, f_sw, di, l)
                    .map_err(err)?;
            out.insert("duty".into(), json!(op.duty()));
            out.insert(
                "l_h".into(),
                json!(l.map_or_else(|| op.inductance().map_err(err), Ok)?),
            );
            out.insert("i_ripple_a".into(), json!(op.i_ripple));
            out.insert("i_l_avg_a".into(), json!(op.i_l_avg()));
            if i_out > 0.0 {
                let crit = BoostOperatingPoint {
                    i_ripple: 2.0 * op.i_l_avg(),
                    ..op
                };
                out.insert("l_crit_h".into(), json!(crit.inductance().map_err(err)?));
                out.insert(
                    "ccm".into(),
                    json!(synchronous || op.i_ripple <= 2.0 * op.i_l_avg()),
                );
            }
            out.insert("synchronous".into(), json!(synchronous));
            cap = Box::new(move |dv, c| {
                Ok((
                    dv.map(|dv| op.output_capacitance(synchronous, dv))
                        .transpose()
                        .map_err(err)?,
                    c.map(|c| op.output_voltage_ripple(synchronous, c))
                        .transpose()
                        .map_err(err)?,
                ))
            });
        }
        "flyback" => {
            let l_lk = num(args, "l_lk", Some(0.0))?;
            let mut op = FlybackOperatingPoint {
                v_in,
                v_out,
                i_out,
                n: num(args, "n", None)?,
                l_m: 1.0,
                l_lk,
                v_clamp: opt(args, "v_clamp")?.unwrap_or(0.0),
                f_sw,
                c_oss: 0.0,
            };
            if l_lk > 0.0 && args.get("v_clamp").is_none() {
                return Err("flyback with l_lk > 0 needs v_clamp (V)".into());
            }
            let di = ripple_target(args, None)?;
            both(di)?;
            op.l_m = match (di, l) {
                (Some(di), _) => op.magnetizing_inductance_for_ripple(di).map_err(err)?,
                (None, Some(l)) => l,
                (None, None) => unreachable!("checked by `both`"),
            };
            let w = op.waveforms().map_err(err)?;
            let ccm = w.mode == FlybackMode::Continuous;
            out.insert("duty".into(), json!(w.duty));
            out.insert("l_m_h".into(), json!(op.l_m));
            out.insert("mode".into(), json!(if ccm { "ccm" } else { "dcm" }));
            out.insert("ccm".into(), json!(ccm));
            out.insert("i_peak_a".into(), json!(w.i_peak));
            out.insert("i_valley_a".into(), json!(w.i_valley));
            if ccm {
                out.insert("i_ripple_a".into(), json!(w.i_peak - w.i_valley));
            }
            if i_out > 0.0 {
                out.insert(
                    "l_crit_h".into(),
                    json!(op.critical_magnetizing_inductance().map_err(err)?),
                );
            }
            cap = Box::new(move |dv, c| {
                Ok((
                    dv.map(|dv| op.output_capacitance(dv))
                        .transpose()
                        .map_err(err)?,
                    c.map(|c| op.output_voltage_ripple(c))
                        .transpose()
                        .map_err(err)?,
                ))
            });
        }
        "push_pull" => {
            let di = ripple_target(args, Some(i_out))?;
            both(di)?;
            let base = PushPullOperatingPoint {
                v_in,
                v_out,
                i_out,
                n: num(args, "n", None)?,
                i_ripple: di.unwrap_or(0.0),
                f_sw,
            };
            let op = match l {
                Some(l) => base.with_output_inductance(l).map_err(err)?,
                None => base,
            };
            out.insert("duty".into(), json!(op.duty()));
            out.insert(
                "l_h".into(),
                json!(l.map_or_else(|| op.output_inductance().map_err(err), Ok)?),
            );
            out.insert("i_ripple_a".into(), json!(op.i_ripple));
            cap = Box::new(move |dv, c| {
                Ok((
                    dv.map(|dv| op.output_capacitance(dv))
                        .transpose()
                        .map_err(err)?,
                    c.map(|c| op.output_voltage_ripple(c))
                        .transpose()
                        .map_err(err)?,
                ))
            });
        }
        "full_bridge" => {
            let di = ripple_target(args, Some(i_out))?;
            both(di)?;
            let base = FullBridgeOperatingPoint {
                v_in,
                v_out,
                i_out,
                n: num(args, "n", None)?,
                l_lk: num(args, "l_lk", Some(0.0))?,
                i_ripple: di.unwrap_or(0.0),
                f_sw,
                c_oss: 0.0,
            };
            let op = match l {
                Some(l) => base.with_output_inductance(l).map_err(err)?,
                None => base,
            };
            let w = op.waveforms().map_err(err)?;
            out.insert("duty".into(), json!(w.duty));
            out.insert("duty_eff".into(), json!(w.duty_eff));
            let l_out = match l {
                Some(l) => l,
                None => w
                    .l_out
                    .ok_or("full_bridge: no output inductance for a ripple of 0 A")?,
            };
            out.insert("l_h".into(), json!(l_out));
            out.insert("i_ripple_a".into(), json!(op.i_ripple));
            cap = Box::new(move |dv, c| {
                Ok((
                    dv.map(|dv| op.output_capacitance(dv))
                        .transpose()
                        .map_err(err)?,
                    c.map(|c| op.output_voltage_ripple(c))
                        .transpose()
                        .map_err(err)?,
                ))
            });
        }
        other => {
            return Err(format!(
                "unknown topology: {other} (one of {})",
                FILTER_TOPOLOGIES.join(", ")
            ))
        }
    }
    let (c, dv) = cap(delta_v, c_out)?;
    if let Some(c) = c {
        out.insert("c_out_f".into(), json!(c));
        out.insert("delta_v_v".into(), json!(delta_v));
    }
    if let Some(dv) = dv {
        out.insert("c_out_f".into(), json!(c_out));
        out.insert("delta_v_v".into(), json!(dv));
    }
    Ok(Value::Object(out))
}
