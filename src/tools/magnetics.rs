//! `magnetics_losses`: JSON ↔ `jouleon_core::losses` magnetics (P5-AI-06).
//!
//! Only mapping: the arguments become a core [`SteinmetzParams`], [`WindingResistance`] and
//! [`CurrentSpectrum`]; every loss, factor and resistance comes from a core call
//! ([`SteinmetzParams::p_v_sine`], [`SteinmetzParams::p_v_piecewise_linear`],
//! [`WindingResistance::loss`], [`WindingResistance::f_r`], [`WindingResistance::r_dc`],
//! [`BuckOperatingPoint::inductor_current_spectrum`]). The split of the winding loss into DC
//! part, AC part and single harmonics is obtained by calling [`WindingResistance::loss`] on the
//! matching part of the spectrum, not by arithmetic here. The few remaining products are
//! bookkeeping of core results: P_core = P_v·V_e (definition of the effective volume),
//! R_ac = R_dc·F_R (definition of F_R) and the sum of the reported core and winding loss.
//!
//! The winding block is shared with `field2d_rac_sweep`, which passes its FEM F_R table in
//! through [`winding_result`].

use jouleon_core::losses::{
    AcFactorTable, AcResistanceFactor, CurrentSpectrum, DowellWinding, SteinmetzParams,
    WindingResistance, COPPER_RHO_20, COPPER_TC,
};
use jouleon_core::topology::BuckOperatingPoint;
use serde_json::{json, Value};

use super::{core_error, num};

/// Largest number of harmonics of a `triangle` or `harmonics` current (count).
pub(super) const MAX_HARMONICS: usize = 10_000;
/// Default harmonic count of a `triangle` current (count).
const DEFAULT_TRIANGLE_HARMONICS: usize = 100;
/// Largest number of points of a piecewise-linear flux, an F_R table or `report_frequencies`.
const MAX_POINTS: usize = 10_000;

/// JSON schema of `winding.current` (shared with `field2d_rac_sweep`).
pub(super) fn current_schema(description: &str) -> Value {
    json!({
        "type": "object",
        "description": description,
        "properties": {
            "kind": { "type": "string", "enum": ["dc", "sine", "harmonics", "triangle"], "description": "dc {i}; sine {f, i_rms}; harmonics {f_0, i_dc, i_rms, tail_rms_sq} (harmonic k at k·f_0); triangle {i_dc, delta_i, duty, f, harmonics} (buck inductor current: rises by delta_i during duty·T, closed-form Fourier series up to harmonic N plus, unless tail = false, the Parseval tail of the higher harmonics charged at F_R((N+1)·f))" },
            "i": { "type": "number", "description": "dc: current in A" },
            "f": { "type": "number", "description": "sine, triangle: fundamental frequency in Hz, > 0" },
            "f_0": { "type": "number", "description": "harmonics: fundamental frequency in Hz, > 0" },
            "i_rms": {
                "description": "sine: RMS current in A (number); harmonics: RMS current of harmonic k = 1, 2, ... at k·f_0 in A (array)",
                "type": ["number", "array"],
                "maxItems": MAX_HARMONICS,
                "items": { "type": "number", "description": "RMS current of one harmonic in A, >= 0" }
            },
            "i_dc": { "type": "number", "description": "harmonics, triangle: DC component (mean) in A", "default": 0 },
            "tail_rms_sq": { "type": "number", "description": "harmonics: mean square of all harmonics above the last listed one in A², >= 0, charged at F_R((N+1)·f_0)", "default": 0 },
            "delta_i": { "type": "number", "description": "triangle: peak-to-peak ripple in A, >= 0" },
            "duty": { "type": "number", "description": "triangle: rise fraction D of the period in 1, 0 < D < 1 (buck: V_out/V_in)" },
            "tail": { "type": "boolean", "description": "triangle: charge the Parseval tail of the harmonics above N at F_R((N+1)·f) (true) or truncate the series after N (false)", "default": true },
            "harmonics": { "type": "integer", "description": "triangle: number of harmonics N listed and evaluated one by one (count)", "default": DEFAULT_TRIANGLE_HARMONICS, "minimum": 1, "maximum": MAX_HARMONICS }
        },
        "required": ["kind"]
    })
}

/// JSON schema of the tool input.
pub(super) fn input_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "core": {
                "type": "object",
                "description": "Core loss (iGSE, one major loop per period, no DC-bias correction)",
                "properties": {
                    "steinmetz": {
                        "type": "object",
                        "description": "Steinmetz parameters, P_v = k·f^alpha·B_peak^beta with f in Hz, B_peak in T, P_v in W/m³ (convert datasheet fits in kW/m³, kHz, mT first)",
                        "properties": {
                            "k": { "type": "number", "description": "Steinmetz coefficient k in W/m³ (with f in Hz, B in T), > 0" },
                            "alpha": { "type": "number", "description": "Frequency exponent alpha (dimensionless), > 0" },
                            "beta": { "type": "number", "description": "Flux-density exponent beta (dimensionless), > 0" }
                        },
                        "required": ["k", "alpha", "beta"]
                    },
                    "v_e": { "type": "number", "description": "Effective core volume V_e in m³, >= 0; P_core = P_v·V_e" },
                    "flux": {
                        "type": "object",
                        "description": "Flux density B(t) of one period: sine {f, b_peak}; triangle {f, delta_b, duty} (rise by delta_b during duty·T, e.g. a buck inductor); piecewise_linear {t, b} (corner points of one closed period, t strictly increasing, period = t[last] - t[0], b[last] = b[0])",
                        "properties": {
                            "kind": { "type": "string", "enum": ["sine", "triangle", "piecewise_linear"], "description": "Waveform kind" },
                            "f": { "type": "number", "description": "sine, triangle: frequency in Hz, > 0" },
                            "b_peak": { "type": "number", "description": "sine: peak flux density in T, >= 0" },
                            "delta_b": { "type": "number", "description": "triangle: peak-to-peak flux density in T, >= 0" },
                            "duty": { "type": "number", "description": "triangle: rise fraction of the period in 1, 0 < duty < 1" },
                            "t": { "type": "array", "description": "piecewise_linear: corner times in s, strictly increasing, at least 3 points", "minItems": 3, "maxItems": MAX_POINTS, "items": { "type": "number", "description": "Time in s" } },
                            "b": { "type": "array", "description": "piecewise_linear: flux density at each corner in T, b[last] = b[0]", "minItems": 3, "maxItems": MAX_POINTS, "items": { "type": "number", "description": "Flux density in T" } }
                        },
                        "required": ["kind"]
                    }
                },
                "required": ["steinmetz", "v_e", "flux"]
            },
            "winding": {
                "type": "object",
                "description": "Winding loss: R(f, T) = R_dc,20·(1 + alpha_20·(T - 20 °C))·F_R(f), P = R_dc(T)·(I_dc² + Σ I_k,rms²·F_R(k·f))",
                "properties": {
                    "r_dc_20": { "type": "number", "description": "DC resistance of the winding at 20 °C in Ω, >= 0" },
                    "conductor": {
                        "description": "\"copper\" (IEC 60028 annealed copper: rho_20 = 1/58e6 Ω·m, alpha_20 = 0.00393 1/K) or an object {rho_20, alpha_20}",
                        "type": ["string", "object"],
                        "properties": {
                            "rho_20": { "type": "number", "description": "Resistivity at 20 °C in Ω·m, > 0 (needed for f_r kind dowell and rho_ohm_m)" },
                            "alpha_20": { "type": "number", "description": "Temperature coefficient of the resistivity at 20 °C in K^-1 (1/K)" }
                        },
                        "required": ["alpha_20"]
                    },
                    "t_winding": { "type": "number", "description": "Winding temperature in °C" },
                    "f_r": {
                        "type": "object",
                        "description": "AC resistance factor F_R(f) = R_ac/R_dc; absent: F_R = 1. table {f, factor} (F_R linear over ln f between points, clamped outside with a warning; the f_r_table of field2d_rac_sweep), or dowell {layers, thickness, porosity} (Dowell 1966, rho(T) in the skin depth)",
                        "properties": {
                            "kind": { "type": "string", "enum": ["table", "dowell"], "description": "Model kind" },
                            "f": { "type": "array", "description": "table: frequencies in Hz, strictly increasing, > 0", "minItems": 1, "maxItems": MAX_POINTS, "items": { "type": "number", "description": "Frequency in Hz" } },
                            "factor": { "type": "array", "description": "table: F_R at each frequency (dimensionless), > 0, non-decreasing", "minItems": 1, "maxItems": MAX_POINTS, "items": { "type": "number", "description": "F_R (dimensionless)" } },
                            "layers": { "type": "integer", "description": "dowell: number of layers m of one winding section (count), >= 1", "minimum": 1 },
                            "thickness": { "type": "number", "description": "dowell: foil or equivalent layer thickness h in m, > 0" },
                            "porosity": { "type": "number", "description": "dowell: porosity eta in 1, 0 < eta <= 1 (conductor width per layer / window height)", "default": 1.0 }
                        },
                        "required": ["kind"]
                    },
                    "current": current_schema("Winding current; absent: only R_dc and report_frequencies are returned"),
                    "report_frequencies": { "type": "array", "description": "Frequencies in Hz (> 0) at which F_R and R_ac are reported (winding.r_ac)", "maxItems": MAX_POINTS, "items": { "type": "number", "description": "Frequency in Hz" } }
                },
                "required": ["r_dc_20", "conductor", "t_winding"]
            }
        }
    })
}

/// Tool description.
pub(super) const DESCRIPTION: &str = "Inductor / transformer winding losses (mode 1): core loss \
    with the iGSE (Venkatachalam 2002) from Steinmetz parameters for a sine, triangle or \
    piecewise-linear flux density, and winding (copper) loss R_dc(T)·(I_dc² + Σ \
    I_k,rms²·F_R(k·f)) with the copper temperature coefficient and F_R(f) from a table (e.g. \
    field2d_rac_sweep f_r_table) or Dowell's foil model, for a DC, sine, explicit-harmonic or \
    buck triangle current. Give core, winding or both. Results: core {k_i, p_v_w_per_m3, \
    p_core_w}; winding {rho_ohm_m, r_dc_ohm, i_rms_a, p_dc_w, p_ac_w, p_winding_w, \
    harmonics[{n, f_hz, i_rms_a, f_r, p_w}], r_ac[{f_hz, f_r, r_ac_ohm}]}; total_w; warnings \
    (e.g. F_R table clamped). Units: W, W/m³, T, Hz, s, m, m³, Ω, Ω·m, A, °C, 1/K.";

/// `magnetics_losses`.
pub(super) fn magnetics_losses(args: &Value) -> Result<Value, String> {
    let core = args.get("core");
    let winding = args.get("winding");
    if core.is_none() && winding.is_none() {
        return Err("give core, winding or both".into());
    }
    let mut out = json!({});
    let mut warnings: Vec<String> = Vec::new();
    let mut total = 0.0;
    if let Some(c) = core {
        let r = core_result(c).map_err(|e| format!("core: {e}"))?;
        total += r["p_core_w"].as_f64().unwrap_or(0.0);
        out["core"] = r;
    }
    if let Some(w) = winding {
        let (model, t) = winding_model(w).map_err(|e| format!("winding: {e}"))?;
        let rho = conductor(w).map_err(|e| format!("winding: {e}"))?.0;
        let mut r = winding_result(&model, t, w, &mut warnings)?;
        // ρ(T) by the same linear law the core applies to R_dc (core WindingResistance::r_dc
        // with ρ20 in place of R_dc,20).
        r["rho_ohm_m"] = match rho {
            Some(rho_20) => json!(WindingResistance {
                r_dc_20: rho_20,
                alpha_t: model.alpha_t,
                ac_factor: AcResistanceFactor::None,
            }
            .r_dc(t)
            .map_err(|e| format!("winding: {}", core_error(e, &[])))?),
            None => Value::Null,
        };
        total += r["p_winding_w"].as_f64().unwrap_or(0.0);
        out["winding"] = r;
    }
    out["total_w"] = json!(total);
    out["warnings"] = json!(warnings);
    Ok(out)
}

fn core_result(c: &Value) -> Result<Value, String> {
    let s = c.get("steinmetz").ok_or("missing object: steinmetz")?;
    let sp = SteinmetzParams {
        k: num(s, "k", None).map_err(|e| format!("steinmetz: {e}"))?,
        alpha: num(s, "alpha", None).map_err(|e| format!("steinmetz: {e}"))?,
        beta: num(s, "beta", None).map_err(|e| format!("steinmetz: {e}"))?,
    };
    let v_e = num(c, "v_e", None)?;
    if !(v_e.is_finite() && v_e >= 0.0) {
        return Err(format!("v_e must be finite and >= 0 m³, got {v_e}"));
    }
    let flux = c.get("flux").ok_or("missing object: flux")?;
    let fnum = |k: &str| num(flux, k, None).map_err(|e| format!("flux: {e}"));
    let ce = |e| core_error(e, &[]);
    let p_v = match flux.get("kind").and_then(Value::as_str) {
        Some("sine") => sp.p_v_sine(fnum("f")?, fnum("b_peak")?).map_err(ce)?,
        Some("triangle") => {
            let (f, db, d) = (fnum("f")?, fnum("delta_b")?, fnum("duty")?);
            if !(f.is_finite() && f > 0.0) {
                return Err(format!("flux: f must be finite and > 0 Hz, got {f}"));
            }
            if !(d > 0.0 && d < 1.0) {
                return Err(format!("flux: duty must be in (0, 1), got {d}"));
            }
            // One period from the corner points (0, −ΔB/2) and (D·T, +ΔB/2), closed by the core.
            let period = 1.0 / f;
            sp.p_v_piecewise_linear(period, &[0.0, d * period], &[-0.5 * db, 0.5 * db])
                .map_err(ce)?
        }
        Some("piecewise_linear") => {
            let t = numbers(flux, "t").map_err(|e| format!("flux: {e}"))?;
            let b = numbers(flux, "b").map_err(|e| format!("flux: {e}"))?;
            if t.len() != b.len() || t.len() < 3 {
                return Err(format!(
                    "flux: t and b need the same length >= 3 (one closed period), got {} and {}",
                    t.len(),
                    b.len()
                ));
            }
            let n = t.len() - 1;
            if b[n] != b[0] {
                return Err(format!(
                    "flux: the period must be closed, b[last] = {} T must equal b[0] = {} T",
                    b[n], b[0]
                ));
            }
            // The core closes the loop itself: drop the closing point, period = t[last] − t[0].
            sp.p_v_piecewise_linear(t[n] - t[0], &t[..n], &b[..n])
                .map_err(ce)?
        }
        other => {
            return Err(format!(
                "flux.kind must be sine, triangle or piecewise_linear, got {other:?}"
            ))
        }
    };
    Ok(json!({
        "k_i": sp.k_i().map_err(ce)?,
        "p_v_w_per_m3": p_v,
        "p_core_w": p_v * v_e,
    }))
}

/// Array of numbers `key` of `v`.
fn numbers(v: &Value, key: &str) -> Result<Vec<f64>, String> {
    let a = v
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing array: {key}"))?;
    if a.len() > MAX_POINTS {
        return Err(format!(
            "{key}: at most {MAX_POINTS} entries, got {}",
            a.len()
        ));
    }
    a.iter()
        .map(|x| {
            x.as_f64()
                .ok_or_else(|| format!("{key}: every entry must be a number, got {x}"))
        })
        .collect()
}

/// `(rho_20 in Ω·m if known, alpha_20 in 1/K)` of `winding.conductor`.
fn conductor(w: &Value) -> Result<(Option<f64>, f64), String> {
    match w.get("conductor") {
        Some(Value::String(s)) if s == "copper" => Ok((Some(COPPER_RHO_20), COPPER_TC)),
        Some(c @ Value::Object(_)) => {
            let rho =
                match c.get("rho_20") {
                    None => None,
                    Some(x) => Some(x.as_f64().ok_or_else(|| {
                        format!("conductor.rho_20 must be a number in Ω·m, got {x}")
                    })?),
                };
            let alpha = num(c, "alpha_20", None)
                .map_err(|_| "conductor: missing number: alpha_20 (1/K)".to_string())?;
            Ok((rho, alpha))
        }
        Some(other) => Err(format!(
            "conductor must be \"copper\" or {{rho_20, alpha_20}}, got {other}"
        )),
        None => Err("missing conductor (\"copper\" or {rho_20, alpha_20})".into()),
    }
}

/// Core winding model and winding temperature (°C) of a `magnetics_losses` winding block.
fn winding_model(w: &Value) -> Result<(WindingResistance, f64), String> {
    let (rho_20, alpha_t) = conductor(w)?;
    let ac_factor = match w.get("f_r") {
        None => AcResistanceFactor::None,
        Some(f) => match f.get("kind").and_then(Value::as_str) {
            Some("table") => AcResistanceFactor::Table(AcFactorTable {
                frequencies: numbers(f, "f").map_err(|e| format!("f_r: {e}"))?,
                factors: numbers(f, "factor").map_err(|e| format!("f_r: {e}"))?,
            }),
            Some("dowell") => {
                let layers = f
                    .get("layers")
                    .and_then(Value::as_u64)
                    .and_then(|m| u32::try_from(m).ok())
                    .ok_or("f_r: layers must be an integer >= 1 (count)")?;
                AcResistanceFactor::Dowell(DowellWinding {
                    layers,
                    thickness: num(f, "thickness", None).map_err(|e| format!("f_r: {e}"))?,
                    porosity: num(f, "porosity", Some(1.0))?,
                    rho_20: rho_20.ok_or(
                        "f_r kind dowell needs the conductor resistivity: conductor \"copper\" \
                         or {rho_20, alpha_20}",
                    )?,
                })
            }
            other => return Err(format!("f_r.kind must be table or dowell, got {other:?}")),
        },
    };
    let model = WindingResistance {
        r_dc_20: num(w, "r_dc_20", None)?,
        alpha_t,
        ac_factor,
    };
    model.validate().map_err(|e| core_error(e, &[]))?;
    Ok((model, num(w, "t_winding", None)?))
}

/// Core spectrum of a `current` block and, for a triangle, the core remainder bound in A².
pub(super) fn spectrum(c: &Value) -> Result<(CurrentSpectrum, Option<f64>, usize), String> {
    let cnum = |k: &str, d: Option<f64>| num(c, k, d).map_err(|e| format!("current: {e}"));
    let s = match c.get("kind").and_then(Value::as_str) {
        Some("dc") => CurrentSpectrum {
            // No harmonic: f_0 is not used (any value > 0).
            f_0: 1.0,
            i_dc: cnum("i", None)?,
            i_rms: Vec::new(),
            tail_rms_sq: 0.0,
        },
        Some("sine") => CurrentSpectrum {
            f_0: cnum("f", None)?,
            i_dc: 0.0,
            i_rms: vec![cnum("i_rms", None)?],
            tail_rms_sq: 0.0,
        },
        Some("harmonics") => {
            let i_rms = numbers(c, "i_rms").map_err(|e| format!("current: {e}"))?;
            if i_rms.len() > MAX_HARMONICS {
                return Err(format!(
                    "current: at most {MAX_HARMONICS} harmonics, got {}",
                    i_rms.len()
                ));
            }
            CurrentSpectrum {
                f_0: cnum("f_0", None)?,
                i_dc: cnum("i_dc", Some(0.0))?,
                i_rms,
                tail_rms_sq: cnum("tail_rms_sq", Some(0.0))?,
            }
        }
        Some("triangle") => {
            let n = match c.get("harmonics") {
                None => DEFAULT_TRIANGLE_HARMONICS,
                Some(v) => v
                    .as_u64()
                    .filter(|&n| (1..=MAX_HARMONICS as u64).contains(&n))
                    .ok_or_else(|| {
                        format!("current: harmonics must be an integer 1 to {MAX_HARMONICS} (count), got {v}")
                    })? as usize,
            };
            let duty = cnum("duty", None)?;
            if !(duty > 0.0 && duty < 1.0) {
                return Err(format!("current: duty must be in (0, 1), got {duty}"));
            }
            let i_dc = cnum("i_dc", Some(0.0))?;
            // The buck inductor current is the triangle: D = V_out/V_in with V_in = 1 V.
            let op = BuckOperatingPoint {
                v_in: 1.0,
                v_out: duty,
                i_out: i_dc.abs(),
                i_ripple: cnum("delta_i", None)?,
                f_sw: cnum("f", None)?,
            };
            let ce = |e| format!("current: {}", core_error(e, &[]));
            let mut s = op.inductor_current_spectrum(n).map_err(ce)?;
            s.i_dc = i_dc;
            match c.get("tail").map(Value::as_bool) {
                None | Some(Some(true)) => {}
                Some(Some(false)) => s.tail_rms_sq = 0.0,
                Some(None) => return Err("current: tail must be true or false".into()),
            }
            let bound = op.inductor_ripple_remainder_bound(n).map_err(ce)?;
            return Ok((s, Some(bound), n));
        }
        other => {
            return Err(format!(
                "current.kind must be dc, sine, harmonics or triangle, got {other:?}"
            ))
        }
    };
    let n = s.i_rms.len();
    s.validate()
        .map_err(|e| format!("current: {}", core_error(e, &[])))?;
    Ok((s, None, n))
}

/// Winding result block of `model` at winding temperature `t` (°C) for the `current` and
/// `report_frequencies` of `w`: R_dc, the loss split and the reported F_R / R_ac.
pub(super) fn winding_result(
    model: &WindingResistance,
    t: f64,
    w: &Value,
    warnings: &mut Vec<String>,
) -> Result<Value, String> {
    let ce = |e| format!("winding: {}", core_error(e, &[]));
    let r_dc = model.r_dc(t).map_err(ce)?;
    let mut out = json!({ "r_dc_ohm": r_dc, "t_winding_c": t });
    if let Some(c) = w.get("current") {
        let (s, bound, _) = spectrum(c).map_err(|e| format!("winding: {e}"))?;
        let total = model.loss(&s, t).map_err(ce)?;
        // DC and AC parts: the core loss of the DC part and of the harmonics alone.
        let dc = model
            .loss(
                &CurrentSpectrum {
                    i_rms: Vec::new(),
                    tail_rms_sq: 0.0,
                    ..s.clone()
                },
                t,
            )
            .map_err(ce)?;
        let ac = model
            .loss(
                &CurrentSpectrum {
                    i_dc: 0.0,
                    ..s.clone()
                },
                t,
            )
            .map_err(ce)?;
        let harmonics = s
            .i_rms
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                let f = (k + 1) as f64 * s.f_0;
                let (f_r, _) = model.f_r(f, t).map_err(ce)?;
                let p = model
                    .loss(
                        &CurrentSpectrum {
                            f_0: f,
                            i_dc: 0.0,
                            i_rms: vec![i],
                            tail_rms_sq: 0.0,
                        },
                        t,
                    )
                    .map_err(ce)?;
                Ok(json!({ "n": k + 1, "f_hz": f, "i_rms_a": i, "f_r": f_r, "p_w": p.p }))
            })
            .collect::<Result<Vec<Value>, String>>()?;
        if total.extrapolated {
            warnings.push(format!(
                "F_R table clamped outside its frequency range for {:.6e} W of the winding loss \
                 {:.6e} W (lower bound above the table: extend f_r.f)",
                total.p_extrapolated, total.p
            ));
        }
        out["i_dc_a"] = json!(s.i_dc);
        out["i_rms_a"] = json!(s.i_rms_total());
        out["tail_rms_sq_a2"] = json!(s.tail_rms_sq);
        out["p_dc_w"] = json!(dc.p);
        out["p_ac_w"] = json!(ac.p);
        out["p_winding_w"] = json!(total.p);
        out["p_extrapolated_w"] = json!(total.p_extrapolated);
        out["harmonics"] = json!(harmonics);
        if let Some(b) = bound {
            out["remainder_bound_a2"] = json!(b);
        }
    }
    if let Some(rf) = w.get("report_frequencies") {
        let fs = numbers(&json!({ "report_frequencies": rf }), "report_frequencies")
            .map_err(|e| format!("winding: {e}"))?;
        let mut clamped = false;
        let r_ac = fs
            .iter()
            .map(|&f| {
                let (f_r, c) = model.f_r(f, t).map_err(ce)?;
                clamped |= c;
                Ok(json!({ "f_hz": f, "f_r": f_r, "r_ac_ohm": r_dc * f_r }))
            })
            .collect::<Result<Vec<Value>, String>>()?;
        if clamped {
            warnings.push(
                "report_frequencies: F_R table clamped outside its frequency range".to_string(),
            );
        }
        out["r_ac"] = json!(r_ac);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::call;

    const K: (f64, f64, f64) = (3.0, 1.45, 2.6);

    fn sp() -> SteinmetzParams {
        SteinmetzParams {
            k: K.0,
            alpha: K.1,
            beta: K.2,
        }
    }

    fn core_args(flux: Value) -> Value {
        json!({ "core": { "steinmetz": { "k": K.0, "alpha": K.1, "beta": K.2 }, "v_e": 5e-6, "flux": flux } })
    }

    #[test]
    fn sine_core_loss_is_passed_through() {
        let r = call(
            "magnetics_losses",
            &core_args(json!({ "kind": "sine", "f": 1e5, "b_peak": 0.1 })),
        )
        .unwrap();
        let p_v = sp().p_v_sine(1e5, 0.1).unwrap();
        assert_eq!(r["core"]["p_v_w_per_m3"], json!(p_v));
        assert_eq!(r["core"]["p_core_w"], json!(p_v * 5e-6));
        assert_eq!(r["core"]["k_i"], json!(sp().k_i().unwrap()));
        assert_eq!(r["total_w"], json!(p_v * 5e-6));
        assert!(r.get("winding").is_none());
    }

    #[test]
    fn piecewise_linear_drops_the_closing_point() {
        let r = call(
            "magnetics_losses",
            &core_args(json!({ "kind": "piecewise_linear", "t": [1e-6, 2e-6, 5e-6, 6e-6], "b": [0.0, 0.1, -0.02, 0.0] })),
        )
        .unwrap();
        let want = sp()
            .p_v_piecewise_linear(5e-6, &[1e-6, 2e-6, 5e-6], &[0.0, 0.1, -0.02])
            .unwrap();
        assert_eq!(r["core"]["p_v_w_per_m3"], json!(want));
        // The triangle shortcut is the same piecewise-linear period.
        let tri = call(
            "magnetics_losses",
            &core_args(json!({ "kind": "triangle", "f": 2e5, "delta_b": 0.1, "duty": 0.25 })),
        )
        .unwrap();
        let want = sp()
            .p_v_piecewise_linear(5e-6, &[0.0, 1.25e-6], &[-0.05, 0.05])
            .unwrap();
        assert_eq!(tri["core"]["p_v_w_per_m3"], json!(want));
    }

    fn winding_args(current: Value) -> Value {
        json!({ "winding": {
            "r_dc_20": 0.01, "conductor": "copper", "t_winding": 80.0,
            "f_r": { "kind": "table", "f": [1e5, 1e6], "factor": [1.2, 3.0] },
            "current": current
        }})
    }

    fn model() -> WindingResistance {
        WindingResistance {
            r_dc_20: 0.01,
            alpha_t: COPPER_TC,
            ac_factor: AcResistanceFactor::Table(AcFactorTable {
                frequencies: vec![1e5, 1e6],
                factors: vec![1.2, 3.0],
            }),
        }
    }

    #[test]
    fn triangle_winding_loss_is_the_core_loss_of_the_buck_spectrum() {
        let r = call(
            "magnetics_losses",
            &winding_args(json!({ "kind": "triangle", "i_dc": 5.0, "delta_i": 2.0, "duty": 0.4, "f": 2e5, "harmonics": 8 })),
        )
        .unwrap();
        let op = BuckOperatingPoint {
            v_in: 1.0,
            v_out: 0.4,
            i_out: 5.0,
            i_ripple: 2.0,
            f_sw: 2e5,
        };
        let s = op.inductor_current_spectrum(8).unwrap();
        let w = model().loss(&s, 80.0).unwrap();
        let rw = &r["winding"];
        assert_eq!(rw["p_winding_w"], json!(w.p));
        assert_eq!(rw["p_extrapolated_w"], json!(w.p_extrapolated));
        assert_eq!(rw["r_dc_ohm"], json!(model().r_dc(80.0).unwrap()));
        assert_eq!(rw["i_rms_a"], json!(s.i_rms_total()));
        assert_eq!(rw["tail_rms_sq_a2"], json!(s.tail_rms_sq));
        assert_eq!(
            rw["remainder_bound_a2"],
            json!(op.inductor_ripple_remainder_bound(8).unwrap())
        );
        let h = rw["harmonics"].as_array().unwrap();
        assert_eq!(h.len(), 8);
        assert_eq!(h[2]["n"], json!(3));
        assert_eq!(h[2]["f_hz"], json!(6e5));
        assert_eq!(h[2]["i_rms_a"], json!(s.i_rms[2]));
        assert_eq!(h[2]["f_r"], json!(model().f_r(6e5, 80.0).unwrap().0));
        let (p_dc, p_ac, p) = (
            rw["p_dc_w"].as_f64().unwrap(),
            rw["p_ac_w"].as_f64().unwrap(),
            w.p,
        );
        assert!((p_dc + p_ac - p).abs() <= 1e-14 * p);
        // Harmonics 6 to 8 (1.2 to 1.6 MHz) and the tail lie above the table.
        assert!(w.extrapolated);
        assert_eq!(r["warnings"].as_array().unwrap().len(), 1);
        assert_eq!(r["total_w"], json!(w.p));
        // rho(T) from the IEC copper data at 80 °C.
        let rho = rw["rho_ohm_m"].as_f64().unwrap();
        assert!((rho - COPPER_RHO_20 * (1.0 + COPPER_TC * 60.0)).abs() < 1e-22);

        // tail = false truncates after N.
        let t = call(
            "magnetics_losses",
            &winding_args(json!({ "kind": "triangle", "i_dc": 5.0, "delta_i": 2.0, "duty": 0.4, "f": 2e5, "harmonics": 8, "tail": false })),
        )
        .unwrap();
        let s0 = CurrentSpectrum {
            tail_rms_sq: 0.0,
            ..s
        };
        assert_eq!(
            t["winding"]["p_winding_w"],
            json!(model().loss(&s0, 80.0).unwrap().p)
        );
    }

    #[test]
    fn harmonics_sine_and_dc_currents_map_to_the_core_spectrum() {
        for (c, s) in [
            (
                json!({ "kind": "harmonics", "f_0": 1e5, "i_dc": 1.0, "i_rms": [2.0, 0.0, 0.5], "tail_rms_sq": 0.01 }),
                CurrentSpectrum {
                    f_0: 1e5,
                    i_dc: 1.0,
                    i_rms: vec![2.0, 0.0, 0.5],
                    tail_rms_sq: 0.01,
                },
            ),
            (
                json!({ "kind": "sine", "f": 3e5, "i_rms": 2.0 }),
                CurrentSpectrum {
                    f_0: 3e5,
                    i_dc: 0.0,
                    i_rms: vec![2.0],
                    tail_rms_sq: 0.0,
                },
            ),
            (
                json!({ "kind": "dc", "i": -3.0 }),
                CurrentSpectrum {
                    f_0: 1.0,
                    i_dc: -3.0,
                    i_rms: vec![],
                    tail_rms_sq: 0.0,
                },
            ),
        ] {
            let r = call("magnetics_losses", &winding_args(c.clone())).unwrap();
            assert_eq!(
                r["winding"]["p_winding_w"],
                json!(model().loss(&s, 80.0).unwrap().p),
                "{c}"
            );
        }
    }

    #[test]
    fn dowell_report_frequencies_are_the_core_factor() {
        let r = call(
            "magnetics_losses",
            &json!({ "winding": {
                "r_dc_20": 0.02, "conductor": { "rho_20": 1.7e-8, "alpha_20": 0.004 }, "t_winding": 100.0,
                "f_r": { "kind": "dowell", "layers": 3, "thickness": 2e-4 },
                "report_frequencies": [1e4, 1e6]
            }}),
        )
        .unwrap();
        let m = WindingResistance {
            r_dc_20: 0.02,
            alpha_t: 0.004,
            ac_factor: AcResistanceFactor::Dowell(DowellWinding {
                layers: 3,
                thickness: 2e-4,
                porosity: 1.0,
                rho_20: 1.7e-8,
            }),
        };
        let f_r = m.f_r(1e6, 100.0).unwrap().0;
        assert_eq!(r["winding"]["r_ac"][1]["f_r"], json!(f_r));
        assert_eq!(
            r["winding"]["r_ac"][1]["r_ac_ohm"],
            json!(m.r_dc(100.0).unwrap() * f_r)
        );
        assert!(r["winding"].get("p_winding_w").is_none());
    }

    #[test]
    fn invalid_input_gives_clean_errors() {
        let sine = json!({ "kind": "sine", "f": 1e5, "b_peak": 0.1 });
        let cases: Vec<(Value, &str)> = vec![
            (json!({}), "core, winding or both"),
            (
                core_args(
                    json!({ "kind": "piecewise_linear", "t": [0.0, 1e-6, 2e-6], "b": [0.0, 0.1, 0.05] }),
                ),
                "closed",
            ),
            (
                core_args(json!({ "kind": "piecewise_linear", "t": [0.0, 1e-6], "b": [0.0, 0.0] })),
                "length >= 3",
            ),
            (core_args(json!({ "kind": "square" })), "flux.kind"),
            (
                core_args(json!({ "kind": "triangle", "f": 1e5, "delta_b": 0.1, "duty": 1.0 })),
                "duty",
            ),
            (
                json!({ "core": { "steinmetz": { "k": -1.0, "alpha": 1.4, "beta": 2.5 }, "v_e": 1e-6, "flux": sine } }),
                "core:",
            ),
            (
                json!({ "winding": { "r_dc_20": 0.01, "conductor": "silver", "t_winding": 20 } }),
                "conductor must be",
            ),
            (
                json!({ "winding": { "r_dc_20": 0.01, "conductor": { "alpha_20": 0.004 }, "t_winding": 20, "f_r": { "kind": "dowell", "layers": 2, "thickness": 1e-4 } } }),
                "dowell needs",
            ),
            (
                json!({ "winding": { "r_dc_20": 0.01, "conductor": "copper", "t_winding": 20, "f_r": { "kind": "table", "f": [2e5, 1e5], "factor": [1.0, 2.0] } } }),
                "winding:",
            ),
            (
                winding_args(
                    json!({ "kind": "triangle", "i_dc": 1.0, "delta_i": 1.0, "duty": 0.0, "f": 1e5 }),
                ),
                "duty",
            ),
            (
                winding_args(
                    json!({ "kind": "triangle", "i_dc": 1.0, "delta_i": 1.0, "duty": 0.5, "f": 1e5, "harmonics": 0 }),
                ),
                "harmonics",
            ),
            (
                winding_args(json!({ "kind": "sine", "f": -1.0, "i_rms": 1.0 })),
                "current",
            ),
            (winding_args(json!({ "kind": "square" })), "current.kind"),
            (
                json!({ "winding": { "r_dc_20": 0.01, "conductor": "copper" } }),
                "t_winding",
            ),
        ];
        for (args, msg) in cases {
            let e = call("magnetics_losses", &args).unwrap_err();
            assert!(e.contains(msg), "{args}: {e}");
        }
    }
}
