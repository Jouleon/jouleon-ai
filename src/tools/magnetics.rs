//! `magnetics_losses`: JSON ↔ `jouleon_core::losses` magnetics (P5-AI-06).
//!
//! Only mapping: the arguments become a core [`SteinmetzParams`], [`WindingResistance`] and
//! [`CurrentSpectrum`]; every loss, factor, resistance and sum comes from a core call
//! ([`SteinmetzParams::core_loss_sine`], [`SteinmetzParams::core_loss_triangle`],
//! [`SteinmetzParams::core_loss_closed_period`], [`WindingResistance::loss_breakdown`],
//! [`WindingResistance::r_ac`], [`WindingResistance::r_dc`], [`resistivity`],
//! [`triangle_current_spectrum`], [`triangle_remainder_bound`], [`LossTotal::new`], the
//! fit-range checks [`SteinmetzFitRange::check`], [`SteinmetzFitRange::check_triangle`],
//! [`SteinmetzFitRange::check_closed_period`] and the segment equivalent frequencies
//! [`triangle_equivalent_frequencies`], [`closed_period_equivalent_frequencies`]).
//! No arithmetic on physical quantities happens here.
//!
//! The winding block is shared with `field2d_rac_sweep`, which passes its FEM F_R table in
//! through [`winding_result`].

use jouleon_core::losses::{
    closed_period_equivalent_frequencies, resistivity, triangle_current_spectrum,
    triangle_equivalent_frequencies, triangle_remainder_bound, AcFactorTable, AcResistanceFactor,
    CurrentSpectrum, DowellWinding, InductorLosses, LossTotal, LossWarning, SteinmetzFitRange,
    SteinmetzParams, WindingResistance, COPPER_RHO_20, COPPER_TC,
};
use serde_json::{json, Value};

use super::{core_error, num, ResultWarnings};

/// Largest number of harmonics of a `triangle` or `harmonics` current (count).
pub(super) const MAX_HARMONICS: usize = 10_000;
/// Default harmonic count of a `triangle` current (count).
const DEFAULT_TRIANGLE_HARMONICS: usize = 100;
/// Largest number of points of a piecewise-linear flux, an F_R table or `report_frequencies`.
const MAX_POINTS: usize = 10_000;

/// `kind`-dependent `required` as a JSON Schema `allOf` of `if`/`then` pairs: for each
/// `(kind, fields)` the fields that the tool reads for that kind (missing ones are tool
/// errors). The local model's grammar enforces them (V1-AI-01).
fn kind_conditions(kinds: &[(&str, &[&str])]) -> Value {
    kinds
        .iter()
        .map(|(kind, fields)| {
            json!({
                "if": { "properties": { "kind": { "const": kind } }, "required": ["kind"] },
                "then": { "required": fields }
            })
        })
        .collect()
}

/// JSON schema of `winding.current` (shared with `field2d_rac_sweep`).
pub(super) fn current_schema(description: &str) -> Value {
    let mut schema = current_schema_base(description);
    schema["allOf"] = kind_conditions(&[
        ("dc", &["i"]),
        ("sine", &["f", "i_rms"]),
        ("harmonics", &["f_0", "i_rms"]),
        ("triangle", &["delta_i", "duty", "f"]),
    ]);
    schema
}

fn current_schema_base(description: &str) -> Value {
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
                "description": "Core loss (iGSE, one major loop per period, no DC-bias correction); exactly one of steinmetz and material",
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
                    "material": { "type": "string", "description": "Library magnetic material id (e.g. example-ferrite); alternative to steinmetz, brings its Steinmetz parameters and fit range" },
                    "fit_range": {
                        "type": "object",
                        "description": "Range the Steinmetz parameters were fitted in (every bound optional, inclusive); outside it the loss is still returned plus a warning. Default: the library material's range, none for inline steinmetz. Checked for every flux kind: sine at (f, b_peak); triangle and piecewise_linear at the iGSE equivalent frequency of each flux ramp (rise or fall between turning points), |ΔB_k|/(2·ΔB·Δt_k) (1/(2·Δt_k) for a full-swing ramp; ≈ f, within +0.5 %, for a sampled sine), and b_peak = ΔB/2",
                        "properties": {
                            "f_min": { "type": "number", "description": "Lowest fitted frequency in Hz" },
                            "f_max": { "type": "number", "description": "Highest fitted frequency in Hz" },
                            "b_peak_min": { "type": "number", "description": "Lowest fitted peak flux density in T" },
                            "b_peak_max": { "type": "number", "description": "Highest fitted peak flux density in T" },
                            "t_min": { "type": "number", "description": "Lowest fitted core temperature in °C (checked only with t_core)" },
                            "t_max": { "type": "number", "description": "Highest fitted core temperature in °C (checked only with t_core)" }
                        }
                    },
                    "t_core": { "type": "number", "description": "Core temperature in °C for the temperature bounds of fit_range (optional; absent: temperature not checked)" },
                    "v_e": { "type": "number", "description": "Effective core volume V_e in m³, >= 0; P_core = P_v·V_e" },
                    "flux": {
                        "type": "object",
                        "description": "Flux density B(t) of one period: sine {f, b_peak}; triangle {f, delta_b, duty} (rise by delta_b during duty·T, e.g. a buck inductor); piecewise_linear {t, b} (corner points of one closed period, t strictly increasing, period = t[last] - t[0], b[last] = b[0])",
                        "properties": {
                            "kind": { "type": "string", "enum": ["sine", "triangle", "piecewise_linear"], "description": "Waveform kind" },
                            "f": { "type": "number", "description": "sine, triangle: frequency in Hz, > 0" },
                            "b_peak": { "type": "number", "description": "sine: peak flux density in T, >= 0" },
                            "delta_b": { "type": "number", "description": "triangle: peak-to-peak flux density in T, >= 0" },
                            "b_dc": { "type": "number", "description": "sine, triangle: DC (mean) flux density in T for the saturation check only, |B|max = |b_dc| + amplitude (default 0; the Steinmetz loss ignores it). piecewise_linear takes absolute b values instead" },
                            "duty": { "type": "number", "description": "triangle: rise fraction of the period in 1, 0 < duty < 1" },
                            "t": { "type": "array", "description": "piecewise_linear: corner times in s, strictly increasing, at least 3 points", "minItems": 3, "maxItems": MAX_POINTS, "items": { "type": "number", "description": "Time in s" } },
                            "b": { "type": "array", "description": "piecewise_linear: flux density at each corner in T, b[last] = b[0]", "minItems": 3, "maxItems": MAX_POINTS, "items": { "type": "number", "description": "Flux density in T" } }
                        },
                        "required": ["kind"],
                        "allOf": kind_conditions(&[
                            ("sine", &["f", "b_peak"]),
                            ("triangle", &["f", "delta_b", "duty"]),
                            ("piecewise_linear", &["t", "b"]),
                        ])
                    }
                },
                "required": ["v_e", "flux"],
                "oneOf": [
                    { "required": ["steinmetz"] },
                    { "required": ["material"] }
                ]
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
                        "required": ["kind"],
                        "allOf": kind_conditions(&[
                            ("table", &["f", "factor"]),
                            ("dowell", &["layers", "thickness"]),
                        ])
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
    p_core_w, f_eq_hz (triangle, piecewise_linear)}; winding {rho_ohm_m, r_dc_ohm, i_rms_a, p_dc_w, p_ac_w, p_winding_w, \
    harmonics[{n, f_hz, i_rms_a, f_r, p_w}], r_ac[{f_hz, f_r, r_ac_ohm}]}; total_w; warnings \
    (e.g. F_R table clamped, core outside the Steinmetz fit range of a library material or of \
    core.fit_range, core saturated: largest |B| above B_sat(t_core) of a library material, checked \
    when t_core is given; sine and triangle are zero-mean, so give flux.b_dc for a DC-biased \
    inductor (|B|max = |b_dc| + B̂ or ΔB/2), piecewise_linear uses its absolute b values; for a triangle or piecewise-linear flux the fit frequency range is checked \
    at the iGSE equivalent frequency of each flux ramp, listed in core.f_eq_hz); \
    warning_details (one object per loss-model warning in warnings, same order: code plus the raw values with their unit in the key, e.g. {code: flux_density_above_saturation, b_max_t, b_sat_t}; text-only warnings have none). Units: W, W/m³, \
    T, Hz, s, m, m³, Ω, Ω·m, A, °C, 1/K.";

/// `magnetics_losses`.
pub(super) fn magnetics_losses(args: &Value) -> Result<Value, String> {
    let core = args.get("core");
    let winding = args.get("winding");
    if core.is_none() && winding.is_none() {
        return Err("give core, winding or both".into());
    }
    let mut out = json!({});
    let mut warnings: Vec<String> = Vec::new();
    let mut fit_warnings: Vec<LossWarning> = Vec::new();
    // Only the parts that were given; the core sums them (`LossTotal::new`).
    let mut parts = InductorLosses::default();
    if let Some(c) = core {
        let (r, p_core, fit) = core_result(c).map_err(|e| format!("core: {e}"))?;
        parts.p_core = p_core;
        out["core"] = r;
        fit_warnings = fit;
    }
    if let Some(w) = winding {
        let (model, t) = winding_model(w).map_err(|e| format!("winding: {e}"))?;
        let rho = conductor(w).map_err(|e| format!("winding: {e}"))?.0;
        let (mut r, p_winding) = winding_result(&model, t, w, &mut warnings)?;
        r["rho_ohm_m"] = match rho {
            Some(rho_20) => json!(resistivity(rho_20, model.alpha_t, t)
                .map_err(|e| format!("winding: {}", core_error(e, &[])))?),
            None => Value::Null,
        };
        parts.p_winding = p_winding.unwrap_or_default();
        out["winding"] = r;
    }
    let total = LossTotal::new(0.0, Some(&parts), fit_warnings).map_err(|e| core_error(e, &[]))?;
    // Loss-model warnings first (with warning_details), then the winding's text-only ones.
    let mut all = ResultWarnings::from_losses(&total.warnings);
    for w in warnings {
        all.text(w);
    }
    out["total_w"] = json!(total.total);
    all.insert_into(&mut out);
    Ok(out)
}

/// Steinmetz parameters and fit range of a core block: inline `steinmetz` (range from
/// `fit_range`) or a library `material` (its range unless `fit_range` is given).
fn core_material(c: &Value) -> Result<(SteinmetzParams, Option<SteinmetzFitRange>), String> {
    let (sp, lib_fit) = match (c.get("steinmetz"), c.get("material")) {
        (Some(s), None) => (
            SteinmetzParams {
                k: num(s, "k", None).map_err(|e| format!("steinmetz: {e}"))?,
                alpha: num(s, "alpha", None).map_err(|e| format!("steinmetz: {e}"))?,
                beta: num(s, "beta", None).map_err(|e| format!("steinmetz: {e}"))?,
            },
            None,
        ),
        (None, Some(m)) => {
            let id = m.as_str().ok_or("material must be a library id (string)")?;
            let mat = jouleon_library::find_magnetic_material(id).ok_or_else(|| {
                format!(
                    "unknown magnetic material: {id}; library: {}",
                    super::design::material_ids()
                )
            })?;
            let lib = |e: jouleon_library::LibraryError| format!("library: {e}");
            (
                mat.steinmetz_params().map_err(lib)?,
                Some(mat.core_fit_range().map_err(lib)?),
            )
        }
        (Some(_), Some(_)) => return Err("give steinmetz or material, not both".into()),
        (None, None) => return Err("missing object: steinmetz (or a library material)".into()),
    };
    let fit = match c.get("fit_range") {
        None => lib_fit,
        Some(r) if r.is_object() => {
            let bound = |k: &str| match r.get(k) {
                None => Ok(None),
                Some(x) => x
                    .as_f64()
                    .map(Some)
                    .ok_or_else(|| format!("fit_range.{k} must be a number, got {x}")),
            };
            Some(SteinmetzFitRange {
                f_min: bound("f_min")?,
                f_max: bound("f_max")?,
                b_peak_min: bound("b_peak_min")?,
                b_peak_max: bound("b_peak_max")?,
                t_min: bound("t_min")?,
                t_max: bound("t_max")?,
            })
        }
        Some(other) => return Err(format!("fit_range must be an object, got {other}")),
    };
    Ok((sp, fit))
}

/// Core result block, the core loss in W and the fit-range warnings (empty without a range).
fn core_result(c: &Value) -> Result<(Value, f64, Vec<LossWarning>), String> {
    let (sp, fit) = core_material(c)?;
    let t_core = match c.get("t_core") {
        None => None,
        Some(x) => Some(
            x.as_f64()
                .ok_or_else(|| format!("t_core must be a number in °C, got {x}"))?,
        ),
    };
    let v_e = num(c, "v_e", None)?;
    let flux = c.get("flux").ok_or("missing object: flux")?;
    let fnum = |k: &str| num(flux, k, None).map_err(|e| format!("flux: {e}"));
    let ce = |e| core_error(e, &[]);
    // Without a core temperature the temperature bounds are not checked (the operating-point
    // temperature then is irrelevant; any finite value).
    let (fit, t_check) = match (fit, t_core) {
        (Some(r), None) => (
            Some(SteinmetzFitRange {
                t_min: None,
                t_max: None,
                ..r
            }),
            20.0,
        ),
        (fit, t) => (fit, t.unwrap_or(20.0)),
    };
    // Core loss, fit-range warnings and, for triangle / piecewise-linear flux, the iGSE
    // equivalent frequencies of the ramps in Hz (the frequencies the fit range is checked at;
    // none for a constant flux).
    // Largest |B(t)| in T of the given flux for the saturation check (#275): sine |b_dc| + B̂,
    // triangle |b_dc| + ΔB/2 (the loss itself is zero-mean Steinmetz, b_dc only shifts the
    // peak); piecewise linear: the largest corner magnitude (absolute values, DC included).
    let b_dc = match flux.get("b_dc") {
        None => 0.0,
        Some(_) => fnum("b_dc")?,
    };
    if !b_dc.is_finite() {
        return Err(format!("flux: b_dc must be finite, got {b_dc}"));
    }
    let b_abs_max: f64;
    let (loss, mut warnings, f_eq) = match flux.get("kind").and_then(Value::as_str) {
        Some("sine") => {
            let (f, b_peak) = (fnum("f")?, fnum("b_peak")?);
            b_abs_max = b_dc.abs() + b_peak.abs();
            let loss = sp.core_loss_sine(f, b_peak, v_e).map_err(ce)?;
            let w = match fit {
                Some(r) => r.check(f, b_peak, t_check).map_err(ce)?,
                None => Vec::new(),
            };
            (loss, w, None)
        }
        Some("triangle") => {
            let (f, delta_b, duty) = (fnum("f")?, fnum("delta_b")?, fnum("duty")?);
            b_abs_max = b_dc.abs() + 0.5 * delta_b.abs();
            let loss = sp.core_loss_triangle(f, delta_b, duty, v_e).map_err(ce)?;
            let w = match fit {
                Some(r) => r.check_triangle(f, delta_b, duty, t_check).map_err(ce)?,
                None => Vec::new(),
            };
            let f_eq = triangle_equivalent_frequencies(f, duty).map_err(ce)?;
            // A zero swing has no ramps and is not frequency-checked (as in the core).
            let f_eq = if delta_b == 0.0 {
                Vec::new()
            } else {
                f_eq.to_vec()
            };
            (loss, w, Some(f_eq))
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
            let last = b.len() - 1;
            if b[last] != b[0] {
                return Err(format!(
                    "flux: the period must be closed, b[last] = {} T must equal b[0] = {} T",
                    b[last], b[0]
                ));
            }
            b_abs_max = b.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            // The core drops the closing point; the period is the span of the corner times.
            let loss = sp.core_loss_closed_period(&t, &b, v_e).map_err(ce)?;
            let w = match fit {
                Some(r) => r.check_closed_period(&t, &b, t_check).map_err(ce)?,
                None => Vec::new(),
            };
            let f_eq = closed_period_equivalent_frequencies(&t, &b).map_err(ce)?;
            (loss, w, Some(f_eq))
        }
        other => {
            return Err(format!(
                "flux.kind must be sine, triangle or piecewise_linear, got {other:?}"
            ))
        }
    };
    // Saturation against B_sat(t_core) of a library material with a B_sat table; needs the
    // core temperature (no check without t_core).
    if let (Some(id), Some(t)) = (c.get("material").and_then(Value::as_str), t_core) {
        let table = jouleon_library::find_magnetic_material(id)
            .map(|m| m.b_sat)
            .unwrap_or_default();
        if !table.is_empty() && b_abs_max.is_finite() {
            let b_sat = jouleon_core::losses::b_sat_at(&table, t).map_err(ce)?;
            warnings
                .extend(jouleon_core::losses::saturation_warning(b_abs_max, b_sat).map_err(ce)?);
        }
    }
    let mut r = json!({
        "k_i": sp.k_i().map_err(ce)?,
        "p_v_w_per_m3": loss.p_v,
        "p_core_w": loss.p,
    });
    if let Some(f_eq) = f_eq {
        r["f_eq_hz"] = json!(f_eq);
    }
    Ok((r, loss.p, warnings))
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
            let (duty, delta_i) = (cnum("duty", None)?, cnum("delta_i", None)?);
            let ce = |e| format!("current: {}", core_error(e, &[]));
            let mut s = triangle_current_spectrum(
                cnum("f", None)?,
                cnum("i_dc", Some(0.0))?,
                delta_i,
                duty,
                n,
            )
            .map_err(ce)?;
            match c.get("tail").map(Value::as_bool) {
                None | Some(Some(true)) => {}
                Some(Some(false)) => s.tail_rms_sq = 0.0,
                Some(None) => return Err("current: tail must be true or false".into()),
            }
            let bound = triangle_remainder_bound(delta_i, duty, n).map_err(ce)?;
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
/// `report_frequencies` of `w`: R_dc, the loss split and the reported F_R / R_ac, plus the
/// winding loss in W when a current was given.
pub(super) fn winding_result(
    model: &WindingResistance,
    t: f64,
    w: &Value,
    warnings: &mut Vec<String>,
) -> Result<(Value, Option<f64>), String> {
    let ce = |e| format!("winding: {}", core_error(e, &[]));
    let r_dc = model.r_dc(t).map_err(ce)?;
    let mut out = json!({ "r_dc_ohm": r_dc, "t_winding_c": t });
    let mut p_winding = None;
    if let Some(c) = w.get("current") {
        let (s, bound, _) = spectrum(c).map_err(|e| format!("winding: {e}"))?;
        let b = model.loss_breakdown(&s, t).map_err(ce)?;
        let harmonics: Vec<Value> = b
            .harmonics
            .iter()
            .map(|h| json!({ "n": h.k, "f_hz": h.f, "i_rms_a": h.i_rms, "f_r": h.f_r, "p_w": h.p }))
            .collect();
        let total = b.total;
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
        out["p_dc_w"] = json!(b.p_dc);
        out["p_ac_w"] = json!(b.p_ac);
        out["p_winding_w"] = json!(total.p);
        out["p_extrapolated_w"] = json!(total.p_extrapolated);
        out["harmonics"] = json!(harmonics);
        if let Some(b) = bound {
            out["remainder_bound_a2"] = json!(b);
        }
        p_winding = Some(total.p);
    }
    if let Some(rf) = w.get("report_frequencies") {
        let fs = numbers(&json!({ "report_frequencies": rf }), "report_frequencies")
            .map_err(|e| format!("winding: {e}"))?;
        let mut clamped = false;
        let r_ac = fs
            .iter()
            .map(|&f| {
                let (f_r, c) = model.f_r(f, t).map_err(ce)?;
                let (r_ac, _) = model.r_ac(f, t).map_err(ce)?;
                clamped |= c;
                Ok(json!({ "f_hz": f, "f_r": f_r, "r_ac_ohm": r_ac }))
            })
            .collect::<Result<Vec<Value>, String>>()?;
        if clamped {
            warnings.push(
                "report_frequencies: F_R table clamped outside its frequency range".to_string(),
            );
        }
        out["r_ac"] = json!(r_ac);
    }
    Ok((out, p_winding))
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
        let c = sp().core_loss_sine(1e5, 0.1, 5e-6).unwrap();
        assert_eq!(r["core"]["p_core_w"], json!(c.p));
        assert_eq!(r["core"]["k_i"], json!(sp().k_i().unwrap()));
        assert_eq!(r["total_w"], json!(c.p));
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
        // Sine results carry no ramp frequencies.
        let sine = call(
            "magnetics_losses",
            &core_args(json!({ "kind": "sine", "f": 1e5, "b_peak": 0.1 })),
        )
        .unwrap();
        assert!(sine["core"].get("f_eq_hz").is_none());
    }

    #[test]
    fn piecewise_linear_fit_range_checked_per_ramp() {
        // Period 5 µs, ΔB = 0.12 T. Rise 1 → 2 µs by 0.12 T (full swing):
        // f_eq = 1/(2·1 µs) = 500 kHz. Fall 2 → 6 µs by 0.12 T in two slopes (0.1 T in 3 µs,
        // 0.02 T in 1 µs, the closing segment) is one ramp: 0.12/(2·0.12·4 µs) = 125 kHz.
        let mut a = core_args(json!({ "kind": "piecewise_linear",
            "t": [1e-6, 2e-6, 5e-6, 6e-6], "b": [0.0, 0.12, 0.02, 0.0] }));
        a["core"]["fit_range"] = json!({ "f_min": 1.3e5, "f_max": 4e5, "t_max": 100.0 });
        a["core"]["t_core"] = json!(110.0);
        let r = call("magnetics_losses", &a).unwrap();
        let f_eq = r["core"]["f_eq_hz"].as_array().unwrap();
        assert_eq!(f_eq.len(), 2);
        for (x, y) in f_eq.iter().zip([5e5, 1.25e5]) {
            assert!((x.as_f64().unwrap() / y - 1.0).abs() < 1e-12, "{x} vs {y}");
        }
        let w: Vec<&str> = r["warnings"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_str().unwrap())
            .collect();
        // 500 kHz above 400 kHz, 125 kHz below 130 kHz, 110 °C above 100 °C.
        assert_eq!(w.len(), 3, "{w:?}");
        assert!(w[0].contains("frequency 500000"), "{w:?}");
        assert!(
            w[1].contains("frequency 12499") || w[1].contains("frequency 125000"),
            "{w:?}"
        );
        assert!(w[2].contains("temperature"), "{w:?}");
        assert!(w.iter().all(|w| !w.contains("not checked")));
        // A triangle without swing has no ramps (P2 of the P6-CORE-01 review).
        let z = call(
            "magnetics_losses",
            &core_args(json!({ "kind": "triangle", "f": 1e5, "delta_b": 0.0, "duty": 0.2 })),
        )
        .unwrap();
        assert_eq!(z["core"]["f_eq_hz"], json!([]));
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
        let s = triangle_current_spectrum(2e5, 5.0, 2.0, 0.4, 8).unwrap();
        let w = model().loss(&s, 80.0).unwrap();
        let rw = &r["winding"];
        assert_eq!(rw["p_winding_w"], json!(w.p));
        assert_eq!(rw["p_extrapolated_w"], json!(w.p_extrapolated));
        assert_eq!(rw["r_dc_ohm"], json!(model().r_dc(80.0).unwrap()));
        assert_eq!(rw["i_rms_a"], json!(s.i_rms_total()));
        assert_eq!(rw["tail_rms_sq_a2"], json!(s.tail_rms_sq));
        assert_eq!(
            rw["remainder_bound_a2"],
            json!(triangle_remainder_bound(2.0, 0.4, 8).unwrap())
        );
        let h = rw["harmonics"].as_array().unwrap();
        assert_eq!(h.len(), 8);
        assert_eq!(h[2]["n"], json!(3));
        assert_eq!(h[2]["f_hz"], json!(6e5));
        assert_eq!(h[2]["i_rms_a"], json!(s.i_rms[2]));
        assert_eq!(h[2]["f_r"], json!(model().f_r(6e5, 80.0).unwrap().0));
        let b = model().loss_breakdown(&s, 80.0).unwrap();
        assert_eq!(rw["p_dc_w"], json!(b.p_dc));
        assert_eq!(rw["p_ac_w"], json!(b.p_ac));
        assert_eq!(h[2]["p_w"], json!(b.harmonics[2].p));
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
            json!(m.r_ac(1e6, 100.0).unwrap().0)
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

    #[test]
    fn library_material_brings_its_saturation_flux_density() {
        // example-ferrite: B_sat = 0.49 T at 25 °C, 0.39 T at 100 °C (linear in between,
        // library data). Saturation needs t_core; the fit range is set wide so that only the
        // saturation check can warn.
        let core = |kind: Value, t_core: Option<f64>| {
            let mut c = json!({ "core": { "material": "example-ferrite", "v_e": 3e-6,
                "fit_range": {}, "flux": kind } });
            if let Some(t) = t_core {
                c["core"]["t_core"] = json!(t);
            }
            c
        };
        let sine = |b: f64| json!({ "kind": "sine", "f": 1e5, "b_peak": b });
        let w = |a: &Value| call("magnetics_losses", a).unwrap()["warnings"].clone();
        assert_eq!(w(&core(sine(0.48), Some(25.0))), json!([]));
        let sat = w(&core(sine(0.50), Some(25.0)));
        assert_eq!(sat.as_array().unwrap().len(), 1, "{sat}");
        assert!(
            sat[0].as_str().unwrap().starts_with("core saturates"),
            "{sat}"
        );
        // At 100 °C B_sat = 0.39 T: 0.40 T saturates; at 62.5 °C B_sat = 0.44 T: 0.43 T does not.
        assert_eq!(
            w(&core(sine(0.40), Some(100.0))).as_array().unwrap().len(),
            1
        );
        assert_eq!(w(&core(sine(0.43), Some(62.5))), json!([]));
        assert_eq!(
            w(&core(sine(0.45), Some(62.5))).as_array().unwrap().len(),
            1
        );
        // DC bias (buck inductor of buck-inductor.jouleon): B_dc = 0.45 T, ΔB = 0.09 T gives
        // |B|max = 0.45 + 0.045 = 0.495 T > 0.49 T at 25 °C; without b_dc only 0.045 T.
        let biased = |b_dc: Option<f64>| {
            let mut f = json!({ "kind": "triangle", "f": 2e5, "delta_b": 0.09, "duty": 0.25 });
            if let Some(b) = b_dc {
                f["b_dc"] = json!(b);
            }
            f
        };
        assert_eq!(w(&core(biased(None), Some(25.0))), json!([]));
        let sat = w(&core(biased(Some(0.45)), Some(25.0)));
        assert_eq!(sat.as_array().unwrap().len(), 1, "{sat}");
        assert!(sat[0].as_str().unwrap().contains("0.495"), "{sat}");
        assert_eq!(
            w(&core(biased(Some(-0.44)), Some(25.0))),
            json!([]),
            "0.44 + 0.045 = 0.485 T < 0.49 T"
        );
        // No core temperature: no saturation check.
        assert_eq!(w(&core(sine(0.60), None)), json!([]));
        // Triangle: |B|max = ΔB/2; piecewise linear: largest |corner|.
        let tri = json!({ "kind": "triangle", "f": 1e5, "delta_b": 1.0, "duty": 0.5 });
        assert_eq!(w(&core(tri, Some(25.0))).as_array().unwrap().len(), 1);
        let pwl = json!({ "kind": "piecewise_linear", "t": [0.0, 2e-6, 1e-5],
            "b": [-0.1, 0.5, -0.1] });
        assert_eq!(w(&core(pwl, Some(25.0))).as_array().unwrap().len(), 1);
    }

    #[test]
    fn library_material_brings_its_fit_range() {
        let mat = jouleon_library::find_magnetic_material("example-ferrite").unwrap();
        let sp = mat.steinmetz_params().unwrap();
        let fit = mat.core_fit_range().unwrap();
        let core = |b_peak: f64| {
            json!({ "core": { "material": "example-ferrite", "v_e": 3e-6,
                "flux": { "kind": "sine", "f": 1e5, "b_peak": b_peak } } })
        };
        let r = call("magnetics_losses", &core(0.35)).unwrap();
        let want = sp.core_loss_sine(1e5, 0.35, 3e-6).unwrap();
        assert_eq!(r["core"]["p_core_w"], json!(want.p));
        let w = fit.check(1e5, 0.35, 20.0).unwrap();
        assert_eq!(w.len(), 1);
        assert_eq!(
            r["warnings"],
            json!([jouleon_io::loss_warning_message(&w[0])])
        );
        // Structured form (#170): B̂ = 0.35 T above the library's 0.02 … 0.3 T.
        assert_eq!(
            r["warning_details"],
            json!([{ "code": "outside_steinmetz_fit_range", "quantity": "flux_density_peak",
                     "unit": "T", "value": 0.35, "min": 0.02, "max": 0.3 }])
        );
        let ok = call("magnetics_losses", &core(0.1)).unwrap();
        assert_eq!(ok["warnings"], json!([]));
        assert_eq!(ok["warning_details"], json!([]));
        // An explicit range overrides the library's; temperature only with t_core.
        let mut a = core(0.1);
        a["core"]["fit_range"] = json!({ "t_max": 80.0 });
        assert_eq!(call("magnetics_losses", &a).unwrap()["warnings"], json!([]));
        a["core"]["t_core"] = json!(100.0);
        let r = call("magnetics_losses", &a).unwrap();
        assert!(
            r["warnings"][0].as_str().unwrap().contains("temperature"),
            "{r}"
        );
        // Triangle flux: checked at the ramps' equivalent frequencies f/(2D), f/(2(1 − D)).
        // D = 0.5 at 100 kHz: both 100 kHz, B̂ = 0.1 T, inside 20 … 500 kHz, 0.02 … 0.3 T.
        let tri = |duty: f64| {
            json!({ "core": { "material": "example-ferrite", "v_e": 3e-6,
                "flux": { "kind": "triangle", "f": 1e5, "delta_b": 0.2, "duty": duty } } })
        };
        let r = call("magnetics_losses", &tri(0.5)).unwrap();
        assert_eq!(r["warnings"], json!([]), "{r}");
        assert_eq!(r["core"]["f_eq_hz"], json!([1e5, 1e5]));
        // D = 0.05: the rise at 100 kHz/(2·0.05) = 1 MHz is above 500 kHz; the fall at
        // 100 kHz/1.9 ≈ 52.6 kHz is inside.
        let r = call("magnetics_losses", &tri(0.05)).unwrap();
        let w = fit.check_triangle(1e5, 0.2, 0.05, 20.0).unwrap();
        assert_eq!(w.len(), 1);
        assert_eq!(
            r["warnings"],
            json!([jouleon_io::loss_warning_message(&w[0])])
        );
        assert!(
            r["warnings"][0]
                .as_str()
                .unwrap()
                .contains("frequency 1000000 Hz"),
            "{r}"
        );
        // Exactly one of steinmetz and material.
        let mut both = core(0.1);
        both["core"]["steinmetz"] = json!({ "k": 1.0, "alpha": 1.0, "beta": 2.0 });
        assert!(call("magnetics_losses", &both)
            .unwrap_err()
            .contains("not both"));
        let mut bad = core(0.1);
        bad["core"]["material"] = json!("nope");
        assert!(call("magnetics_losses", &bad)
            .unwrap_err()
            .contains("unknown"));
    }
}
