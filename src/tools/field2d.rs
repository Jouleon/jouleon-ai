//! `field2d_rac_sweep` and `field2d_field_map`: JSON ↔ `jouleon_fem2d` eddy-current templates
//! (P5-AI-06).
//!
//! Only mapping: the template is built from the arguments, the solver crate computes the
//! R_ac(f) sweep ([`jouleon_fem2d::templates::rac_sweep`]) and the field map
//! ([`jouleon_fem2d::templates::EddyCurrentModel::field_map`], decimated by
//! [`jouleon_fem2d::FieldMap::decimate`]). The harmonic copper loss of `field2d_rac_sweep` is
//! the core [`jouleon_core::losses::WindingResistance::loss`] with the FEM F_R table, through the
//! same winding block as `magnetics_losses`; the one product here is R_dc = R'_dc·length
//! (per-unit-length result times the conductor length, as `field2d_extract_rl` does for L).

use jouleon_core::losses::{AcFactorTable, AcResistanceFactor, WindingResistance};
use jouleon_fem2d::templates::{self, EddyCurrentModel};
use jouleon_fem2d::FieldQuantity;
use serde_json::{json, Value};

use super::{array, core_error, magnetics, num, refinement};

/// Eddy-current templates of `field2d_rac_sweep` and `field2d_field_map`.
pub(super) const EDDY_TEMPLATES: [&str; 6] = [
    "round_wire",
    "tube",
    "slot_conductor",
    "two_wire",
    "foil_winding",
    "busbar",
];

/// Largest number of sweep frequencies (count; the solver's limit is higher).
const MAX_FREQUENCIES: usize = 64;
/// Default and largest `max_triangles` of `field2d_field_map` (count).
const DEFAULT_MAX_TRIANGLES: usize = 10_000;
const MAX_TRIANGLES: usize = 100_000;

/// Template description shared by both tools.
macro_rules! templates_text {
    () => {
        "Templates (planar cross-section, per unit length, loop current \
    +I with return): round_wire (geometry radius, r_return), tube (r_inner, r_outer, r_return), \
    slot_conductor (height, width; ideal iron), two_wire (radius, distance), foil_winding \
    (layers, thickness, gap, width: Dowell's 1D foil stack in an ideal core window), busbar \
    (width, thickness, r_return); materials sigma, mu_r."
    };
}

/// Schema properties of the template, geometry, materials, fineness and refinement.
fn template_properties() -> serde_json::Map<String, Value> {
    let v = json!({
        "template": { "type": "string", "enum": EDDY_TEMPLATES, "description": "Eddy-current geometry template (see the tool description)" },
        "geometry": {
            "type": "object",
            "description": "Template dimensions in m (fields per template, see the tool description)",
            "properties": {
                "radius": { "type": "number", "description": "round_wire, two_wire: wire radius in m" },
                "r_return": { "type": "number", "description": "round_wire, tube, busbar: radius of the coaxial thin return conductor (A = 0) in m" },
                "r_inner": { "type": "number", "description": "tube: inner radius in m" },
                "r_outer": { "type": "number", "description": "tube: outer radius in m" },
                "distance": { "type": "number", "description": "two_wire: centre-to-centre distance in m (> 2·radius)" },
                "height": { "type": "number", "description": "slot_conductor: conductor height in m" },
                "width": { "type": "number", "description": "slot_conductor: conductor width in m; foil_winding: foil width = window height in m; busbar: bar width in m" },
                "layers": { "type": "integer", "description": "foil_winding: number of foil layers m (count), 1 to 32", "minimum": 1, "maximum": templates::eddy::MAX_FOIL_LAYERS },
                "thickness": { "type": "number", "description": "foil_winding: foil thickness in m; busbar: bar thickness in m" },
                "gap": { "type": "number", "description": "foil_winding: insulation gap between foils in m, >= 0", "default": 0.0 }
            }
        },
        "materials": {
            "type": "object",
            "description": "Material constants",
            "properties": {
                "sigma": { "type": "number", "description": "Conductivity of the conductor(s) in S/m" },
                "mu_r": { "type": "number", "description": "Relative permeability of the conductor(s) (dimensionless)", "default": 1.0 },
                "iron": { "type": "string", "enum": ["ideal"], "description": "slot_conductor: slot iron model (mu -> infinity)", "default": "ideal" }
            },
            "required": ["sigma"]
        },
        "fineness": { "type": "number", "description": "Mesh fineness (dimensionless), 1 = default mesh, 2 = half the element size; range (0, 16]", "default": 1.0 },
        "refinement": { "type": "integer", "description": "Number of uniform refinements of the fineness mesh (count), 0 to 3", "default": 0, "minimum": 0, "maximum": 3 }
    });
    match v {
        Value::Object(m) => m,
        _ => unreachable!("literal object"),
    }
}

/// The eddy-current model of `template`, or `None` if `template` is not an eddy template.
pub(super) fn eddy_model(template: &str, args: &Value) -> Result<Option<EddyCurrentModel>, String> {
    if !EDDY_TEMPLATES.contains(&template) {
        return Ok(None);
    }
    let empty = json!({});
    let g = args.get("geometry").ok_or("missing object: geometry")?;
    let m = args.get("materials").unwrap_or(&empty);
    let gnum =
        |key: &str| num(g, key, None).map_err(|_| format!("geometry: missing number: {key}"));
    let sigma = num(m, "sigma", None).map_err(|_| "materials: missing number: sigma")?;
    let mu_r = num(m, "mu_r", Some(1.0))?;
    let fineness = num(args, "fineness", Some(1.0))?;
    let fem = |e: jouleon_core::Error| e.to_string();
    let model = match template {
        "round_wire" => {
            templates::round_wire(gnum("radius")?, gnum("r_return")?, sigma, mu_r, fineness)
        }
        "tube" => templates::tube(
            gnum("r_inner")?,
            gnum("r_outer")?,
            gnum("r_return")?,
            sigma,
            mu_r,
            fineness,
        ),
        "slot_conductor" => {
            match m.get("iron").map_or(Some("ideal"), Value::as_str) {
                Some("ideal") => {}
                _ => return Err("materials.iron must be \"ideal\" (mu -> infinity)".into()),
            }
            templates::slot_conductor(gnum("height")?, gnum("width")?, sigma, mu_r, fineness)
        }
        "two_wire" => {
            templates::two_wire(gnum("radius")?, gnum("distance")?, sigma, mu_r, fineness)
        }
        "foil_winding" => {
            let layers = g
                .get("layers")
                .and_then(Value::as_u64)
                .ok_or("geometry: missing integer: layers (count)")?;
            templates::foil_winding(
                usize::try_from(layers).unwrap_or(usize::MAX),
                gnum("thickness")?,
                num(g, "gap", Some(0.0))?,
                gnum("width")?,
                sigma,
                mu_r,
                fineness,
            )
        }
        "busbar" => templates::busbar(
            gnum("width")?,
            gnum("thickness")?,
            gnum("r_return")?,
            sigma,
            mu_r,
            fineness,
        ),
        _ => unreachable!("checked against EDDY_TEMPLATES"),
    };
    model.map(Some).map_err(fem)
}

fn template_arg(args: &Value) -> Result<&str, String> {
    let t = args
        .get("template")
        .and_then(Value::as_str)
        .ok_or("missing string: template")?;
    if EDDY_TEMPLATES.contains(&t) {
        Ok(t)
    } else {
        Err(format!(
            "unknown template: {t} (supported: {})",
            EDDY_TEMPLATES.join(", ")
        ))
    }
}

// ---------------------------------------------------------------------------------------------
// field2d_rac_sweep
// ---------------------------------------------------------------------------------------------

/// Description of `field2d_rac_sweep`.
pub(super) const RAC_SWEEP_DESCRIPTION: &str = concat!(
    "2D eddy-current FEM R_ac(f) sweep of a conductor template: R'_dc from the static \
         (f = 0) solve and R'(f), L'(f), F_R = R'(f)/R'_dc at every sweep frequency (each with \
         its own skin-depth graded mesh). Returns r_dc_ohm_per_m, points[{f_hz, r_ohm_per_m, \
         l_h_per_m, f_r, delta_skin_m}] and f_r_table {kind: table, f, factor}, the shape \
         magnetics_losses takes as winding.f_r. With length and current also the harmonic \
         copper loss through it (winding block as magnetics_losses: p_dc_w, p_ac_w, \
         p_winding_w, harmonics; R_dc = R'_dc·length, F_R from the table, t_winding_c = 20 is a \
         label only: the FEM uses the fixed sigma given and alpha_T = 0, so no temperature is \
         implied). ",
    templates_text!(),
    " Units: m, S/m, Hz, Ω/m, H/m, Ω, A, W."
);

/// Input schema of `field2d_rac_sweep`.
pub(super) fn rac_sweep_schema() -> Value {
    let mut p = template_properties();
    p.insert(
        "frequencies".into(),
        json!({ "type": "array", "description": "Sweep frequencies in Hz, > 0 and strictly increasing", "minItems": 1, "maxItems": MAX_FREQUENCIES, "items": { "type": "number", "description": "Frequency in Hz" } }),
    );
    p.insert(
        "length".into(),
        json!({ "type": "number", "description": "Conductor (loop) length in m, > 0; needed with current: R = R'·length" }),
    );
    p.insert(
        "current".into(),
        magnetics::current_schema(
            "Optional loop current for the harmonic copper loss (as winding.current of magnetics_losses)",
        ),
    );
    json!({ "type": "object", "properties": p, "required": ["template", "geometry", "materials", "frequencies"] })
}

/// `field2d_rac_sweep`.
pub(super) fn field2d_rac_sweep(args: &Value) -> Result<Value, String> {
    let template = template_arg(args)?;
    let freqs = array(args, "frequencies")?
        .iter()
        .map(|v| {
            v.as_f64()
                .ok_or_else(|| format!("frequencies: every entry must be a number in Hz, got {v}"))
        })
        .collect::<Result<Vec<f64>, String>>()?;
    if freqs.is_empty() || freqs.len() > MAX_FREQUENCIES {
        return Err(format!(
            "frequencies: 1 to {MAX_FREQUENCIES} entries, got {}",
            freqs.len()
        ));
    }
    if let Some(f) = freqs.iter().find(|&&f| !(f > 0.0 && f.is_finite())) {
        return Err(format!("frequency {f} Hz: must be finite and > 0"));
    }
    if freqs.windows(2).any(|w| w[1] <= w[0]) {
        return Err("frequencies must be strictly increasing".into());
    }
    let refinement = refinement(args)?;
    // Parse the current before the (slow) solve so that bad input fails fast.
    let length = match (args.get("current"), args.get("length")) {
        (Some(c), _) => {
            magnetics::spectrum(c)?;
            let l = num(args, "length", None).map_err(|_| "current needs length in m")?;
            if !(l.is_finite() && l > 0.0) {
                return Err(format!("length must be finite and > 0 m, got {l}"));
            }
            Some(l)
        }
        (None, Some(_)) => None,
        (None, None) => None,
    };
    let model = eddy_model(template, args)?.ok_or("internal: not an eddy template")?;
    // The static point first: the sweep returns R'(0) = R'_dc of the same model and level.
    let mut with_dc = vec![0.0];
    with_dc.extend(&freqs);
    let pts = templates::rac_sweep(&model, &with_dc, refinement).map_err(|e| e.to_string())?;
    let r_dc = pts[0].r_ac_ohm_per_m;
    let pts = &pts[1..];
    let points: Vec<Value> = pts
        .iter()
        .map(|p| {
            json!({
                "f_hz": p.f_hz,
                "r_ohm_per_m": p.r_ac_ohm_per_m,
                "l_h_per_m": p.l_ac_h_per_m,
                "f_r": p.f_r,
                "delta_skin_m": if p.delta_skin_m.is_finite() { json!(p.delta_skin_m) } else { Value::Null },
            })
        })
        .collect();
    let table = AcFactorTable {
        frequencies: pts.iter().map(|p| p.f_hz).collect(),
        factors: pts.iter().map(|p| p.f_r).collect(),
    };
    let mut out = json!({
        "template": template,
        "refinement": refinement,
        "r_dc_ohm_per_m": r_dc,
        "points": points,
        "f_r_table": { "kind": "table", "f": table.frequencies, "factor": table.factors },
    });
    let mut warnings = Vec::new();
    if let Some(l) = length {
        // R_dc = R'_dc·l in the core; the FEM model is at its own (fixed) conductivity, so no
        // temperature coefficient and T = 20 °C (the reference of `r_dc_20`).
        let winding = WindingResistance::from_resistance_per_length(
            r_dc,
            l,
            0.0,
            AcResistanceFactor::Table(table),
        )
        .map_err(|e| format!("winding: {}", core_error(e, &[])))?;
        let w = json!({ "current": args["current"] });
        let (mut r, _) = magnetics::winding_result(&winding, 20.0, &w, &mut warnings)?;
        r["length_m"] = json!(l);
        out["winding"] = r;
    }
    out["warnings"] = json!(warnings);
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// field2d_field_map
// ---------------------------------------------------------------------------------------------

/// Description of `field2d_field_map`.
pub(super) const FIELD_MAP_DESCRIPTION: &str = concat!(
    "2D eddy-current FEM field map of a conductor template at one frequency for display: \
         one value per triangle (|J| peak current density in A/m² or time-averaged loss \
         density ½|J|²/sigma in W/m³) for the loop current current_peak (peak phasor). The \
         solve runs on the requested mesh; the map is decimated onto coarser refinement levels \
         until it has at most max_triangles triangles (area-weighted means, merge-free; for \
         display, not for loss extraction). Returns quantity, unit, min, max, nodes [[x, y] in \
         m], triangles [[i, j, k] node indices], values, regions (region id per triangle), \
         refinement_levels, triangles_solved. ",
    templates_text!(),
    " Units: m, S/m, Hz, A, A/m², W/m³."
);

/// Input schema of `field2d_field_map`.
pub(super) fn field_map_schema() -> Value {
    let mut p = template_properties();
    p.insert(
        "physics".into(),
        json!({ "type": "string", "enum": ["eddy_current"], "description": "Field problem (eddy_current: time-harmonic A-formulation of the templates)", "default": "eddy_current" }),
    );
    p.insert(
        "frequency".into(),
        json!({ "type": "number", "description": "Frequency in Hz, >= 0 (0 = DC current distribution)" }),
    );
    p.insert(
        "quantity".into(),
        json!({ "type": "string", "enum": ["current_density", "loss_density"], "description": "current_density: |J| in A/m² (peak); loss_density: ½|J|²/sigma in W/m³ (time average)", "default": "current_density" }),
    );
    p.insert(
        "current_peak".into(),
        json!({ "type": "number", "description": "Peak amplitude of the loop current in A, finite", "default": 1.0 }),
    );
    p.insert(
        "max_triangles".into(),
        json!({ "type": "integer", "description": "Largest number of returned triangles (count); the map is decimated onto coarser refinement levels; error if even the base mesh is larger (lower fineness)", "default": DEFAULT_MAX_TRIANGLES, "minimum": 1, "maximum": MAX_TRIANGLES }),
    );
    json!({ "type": "object", "properties": p, "required": ["template", "geometry", "materials", "frequency"] })
}

/// `field2d_field_map`.
pub(super) fn field2d_field_map(args: &Value) -> Result<Value, String> {
    match args
        .get("physics")
        .map_or(Some("eddy_current"), Value::as_str)
    {
        Some("eddy_current") => {}
        other => return Err(format!("physics must be \"eddy_current\", got {other:?}")),
    }
    let template = template_arg(args)?;
    let f = num(args, "frequency", None)?;
    if !(f >= 0.0 && f.is_finite()) {
        return Err(format!("frequency {f} Hz: must be finite and >= 0"));
    }
    let quantity = match args
        .get("quantity")
        .map_or(Some("current_density"), Value::as_str)
    {
        Some("current_density") => FieldQuantity::CurrentDensity,
        Some("loss_density") => FieldQuantity::LossDensity,
        other => {
            return Err(format!(
                "quantity must be current_density or loss_density, got {other:?}"
            ))
        }
    };
    let current = num(args, "current_peak", Some(1.0))?;
    let max_triangles = match args.get("max_triangles") {
        None => DEFAULT_MAX_TRIANGLES,
        Some(v) => v
            .as_u64()
            .filter(|&n| (1..=MAX_TRIANGLES as u64).contains(&n))
            .ok_or_else(|| {
                format!("max_triangles must be an integer 1 to {MAX_TRIANGLES} (count), got {v}")
            })? as usize,
    };
    let refinement = refinement(args)?;
    let model = eddy_model(template, args)?.ok_or("internal: not an eddy template")?;
    let fem = |e: jouleon_core::Error| e.to_string();
    let full = model
        .field_map(f, refinement, quantity, current, None)
        .map_err(fem)?;
    let solved = full.triangles.len();
    let map = full.decimate(max_triangles).map_err(fem)?;
    if map.triangles.len() > max_triangles {
        return Err(format!(
            "the base mesh has {} triangles, more than max_triangles = {max_triangles}; lower \
             fineness or raise max_triangles",
            map.triangles.len()
        ));
    }
    Ok(json!({
        "template": template,
        "frequency_hz": f,
        "quantity": quantity_name(quantity),
        "symbol": quantity.symbol(),
        "unit": map.unit,
        "min": map.min,
        "max": map.max,
        "nodes": map.nodes.iter().map(|p| [p.x, p.y]).collect::<Vec<_>>(),
        "triangles": map.triangles,
        "values": map.values,
        "regions": map.region_of_triangle.iter().map(|r| r.0).collect::<Vec<_>>(),
        "refinement": refinement,
        "refinement_levels": map.refinement_levels,
        "triangles_solved": solved,
    }))
}

fn quantity_name(q: FieldQuantity) -> &'static str {
    match q {
        FieldQuantity::CurrentDensity => "current_density",
        FieldQuantity::LossDensity => "loss_density",
        FieldQuantity::FluxDensity => "flux_density",
        FieldQuantity::VectorPotential => "vector_potential",
        FieldQuantity::ElectricField => "electric_field",
        FieldQuantity::Potential => "potential",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::call;

    fn wire() -> Value {
        json!({
            "template": "round_wire",
            "geometry": { "radius": 5e-4, "r_return": 5e-3 },
            "materials": { "sigma": 5.8e7 },
            "fineness": 0.5
        })
    }

    fn model() -> EddyCurrentModel {
        templates::round_wire(5e-4, 5e-3, 5.8e7, 1.0, 0.5).unwrap()
    }

    #[test]
    fn rac_sweep_passes_the_fem_table_through() {
        let mut a = wire();
        a["frequencies"] = json!([1e5, 3e5]);
        a["length"] = json!(2.0);
        a["current"] = json!({ "kind": "sine", "f": 1e5, "i_rms": 1.0 });
        let r = call("field2d_rac_sweep", &a).unwrap();
        let pts = templates::rac_sweep(&model(), &[0.0, 1e5, 3e5], 0).unwrap();
        assert_eq!(r["r_dc_ohm_per_m"], json!(pts[0].r_ac_ohm_per_m));
        assert_eq!(r["points"][1]["r_ohm_per_m"], json!(pts[2].r_ac_ohm_per_m));
        assert_eq!(r["points"][1]["f_r"], json!(pts[2].f_r));
        assert_eq!(r["f_r_table"]["factor"][0], json!(pts[1].f_r));
        // The table is the magnetics_losses input: the same winding loss.
        let m = call(
            "magnetics_losses",
            &json!({ "winding": {
                "r_dc_20": pts[0].r_ac_ohm_per_m * 2.0,
                "conductor": { "alpha_20": 0.0 }, "t_winding": 20.0,
                "f_r": r["f_r_table"], "current": a["current"]
            }}),
        )
        .unwrap();
        assert_eq!(r["winding"]["p_winding_w"], m["winding"]["p_winding_w"]);
        assert_eq!(r["winding"]["length_m"], json!(2.0));
    }

    #[test]
    fn rac_sweep_rejects_bad_input() {
        let with = |k: &str, v: Value| {
            let mut a = wire();
            a["frequencies"] = json!([1e5]);
            a[k] = v;
            a
        };
        let cases: Vec<(Value, &str)> = vec![
            (wire(), "frequencies"),
            (with("frequencies", json!([0.0])), "> 0"),
            (with("frequencies", json!([2e5, 1e5])), "increasing"),
            (with("template", json!("coax")), "unknown template"),
            (with("current", json!({ "kind": "dc", "i": 1.0 })), "length"),
            (with("geometry", json!({ "radius": 5e-4 })), "r_return"),
            (with("materials", json!({ "sigma": -1.0 })), "sigma"),
        ];
        for (a, msg) in cases {
            let e = call("field2d_rac_sweep", &a).unwrap_err();
            assert!(e.contains(msg), "{a}: {e}");
        }
    }

    #[test]
    fn field_map_is_the_decimated_fem_map() {
        let mut a = wire();
        a["frequency"] = json!(1e5);
        a["quantity"] = json!("loss_density");
        a["current_peak"] = json!(2.0);
        a["refinement"] = json!(1);
        let full = model()
            .field_map(1e5, 1, FieldQuantity::LossDensity, 2.0, None)
            .unwrap();
        let n = full.triangles.len();
        a["max_triangles"] = json!(n - 1);
        let r = call("field2d_field_map", &a).unwrap();
        let want = full.decimate(n - 1).unwrap();
        assert!(want.triangles.len() < n);
        assert_eq!(r["values"], json!(want.values));
        assert_eq!(r["triangles"], json!(want.triangles));
        assert_eq!(r["nodes"].as_array().unwrap().len(), want.nodes.len());
        assert_eq!(r["unit"], json!("W/m^3"));
        assert_eq!(r["max"], json!(want.max));
        assert_eq!(r["triangles_solved"], json!(n));
        assert_eq!(r["refinement_levels"], json!(0));
        // The base mesh alone exceeds a tiny cap: error, never an oversize map.
        a["max_triangles"] = json!(1);
        let e = call("field2d_field_map", &a).unwrap_err();
        assert!(e.contains("max_triangles"), "{e}");
    }

    #[test]
    fn field_map_rejects_bad_input() {
        let with = |k: &str, v: Value| {
            let mut a = wire();
            a["frequency"] = json!(1e5);
            a[k] = v;
            a
        };
        let cases: Vec<(Value, &str)> = vec![
            (wire(), "frequency"),
            (with("frequency", json!(-1.0)), ">= 0"),
            (with("quantity", json!("flux_density")), "quantity"),
            (with("max_triangles", json!(0)), "max_triangles"),
            (with("max_triangles", json!(1_000_000)), "max_triangles"),
            (with("physics", json!("electrostatic")), "physics"),
            (with("template", json!("bar")), "unknown template"),
        ];
        for (a, msg) in cases {
            let e = call("field2d_field_map", &a).unwrap_err();
            assert!(e.contains(msg), "{a}: {e}");
        }
    }

    #[test]
    fn foil_and_busbar_templates_build() {
        for (t, g) in [
            (
                "foil_winding",
                json!({ "layers": 3, "thickness": 1e-4, "gap": 2e-5, "width": 5e-3 }),
            ),
            (
                "busbar",
                json!({ "width": 4e-3, "thickness": 1e-3, "r_return": 1e-2 }),
            ),
        ] {
            let a = json!({ "template": t, "geometry": g, "materials": { "sigma": 5.8e7 }, "fineness": 0.5, "frequencies": [1e5] });
            let r = call("field2d_rac_sweep", &a).unwrap();
            assert!(r["points"][0]["f_r"].as_f64().unwrap() > 1.0, "{t}: {r}");
            let r = call("field2d_extract_rl", &a).unwrap();
            assert!(
                r["results"][0]["r_ohm_per_m"].as_f64().unwrap() > 0.0,
                "{t}"
            );
        }
    }
}
