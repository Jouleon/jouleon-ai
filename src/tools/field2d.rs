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
use jouleon_fem2d::{FieldMaps, FieldQuantity};
use serde_json::{json, Value};

use super::{array, cancel, core_error, magnetics, num, refinement};

/// Eddy-current templates of `field2d_rac_sweep` and `field2d_field_map`.
pub(super) const EDDY_TEMPLATES: [&str; 7] = [
    "round_wire",
    "tube",
    "slot_conductor",
    "two_wire",
    "foil_winding",
    "busbar",
    "busbar_pair",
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
    (width, thickness, r_return), busbar_pair (two bars facing each other across gap, +I and -I, open \
    space: width, thickness, gap); materials sigma, mu_r."
    };
}

/// Schema properties of the template, geometry, materials, fineness and refinement.
pub(super) fn template_properties() -> serde_json::Map<String, Value> {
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
                "width": { "type": "number", "description": "slot_conductor: conductor width in m; foil_winding: foil width = window height in m; busbar, busbar_pair: bar width in m" },
                "layers": { "type": "integer", "description": "foil_winding: number of foil layers m (count), 1 to 32", "minimum": 1, "maximum": templates::eddy::MAX_FOIL_LAYERS },
                "thickness": { "type": "number", "description": "foil_winding: foil thickness in m; busbar, busbar_pair: bar thickness in m" },
                "gap": { "type": "number", "description": "foil_winding: insulation gap between foils in m, >= 0; busbar_pair: gap between the bars in m, > 0", "default": 0.0 }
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

/// Geometry and material fields each planar template needs: `(template, geometry, materials)`.
///
/// The tools read exactly these fields (missing ones are tool errors); the schemas state them
/// with [`template_conditions`] so a grammar-constrained model cannot leave them out (#166).
const TEMPLATE_FIELDS: &[(&str, &[&str], &[&str])] = &[
    (
        "coax",
        &["r_inner", "r_outer_inner", "r_outer_outer"],
        &["sigma"],
    ),
    (
        "toroid_top_view",
        &[
            "r_core_inner",
            "r_core_outer",
            "height",
            "winding_thickness",
            "turns",
        ],
        &["mu_r_core"],
    ),
    ("round_wire", &["radius", "r_return"], &["sigma"]),
    ("tube", &["r_inner", "r_outer", "r_return"], &["sigma"]),
    ("slot_conductor", &["height", "width"], &["sigma"]),
    ("two_wire", &["radius", "distance"], &["sigma"]),
    (
        "foil_winding",
        &["layers", "thickness", "width"],
        &["sigma"],
    ),
    ("busbar", &["width", "thickness", "r_return"], &["sigma"]),
    ("busbar_pair", &["width", "thickness", "gap"], &["sigma"]),
];

/// Template-dependent `required` as a JSON Schema `allOf` list of `if`/`then` pairs: for each of
/// `templates` (in [`TEMPLATE_FIELDS`]) `geometry` and `materials` and their per-template fields
/// become required.
///
/// Placed at the top level of a tool schema, where some tool-use APIs reject combinators;
/// [`super::ToolSpec::client_input_schema`] removes it for those clients (`tools::call` checks
/// the same fields).
pub(super) fn template_conditions(templates: &[&str]) -> Value {
    let items: Vec<Value> = TEMPLATE_FIELDS
        .iter()
        .filter(|(t, _, _)| templates.contains(t))
        .map(|(t, geometry, materials)| {
            json!({
                "if": { "properties": { "template": { "const": t } }, "required": ["template"] },
                "then": {
                    "properties": {
                        "geometry": { "required": geometry },
                        "materials": { "required": materials }
                    },
                    "required": ["geometry", "materials"]
                }
            })
        })
        .collect();
    Value::Array(items)
}

/// Adds [`template_conditions`] for `templates` to an object schema as `allOf`.
pub(super) fn with_template_conditions(mut schema: Value, templates: &[&str]) -> Value {
    if let Value::Object(m) = &mut schema {
        m.insert("allOf".into(), template_conditions(templates));
    }
    schema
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
        "busbar_pair" => templates::busbar_pair(
            gnum("width")?,
            gnum("thickness")?,
            gnum("gap")?,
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
    with_template_conditions(
        json!({ "type": "object", "properties": p, "required": ["template", "geometry", "materials", "frequencies"] }),
        &EDDY_TEMPLATES,
    )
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
    let pts = templates::rac_sweep_observed(&model, &with_dc, refinement, &mut cancel::observer())
        .map_err(|e| e.to_string())?;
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
    "2D FEM field map of a template for display. physics eddy_current (default): conductor \
         template at one frequency, one value per triangle (|J| peak current density in A/m², \
         time-averaged loss density ½|J|²/sigma in W/m³ or peak flux density |B| in T) for the loop current current_peak \
         (peak phasor); nodal potential Re(A_z) in Wb/m at ωt = 0 (contours = flux lines). \
         physics electrostatic: template microstrip (geometry width, height, strip_thickness = \
         0 in m; materials eps_r) with the strip at voltage (V) against the ground plane, \
         half model x >= 0 (symmetric about x = 0), |E| in V/m (electric_field) or φ in V \
         (potential, triangle mean); nodal potential φ in V (contours = equipotentials); \
         gauss {charge_c_per_m: strip charge Q' = ∮D·n ds in C/m, c_f_per_m: C' of the same \
         solve in F/m, mismatch: Q'/(C'·V) - 1} (Gauss's law check; null at voltage 0). The \
         solve runs on the requested mesh; jouleon-fem2d decimates the map onto coarser \
         refinement levels until it has at most max_triangles triangles (area-weighted means, \
         merge-free; for display, not for loss extraction). Returns quantity, unit, min, max, \
         nodes [[x, y] in m], triangles [[i, j, k] node indices], values, regions (region id \
         per triangle), refinement_levels, triangles_solved; with contours = n also n contour \
         lines of the nodal potential at evenly spaced levels {level, segments [[x0, y0, x1, \
         y1] in m]} and nodal {quantity, unit, min, max, values per node} on the same nodes. \
         points [[x, y], ...] adds the field at these points from the solve on the requested \
         mesh (not the decimated map): eddy_current points [{x_m, y_m, region, \
         a_z_re_wb_per_m, a_z_im_wb_per_m, b_x_re_t, b_x_im_t, b_y_re_t, b_y_im_t (peak phasors \
         for current_peak, e^(jωt), phase relative to the current, B = (dA_z/dy, -dA_z/dx)), \
         b_abs_t = sqrt(|B_x|^2 + |B_y|^2)}]; \
         electrostatic points [{x_m, y_m, region, phi_v, e_x_v_per_m, e_y_v_per_m, \
         e_abs_v_per_m}] (x >= 0, half model). ",
    "Point values use a recovered gradient (quadratic fit to the nodal potentials inside one \
         material): at the default mesh typically within 0.2 to 2 % in smooth field regions \
         (inside a conductor with skin effect up to about 5 % of the surface field), about a \
         third of that after one refinement; not meaningful at a field singularity \
         (microstrip strip edge, sharp conductor corner), probe a few elements away. A point \
         outside the mesh is an error. ",
    templates_text!(),
    " Units: m, S/m, Hz, A, V, A/m², W/m³, V/m, Wb/m, C/m, F/m, T."
);

/// Input schema of `field2d_field_map`.
pub(super) fn field_map_schema() -> Value {
    let mut p = template_properties();
    p.insert(
        "template".into(),
        json!({ "type": "string", "enum": EDDY_TEMPLATES.iter().copied().chain(["microstrip"]).collect::<Vec<_>>(), "description": "Geometry template (see the tool description); microstrip needs physics electrostatic" }),
    );
    p.insert(
        "physics".into(),
        json!({ "type": "string", "enum": ["eddy_current", "electrostatic"], "description": "Field problem: eddy_current (time-harmonic A-formulation of the conductor templates) or electrostatic (microstrip)", "default": "eddy_current" }),
    );
    p.insert(
        "frequency".into(),
        json!({ "type": "number", "description": "eddy_current: frequency in Hz, >= 0 (0 = DC current distribution)" }),
    );
    p.insert(
        "quantity".into(),
        json!({ "type": "string", "enum": ["current_density", "loss_density", "flux_density", "electric_field", "potential"], "description": "eddy_current: current_density |J| in A/m² (peak, default), loss_density ½|J|²/sigma in W/m³ (time average) or flux_density |B| in T (peak); electrostatic: electric_field |E| in V/m (default) or potential φ in V" }),
    );
    p.insert(
        "current_peak".into(),
        json!({ "type": "number", "description": "eddy_current: peak amplitude of the loop current in A, finite", "default": 1.0 }),
    );
    p.insert(
        "voltage".into(),
        json!({ "type": "number", "description": "electrostatic: strip potential against the ground plane in V, finite", "default": 1.0 }),
    );
    p.insert(
        "max_triangles".into(),
        json!({ "type": "integer", "description": "Largest number of returned triangles (count); the map is decimated onto coarser refinement levels (always within the cap; a cap below 64 is an error)", "default": DEFAULT_MAX_TRIANGLES, "minimum": 1, "maximum": MAX_TRIANGLES }),
    );
    p.insert(
        "contours".into(),
        json!({ "type": "integer", "description": "Number of contour lines of the nodal potential (flux lines / equipotentials) at evenly spaced levels inside [min, max] (count); 0 = none and no nodal block", "default": 0, "minimum": 0, "maximum": MAX_CONTOURS }),
    );
    p.insert(
        "points".into(),
        super::fem_input::points_schema(
            "the field of the solve there is returned in points (eddy_current: A_z and B, \
             electrostatic: potential and E)",
        ),
    );
    with_template_conditions(
        json!({ "type": "object", "properties": p, "required": ["template", "geometry", "materials"] }),
        &EDDY_TEMPLATES,
    )
}

/// Largest `contours` of `field2d_field_map` (count).
const MAX_CONTOURS: u64 = 100;

/// `field2d_field_map`.
pub(super) fn field2d_field_map(args: &Value) -> Result<Value, String> {
    let physics = match args
        .get("physics")
        .map_or(Some("eddy_current"), Value::as_str)
    {
        Some(p @ ("eddy_current" | "electrostatic")) => p,
        other => {
            return Err(format!(
                "physics must be \"eddy_current\" or \"electrostatic\", got {other:?}"
            ))
        }
    };
    let (max_triangles, contours) = map_options(args)?;
    let refinement = refinement(args)?;
    let fem = |e: jouleon_core::Error| e.to_string();
    let pts = super::fem_input::points(args)?;
    let quantity_arg = args.get("quantity").map(|q| q.as_str().ok_or(q));
    let (maps, mut out) = if physics == "eddy_current" {
        let template = template_arg(args)?;
        let f = num(args, "frequency", None)?;
        if !(f >= 0.0 && f.is_finite()) {
            return Err(format!("frequency {f} Hz: must be finite and >= 0"));
        }
        let quantity = match quantity_arg {
            None | Some(Ok("current_density")) => FieldQuantity::CurrentDensity,
            Some(Ok("loss_density")) => FieldQuantity::LossDensity,
            Some(Ok("flux_density")) => FieldQuantity::FluxDensity,
            other => {
                return Err(format!(
                    "quantity must be current_density, loss_density or flux_density for eddy_current, got \
                     {other:?}"
                ))
            }
        };
        let current = num(args, "current_peak", Some(1.0))?;
        let model = eddy_model(template, args)?.ok_or("internal: not an eddy template")?;
        let maps = model
            .field_map_observed(
                f,
                refinement,
                quantity,
                current,
                None,
                &mut cancel::observer(),
            )
            .map_err(fem)?;
        let mut out = json!({ "template": template, "physics": physics, "frequency_hz": f });
        if !pts.is_empty() {
            let (_, probes) = model
                .solve_with_probe(f, refinement, current, &pts)
                .map_err(fem)?;
            out["points"] = super::probe::harmonic_json(&probes, &super::probe::no_names);
        }
        (maps, out)
    } else {
        let template = args
            .get("template")
            .and_then(Value::as_str)
            .ok_or("missing string: template")?;
        if template != "microstrip" {
            return Err(format!(
                "unknown template for electrostatic: {template} (supported: microstrip)"
            ));
        }
        let quantity = match quantity_arg {
            None | Some(Ok("electric_field")) => FieldQuantity::ElectricField,
            Some(Ok("potential")) => FieldQuantity::Potential,
            other => {
                return Err(format!(
                    "quantity must be electric_field or potential for electrostatic, got \
                     {other:?}"
                ))
            }
        };
        let empty = json!({});
        let g = args.get("geometry").ok_or("missing object: geometry")?;
        let m = args.get("materials").unwrap_or(&empty);
        let gnum =
            |key: &str| num(g, key, None).map_err(|_| format!("geometry: missing number: {key}"));
        let voltage = num(args, "voltage", Some(1.0))?;
        let model = templates::microstrip(
            gnum("width")?,
            gnum("height")?,
            num(g, "strip_thickness", Some(0.0))?,
            num(m, "eps_r", None).map_err(|_| "materials: missing number: eps_r")?,
            num(args, "fineness", Some(1.0))?,
        )
        .map_err(fem)?;
        let mut observer = cancel::observer();
        // The Gauss's-law check of jouleon-fem2d needs V != 0 (its mismatch is relative).
        let (maps, gauss) = if voltage == 0.0 {
            let m = model.field_map_observed(refinement, voltage, quantity, None, &mut observer);
            (m.map_err(fem)?, Value::Null)
        } else {
            let (m, g) = model
                .field_map_gauss_observed(refinement, voltage, quantity, None, &mut observer)
                .map_err(fem)?;
            let g = json!({
                "charge_c_per_m": g.charge_c_per_m,
                "c_f_per_m": g.c_f_per_m,
                "mismatch": g.mismatch,
            });
            (m, g)
        };
        let mut out = json!({ "template": template, "physics": physics, "voltage_v": voltage,
                "half_model": true, "gauss": gauss });
        if !pts.is_empty() {
            let probes = model.probe(refinement, voltage, &pts).map_err(fem)?;
            out["points"] = super::probe::electric_json(&probes, &super::probe::no_names);
        }
        (maps, out)
    };
    let display = maps_json(maps, max_triangles, contours)?;
    if let (Value::Object(o), Value::Object(d)) = (&mut out, display) {
        o.extend(d);
    }
    out["refinement"] = json!(refinement);
    Ok(out)
}

/// Display JSON of field maps (layout of `field2d_field_map`): the maps decimated to at most
/// `max_triangles` triangles by jouleon-fem2d, with `contours` contour lines of the nodal
/// field (0 = none and no `nodal` block). Keys: quantity, symbol, unit, min, max, nodes,
/// triangles, values, regions, refinement_levels, triangles_solved, contours, nodal.
pub(super) fn maps_json(
    maps: FieldMaps,
    max_triangles: usize,
    contours: usize,
) -> Result<Value, String> {
    let fem = |e: jouleon_core::Error| e.to_string();
    let solved = maps.map.triangles.len();
    let FieldMaps { map, nodal } = maps.decimated(Some(max_triangles)).map_err(fem)?;
    let mut out = json!({});
    out["quantity"] = json!(quantity_name(map.quantity));
    out["symbol"] = json!(map.quantity.symbol());
    out["unit"] = json!(map.unit);
    out["min"] = json!(map.min);
    out["max"] = json!(map.max);
    out["nodes"] = json!(map.nodes.iter().map(|p| [p.x, p.y]).collect::<Vec<_>>());
    out["triangles"] = json!(map.triangles);
    out["values"] = json!(map.values);
    out["regions"] = json!(map
        .region_of_triangle
        .iter()
        .map(|r| r.0)
        .collect::<Vec<_>>());
    out["refinement_levels"] = json!(map.refinement_levels);
    out["triangles_solved"] = json!(solved);
    if contours > 0 {
        let lines = nodal.iso_lines(&nodal.iso_levels(contours)).map_err(fem)?;
        out["contours"] = json!(lines
            .iter()
            .map(|l| json!({
                "level": l.level,
                "segments": l.segments.iter().map(|[a, b]| [a.x, a.y, b.x, b.y]).collect::<Vec<_>>(),
            }))
            .collect::<Vec<_>>());
        out["nodal"] = json!({
            "quantity": quantity_name(nodal.quantity),
            "unit": nodal.unit,
            "min": nodal.min,
            "max": nodal.max,
            "values": nodal.values,
        });
    }
    Ok(out)
}

/// `max_triangles` and `contours` of a field-map request: (max_triangles, contours), counts.
pub(super) fn map_options(args: &Value) -> Result<(usize, usize), String> {
    let max_triangles = match args.get("max_triangles") {
        None => DEFAULT_MAX_TRIANGLES,
        Some(v) => v
            .as_u64()
            .filter(|&n| (1..=MAX_TRIANGLES as u64).contains(&n))
            .ok_or_else(|| {
                format!("max_triangles must be an integer 1 to {MAX_TRIANGLES} (count), got {v}")
            })? as usize,
    };
    let contours = match args.get("contours") {
        None => 0,
        Some(v) => v.as_u64().filter(|&n| n <= MAX_CONTOURS).ok_or_else(|| {
            format!("contours must be an integer 0 to {MAX_CONTOURS} (count), got {v}")
        })? as usize,
    };
    Ok((max_triangles, contours))
}

/// Schema properties `max_triangles` and `contours` of a field map (see [`map_options`]).
pub(super) fn map_option_properties() -> (Value, Value) {
    (
        json!({ "type": "integer", "description": "Largest number of returned triangles (count); the map is decimated onto coarser refinement levels (always within the cap; a cap below 64 is an error)", "default": DEFAULT_MAX_TRIANGLES, "minimum": 1, "maximum": MAX_TRIANGLES }),
        json!({ "type": "integer", "description": "Number of contour lines of the nodal field at evenly spaced levels inside [min, max] (count); 0 = none and no nodal block", "default": 0, "minimum": 0, "maximum": MAX_CONTOURS }),
    )
}

fn quantity_name(q: FieldQuantity) -> &'static str {
    match q {
        FieldQuantity::CurrentDensity => "current_density",
        FieldQuantity::LossDensity => "loss_density",
        FieldQuantity::FluxDensity => "flux_density",
        FieldQuantity::VectorPotential => "vector_potential",
        FieldQuantity::ElectricField => "electric_field",
        FieldQuantity::Potential => "potential",
        FieldQuantity::Temperature => "temperature",
        FieldQuantity::HeatFluxDensity => "heat_flux_density",
        FieldQuantity::MagneticFlux => "magnetic_flux",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::call;
    use jouleon_fem2d::Control;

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
            (with("quantity", json!("magnetic_flux")), "quantity"),
            (with("max_triangles", json!(0)), "max_triangles"),
            (with("max_triangles", json!(1_000_000)), "max_triangles"),
            (with("physics", json!("magnetostatic")), "physics"),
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

    #[test]
    fn field_map_electrostatic_microstrip_and_contours_pass_fem2d_through() {
        let a = json!({ "template": "microstrip", "physics": "electrostatic",
            "geometry": { "width": 1.9e-3, "height": 1e-3 }, "materials": { "eps_r": 4.4 },
            "voltage": 5.0, "quantity": "potential", "fineness": 0.5, "max_triangles": 500,
            "contours": 3 });
        let r = call("field2d_field_map", &a).unwrap();
        let full = templates::microstrip(1.9e-3, 1e-3, 0.0, 4.4, 0.5)
            .unwrap()
            .field_map_observed(0, 5.0, FieldQuantity::Potential, None, &mut |_| {
                Control::Continue
            })
            .unwrap();
        let n = full.map.triangles.len();
        let maps = full.decimated(Some(500)).unwrap();
        assert_eq!(r["values"], json!(maps.map.values));
        assert_eq!(r["triangles_solved"], json!(n));
        assert!(r["triangles"].as_array().unwrap().len() <= 500);
        assert_eq!(r["unit"], json!("V"));
        let levels = maps.nodal.iso_levels(3);
        let lines = maps.nodal.iso_lines(&levels).unwrap();
        assert_eq!(r["contours"].as_array().unwrap().len(), 3);
        assert_eq!(r["contours"][1]["level"], json!(levels[1]));
        assert_eq!(
            r["contours"][1]["segments"].as_array().unwrap().len(),
            lines[1].segments.len()
        );
        assert_eq!(r["nodal"]["values"], json!(maps.nodal.values));
        let g = templates::microstrip(1.9e-3, 1e-3, 0.0, 4.4, 0.5)
            .unwrap()
            .gauss_law(0, 5.0)
            .unwrap();
        assert_eq!(r["gauss"]["charge_c_per_m"], json!(g.charge_c_per_m));
        assert_eq!(r["gauss"]["c_f_per_m"], json!(g.c_f_per_m));
        assert_eq!(r["gauss"]["mismatch"], json!(g.mismatch));
        // Eddy-current contours are flux lines of A_z.
        let mut w = wire();
        w["frequency"] = json!(1e5);
        w["contours"] = json!(2);
        let r = call("field2d_field_map", &w).unwrap();
        assert_eq!(r["nodal"]["quantity"], json!("vector_potential"));
        // Bad combinations.
        let mut e = a.clone();
        e["quantity"] = json!("loss_density");
        assert!(call("field2d_field_map", &e)
            .unwrap_err()
            .contains("quantity"));
        e = a.clone();
        e["template"] = json!("coax");
        assert!(call("field2d_field_map", &e)
            .unwrap_err()
            .contains("microstrip"));
        e = a.clone();
        e["contours"] = json!(1000);
        assert!(call("field2d_field_map", &e)
            .unwrap_err()
            .contains("contours"));
    }
}
