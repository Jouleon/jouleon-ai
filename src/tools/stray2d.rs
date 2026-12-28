//! `field2d_stray_field`: flux density around conductors over the distance, and the voltage that it
//! induces in another circuit.
//!
//! Only mapping: field, distance and induced voltage come from [`jouleon_fem2d::stray`].

use jouleon_fem2d::axisymmetric::axisymmetric_flux_function;
use jouleon_fem2d::eddy::solve_eddy_current;
use jouleon_fem2d::magnetostatics::vector_potential;
use jouleon_fem2d::stray::{BelowFrom, Induced, StrayField, VictimLoop};
use jouleon_fem2d::templates::coaxial_coils;
use jouleon_fem2d::{ModelKind, Point2};
use serde::Deserialize;
use serde_json::{json, Value};

use super::fem_input::{custom_model, model_schema};
use super::field2d::{eddy_model, template_properties, with_template_conditions};
use super::{coils_arg, coils_schema, num, refinement};

pub(super) const DESCRIPTION: &str =
    "2D FEM stray field of conductors: flux density |B| along a line, the distance from which on it \
     stays below a value, and the voltage induced in a victim loop or a pair of conductors \
     (coupling M). Templates: two_wire (geometry radius, distance; wires at x = -distance/2 with +I and \
     x = +distance/2 with -I), busbar_pair (geometry width along x, thickness, gap in y; upper bar +I, lower \
     bar -I; laminated or facing busbars), both planar, per unit length, centred on (0, 0) in open space \
     with eddy currents in the conductors; coaxial_coils (list coils, body of revolution around r = 0: \
     cylindrical air coils in series, points are [r, z]); custom (free geometry in model, planar or \
     axisymmetric, e.g. an inductor with core and air gap; coil names the one that carries the \
     current). The line runs from `from` to `to`. A victim is, in a planar model, a loop of two \
     conductors along z (go, back, length), in an axisymmetric one a circle around the axis through \
     at = [r, z]. All values are peak values for current_peak at frequency; for a current edge the \
     induced voltage is M·di/dt. Results hold for straight, long conductors and for the drawn parts \
     only: pass the notes on. It does not say whether a limit for people or devices is met. Units: \
     m, S/m, Hz, A, T, Wb, H, V.";

/// Templates of the tool.
const TEMPLATES: [&str; 4] = ["two_wire", "busbar_pair", "coaxial_coils", "custom"];
/// Most points of the line in the result (count).
const MAX_POINTS: usize = 500;
/// Points with which the distance is looked for (count).
const SEARCH_POINTS: usize = 500;
/// Most victims (count).
const MAX_VICTIMS: usize = 16;

fn point_schema(what: &str) -> Value {
    json!({ "type": "array", "minItems": 2, "maxItems": 2, "description": what,
            "items": { "type": "number", "description": "Coordinate in m" } })
}

pub(super) fn input_schema() -> Value {
    let positive = |d: &str| json!({ "type": "number", "exclusiveMinimum": 0, "description": d });
    let mut p = template_properties();
    p.insert(
        "template".into(),
        json!({ "type": "string", "enum": TEMPLATES, "description": "Geometry template (see the tool description)" }),
    );
    p.insert("coils".into(), coils_schema());
    p.insert(
        "model".into(),
        model_schema("Stray field: draw enough air around the parts and give the outer boundary dirichlet A = 0."),
    );
    let more = json!({
        "coil": { "type": "string", "description": "custom: name of the coil that carries the current; default the first one" },
        "frequency": { "type": "number", "minimum": 0, "description": "Frequency in Hz; 0 = direct current, without an induced voltage" },
        "current_peak": positive("Peak value of the current in A (per turn)"),
        "from": point_schema("Start of the line [x, y] in m ([r, z] in an axisymmetric model), e.g. at the surface of the conductor"),
        "to": point_schema("End of the line in m"),
        "line_points": { "type": "integer", "minimum": 2, "maximum": MAX_POINTS, "description": "Points on the line, both ends included (count)", "default": 21 },
        "b_limit": positive("Peak flux density in T: the result has the distance from `from` from which on |B| stays below it"),
        "victims": {
            "type": "array", "maxItems": MAX_VICTIMS,
            "description": "Loops in which a voltage is induced",
            "items": { "type": "object", "properties": {
                "name": { "type": "string", "description": "Name in the result" },
                "go": point_schema("Planar model: place of one conductor in m"),
                "back": point_schema("Planar model: place of the return conductor in m"),
                "length": positive("Planar model: length along z in m"),
                "at": point_schema("Axisymmetric model: a point [r, z] of the circle in m"),
                "turns": { "type": "number", "exclusiveMinimum": 0, "description": "Turns of the loop (count)", "default": 1 }
            } }
        },
        "refinement": { "type": "integer", "minimum": 0, "maximum": 3, "description": "Number of uniform refinements of the mesh (count); default 0, for coaxial_coils 1" }
    });
    if let Value::Object(more) = more {
        p.extend(more);
    }
    with_template_conditions(
        json!({ "type": "object", "properties": p, "required": ["template", "frequency", "current_peak"] }),
        &["two_wire", "busbar_pair"],
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VictimArgs {
    #[serde(default)]
    name: Option<String>,
    go: Option<[f64; 2]>,
    back: Option<[f64; 2]>,
    length: Option<f64>,
    at: Option<[f64; 2]>,
    #[serde(default = "one")]
    turns: f64,
}

fn one() -> f64 {
    1.0
}

fn point([x, y]: [f64; 2]) -> Point2 {
    Point2::new(x, y)
}

fn read<T: serde::de::DeserializeOwned>(args: &Value, key: &str) -> Result<Option<T>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => serde_json::from_value(v.clone())
            .map(Some)
            .map_err(|e| format!("{key}: {e}")),
    }
}

fn fem(e: jouleon_core::Error) -> String {
    e.to_string()
}

/// The solved field, and whether the model is axisymmetric.
fn field(args: &Value, f: f64, current: f64) -> Result<(StrayField, bool), String> {
    let template = args.get("template").and_then(Value::as_str);
    let levels = |default: u32| match args.get("refinement") {
        None | Some(Value::Null) => Ok(default),
        Some(_) => refinement(args),
    };
    match template {
        Some(t @ ("two_wire" | "busbar_pair")) => {
            let model = eddy_model(t, args)?.ok_or("internal: not an eddy template")?;
            let s = model.stray_field(f, levels(0)?, current).map_err(fem)?;
            Ok((s, false))
        }
        Some("coaxial_coils") => {
            let levels = levels(1)?;
            let model = coaxial_coils(&coils_arg(args)?, num(args, "fineness", Some(1.0))?);
            let s = model.and_then(|m| m.stray_field(f, levels, current));
            Ok((s.map_err(fem)?, true))
        }
        Some("custom") => {
            let built = custom_model(args)?;
            let names = built.coil_names();
            let coil: Option<String> = read(args, "coil")?;
            let k = match &coil {
                Some(name) => built.coil_index(name).map_err(fem)?,
                None if names.is_empty() => {
                    return Err("model: the model has no conductors".into());
                }
                None => 0,
            };
            let mut currents = vec![0.0; names.len()];
            currents[k] = 1.0;
            let mesh = built.mesh();
            if matches!(built.kind(), ModelKind::Axisymmetric) {
                let problem = built.axisymmetric_problem().map_err(fem)?;
                let psi = axisymmetric_flux_function(&problem, &currents).map_err(fem)?;
                let s = StrayField::axisymmetric(mesh.clone(), &psi, f, current).map_err(fem)?;
                return Ok((s, true));
            }
            let s = if f == 0.0 {
                let problem = built.magnetostatic_problem().map_err(fem)?;
                let a = vector_potential(&problem, &currents).map_err(fem)?;
                StrayField::magnetostatic(mesh.clone(), &a, current)
            } else {
                let problem = built.eddy_problem(&names[k], f).map_err(fem)?;
                let a = solve_eddy_current(&problem).map_err(fem)?.a;
                StrayField::new(mesh.clone(), a, f, current)
            }
            .map_err(fem)?;
            Ok((s, false))
        }
        other => Err(format!(
            "unknown template: {other:?} (supported: {})",
            TEMPLATES.join(", ")
        )),
    }
}

/// The voltage and the coupling of `v`.
fn induced(field: &StrayField, v: &VictimArgs, axisymmetric: bool) -> Result<Induced, String> {
    if axisymmetric {
        let at = v.at.ok_or("give at = [r, z] in an axisymmetric model")?;
        if v.go.is_some() || v.back.is_some() || v.length.is_some() {
            return Err("go, back and length are for planar models".into());
        }
        return field.induced_coaxial(point(at), v.turns).map_err(fem);
    }
    let (Some(go), Some(back), Some(length), None) = (v.go, v.back, v.length, v.at) else {
        return Err("give go, back and length in a planar model".into());
    };
    let victim = VictimLoop {
        go: point(go),
        back: point(back),
        length,
        turns: v.turns,
    };
    field.induced(&victim).map_err(fem)
}

/// `field2d_stray_field`: `{template, line, below, victims, notes}`.
pub(super) fn field2d_stray_field(args: &Value) -> Result<Value, String> {
    let f = num(args, "frequency", None)?;
    let current = num(args, "current_peak", None)?;
    if !(f >= 0.0 && f.is_finite()) {
        return Err(format!("frequency {f} Hz: must be finite and >= 0"));
    }
    let from: Option<[f64; 2]> = read(args, "from")?;
    let to: Option<[f64; 2]> = read(args, "to")?;
    let victims: Vec<VictimArgs> = read(args, "victims")?.unwrap_or_default();
    let limit: Option<f64> = read(args, "b_limit")?;
    let n: usize = read(args, "line_points")?.unwrap_or(21);
    let line = match (from, to) {
        (Some(a), Some(b)) => Some((point(a), point(b))),
        (None, None) if limit.is_some() => return Err("b_limit needs from and to".into()),
        (None, None) if victims.is_empty() => {
            return Err("give a line (from, to) or victims".into());
        }
        (None, None) => None,
        _ => return Err("the line needs from and to".into()),
    };
    if !(2..=MAX_POINTS).contains(&n) {
        return Err(format!("line_points must be 2 to {MAX_POINTS} (count)"));
    }
    if victims.len() > MAX_VICTIMS {
        return Err(format!("at most {MAX_VICTIMS} victims"));
    }
    let (field, axisymmetric) = field(args, f, current)?;
    let mut out = json!({
        "template": args["template"], "frequency_hz": f, "current_peak_a": current,
        "axisymmetric": axisymmetric,
    });
    if let Some((a, b)) = line {
        let [x, y] = if axisymmetric { ["r", "z"] } else { ["x", "y"] };
        let points = field.along(a, b, n).map_err(fem)?;
        out["line"] = points
            .iter()
            .map(|p| {
                json!({
                    "distance_m": p.distance,
                    format!("{x}_m"): p.field.point.x, format!("{y}_m"): p.field.point.y,
                    format!("b_{x}_t"): p.field.b_t[0].norm(), format!("b_{y}_t"): p.field.b_t[1].norm(),
                    "b_abs_t": p.field.b_abs_t,
                })
            })
            .collect();
        if let Some(limit) = limit {
            let below = field.below_from(a, b, limit, SEARCH_POINTS).map_err(fem)?;
            out["below"] = match below {
                BelowFrom::Start => {
                    json!({ "b_limit_t": limit, "result": "on the whole line", "distance_m": 0.0 })
                }
                BelowFrom::Distance(d) => {
                    json!({ "b_limit_t": limit, "result": "from this distance on", "distance_m": d })
                }
                BelowFrom::Beyond => {
                    json!({ "b_limit_t": limit, "result": "not even at the end of the line", "distance_m": null })
                }
            };
        }
    }
    let results = victims.iter().enumerate().map(|(k, v)| {
        let i = induced(&field, v, axisymmetric).map_err(|e| format!("victims[{k}]: {e}"))?;
        Ok(json!({
            "name": v.name, "flux_linkage_wb": i.flux_linkage.norm(),
            "mutual_h": i.mutual.re, "voltage_v": i.voltage.norm(),
        }))
    });
    out["victims"] = Value::Array(results.collect::<Result<_, String>>()?);
    let mut notes = vec![
        "peak values; the field of everything that is not in the model (enclosure, ground planes, \
         other conductors) is missing",
        "the victim carries no current itself: its own load and shielding are not included",
    ];
    if axisymmetric {
        notes.push(
            "the winding is a body of revolution without eddy currents; its leads are missing",
        );
    } else {
        notes.push(
            "planar model: conductors straight and endless along z. The real field of a short \
             arrangement falls faster with the distance, near ends and bends it differs, and a loop \
             whose plane is perpendicular to z has no flux here",
        );
    }
    out["notes"] = json!(notes);
    Ok(out)
}
