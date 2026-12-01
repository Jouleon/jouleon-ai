//! Shared input mapping of the field tools: the free geometry model (`model`, JSON of
//! [`jouleon_fem2d::custom::CustomModel`]), evaluation points and the size guards that keep the
//! assistant from starting runs that take minutes (V12-AI-01).
//!
//! Only mapping and limits; every number of a result comes from jouleon-fem2d or jouleon-core.

use jouleon_fem2d::custom::{BuiltModel, CustomModel};
use jouleon_fem2d::Point2;
use serde_json::{json, Value};

use super::num;

/// Largest mesh (triangles, count) a thermal or transient tool solves.
pub(super) const MAX_SOLVE_TRIANGLES: usize = 100_000;
/// Largest number of time steps (count) of `field2d_transient`.
pub(super) const MAX_STEPS: usize = 20_000;
/// Largest product time steps × triangles of `field2d_transient` (count): about a minute of
/// a release build (one PCG solve per step on the mesh).
pub(super) const MAX_STEP_TRIANGLES: f64 = 5e7;
/// Largest number of evaluation points (count).
pub(super) const MAX_POINTS: usize = 64;

/// Error unless `triangles` (count) is within [`MAX_SOLVE_TRIANGLES`].
pub(super) fn check_triangles(triangles: usize) -> Result<(), String> {
    if triangles > MAX_SOLVE_TRIANGLES {
        Err(format!(
            "mesh too large: {triangles} triangles (limit {MAX_SOLVE_TRIANGLES}); use a smaller \
             fineness or refinement, or a larger max_element_size in the model"
        ))
    } else {
        Ok(())
    }
}

/// Schema of the `model` argument (a custom model object).
pub(super) fn model_schema(use_for: &str) -> Value {
    json!({
        "type": "object",
        "description": format!(
            "template custom: free 2D model (JSON layout of jouleon-fem2d custom models, version \
             1, all lengths in m): version, model_kind {{kind: planar, length_z}} or \
             {{kind: axisymmetric}}, materials [{{name, sigma, mu_r, eps_r, lambda, q, alpha \
             (K^-1), rho_c (J/m³/K, transient heat conduction), bh_curve ([[H in A/m, B in \
             T], ...])}}], shapes \
             [{{name, material, type rectangle (x0, y0, x1, y1) | circle (center [x, y], \
             radius) | polygon (vertices [[x, y], ...])}}] (nested shapes become holes filled \
             by the inner shape), outer_boundary {{kind: outermost_shape}} or {{kind: air_box, \
             name, material, factor}}, boundary_conditions [{{name, on {{shape}} or {{segment \
             {{from, to}}}}, condition {{type dirichlet, value}} | {{type neumann}} | {{type \
             convection, h, t_amb}} | {{type fixed_temperature, t}}}}], conductors [{{name, \
             coil, shapes, direction positive|negative, kind solid | stranded with turns}}], \
             electrodes [{{name, shapes, voltage, ground}}], mesh {{fineness, \
             max_element_size, min_angle_deg, refinements}}. Units: m, S/m, W/m/K, W/m³, \
             J/m³/K, W/m²/K, °C, V, K^-1, A/m, T. {use_for}"
        )
    })
}

/// The custom model of `args.model`, with `fineness` (if given) replacing the model's mesh
/// fineness and `refinement` (count, 0 to 3) added to its uniform refinements, built into
/// mesh and problem data by jouleon-fem2d. The mesh is checked with [`check_triangles`].
pub(super) fn custom_model(args: &Value) -> Result<BuiltModel, String> {
    let m = args
        .get("model")
        .filter(|m| m.is_object())
        .ok_or("template custom needs the object model (custom model JSON)")?;
    let mut model: CustomModel =
        serde_json::from_value(m.clone()).map_err(|e| format!("model: {e}"))?;
    if args.get("fineness").is_some() {
        model.mesh.fineness = num(args, "fineness", None)?;
    }
    model.mesh.refinements = model
        .mesh
        .refinements
        .saturating_add(super::refinement(args)?);
    let built = model.build().map_err(|e| format!("model: {e}"))?;
    check_triangles(built.mesh().triangles.len())?;
    Ok(built)
}

/// Name of the shape whose region is `id` in a built custom model.
pub(super) fn shape_name(built: &BuiltModel, id: u32) -> Option<String> {
    built
        .shape_regions()
        .iter()
        .find(|(_, r)| r.map(|r| r.0) == Some(id))
        .map(|(n, _)| n.clone())
}

/// Schema of `points`: evaluation points [x, y] in m.
pub(super) fn points_schema(what: &str) -> Value {
    json!({
        "type": "array",
        "description": format!("Evaluation points [x, y] in m (at most {MAX_POINTS}); {what}"),
        "maxItems": MAX_POINTS,
        "items": {
            "type": "array",
            "minItems": 2,
            "maxItems": 2,
            "items": { "type": "number", "description": "Coordinate in m" }
        }
    })
}

/// The `points` argument ([x, y] in m, finite), empty if absent.
pub(super) fn points(args: &Value) -> Result<Vec<Point2>, String> {
    let Some(v) = args.get("points") else {
        return Ok(Vec::new());
    };
    let list = v
        .as_array()
        .ok_or("points must be an array of [x, y] in m")?;
    if list.len() > MAX_POINTS {
        return Err(format!(
            "points: at most {MAX_POINTS} entries, got {}",
            list.len()
        ));
    }
    list.iter()
        .enumerate()
        .map(|(k, p)| {
            let xy = p
                .as_array()
                .filter(|a| a.len() == 2)
                .and_then(|a| Some((a[0].as_f64()?, a[1].as_f64()?)))
                .filter(|(x, y)| x.is_finite() && y.is_finite())
                .ok_or_else(|| format!("points[{k}] must be [x, y] with finite numbers in m"))?;
            Ok(Point2::new(xy.0, xy.1))
        })
        .collect()
}
