//! `field2d_thermal`: JSON ↔ the steady-state heat conduction of jouleon-fem2d (F6,
//! [`jouleon_fem2d::thermal`]) on a template, a custom model or a Gmsh mesh, optionally heated
//! by the ohmic loss of a current (F3 / DC) with σ(T) coupling (V12-AI-01).
//!
//! Only mapping: the problem structs are filled from the arguments and the models' public
//! data; temperatures, heat flows, the energy balance, the loss density and the coupled fixed
//! point all come from jouleon-fem2d.

use jouleon_fem2d::custom::{BoundaryKind, BuiltModel};
use jouleon_fem2d::eddy::solve_eddy_current_observed;
use jouleon_fem2d::gmsh::parse_msh;
use jouleon_fem2d::templates::thermal::{
    busbar_on_plate, insulated_round_wire, BusbarOnPlate, ThermalModel, CONDUCTOR,
    MAX_THERMAL_REFINEMENT,
};
use jouleon_fem2d::thermal::{
    eddy_heat_source, heat_flux_density, heat_flux_field_map, solve_electro_thermal_observed,
    solve_thermal_axisymmetric_observed, solve_thermal_observed, thermal_field_maps,
    BoundarySelection, ConductorMaterial, ElectroThermalOptions, ElectroThermalProblem,
    ElectroThermalSolution, ThermalBoundary, ThermalCondition, ThermalGeometry, ThermalProblem,
    ThermalSolution,
};
use jouleon_fem2d::thermal_transient::{
    solve_thermal_transient_observed, InitialTemperature, ThermalIntegration,
    TransientThermalOptions, TransientThermalProblem,
};
use jouleon_fem2d::{MaterialId, Mesh, ModelKind, Point2, RegionId};
use serde_json::{json, Value};

use super::fem_input::{
    check_triangles, custom_model, model_schema, points, points_schema, shape_name,
};
use super::field2d::{map_option_properties, map_options, maps_json};
use super::mission::decimated_indices;
use super::{cancel, num};

/// Largest number of transient F6 steps (count).
const MAX_TRANSIENT_STEPS: usize = 100_000;
/// Largest steps × triangles of a transient F6 run (count), as the F5 tool limits its runs.
const MAX_TRANSIENT_WORK: usize = 50_000_000;

/// Templates and input forms of `field2d_thermal`.
const TEMPLATES: [&str; 4] = ["insulated_round_wire", "busbar_on_plate", "custom", "msh"];

/// Description of `field2d_thermal`.
pub(super) const DESCRIPTION: &str = "2D steady-state heat conduction (FEM F6, planar \
     cross-section, per unit length): -div(lambda grad T) = q with fixed-temperature and \
     convection boundaries (adiabatic elsewhere). Input forms (template): \
     insulated_round_wire (geometry r_wire, r_insulation; materials lambda_wire, \
     lambda_insulation; boundary h, t_amb on the outer surface; regions wire, insulation), \
     busbar_on_plate (geometry width, thickness, insulation_thickness, plate_width, \
     plate_thickness; materials lambda_bar, lambda_insulation, lambda_plate; boundary h, t_amb \
     on all free surfaces and t_sink on the plate bottom; regions busbar, insulation, plate; \
     busbar centred at x = 0 on y in [insulation_thickness, insulation_thickness + \
     thickness]), custom (model: free geometry with materials lambda and q, boundary \
     conditions convection / fixed_temperature, or dirichlet = temperature in °C when there \
     is no thermal-only condition), msh (msh: Gmsh .msh text, msh_scale, msh_materials per \
     physical surface name, msh_boundaries by region name or segment). Heat source: q \
     (templates: uniform in the conductor) or current_rms (ohmic loss of the current: \
     templates DC with sigma_20; custom through coil at frequency, F3 eddy-current loss \
     density for f > 0). With alpha the conductivity follows the mean conductor temperature, \
     sigma(T) = sigma_20/(1 + alpha·(T - 20 °C)), solved as a damped fixed point (custom: \
     sigma_20 is each conducting material's sigma). Returns t_max_c, t_min_c, \
     region_mean_t_c [{region, name, t_c}], boundaries [{name, kind, heat_w_per_m (leaving \
     the domain)}], source_w_per_m (total heat), energy_balance_error_w_per_m, points \
     [{x_m, y_m, t_c}], vertices, triangles; with a current electro_thermal {current_rms_a, \
     frequency_hz, r_ohm_per_m, loss_w_per_m or l_h_per_m, conductors [{material, \
     sigma_s_per_m, t_mean_c}], iterations}; with field_map the temperature map (field_map_quantity heat_flux_density: |q| in W/m² per triangle; layout of \
     field2d_field_map). Custom models: a material's own alpha (model JSON) is used for it, alpha (argument) \
     is the default of the others; the coupling runs when either is given. heat_flux: true adds \
     heat_flux {max_w_per_m2, x_m, y_m} (largest |q| = |-lambda grad T| of a triangle and its \
     centroid). Templates msh and custom: axisymmetric: true reads the mesh as a body of \
     revolution (x = r >= 0, y = z; heat flows and sources in W of the whole body, not W/m, \
     also given as boundaries[k].heat_w and source_w; custom: the model's model_kind \
     axisymmetric decides, the argument may repeat it); transient \
     {dt, steps, method backward_euler | crank_nicolson, t_initial, max_points} solves \
     rho_c·dT/dt - div(lambda grad T) = q from a uniform start temperature (rho_c in J/m³/K \
     required per msh_materials entry or custom model material) and returns transient {times_s, t_max_c, \
     region_mean_t_c [{region, name, t_c[k]}], boundary_heat [{name, heat[k]}], source[k], \
     stored_energy[k] (J/m or J), energy_balance_error_max}, min/max-decimated to about \
     max_points, plus the final field as t_max_c, t_min_c and points. Meshes above 100 000 \
     triangles are refused. Units: m, W/m/K, W/m³, J/m³/K, W/m²/K, W/m², °C, A, Hz, S/m, K^-1, \
     s, W/m (W axisymmetric), Ω/m.";

fn object(v: Value) -> serde_json::Map<String, Value> {
    match v {
        Value::Object(m) => m,
        _ => serde_json::Map::new(),
    }
}

/// Input schema of `field2d_thermal`.
pub(super) fn input_schema() -> Value {
    let (max_triangles, contours) = map_option_properties();
    let mut p = object(json!({
        "template": { "type": "string", "enum": TEMPLATES, "description": "Input form (see the tool description)" },
        "geometry": {
            "type": "object",
            "description": "Template dimensions in m",
            "properties": {
                "r_wire": { "type": "number", "description": "insulated_round_wire: wire radius in m" },
                "r_insulation": { "type": "number", "description": "insulated_round_wire: outer radius of the insulation in m (> r_wire)" },
                "width": { "type": "number", "description": "busbar_on_plate: busbar width in m" },
                "thickness": { "type": "number", "description": "busbar_on_plate: busbar thickness in m" },
                "insulation_thickness": { "type": "number", "description": "busbar_on_plate: thickness of the insulation layer under the busbar in m" },
                "plate_width": { "type": "number", "description": "busbar_on_plate: plate width in m (> width)" },
                "plate_thickness": { "type": "number", "description": "busbar_on_plate: plate thickness in m" }
            }
        },
        "materials": {
            "type": "object",
            "description": "Template thermal conductivities in W/m/K",
            "properties": {
                "lambda_wire": { "type": "number", "description": "insulated_round_wire: wire conductivity in W/m/K" },
                "lambda_insulation": { "type": "number", "description": "Insulation conductivity in W/m/K" },
                "lambda_bar": { "type": "number", "description": "busbar_on_plate: busbar conductivity in W/m/K" },
                "lambda_plate": { "type": "number", "description": "busbar_on_plate: plate conductivity in W/m/K" }
            }
        },
        "boundary": {
            "type": "object",
            "description": "Template boundary data",
            "properties": {
                "h": { "type": "number", "description": "Heat transfer coefficient of the convective surfaces in W/m²/K, > 0" },
                "t_amb": { "type": "number", "description": "Ambient temperature of the convective surfaces in °C" },
                "t_sink": { "type": "number", "description": "busbar_on_plate: temperature of the plate bottom (heat sink) in °C" }
            }
        },
        "q": { "type": "number", "description": "Templates: uniform heat source density in the conductor (wire, busbar) in W/m³" },
        "current_rms": { "type": "number", "description": "RMS current of the conductor (templates, DC) or coil (custom) in A; its ohmic loss is the heat source" },
        "frequency": { "type": "number", "description": "custom with current_rms: frequency in Hz, >= 0 (0 = DC; templates only 0)", "default": 0.0 },
        "coil": { "type": "string", "description": "custom with current_rms: coil name of the model (default: the first coil)" },
        "sigma_20": { "type": "number", "description": "Templates with current_rms: conductor conductivity at 20 °C in S/m" },
        "alpha": { "type": "number", "description": "Temperature coefficient of the resistivity in K^-1 (e.g. 0.00393 for copper); given: sigma(T) coupling; templates default 0" },
        "iteration": {
            "type": "object",
            "description": "Fixed-point options of the current-heated solve",
            "properties": {
                "tol": { "type": "number", "description": "Stop when every conductor mean temperature changes by less than tol in K", "default": 1e-3 },
                "max_iter": { "type": "integer", "description": "Maximum fixed-point iterations (count)", "default": 50, "minimum": 1, "maximum": 200 },
                "damping": { "type": "number", "description": "Damping of the update in 1, (0, 1]", "default": 1.0 },
                "t_max": { "type": "number", "description": "Runaway limit of a rising conductor temperature in °C", "default": 1000.0 }
            }
        },
        "msh": { "type": "string", "description": "template msh: text of a Gmsh .msh file (ASCII 4.1 or 2.2, 3-node triangles)" },
        "msh_scale": { "type": "number", "description": "template msh: factor from file units to m (dimensionless), e.g. 0.001 for a model drawn in mm", "default": 1.0 },
        "msh_materials": {
            "type": "object",
            "description": "template msh: per physical surface name (or tag as text) {lambda, q}",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "lambda": { "type": "number", "description": "Thermal conductivity in W/m/K, > 0" },
                    "q": { "type": "number", "description": "Heat source density in W/m³", "default": 0.0 },
                    "rho_c": { "type": "number", "description": "Volumetric heat capacity rho·c in J/m³/K, > 0 (transient only; e.g. copper 3.45e6)" }
                },
                "required": ["lambda"]
            }
        },
        "msh_boundaries": {
            "type": "array",
            "description": "template msh: thermal boundaries, each on the domain-boundary edges of a physical surface (region) or on a straight segment",
            "maxItems": 32,
            "items": {
                "type": "object",
                "properties": {
                    "name": { "type": "string", "description": "Label of the boundary in the result" },
                    "region": { "type": "string", "description": "Physical surface name (or tag as text)" },
                    "from": { "type": "array", "description": "Segment start [x, y] in m", "minItems": 2, "maxItems": 2, "items": { "type": "number", "description": "Coordinate in m" } },
                    "to": { "type": "array", "description": "Segment end [x, y] in m", "minItems": 2, "maxItems": 2, "items": { "type": "number", "description": "Coordinate in m" } },
                    "type": { "type": "string", "enum": ["fixed_temperature", "convection"], "description": "Condition" },
                    "t": { "type": "number", "description": "fixed_temperature: temperature in °C" },
                    "h": { "type": "number", "description": "convection: heat transfer coefficient in W/m²/K" },
                    "t_amb": { "type": "number", "description": "convection: ambient temperature in °C" }
                },
                "required": ["type"]
            }
        },
        "points": points_schema("temperatures there are returned in points"),
        "heat_flux": { "type": "boolean", "description": "Also return the largest heat flux density |q| in W/m² and where it occurs", "default": false },
        "axisymmetric": { "type": "boolean", "description": "template msh: the mesh is a body of revolution (x = r >= 0 in m, y = z in m); heat flows in W of the whole body. template custom: must agree with the model's model_kind (which decides)", "default": false },
        "transient": {
            "type": "object",
            "description": "template msh or custom: transient heat conduction instead of the steady state (needs rho_c in every msh_materials entry or meshed custom-model material)",
            "properties": {
                "dt": { "type": "number", "description": "Time step in s, > 0" },
                "steps": { "type": "integer", "description": "Number of time steps (count), 1 to 100000", "minimum": 1, "maximum": MAX_TRANSIENT_STEPS },
                "method": { "type": "string", "enum": ["backward_euler", "crank_nicolson"], "description": "Time integration", "default": "backward_euler" },
                "t_initial": { "type": "number", "description": "Uniform temperature at t = 0 in °C" },
                "max_points": { "type": "integer", "description": "Points per returned time series (count), >= 4, min/max-decimated", "default": 200, "minimum": 4, "maximum": 100000 }
            },
            "required": ["dt", "steps", "t_initial"]
        },
        "field_map": { "type": "boolean", "description": "Also return the temperature field map (triangle means, nodal values, isotherms with contours)", "default": false },
        "field_map_quantity": { "type": "string", "enum": ["temperature", "heat_flux_density"], "description": "Triangle quantity of field_map: temperature in °C or the heat flux density |q| = λ·|∇T| in W/m²; the nodal block and the isotherms stay the temperature", "default": "temperature" },
        "fineness": { "type": "number", "description": "Mesh fineness (dimensionless), 1 = default mesh, 2 = half the element size; range (0, 16]; custom: replaces the model's fineness", "default": 1.0 },
        "refinement": { "type": "integer", "description": "Uniform refinements of the mesh (count), templates 0 to 4, custom 0 to 3 (added to the model's)", "default": 0, "minimum": 0, "maximum": MAX_THERMAL_REFINEMENT }
    }));
    p.insert(
        "model".into(),
        model_schema("F6 needs lambda for every meshed material."),
    );
    p.insert("max_triangles".into(), max_triangles);
    p.insert("contours".into(), contours);
    let cond = |t: &str, then: Value| json!({ "if": { "properties": { "template": { "const": t } }, "required": ["template"] }, "then": then });
    json!({
        "type": "object",
        "properties": p,
        "required": ["template"],
        "allOf": [
            cond("insulated_round_wire", json!({
                "properties": {
                    "geometry": { "required": ["r_wire", "r_insulation"] },
                    "materials": { "required": ["lambda_wire", "lambda_insulation"] },
                    "boundary": { "required": ["h", "t_amb"] }
                },
                "required": ["geometry", "materials", "boundary"]
            })),
            cond("busbar_on_plate", json!({
                "properties": {
                    "geometry": { "required": ["width", "thickness", "insulation_thickness", "plate_width", "plate_thickness"] },
                    "materials": { "required": ["lambda_bar", "lambda_insulation", "lambda_plate"] },
                    "boundary": { "required": ["h", "t_amb", "t_sink"] }
                },
                "required": ["geometry", "materials", "boundary"]
            })),
            cond("custom", json!({ "required": ["model"] })),
            cond("msh", json!({ "required": ["msh", "msh_materials", "msh_boundaries"] }))
        ]
    })
}

/// The heat source of a template run.
enum Source {
    Q(f64),
    Current { i_rms: f64 },
}

fn source(args: &Value) -> Result<Option<Source>, String> {
    match (args.get("q"), args.get("current_rms")) {
        (Some(_), Some(_)) => Err("give either q (W/m³) or current_rms (A), not both".into()),
        (Some(_), None) => {
            let q = num(args, "q", None)?;
            if !q.is_finite() {
                return Err(format!("q must be finite W/m³, got {q}"));
            }
            Ok(Some(Source::Q(q)))
        }
        (None, Some(_)) => {
            let i = num(args, "current_rms", None)?;
            if !i.is_finite() {
                return Err(format!("current_rms must be finite A, got {i}"));
            }
            Ok(Some(Source::Current { i_rms: i }))
        }
        (None, None) => Ok(None),
    }
}

fn options(args: &Value) -> Result<ElectroThermalOptions, String> {
    let d = ElectroThermalOptions::default();
    let Some(it) = args.get("iteration") else {
        return Ok(d);
    };
    let max_iter = match it.get("max_iter") {
        None => d.max_iter,
        Some(v) => v
            .as_u64()
            .filter(|n| (1..=200).contains(n))
            .ok_or_else(|| {
                format!("iteration.max_iter must be an integer 1 to 200 (count), got {v}")
            })? as usize,
    };
    Ok(ElectroThermalOptions {
        tol: num(it, "tol", Some(d.tol))?,
        max_iter,
        damping: num(it, "damping", Some(d.damping))?,
        t_max_c: num(it, "t_max", Some(d.t_max_c))?,
    })
}

/// The frequency argument (Hz, finite, ≥ 0; default 0).
fn frequency(args: &Value) -> Result<f64, String> {
    let f = num(args, "frequency", Some(0.0))?;
    if f >= 0.0 && f.is_finite() {
        Ok(f)
    } else {
        Err(format!("frequency must be finite and >= 0 Hz, got {f}"))
    }
}

/// Everything the result writer needs: mesh, solution, names.
struct Solved<'a> {
    mesh: &'a Mesh,
    lambda: &'a [(MaterialId, f64)],
    solution: &'a ThermalSolution,
    boundaries: &'a [ThermalBoundary],
    boundary_names: Vec<String>,
    region_name: &'a dyn Fn(RegionId) -> Option<String>,
    refinement_levels: u32,
    /// Body of revolution: the heat flows are W of the whole body (also as `heat_w`).
    axisymmetric: bool,
}

fn result_json(s: &Solved<'_>, args: &Value, pts: &[Point2]) -> Result<Value, String> {
    let fem = |e: jouleon_core::Error| e.to_string();
    let sol = s.solution;
    let regions: Vec<Value> = sol
        .region_mean_t_c
        .iter()
        .map(|&(r, t)| json!({ "region": r.0, "name": (s.region_name)(r), "t_c": t }))
        .collect();
    let boundaries: Vec<Value> = s
        .boundaries
        .iter()
        .zip(&sol.boundary_heat_w_per_m)
        .enumerate()
        .map(|(k, (b, heat))| {
            let mut v = match b.condition {
                ThermalCondition::FixedTemperature { t_c } => {
                    json!({ "kind": "fixed_temperature", "t_c": t_c })
                }
                ThermalCondition::Convection { h, t_amb_c } => {
                    json!({ "kind": "convection", "h_w_per_m2_k": h, "t_amb_c": t_amb_c })
                }
            };
            v["name"] = json!(s.boundary_names.get(k));
            v["heat_w_per_m"] = json!(heat);
            if s.axisymmetric {
                v["heat_w"] = json!(heat);
            }
            v
        })
        .collect();
    let points = pts
        .iter()
        .map(|&p| {
            let t = sol.temperature_at(s.mesh, p).map_err(fem)?;
            Ok(json!({ "x_m": p.x, "y_m": p.y, "t_c": t }))
        })
        .collect::<Result<Vec<Value>, String>>()?;
    let mut out = json!({
        "t_max_c": sol.t_max_c,
        "t_min_c": sol.t_min_c,
        "region_mean_t_c": regions,
        "boundaries": boundaries,
        "source_w_per_m": sol.source_w_per_m,
        "energy_balance_error_w_per_m": sol.energy_balance_error_w_per_m,
        "points": points,
        "vertices": s.mesh.vertices.len(),
        "triangles": s.mesh.triangles.len(),
    });
    if s.axisymmetric {
        out["source_w"] = json!(sol.source_w_per_m);
    }
    if args
        .get("heat_flux")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        out["heat_flux"] = heat_flux_json(s.mesh, s.lambda, &sol.t_c)?;
    }
    if args
        .get("field_map")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        let (max_triangles, contours) = map_options(args)?;
        let mut maps = thermal_field_maps(s.mesh, sol, s.refinement_levels).map_err(fem)?;
        match args.get("field_map_quantity").map(|q| q.as_str().ok_or(q)) {
            None | Some(Ok("temperature")) => {}
            // |q| per triangle over the temperature isotherms (v2.9.0).
            Some(Ok("heat_flux_density")) => {
                maps.map =
                    heat_flux_field_map(s.mesh, s.lambda, sol, s.refinement_levels).map_err(fem)?;
            }
            Some(Ok(q)) => {
                return Err(format!(
                    "field_map_quantity must be temperature or heat_flux_density, got {q}"
                ))
            }
            Some(Err(q)) => return Err(format!("field_map_quantity must be a string, got {q}")),
        }
        out["field_map"] = maps_json(maps, max_triangles, contours)?;
    }
    Ok(out)
}

/// The triangle with the largest heat flux density of the field `t_c` (°C per vertex):
/// `{max_w_per_m2, x_m, y_m}` with the centroid of that triangle (fem2d `heat_flux_density`;
/// the magnitude of its two components and the vertex mean are display bookkeeping).
fn heat_flux_json(mesh: &Mesh, lambda: &[(MaterialId, f64)], t_c: &[f64]) -> Result<Value, String> {
    let q = heat_flux_density(mesh, lambda, t_c).map_err(|e| e.to_string())?;
    let best = q
        .iter()
        .map(|v| v[0].hypot(v[1]))
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1));
    let Some((k, max)) = best else {
        return Ok(Value::Null);
    };
    let tri = mesh.triangles[k];
    let c = |i: usize| {
        tri.iter()
            .map(|&v| [mesh.vertices[v].x, mesh.vertices[v].y][i])
            .sum::<f64>()
            / 3.0
    };
    Ok(json!({ "max_w_per_m2": max, "x_m": c(0), "y_m": c(1) }))
}

fn electro_thermal_json(
    e: &ElectroThermalSolution,
    materials: &[(String, ConductorMaterial)],
    i_rms: f64,
    f: f64,
) -> Value {
    let conductors: Vec<Value> = materials
        .iter()
        .zip(e.conductor_t_c.iter().zip(&e.sigma_s_per_m))
        .map(|((name, m), (t, s))| {
            json!({ "material": name, "sigma_20_s_per_m": m.sigma_20, "alpha_per_k": m.alpha,
                    "t_mean_c": t, "sigma_s_per_m": s })
        })
        .collect();
    json!({
        "current_rms_a": i_rms,
        "frequency_hz": f,
        "r_ohm_per_m": e.r_ohm_per_m,
        "loss_w_per_m": e.loss_w_per_m,
        "conductors": conductors,
        "iterations": e.iterations,
    })
}

/// `field2d_thermal`.
pub(super) fn field2d_thermal(args: &Value) -> Result<Value, String> {
    let template = args
        .get("template")
        .and_then(Value::as_str)
        .ok_or("missing string: template")?;
    let pts = points(args)?;
    map_options(args)?;
    let mut out = match template {
        "insulated_round_wire" | "busbar_on_plate" => template_run(template, args, &pts)?,
        "custom" => custom_run(args, &pts)?,
        "msh" => msh_run(args, &pts)?,
        other => {
            return Err(format!(
                "unknown template: {other} (supported: {})",
                TEMPLATES.join(", ")
            ))
        }
    };
    out["template"] = json!(template);
    Ok(out)
}

fn template_model(template: &str, args: &Value) -> Result<ThermalModel, String> {
    let empty = json!({});
    let g = args.get("geometry").ok_or("missing object: geometry")?;
    let m = args.get("materials").ok_or("missing object: materials")?;
    let b = args.get("boundary").unwrap_or(&empty);
    let n = |o: &Value, what: &str, key: &str| {
        num(o, key, None).map_err(|_| format!("{what}: missing number: {key}"))
    };
    let fineness = num(args, "fineness", Some(1.0))?;
    let fem = |e: jouleon_core::Error| e.to_string();
    if template == "insulated_round_wire" {
        insulated_round_wire(
            n(g, "geometry", "r_wire")?,
            n(g, "geometry", "r_insulation")?,
            n(m, "materials", "lambda_wire")?,
            n(m, "materials", "lambda_insulation")?,
            n(b, "boundary", "h")?,
            n(b, "boundary", "t_amb")?,
            fineness,
        )
        .map_err(fem)
    } else {
        busbar_on_plate(
            &BusbarOnPlate {
                width: n(g, "geometry", "width")?,
                thickness: n(g, "geometry", "thickness")?,
                insulation_thickness: n(g, "geometry", "insulation_thickness")?,
                plate_width: n(g, "geometry", "plate_width")?,
                plate_thickness: n(g, "geometry", "plate_thickness")?,
                lambda_bar: n(m, "materials", "lambda_bar")?,
                lambda_insulation: n(m, "materials", "lambda_insulation")?,
                lambda_plate: n(m, "materials", "lambda_plate")?,
                h: n(b, "boundary", "h")?,
                t_amb_c: n(b, "boundary", "t_amb")?,
                t_sink_c: n(b, "boundary", "t_sink")?,
            },
            fineness,
        )
        .map_err(fem)
    }
}

fn template_run(template: &str, args: &Value, pts: &[Point2]) -> Result<Value, String> {
    let refinement = match args.get("refinement") {
        None => 0,
        Some(v) => v
            .as_u64()
            .filter(|&k| k <= u64::from(MAX_THERMAL_REFINEMENT))
            .ok_or_else(|| {
                format!(
                    "refinement must be an integer 0 to {MAX_THERMAL_REFINEMENT} (count), got {v}"
                )
            })? as u32,
    };
    let src = source(args)?.ok_or("give a heat source: q (W/m³) or current_rms (A)")?;
    let model = template_model(template, args)?;
    let fem = |e: jouleon_core::Error| e.to_string();
    let mesh = model.mesh(refinement).map_err(fem)?;
    check_triangles(mesh.triangles.len())?;
    let names: &[&str] = if template == "insulated_round_wire" {
        &["wire", "insulation"]
    } else {
        &["busbar", "insulation", "plate"]
    };
    let boundary_names: Vec<String> = if template == "insulated_round_wire" {
        vec!["surface".into()]
    } else {
        vec!["sink".into(), "surface".into()]
    };
    let region_name = |r: RegionId| names.get(r.0 as usize).map(|s| (*s).to_string());
    let (solution, et) = match src {
        Source::Q(q) => {
            let qt = [(CONDUCTOR, q)];
            let problem = ThermalProblem {
                mesh: &mesh,
                lambda: &model.lambda,
                q: &qt,
                q_triangle: None,
                boundaries: &model.boundaries,
            };
            let s = solve_thermal_observed(&problem, &mut cancel::observer()).map_err(fem)?;
            (s, None)
        }
        Source::Current { i_rms } => {
            let f = frequency(args)?;
            if f != 0.0 {
                return Err(format!(
                    "frequency {f} Hz: the thermal templates support DC only (frequency 0); use \
                     template custom for an AC loss"
                ));
            }
            let sigma_20 = num(args, "sigma_20", None)
                .map_err(|_| "current_rms needs sigma_20 in S/m (conductor at 20 °C)")?;
            let alpha = num(args, "alpha", Some(0.0))?;
            let e = model
                .solve_electro_thermal_dc(i_rms, sigma_20, alpha, refinement, &options(args)?)
                .map_err(fem)?;
            let mat = ConductorMaterial {
                material: CONDUCTOR,
                sigma_20,
                alpha,
            };
            let block = electro_thermal_json(&e, &[(names[0].to_string(), mat)], i_rms, f);
            (e.thermal, Some(block))
        }
    };
    let mut out = result_json(
        &Solved {
            mesh: &mesh,
            lambda: &model.lambda,
            solution: &solution,
            boundaries: &model.boundaries,
            boundary_names,
            region_name: &region_name,
            refinement_levels: refinement,
            axisymmetric: false,
        },
        args,
        pts,
    )?;
    out["refinement"] = json!(refinement);
    if let Some(b) = et {
        out["electro_thermal"] = b;
    }
    Ok(out)
}

fn custom_run(args: &Value, pts: &[Point2]) -> Result<Value, String> {
    if args.get("q").is_some() || args.get("sigma_20").is_some() {
        return Err(
            "template custom takes q and sigma from the model's materials (no q or sigma_20 \
             argument)"
                .into(),
        );
    }
    let i_rms = match source(args)? {
        Some(Source::Current { i_rms }) => Some(i_rms),
        _ => None,
    };
    let f = frequency(args)?;
    let built = custom_model(args)?;
    let fem = |e: jouleon_core::Error| format!("model: {e}");
    let axisymmetric = matches!(built.kind(), ModelKind::Axisymmetric);
    if let Some(v) = args.get("axisymmetric") {
        let want = v.as_bool().ok_or("axisymmetric must be true or false")?;
        if want != axisymmetric {
            return Err(format!(
                "axisymmetric = {want} disagrees with the model's model_kind ({}); the model \
                 decides",
                if axisymmetric {
                    "axisymmetric"
                } else {
                    "planar"
                }
            ));
        }
    }
    let transient = args.get("transient");
    if i_rms.is_some() && (axisymmetric || transient.is_some()) {
        return Err(
            "current_rms (ohmic heating) needs a planar steady-state run; give the heat \
             source as the materials' q"
                .into(),
        );
    }
    let th = if axisymmetric {
        built.thermal_axisymmetric()
    } else {
        built.thermal()
    }
    .map_err(fem)?;
    let mesh = built.mesh();
    let region_name = |r: RegionId| shape_name(&built, r.0);
    let levels = built.model().mesh.refinements;
    if let Some(tr) = transient {
        let rho_c = built.rho_c_table().map_err(fem)?;
        let mut out = msh_transient(
            &TransientThermalProblem {
                mesh,
                geometry: if axisymmetric {
                    ThermalGeometry::Axisymmetric
                } else {
                    ThermalGeometry::Planar
                },
                lambda: &th.lambda,
                rho_c: &rho_c,
                q: &th.q,
                q_steps: None,
                boundaries: &th.boundaries,
                initial: InitialTemperature::Uniform(
                    num(tr, "t_initial", None)
                        .map_err(|_| "transient: missing number: t_initial (°C)".to_string())?,
                ),
            },
            tr,
            &th.boundary_names,
            &region_name,
            pts,
        )?;
        if args.get("heat_flux").and_then(Value::as_bool) == Some(true) {
            let t_c: Vec<f64> = out["final_t_c"]
                .as_array()
                .map(|a| a.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default();
            out["heat_flux"] = heat_flux_json(mesh, &th.lambda, &t_c)?;
        }
        if let Some(o) = out.as_object_mut() {
            o.remove("final_t_c");
        }
        out["axisymmetric"] = json!(axisymmetric);
        return Ok(out);
    }
    let (solution, et) = match i_rms {
        None if axisymmetric => (
            solve_thermal_axisymmetric_observed(&th.problem(mesh, None), &mut cancel::observer())
                .map_err(fem)?,
            None,
        ),
        None => (
            solve_thermal_observed(&th.problem(mesh, None), &mut cancel::observer())
                .map_err(fem)?,
            None,
        ),
        Some(i_rms) => {
            let coil = coil_name(&built, args)?;
            let eddy = built.eddy_problem(&coil, f).map_err(fem)?;
            let own_alpha = built.model().materials.iter().any(|m| m.alpha.is_some());
            if args.get("alpha").is_some() || own_alpha {
                let alpha = num(args, "alpha", Some(0.0))?;
                let materials = conducting_materials(&built, alpha)?;
                let cm: Vec<ConductorMaterial> = materials.iter().map(|(_, m)| *m).collect();
                let e = solve_electro_thermal_observed(
                    &ElectroThermalProblem {
                        mesh,
                        lambda: &th.lambda,
                        q: &th.q,
                        boundaries: &th.boundaries,
                        mu_r: eddy.mu_r,
                        conductor_materials: &cm,
                        conductors: eddy.conductors,
                        dirichlet: eddy.dirichlet,
                        frequency: f,
                        current_rms: i_rms,
                    },
                    &options(args)?,
                    &mut cancel::observer(),
                )
                .map_err(fem)?;
                let mut block = electro_thermal_json(&e, &materials, i_rms, f);
                block["coil"] = json!(coil);
                (e.thermal, Some(block))
            } else {
                let sol =
                    solve_eddy_current_observed(&eddy, &mut cancel::observer()).map_err(fem)?;
                let q = eddy_heat_source(&eddy, &sol, i_rms).map_err(fem)?;
                let s =
                    solve_thermal_observed(&th.problem(mesh, Some(&q)), &mut cancel::observer())
                        .map_err(fem)?;
                let block = json!({
                    "coil": coil,
                    "current_rms_a": i_rms,
                    "frequency_hz": f,
                    "r_ohm_per_m": sol.r_ohm_per_m,
                    "l_h_per_m": sol.l_h_per_m,
                });
                (s, Some(block))
            }
        }
    };
    let mut out = result_json(
        &Solved {
            mesh,
            lambda: &th.lambda,
            solution: &solution,
            boundaries: &th.boundaries,
            boundary_names: th.boundary_names.clone(),
            region_name: &region_name,
            refinement_levels: levels,
            axisymmetric,
        },
        args,
        pts,
    )?;
    if let Some(b) = et {
        out["electro_thermal"] = b;
    }
    out["axisymmetric"] = json!(axisymmetric);
    let bcs = &built.model().boundary_conditions;
    let thermal_only = bcs.iter().any(|b| {
        matches!(
            b.condition,
            BoundaryKind::Convection { .. } | BoundaryKind::FixedTemperature { .. }
        )
    });
    let dirichlet: Vec<&str> = bcs
        .iter()
        .filter(|b| matches!(b.condition, BoundaryKind::Dirichlet { .. }))
        .map(|b| b.name.as_str())
        .collect();
    if !thermal_only && !dirichlet.is_empty() {
        out["warnings"] = json!([format!(
            "the model has no convection or fixed_temperature condition: the dirichlet \
             condition(s) {} are used as fixed temperatures in °C (their value), e.g. an A = 0 \
             wall becomes T = 0 °C",
            dirichlet.join(", ")
        )]);
    }
    Ok(out)
}

/// The `coil` argument or the model's first coil.
fn coil_name(built: &BuiltModel, args: &Value) -> Result<String, String> {
    match args.get("coil") {
        Some(c) => c
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| "coil must be a string (coil name of the model)".into()),
        None => built
            .coil_names()
            .first()
            .cloned()
            .ok_or_else(|| "model: the model has no conductors (a current needs a coil)".into()),
    }
}

/// Every conducting (σ > 0) meshed material with σ_20 = its σ and its own α, or the default
/// `alpha` (K^-1) where the model gives none (`BuiltModel::conductor_materials`).
fn conducting_materials(
    built: &BuiltModel,
    alpha: f64,
) -> Result<Vec<(String, ConductorMaterial)>, String> {
    let out: Vec<(String, ConductorMaterial)> = built
        .conductor_materials(alpha)
        .map_err(|e| format!("model: {e}"))?
        .into_iter()
        .map(|m| {
            let name = built
                .model()
                .materials
                .get(m.material.0 as usize)
                .map(|x| x.name.clone())
                .unwrap_or_default();
            (name, m)
        })
        .collect();
    if out.is_empty() {
        return Err("model: no material with sigma > 0 S/m (nothing carries the current)".into());
    }
    Ok(out)
}

fn msh_run(args: &Value, pts: &[Point2]) -> Result<Value, String> {
    if args.get("current_rms").is_some() || args.get("q").is_some() {
        return Err(
            "template msh takes the heat source from msh_materials (q per region); \
             current_rms and q are not supported"
                .into(),
        );
    }
    let text = args
        .get("msh")
        .and_then(Value::as_str)
        .ok_or("template msh needs the string msh (.msh file text)")?;
    let scale = num(args, "msh_scale", Some(1.0))?;
    let fem = |e: jouleon_core::Error| e.to_string();
    let imp = parse_msh(text, scale).map_err(fem)?;
    check_triangles(imp.mesh.triangles.len())?;
    let key = |r: &jouleon_fem2d::gmsh::GmshRegion| r.name.clone().unwrap_or(r.id.0.to_string());
    let region_by = |name: &str| {
        imp.regions
            .iter()
            .find(|r| key(r) == name)
            .map(|r| r.id)
            .ok_or_else(|| {
                let known: Vec<String> = imp.regions.iter().map(key).collect();
                format!(
                    "msh: no physical surface '{name}' (known: {})",
                    known.join(", ")
                )
            })
    };
    let mats = args
        .get("msh_materials")
        .and_then(Value::as_object)
        .ok_or("template msh needs the object msh_materials")?;
    for name in mats.keys() {
        region_by(name)?;
    }
    let transient = args.get("transient");
    let axisymmetric = match args.get("axisymmetric") {
        None => false,
        Some(v) => v.as_bool().ok_or("axisymmetric must be true or false")?,
    };
    let mut lambda = Vec::new();
    let mut q = Vec::new();
    let mut rho_c = Vec::new();
    for r in &imp.regions {
        let k = key(r);
        let m = mats
            .get(&k)
            .ok_or_else(|| format!("msh_materials: missing entry for physical surface '{k}'"))?;
        let l = num(m, "lambda", None)
            .map_err(|_| format!("msh_materials.{k}: missing number: lambda"))?;
        lambda.push((MaterialId(r.id.0), l));
        q.push((MaterialId(r.id.0), num(m, "q", Some(0.0))?));
        if transient.is_some() {
            let c = num(m, "rho_c", None)
                .map_err(|_| format!("msh_materials.{k}: a transient run needs rho_c in J/m³/K"))?;
            rho_c.push((MaterialId(r.id.0), c));
        }
    }
    let list = args
        .get("msh_boundaries")
        .and_then(Value::as_array)
        .ok_or("template msh needs the array msh_boundaries")?;
    if list.len() > 32 {
        return Err(format!(
            "msh_boundaries: at most 32 entries, got {}",
            list.len()
        ));
    }
    let mut boundaries = Vec::new();
    let mut names = Vec::new();
    for (k, b) in list.iter().enumerate() {
        let what = format!("msh_boundaries[{k}]");
        let n = |key: &str| num(b, key, None).map_err(|_| format!("{what}: missing number: {key}"));
        let condition = match b.get("type").and_then(Value::as_str) {
            Some("fixed_temperature") => ThermalCondition::FixedTemperature { t_c: n("t")? },
            Some("convection") => ThermalCondition::Convection {
                h: n("h")?,
                t_amb_c: n("t_amb")?,
            },
            other => {
                return Err(format!(
                    "{what}: type must be fixed_temperature or convection, got {other:?}"
                ))
            }
        };
        let point = |key: &str| {
            b.get(key)
                .and_then(Value::as_array)
                .filter(|a| a.len() == 2)
                .and_then(|a| Some(Point2::new(a[0].as_f64()?, a[1].as_f64()?)))
                .ok_or_else(|| format!("{what}: {key} must be [x, y] in m"))
        };
        let selection = match (b.get("region"), b.get("from")) {
            (Some(r), None) => {
                let r = r
                    .as_str()
                    .ok_or_else(|| format!("{what}: region must be a string"))?;
                BoundarySelection::Regions(vec![region_by(r)?])
            }
            (None, Some(_)) => BoundarySelection::Segment {
                from: point("from")?,
                to: point("to")?,
            },
            _ => return Err(format!("{what}: give either region or from and to")),
        };
        let name = b
            .get("name")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("boundary {k}"));
        boundaries.push(ThermalBoundary {
            selection,
            condition,
        });
        names.push(name);
    }
    let region_name = |r: RegionId| {
        imp.regions
            .iter()
            .find(|g| g.id == r)
            .and_then(|g| g.name.clone())
    };
    if let Some(tr) = transient {
        let geometry = if axisymmetric {
            ThermalGeometry::Axisymmetric
        } else {
            ThermalGeometry::Planar
        };
        let mut out = msh_transient(
            &TransientThermalProblem {
                mesh: &imp.mesh,
                geometry,
                lambda: &lambda,
                rho_c: &rho_c,
                q: &q,
                q_steps: None,
                boundaries: &boundaries,
                initial: InitialTemperature::Uniform(
                    num(tr, "t_initial", None)
                        .map_err(|_| "transient: missing number: t_initial (°C)".to_string())?,
                ),
            },
            tr,
            &names,
            &region_name,
            pts,
        )?;
        if args.get("heat_flux").and_then(Value::as_bool) == Some(true) {
            let t_c: Vec<f64> = out["final_t_c"]
                .as_array()
                .map(|a| a.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default();
            out["heat_flux"] = heat_flux_json(&imp.mesh, &lambda, &t_c)?;
        }
        if let Some(o) = out.as_object_mut() {
            o.remove("final_t_c");
        }
        out["axisymmetric"] = json!(axisymmetric);
        return Ok(out);
    }
    let problem = ThermalProblem {
        mesh: &imp.mesh,
        lambda: &lambda,
        q: &q,
        q_triangle: None,
        boundaries: &boundaries,
    };
    let solution = if axisymmetric {
        solve_thermal_axisymmetric_observed(&problem, &mut cancel::observer())
    } else {
        solve_thermal_observed(&problem, &mut cancel::observer())
    }
    .map_err(fem)?;
    let mut out = result_json(
        &Solved {
            mesh: &imp.mesh,
            lambda: &lambda,
            solution: &solution,
            boundaries: &boundaries,
            boundary_names: names,
            region_name: &region_name,
            refinement_levels: 0,
            axisymmetric,
        },
        args,
        pts,
    )?;
    out["axisymmetric"] = json!(axisymmetric);
    Ok(out)
}

/// Transient F6 of a Gmsh mesh or custom model (`transient` options `tr`): the fem2d result with its series
/// min/max-decimated (over the largest temperature and every region mean) and the final field
/// (`final_t_c`, removed by the caller after use).
fn msh_transient(
    problem: &TransientThermalProblem<'_>,
    tr: &Value,
    boundary_names: &[String],
    region_name: &dyn Fn(RegionId) -> Option<String>,
    pts: &[Point2],
) -> Result<Value, String> {
    let fem = |e: jouleon_core::Error| e.to_string();
    let steps = match tr.get("steps") {
        Some(v) => v
            .as_u64()
            .filter(|n| (1..=MAX_TRANSIENT_STEPS as u64).contains(n))
            .ok_or_else(|| {
                format!("transient.steps must be an integer 1 to {MAX_TRANSIENT_STEPS} (count), got {v}")
            })? as usize,
        None => return Err("transient: missing integer: steps (count)".into()),
    };
    let work = steps.saturating_mul(problem.mesh.triangles.len());
    if work > MAX_TRANSIENT_WORK {
        return Err(format!(
            "run too large: {steps} steps × {} triangles exceeds {MAX_TRANSIENT_WORK:e}; use \
             fewer steps or a coarser mesh",
            problem.mesh.triangles.len()
        ));
    }
    let method = match tr.get("method").and_then(Value::as_str) {
        None | Some("backward_euler") => ThermalIntegration::BackwardEuler,
        Some("crank_nicolson") => ThermalIntegration::CrankNicolson,
        Some(other) => {
            return Err(format!(
                "transient.method must be backward_euler or crank_nicolson, got {other:?}"
            ))
        }
    };
    let max_points = super::mission::count(tr, "max_points", 200, 100_000)?.max(4);
    let r = solve_thermal_transient_observed(
        problem,
        &TransientThermalOptions {
            dt: num(tr, "dt", None).map_err(|_| "transient: missing number: dt (s)")?,
            steps,
            method,
            snapshot_every: 0,
        },
        &mut cancel::observer(),
    )
    .map_err(fem)?;
    let mut series: Vec<&[f64]> = vec![&r.t_max_c];
    series.extend(r.region_mean_t_c.iter().map(Vec::as_slice));
    let keep = decimated_indices(&r.times_s, &series, max_points);
    let pick = |y: &[f64]| {
        keep.iter()
            .filter_map(|&i| y.get(i).copied())
            .collect::<Vec<f64>>()
    };
    let regions: Vec<Value> = r
        .regions
        .iter()
        .zip(&r.region_mean_t_c)
        .map(|(id, y)| json!({ "region": id.0, "name": region_name(*id), "t_c": pick(y) }))
        .collect();
    let heat: Vec<Value> = r
        .boundary_heat
        .iter()
        .enumerate()
        .map(|(k, y)| json!({ "name": boundary_names.get(k), "heat": pick(y) }))
        .collect();
    let balance = r
        .energy_balance_error
        .iter()
        .map(|e| e.abs())
        .fold(0.0, f64::max);
    let mesh = problem.mesh;
    let (t_min, t_max) = r
        .t_c
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &t| {
            (a.min(t), b.max(t))
        });
    // Only the final nodal field is needed (for `temperature_at`, the P1 interpolation).
    let final_solution = ThermalSolution {
        t_c: r.t_c.clone(),
        t_max_c: t_max,
        t_min_c: t_min,
        region_mean_t_c: Vec::new(),
        boundary_heat_w_per_m: Vec::new(),
        source_w_per_m: 0.0,
        energy_balance_error_w_per_m: 0.0,
        q_w_per_m3: Vec::new(),
    };
    let points = pts
        .iter()
        .map(|&p| {
            let t = final_solution.temperature_at(mesh, p).map_err(fem)?;
            Ok(json!({ "x_m": p.x, "y_m": p.y, "t_c": t }))
        })
        .collect::<Result<Vec<Value>, String>>()?;
    Ok(json!({
        "transient": {
            "times_s": pick(&r.times_s),
            "t_max_c": pick(&r.t_max_c),
            "region_mean_t_c": regions,
            "boundary_heat": heat,
            "source": pick(&r.source),
            "stored_energy": pick(&r.stored_energy),
            "energy_balance_error_max": balance,
            "points_total": r.times_s.len(),
        },
        "t_max_c": t_max,
        "t_min_c": t_min,
        "points": points,
        "vertices": mesh.vertices.len(),
        "triangles": mesh.triangles.len(),
        "final_t_c": r.t_c,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::call;
    use jouleon_fem2d::custom::CustomModel;
    use jouleon_fem2d::thermal::{
        solve_electro_thermal, solve_thermal, solve_thermal_axisymmetric,
    };

    /// Custom model of a wall between two fixed temperatures (planar slab x in [0, 10 mm] or
    /// axisymmetric hollow cylinder r in [10, 30 mm]), coarse mesh.
    fn wall(axisymmetric: bool) -> Value {
        let (kind, x0, x1) = if axisymmetric {
            (json!({ "kind": "axisymmetric" }), 0.01, 0.03)
        } else {
            (json!({ "kind": "planar", "length_z": 1.0 }), 0.0, 0.01)
        };
        json!({
            "version": 1,
            "model_kind": kind,
            "materials": [{ "name": "steel", "lambda": 50.0, "rho_c": 4e6 }],
            "shapes": [{ "name": "wall", "material": "steel", "type": "rectangle",
                         "x0": x0, "y0": 0.0, "x1": x1, "y1": 0.002 }],
            "boundary_conditions": [
                { "name": "a", "on": { "segment": { "from": [x0, 0.0], "to": [x0, 0.002] } },
                  "condition": { "type": "fixed_temperature", "t": 100.0 } },
                { "name": "b", "on": { "segment": { "from": [x1, 0.0], "to": [x1, 0.002] } },
                  "condition": { "type": "fixed_temperature", "t": 20.0 } }
            ],
            "mesh": { "max_element_size": 0.001 }
        })
    }

    #[test]
    fn custom_axisymmetric_wall_carries_the_heat_of_the_whole_body() {
        // Q = 2π·λ·H·ΔT/ln(r_o/r_i) = 2π·50·0.002·80/ln 3 W (Incropera §3.3.1), leaving
        // through the cold face; the result keys of a body of revolution are in W.
        let r = call(
            "field2d_thermal",
            &json!({ "template": "custom", "model": wall(true) }),
        )
        .unwrap();
        let q = 2.0 * std::f64::consts::PI * 50.0 * 0.002 * 80.0 / 3.0_f64.ln();
        let b = &r["boundaries"];
        let out = b[1]["heat_w"].as_f64().unwrap();
        assert!((out / q - 1.0).abs() < 0.01, "{out} vs {q}");
        assert_eq!(b[0]["heat_w"], b[0]["heat_w_per_m"]);
        assert_eq!(r["source_w"], json!(0.0));
        assert_eq!(r["axisymmetric"], json!(true));
        // The argument must agree with the model.
        let e = call(
            "field2d_thermal",
            &json!({ "template": "custom", "model": wall(true), "axisymmetric": false }),
        )
        .unwrap_err();
        assert!(e.contains("model_kind"), "{e}");
        let e = call(
            "field2d_thermal",
            &json!({ "template": "custom", "model": wall(true), "current_rms": 1.0 }),
        )
        .unwrap_err();
        assert!(e.contains("planar steady-state"), "{e}");
        // A planar result has no whole-body keys.
        let r = call(
            "field2d_thermal",
            &json!({ "template": "custom", "model": wall(false) }),
        )
        .unwrap();
        assert!(r.get("source_w").is_none() && r["boundaries"][0].get("heat_w").is_none());
    }

    #[test]
    fn heat_flux_map_of_a_slab_is_lambda_times_the_gradient() {
        // Plane wall: |q| = λ·ΔT/d = 50·80/0.01 W/m² everywhere (Fourier, Incropera §3.1);
        // P1 is exact for a linear temperature.
        let r = call(
            "field2d_thermal",
            &json!({ "template": "custom", "model": wall(false), "field_map": true,
                     "field_map_quantity": "heat_flux_density", "contours": 3 }),
        )
        .unwrap();
        let m = &r["field_map"];
        assert_eq!(m["quantity"], json!("heat_flux_density"));
        assert_eq!(m["unit"], json!("W/m^2"));
        let want = 50.0 * 80.0 / 0.01;
        for key in ["min", "max"] {
            let v = m[key].as_f64().unwrap();
            assert!((v / want - 1.0).abs() < 1e-9, "{key} {v} vs {want}");
        }
        assert_eq!(m["nodal"]["quantity"], json!("temperature"));
        let e = call(
            "field2d_thermal",
            &json!({ "template": "custom", "model": wall(false), "field_map": true,
                     "field_map_quantity": "flux" }),
        )
        .unwrap_err();
        assert!(e.contains("field_map_quantity"), "{e}");
    }

    #[test]
    fn custom_transient_returns_every_step_and_needs_rho_c() {
        let dt = 0.01;
        let r = call(
            "field2d_thermal",
            &json!({ "template": "custom", "model": wall(false),
                     "transient": { "dt": dt, "steps": 20, "t_initial": 20.0, "max_points": 100 } }),
        )
        .unwrap();
        let t = r["transient"]["times_s"].as_array().unwrap();
        assert_eq!(t.len(), 21);
        for (k, v) in t.iter().enumerate() {
            assert!(
                (v.as_f64().unwrap() - k as f64 * dt).abs() < 1e-12,
                "{k}: {v}"
            );
        }
        // Heated from one side: the largest temperature is the fixed 100 °C face.
        let t_max = r["transient"]["t_max_c"].as_array().unwrap();
        assert!((t_max[20].as_f64().unwrap() - 100.0).abs() < 1e-9);
        let mut m = wall(false);
        m["materials"][0].as_object_mut().unwrap().remove("rho_c");
        let e = call(
            "field2d_thermal",
            &json!({ "template": "custom", "model": m,
                     "transient": { "dt": dt, "steps": 2, "t_initial": 20.0 } }),
        )
        .unwrap_err();
        assert!(e.contains("rho_c"), "{e}");
    }

    fn wire() -> Value {
        json!({
            "template": "insulated_round_wire",
            "geometry": { "r_wire": 1e-3, "r_insulation": 2e-3 },
            "materials": { "lambda_wire": 400.0, "lambda_insulation": 0.2 },
            "boundary": { "h": 10.0, "t_amb": 25.0 },
            "fineness": 0.25,
            "q": 1e7,
            "points": [[0.0, 0.0]]
        })
    }

    #[test]
    fn insulated_round_wire_passes_fem2d_values_through() {
        let r = call("field2d_thermal", &wire()).unwrap();
        let model = insulated_round_wire(1e-3, 2e-3, 400.0, 0.2, 10.0, 25.0, 0.25).unwrap();
        let s = model.solve(1e7, 0).unwrap();
        let mesh = model.mesh(0).unwrap();
        assert_eq!(r["t_max_c"], json!(s.t_max_c));
        assert_eq!(r["t_min_c"], json!(s.t_min_c));
        assert_eq!(
            r["points"][0]["t_c"],
            json!(s.temperature_at(&mesh, Point2::new(0.0, 0.0)).unwrap())
        );
        assert_eq!(r["region_mean_t_c"][0]["name"], json!("wire"));
        assert_eq!(
            r["region_mean_t_c"][1]["t_c"],
            json!(s.region_mean_t_c[1].1)
        );
        assert_eq!(r["boundaries"][0]["kind"], json!("convection"));
        assert_eq!(
            r["boundaries"][0]["heat_w_per_m"],
            json!(s.boundary_heat_w_per_m[0])
        );
        assert_eq!(r["source_w_per_m"], json!(s.source_w_per_m));
        assert_eq!(r["triangles"], json!(mesh.triangles.len()));
        assert!(r.get("field_map").is_none());
        // With a field map: the temperature map of the same solve.
        let mut a = wire();
        a["field_map"] = json!(true);
        a["contours"] = json!(3);
        let r = call("field2d_thermal", &a).unwrap();
        assert_eq!(r["field_map"]["quantity"], json!("temperature"));
        assert_eq!(r["field_map"]["nodal"]["max"], json!(s.t_max_c));
        assert_eq!(r["field_map"]["contours"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn current_heated_templates_pass_the_coupled_solution_through() {
        let mut a = wire();
        a.as_object_mut().unwrap().remove("q");
        a["current_rms"] = json!(20.0);
        a["sigma_20"] = json!(5.8e7);
        a["alpha"] = json!(3.93e-3);
        let r = call("field2d_thermal", &a).unwrap();
        let model = insulated_round_wire(1e-3, 2e-3, 400.0, 0.2, 10.0, 25.0, 0.25).unwrap();
        let e = model
            .solve_electro_thermal_dc(20.0, 5.8e7, 3.93e-3, 0, &ElectroThermalOptions::default())
            .unwrap();
        assert_eq!(r["t_max_c"], json!(e.thermal.t_max_c));
        let et = &r["electro_thermal"];
        assert_eq!(et["r_ohm_per_m"], json!(e.r_ohm_per_m));
        assert_eq!(et["loss_w_per_m"], json!(e.loss_w_per_m));
        assert_eq!(et["iterations"], json!(e.iterations));
        assert_eq!(et["conductors"][0]["t_mean_c"], json!(e.conductor_t_c[0]));
        assert_eq!(
            et["conductors"][0]["sigma_s_per_m"],
            json!(e.sigma_s_per_m[0])
        );
        // busbar_on_plate with q.
        let b = json!({
            "template": "busbar_on_plate",
            "geometry": { "width": 1e-2, "thickness": 2e-3, "insulation_thickness": 2e-4,
                          "plate_width": 3e-2, "plate_thickness": 3e-3 },
            "materials": { "lambda_bar": 390.0, "lambda_insulation": 1.0, "lambda_plate": 200.0 },
            "boundary": { "h": 10.0, "t_amb": 25.0, "t_sink": 40.0 },
            "q": 1e6, "fineness": 0.5
        });
        let r = call("field2d_thermal", &b).unwrap();
        let m = template_model("busbar_on_plate", &b).unwrap();
        let s = m.solve(1e6, 0).unwrap();
        assert_eq!(r["t_max_c"], json!(s.t_max_c));
        assert_eq!(r["boundaries"][0]["name"], json!("sink"));
        assert_eq!(r["boundaries"][0]["kind"], json!("fixed_temperature"));
        assert_eq!(
            r["boundaries"][1]["heat_w_per_m"],
            json!(s.boundary_heat_w_per_m[1])
        );
    }

    /// Copper wire (r = 1 mm, λ = 400, σ = 5.8e7) in PVC (λ = 0.2) up to 2 mm with convection,
    /// inside an air box with the A = 0 wall for F3.
    fn custom_wire() -> Value {
        json!({
            "version": 1,
            "model_kind": { "kind": "planar", "length_z": 1.0 },
            "materials": [
                { "name": "cu", "sigma": 5.8e7, "lambda": 400.0 },
                { "name": "pvc", "lambda": 0.2 }
            ],
            "shapes": [
                { "name": "wire", "material": "cu", "type": "circle", "center": [0.0, 0.0], "radius": 1e-3 },
                { "name": "jacket", "material": "pvc", "type": "circle", "center": [0.0, 0.0], "radius": 2e-3 }
            ],
            "boundary_conditions": [
                { "name": "wall", "on": { "shape": "jacket" }, "condition": { "type": "dirichlet", "value": 0.0 } },
                { "name": "air", "on": { "shape": "jacket" }, "condition": { "type": "convection", "h": 10.0, "t_amb": 25.0 } }
            ],
            "conductors": [ { "name": "go", "shapes": ["wire"], "direction": "positive", "kind": "solid" } ],
            "mesh": { "fineness": 0.25 }
        })
    }

    #[test]
    fn custom_models_pass_fem2d_values_through() {
        let a = json!({ "template": "custom", "model": custom_wire(), "current_rms": 10.0,
                        "frequency": 1e4, "points": [[0.0, 0.0]] });
        let r = call("field2d_thermal", &a).unwrap();
        let model: CustomModel = serde_json::from_value(custom_wire()).unwrap();
        let built = model.build().unwrap();
        let th = built.thermal().unwrap();
        let eddy = built.eddy_problem("go", 1e4).unwrap();
        let sol = jouleon_fem2d::eddy::solve_eddy_current(&eddy).unwrap();
        let q = eddy_heat_source(&eddy, &sol, 10.0).unwrap();
        let s = solve_thermal(&th.problem(built.mesh(), Some(&q))).unwrap();
        assert_eq!(r["t_max_c"], json!(s.t_max_c));
        assert_eq!(r["source_w_per_m"], json!(s.source_w_per_m));
        assert_eq!(r["boundaries"].as_array().unwrap().len(), 1);
        assert_eq!(r["boundaries"][0]["name"], json!("air"));
        assert_eq!(r["region_mean_t_c"][0]["name"], json!("wire"));
        assert_eq!(r["electro_thermal"]["r_ohm_per_m"], json!(sol.r_ohm_per_m));
        assert_eq!(r["electro_thermal"]["coil"], json!("go"));
        // σ(T) coupling.
        let mut c = a.clone();
        c["alpha"] = json!(3.93e-3);
        let r = call("field2d_thermal", &c).unwrap();
        let cm = [ConductorMaterial {
            material: MaterialId(0),
            sigma_20: 5.8e7,
            alpha: 3.93e-3,
        }];
        let e = solve_electro_thermal(
            &ElectroThermalProblem {
                mesh: built.mesh(),
                lambda: &th.lambda,
                q: &th.q,
                boundaries: &th.boundaries,
                mu_r: eddy.mu_r,
                conductor_materials: &cm,
                conductors: eddy.conductors,
                dirichlet: eddy.dirichlet,
                frequency: 1e4,
                current_rms: 10.0,
            },
            &ElectroThermalOptions::default(),
        )
        .unwrap();
        assert_eq!(r["t_max_c"], json!(e.thermal.t_max_c));
        assert_eq!(r["electro_thermal"]["loss_w_per_m"], json!(e.loss_w_per_m));
        assert_eq!(
            r["electro_thermal"]["conductors"][0]["material"],
            json!("cu")
        );
        // Heat source from the model's materials only.
        let mut m = custom_wire();
        m["materials"][0]["q"] = json!(1e6);
        let r = call(
            "field2d_thermal",
            &json!({ "template": "custom", "model": m }),
        )
        .unwrap();
        let built = serde_json::from_value::<CustomModel>(m)
            .unwrap()
            .build()
            .unwrap();
        let th = built.thermal().unwrap();
        let s = solve_thermal(&th.problem(built.mesh(), None)).unwrap();
        assert_eq!(r["t_max_c"], json!(s.t_max_c));
        assert!(r.get("electro_thermal").is_none());
    }

    /// Unit square split at x = 0.5 into "left" and "right" (MSH 2.2, from the gmsh import
    /// tests).
    const SQUARE: &str =
        "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n3\n1 3 \"bottom\"\n\
        2 1 \"left\"\n2 2 \"right\"\n$EndPhysicalNames\n$Nodes\n6\n1 0 0 0\n2 500 0 0\n\
        3 1000 0 0\n4 0 1000 0\n5 500 1000 0\n6 1000 1000 0\n$EndNodes\n$Elements\n7\n\
        1 1 2 3 1 1 2\n2 1 2 3 1 2 3\n3 2 2 1 1 1 2 5\n4 2 2 1 1 1 5 4\n5 2 2 2 2 2 3 6\n\
        6 2 2 2 2 2 6 5\n7 15 2 0 1 1\n$EndElements\n";

    fn slabs() -> Value {
        json!({
            "template": "msh", "msh": SQUARE, "msh_scale": 1e-3,
            "msh_materials": { "left": { "lambda": 1.0 }, "right": { "lambda": 2.0 } },
            "msh_boundaries": [
                { "name": "cold", "from": [0.0, 0.0], "to": [0.0, 1.0], "type": "fixed_temperature", "t": 0.0 },
                { "name": "hot", "from": [1.0, 0.0], "to": [1.0, 1.0], "type": "fixed_temperature", "t": 100.0 }
            ],
            "points": [[0.5, 0.5]]
        })
    }

    #[test]
    fn msh_two_slabs_match_the_series_conduction_closed_form() {
        // Two slabs of 0.5 m in series (λ = 1 and 2 W/(m·K), 1 m high), 0 °C and 100 °C on the
        // outer faces: q'' = 100/(0.5/1 + 0.5/2) = 133.33 W/m², interface 66.667 °C. The field
        // is linear in each slab, so P1 is exact up to the solver tolerance.
        let r = call("field2d_thermal", &slabs()).unwrap();
        let t = r["points"][0]["t_c"].as_f64().unwrap();
        assert!((t - 200.0 / 3.0).abs() < 1e-6, "{t}");
        let heat = r["boundaries"][1]["heat_w_per_m"].as_f64().unwrap();
        assert!((heat + 400.0 / 3.0).abs() < 1e-6, "{heat}");
        assert_eq!(r["region_mean_t_c"][1]["name"], json!("right"));
        assert_eq!(r["boundaries"][0]["name"], json!("cold"));
        // Region selection: every domain-boundary edge of "right" convects.
        let mut a = slabs();
        a["msh_boundaries"][1] =
            json!({ "region": "right", "type": "convection", "h": 5.0, "t_amb": 50.0 });
        let r = call("field2d_thermal", &a).unwrap();
        assert_eq!(r["boundaries"][1]["kind"], json!("convection"));
        // Errors.
        let err = |a: &Value| call("field2d_thermal", a).unwrap_err();
        let mut e = slabs();
        e["msh_materials"] = json!({ "left": { "lambda": 1.0 } });
        assert!(err(&e).contains("right"), "{}", err(&e));
        e = slabs();
        e["msh_boundaries"][0]["region"] = json!("nowhere");
        assert!(err(&e).contains("either region"), "{}", err(&e));
        e = slabs();
        e["msh_boundaries"][0] =
            json!({ "region": "nowhere", "type": "convection", "h": 1.0, "t_amb": 0.0 });
        assert!(err(&e).contains("nowhere"), "{}", err(&e));
        e = slabs();
        e["msh"] = json!("$MeshFormat\n2.2 1 8\n$EndMeshFormat\n");
        assert!(
            err(&e).contains("msh:") && !err(&e).contains("msh: invalid parameter: msh:"),
            "{}",
            err(&e)
        );
        e = slabs();
        e["current_rms"] = json!(1.0);
        assert!(err(&e).contains("not supported"), "{}", err(&e));
    }

    #[test]
    fn custom_material_alpha_drives_the_coupling() {
        // The material's own alpha couples sigma(T) without the alpha argument and is the one
        // reported (and used) for that material.
        let mut m = custom_wire();
        m["materials"][0]["alpha"] = json!(4e-3);
        let a = json!({ "template": "custom", "model": m.clone(), "current_rms": 10.0 });
        let r = call("field2d_thermal", &a).unwrap();
        let c = &r["electro_thermal"]["conductors"][0];
        assert_eq!(c["alpha_per_k"], json!(4e-3));
        // The argument is only the default: the material keeps its own value.
        let mut b = a.clone();
        b["alpha"] = json!(1e-3);
        let r2 = call("field2d_thermal", &b).unwrap();
        assert_eq!(
            r2["electro_thermal"]["conductors"][0]["alpha_per_k"],
            json!(4e-3)
        );
        assert_eq!(r2["t_max_c"], r["t_max_c"]);
        let built = serde_json::from_value::<CustomModel>(m)
            .unwrap()
            .build()
            .unwrap();
        let cm = built.conductor_materials(0.0).unwrap();
        assert_eq!(c["sigma_20_s_per_m"], json!(cm[0].sigma_20));
    }

    #[test]
    fn msh_heat_flux_matches_the_series_conduction_closed_form() {
        // Two slabs in series (see below): uniform q'' = 100 K / (0.5/1 + 0.5/2) K/(W/m²)
        // = 133.33 W/m² everywhere (P1 exact for the piecewise linear field).
        let mut a = slabs();
        a["heat_flux"] = json!(true);
        let r = call("field2d_thermal", &a).unwrap();
        let q = r["heat_flux"]["max_w_per_m2"].as_f64().unwrap();
        assert!((q - 400.0 / 3.0).abs() < 1e-6, "{q}");
        assert_eq!(r["axisymmetric"], json!(false));
    }

    #[test]
    fn msh_axisymmetric_passes_fem2d_values_through() {
        let mut a = slabs();
        a["axisymmetric"] = json!(true);
        // The axis r = 0 is not a boundary: fix the outer face only, heat the inner slab.
        a["msh_boundaries"] = json!([{ "name": "hot", "from": [1.0, 0.0], "to": [1.0, 1.0], "type": "fixed_temperature", "t": 100.0 }]);
        a["msh_materials"]["left"]["q"] = json!(1000.0);
        let r = call("field2d_thermal", &a).unwrap();
        let imp = parse_msh(SQUARE, 1e-3).unwrap();
        let mats = |f: &dyn Fn(&str) -> f64| -> Vec<(MaterialId, f64)> {
            imp.regions
                .iter()
                .map(|g| (MaterialId(g.id.0), f(g.name.as_deref().unwrap())))
                .collect()
        };
        let lambda = mats(&|n| if n == "left" { 1.0 } else { 2.0 });
        let q = mats(&|n| if n == "left" { 1000.0 } else { 0.0 });
        let boundaries = [ThermalBoundary {
            selection: BoundarySelection::Segment {
                from: Point2::new(1.0, 0.0),
                to: Point2::new(1.0, 1.0),
            },
            condition: ThermalCondition::FixedTemperature { t_c: 100.0 },
        }];
        let s = solve_thermal_axisymmetric(&ThermalProblem {
            mesh: &imp.mesh,
            lambda: &lambda,
            q: &q,
            q_triangle: None,
            boundaries: &boundaries,
        })
        .unwrap();
        assert_eq!(r["t_max_c"], json!(s.t_max_c));
        assert_eq!(r["source_w_per_m"], json!(s.source_w_per_m));
        assert_eq!(r["axisymmetric"], json!(true));
    }

    #[test]
    fn msh_transient_reaches_the_series_conduction_steady_state() {
        // Closed form of the steady limit: interface temperature 200/3 °C (two slabs, see
        // msh_two_slabs_match_the_series_conduction_closed_form). Time constant of the slabs
        // ~ rho_c·L²/lambda = 1e3 s; 60 backward-Euler steps of 1e4 s reach the steady state.
        let mut a = slabs();
        a["msh_materials"]["left"]["rho_c"] = json!(1e3);
        a["msh_materials"]["right"]["rho_c"] = json!(1e3);
        a["transient"] = json!({ "dt": 1e4, "steps": 60, "t_initial": 0.0, "max_points": 10 });
        let r = call("field2d_thermal", &a).unwrap();
        let t = r["points"][0]["t_c"].as_f64().unwrap();
        assert!((t - 200.0 / 3.0).abs() < 1e-6, "{t}");
        let tr = &r["transient"];
        assert_eq!(tr["points_total"], json!(61));
        let n = tr["times_s"].as_array().unwrap().len();
        assert!(n <= 10, "{n}");
        assert_eq!(tr["region_mean_t_c"][0]["t_c"].as_array().unwrap().len(), n);
        assert_eq!(tr["times_s"][n - 1], json!(6e5));
        assert!(tr["energy_balance_error_max"].as_f64().unwrap() < 1e-6);
        // Errors: rho_c missing, bad method.
        let mut b = slabs();
        b["transient"] = json!({ "dt": 1.0, "steps": 2, "t_initial": 0.0 });
        let e = call("field2d_thermal", &b).unwrap_err();
        assert!(e.contains("rho_c"), "{e}");
        let mut c = a.clone();
        c["transient"]["method"] = json!("rk4");
        let e = call("field2d_thermal", &c).unwrap_err();
        assert!(e.contains("method"), "{e}");
    }

    #[test]
    fn field2d_thermal_rejects_bad_input() {
        let err = |a: &Value| call("field2d_thermal", a).unwrap_err();
        assert!(err(&json!({})).contains("template"));
        let mut a = wire();
        a["template"] = json!("teapot");
        assert!(err(&a).contains("unknown template"));
        a = wire();
        a["current_rms"] = json!(1.0);
        assert!(err(&a).contains("not both"));
        a = wire();
        a.as_object_mut().unwrap().remove("q");
        assert!(err(&a).contains("heat source"));
        a["current_rms"] = json!(1.0);
        assert!(err(&a).contains("sigma_20"));
        a["sigma_20"] = json!(5.8e7);
        a["frequency"] = json!(50.0);
        assert!(err(&a).contains("DC only"));
        a = wire();
        a["geometry"]["r_insulation"] = json!(5e-4);
        assert!(err(&a).contains("r_wire"));
        a = wire();
        a["refinement"] = json!(5);
        assert!(err(&a).contains("refinement"));
        a = wire();
        a["points"] = json!([[1.0, 1.0]]);
        assert!(err(&a).contains("outside"));
        a = wire();
        a["points"] = json!([[1.0]]);
        assert!(err(&a).contains("points[0]"));
        a = wire();
        a["max_triangles"] = json!(0);
        assert!(err(&a).contains("max_triangles"));
        let c = json!({ "template": "custom" });
        assert!(err(&c).contains("model"));
        let c = json!({ "template": "custom", "model": { "version": 7 } });
        assert!(err(&c).starts_with("model:"));
        let c = json!({ "template": "custom", "model": custom_wire(), "q": 1.0 });
        assert!(err(&c).contains("materials"));
        assert!(super::super::fem_input::check_triangles(100_001)
            .unwrap_err()
            .contains("too large"));
    }
}
