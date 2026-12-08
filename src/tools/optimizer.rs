//! `optimize_design`: optimizer and grid sweep of a project (V20-AI-01), JSON ↔
//! `jouleon_io::optimize` / `jouleon_io::sweep`.
//!
//! Only mapping. The result is a **proposal**: parameter values and the predicted result of the
//! project with them (`jouleon_io::evaluate_document`); no project file is changed. The app
//! applies a proposal only after the user confirms it. The best sweep point is the feasible
//! point with the lowest objective value (selection, no arithmetic).

use jouleon_core::optimize::{EvaluationRecord, Spacing};
use serde_json::{json, Value};

use super::mission::count;
use super::{project_arg, project_result_json, project_schema};

/// Default and largest number of sweep points per axis (count).
const DEFAULT_POINTS: usize = 11;
const MAX_POINTS: usize = 101;
/// Largest number of history records returned by `optimize` (count).
const MAX_HISTORY: usize = 10_000;

/// Description of `optimize_design`.
pub(super) const DESCRIPTION: &str = "Design optimisation of a Jouleon project (format version \
     8). mode optimize: minimises the objective (total_loss in W, efficiency (minimises -η, \
     dimensionless), max_junction_temperature in °C) over 1 to 4 continuous project \
     parameters within bounds (Brent / golden section for one, Nelder-Mead for more) plus \
     integer turns (enumerated), with optional constraints t_j_max (°C) and b_peak_max (T, \
     needs study.inductor.design). mode sweep: grid of points per axis (1 to 3 parameters, \
     linear or log spacing). Settings: optimizer (layout of the project's optimizer section) or, \
     when omitted, the project's own optimizer section. Parameters: load_current A, \
     switching_frequency Hz, input_voltage V, output_voltage V, ripple_current A, \
     modulation_index 1, power_factor 1, ambient_temperature °C, inductance H, \
     sink_resistance K/W, turns 1, air_gap m. Every point is evaluated like evaluate_project. \
     The result is a PROPOSAL only, the project is not changed: optimize returns proposal \
     {parameters [{parameter, value, unit}], objective, objective_value, objective_unit, \
     constraints [{name, value, unit} with value <= 0 feasible], feasible, converged, \
     evaluations, failed_evaluations} and predicted (the evaluate_project result with the \
     proposed values); sweep returns axes [{parameter, unit, values}], points [{x, objective, \
     constraints, feasible, error}] (row-major, last axis fastest), failed and best_index \
     (feasible point with the lowest objective, null if none); with the optional sweep input \
     outputs (keys total_loss W, efficiency 1, p_out W, t_j_max °C, t_sink °C, loss:<device> W, \
     t_j:<device> °C, or \"all\") also outputs [{key, unit}] and per point values {key: value \
     or null}. Tell the user the proposal \
     must be confirmed in the app before it is applied. Units: see the parameters; W, °C, K, T.";

/// Input schema of `optimize_design`.
pub(super) fn input_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "project": project_schema(),
            "mode": { "type": "string", "enum": ["optimize", "sweep"], "description": "optimize (search the best point) or sweep (grid)", "default": "optimize" },
            "optimizer": {
                "type": "object",
                "description": "Optimizer settings; omitted: the project's optimizer section",
                "properties": {
                    "parameters": {
                        "type": "array",
                        "description": "Parameters with bounds (each at most once)",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "parameter": { "type": "string", "enum": ["load_current", "switching_frequency", "input_voltage", "output_voltage", "ripple_current", "modulation_index", "power_factor", "ambient_temperature", "inductance", "sink_resistance", "turns", "air_gap"], "description": "Project parameter (unit: see the tool description)" },
                                "lower": { "type": "number", "description": "Lower bound in A, Hz, V, 1, °C, H, K/W or m (the parameter's unit)" },
                                "upper": { "type": "number", "description": "Upper bound in A, Hz, V, 1, °C, H, K/W or m (the parameter's unit)" },
                                "initial": { "type": "number", "description": "Nelder-Mead start value in A, Hz, V, 1, °C, H, K/W or m (the parameter's unit; default: middle)" }
                            },
                            "required": ["parameter", "lower", "upper"]
                        }
                    },
                    "objective": { "type": "string", "enum": ["total_loss", "efficiency", "max_junction_temperature"], "description": "What is minimised (efficiency: maximised)" },
                    "constraints": {
                        "type": "object",
                        "description": "Optional limits",
                        "properties": {
                            "t_j_max": { "type": "number", "description": "Limit of the highest junction temperature in °C" },
                            "b_peak_max": { "type": "number", "description": "Limit of the inductor peak flux density in T" }
                        }
                    },
                    "method": { "type": "string", "enum": ["brent", "golden_section"], "description": "Search for one continuous parameter", "default": "brent" },
                    "x_tol": { "type": "number", "description": "Position tolerance relative to each parameter range in 1, (0, 0.1]", "default": jouleon_io::DEFAULT_X_TOL },
                    "max_evaluations": { "type": "integer", "description": "Evaluation budget (count), >= 1", "default": jouleon_io::DEFAULT_MAX_EVALUATIONS, "minimum": 1 },
                    "penalty_weight": { "type": "number", "description": "Quadratic penalty weight of violated constraints in W/K², W/T², K^-1 or 1/T² (objective unit per constraint unit squared), > 0; omitted: violating points are rejected" }
                },
                "required": ["parameters", "objective"]
            },
            "points": { "type": "integer", "description": "sweep: values per axis (count), 2 to 101", "default": DEFAULT_POINTS, "minimum": 2, "maximum": MAX_POINTS },
            "spacing": { "type": "string", "enum": ["linear", "log"], "description": "sweep: equal steps or equal ratios (log needs lower > 0)", "default": "linear" },
            "outputs": {
                "type": "array",
                "description": "sweep: extra outputs per point, keys total_loss (W), efficiency (1), p_out (W), t_j_max (°C), t_sink (°C), loss:<device> (W), t_j:<device> (°C) with the device's placement id, or \"all\"; omitted: only objective and constraints",
                "items": { "type": "string" }
            },
            "max_history": { "type": "integer", "description": "optimize: return the last evaluations as history [{x, objective, feasible, error}] (count)", "default": 0, "minimum": 0, "maximum": MAX_HISTORY }
        },
        "required": ["project"]
    })
}

fn objective_unit(o: jouleon_io::OptimizerObjective) -> &'static str {
    match o {
        jouleon_io::OptimizerObjective::TotalLoss => "W",
        jouleon_io::OptimizerObjective::Efficiency => "1",
        jouleon_io::OptimizerObjective::MaxJunctionTemperature => "°C",
    }
}

fn name<T: serde::Serialize>(v: &T) -> Value {
    serde_json::to_value(v).unwrap_or(Value::Null)
}

/// Names and units of the constraint values, in the order of `jouleon_io::evaluate_point`.
fn constraint_names(s: &jouleon_io::OptimizerSettings) -> Vec<(&'static str, &'static str)> {
    let mut out = Vec::new();
    if s.constraints.t_j_max.is_some() {
        out.push(("t_j_max", "K"));
    }
    if s.constraints.b_peak_max.is_some() {
        out.push(("b_peak_max", "T"));
    }
    out
}

fn record_json(r: &EvaluationRecord) -> Value {
    json!({
        "x": r.x,
        "objective": r.evaluation.as_ref().and_then(|e| e.objectives.first()),
        "constraints": r.evaluation.as_ref().map(|e| e.constraints.clone()),
        "feasible": r.feasible,
        "error": r.error,
    })
}

/// `optimize_design`.
pub(super) fn optimize_design(args: &Value) -> Result<Value, String> {
    let sweep = match args.get("mode").and_then(Value::as_str) {
        None | Some("optimize") => false,
        Some("sweep") => true,
        Some(other) => return Err(format!("mode must be optimize or sweep, got {other:?}")),
    };
    let doc = project_arg(args)?;
    let settings: jouleon_io::OptimizerSettings = match args.get("optimizer") {
        Some(o) => serde_json::from_value(o.clone()).map_err(|e| format!("optimizer: {e}"))?,
        None => doc.project.optimizer.clone().ok_or(
            "the project has no optimizer section; give optimizer {parameters, objective}",
        )?,
    };
    let names = constraint_names(&settings);
    let constraint_units: Vec<Value> = names
        .iter()
        .map(|(n, u)| json!({ "name": n, "unit": u }))
        .collect();
    if sweep {
        let points = count(args, "points", DEFAULT_POINTS, MAX_POINTS)?;
        if points < 2 {
            return Err(format!(
                "points must be 2 to {MAX_POINTS} (count), got {points}"
            ));
        }
        let spacing = match args.get("spacing").and_then(Value::as_str) {
            None | Some("linear") => Spacing::Linear,
            Some("log") => Spacing::Log,
            Some(other) => return Err(format!("spacing must be linear or log, got {other:?}")),
        };
        let wanted: Option<Vec<String>> = match args.get("outputs") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                serde_json::from_value(v.clone())
                    .map_err(|e| format!("outputs must be a list of output keys: {e}"))?,
            ),
        };
        let run = jouleon_io::sweep_run(&doc, &settings, points, spacing, &mut |_| {
            jouleon_core::circuit::Control::Continue
        })
        .map_err(|e| e.to_string())?;
        // Selected outputs (in the run's order); an unknown key is an error.
        let selected: Vec<usize> = match &wanted {
            None => Vec::new(),
            Some(keys) if keys.iter().any(|k| k == "all") => (0..run.outputs.len()).collect(),
            Some(keys) => keys
                .iter()
                .map(|k| {
                    run.output(k).ok_or_else(|| {
                        let known: Vec<&str> = run.outputs.iter().map(|o| o.key.as_str()).collect();
                        format!("unknown output {k:?} (outputs: {})", known.join(", "))
                    })
                })
                .collect::<Result<_, _>>()?,
        };
        let r = &run.records;
        let best = r
            .points
            .iter()
            .enumerate()
            .filter(|(_, p)| p.feasible)
            .filter_map(|(k, p)| Some((k, *p.evaluation.as_ref()?.objectives.first()?)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(k, _)| k);
        let axes: Vec<Value> = settings
            .parameters
            .iter()
            .zip(&r.axis_values)
            .map(|(p, v)| json!({ "parameter": p.parameter.name(), "unit": p.parameter.unit(), "values": v }))
            .collect();
        let mut points_json: Vec<Value> = r.points.iter().map(record_json).collect();
        if wanted.is_some() {
            for (pj, pt) in points_json.iter_mut().zip(&run.points) {
                let values: serde_json::Map<String, Value> = selected
                    .iter()
                    .map(|&k| (run.outputs[k].key.clone(), json!(pt.values[k])))
                    .collect();
                pj["values"] = Value::Object(values);
            }
        }
        let outputs: Option<Vec<Value>> = wanted.as_ref().map(|_| {
            selected
                .iter()
                .map(|&k| json!({ "key": run.outputs[k].key, "unit": run.outputs[k].unit }))
                .collect()
        });
        let mut out = json!({
            "mode": "sweep",
            "objective": name(&settings.objective),
            "objective_unit": objective_unit(settings.objective),
            "constraints": constraint_units,
            "axes": axes,
            "points": points_json,
            "failed": r.failed(),
            "best_index": best,
            "note": "proposal only: the project is not changed; apply a point in the app after the user confirms",
        });
        if let Some(o) = outputs {
            out["outputs"] = Value::Array(o);
        }
        return Ok(out);
    }
    let max_history = count(args, "max_history", 0, MAX_HISTORY)?;
    let o = jouleon_io::optimize(&doc, &settings).map_err(|e| e.to_string())?;
    let r = &o.result;
    let parameters: Vec<Value> = settings
        .parameters
        .iter()
        .zip(&r.x)
        .map(|(p, x)| json!({ "parameter": p.parameter.name(), "value": x, "unit": p.parameter.unit() }))
        .collect();
    let constraints: Vec<Value> = names
        .iter()
        .zip(&r.evaluation.constraints)
        .map(|((n, u), v)| json!({ "name": n, "value": v, "unit": u }))
        .collect();
    let predicted_doc = jouleon_io::ProjectDocument {
        project: o.project.clone(),
        components: doc.components.clone(),
    };
    let predicted = jouleon_io::evaluate_document(&predicted_doc).map_err(|e| e.to_string())?;
    let skip = r.history.len().saturating_sub(max_history);
    // The whole proposed project file (format version 8), so the app can show the change as a
    // diff and apply it only after the user confirms.
    let project: Value = predicted_doc
        .to_json()
        .map_err(|e| e.to_string())
        .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))?;
    Ok(json!({
        "mode": "optimize",
        "project": project,
        "proposal": {
            "parameters": parameters,
            "objective": name(&settings.objective),
            "objective_value": r.evaluation.objectives.first(),
            "objective_unit": objective_unit(settings.objective),
            "constraints": constraints,
            "feasible": r.feasible,
            "converged": r.converged,
            "evaluations": r.evaluations,
            "failed_evaluations": r.failed_evaluations,
        },
        "predicted": project_result_json(&predicted),
        "history": r.history.iter().skip(skip).map(record_json).collect::<Vec<_>>(),
        "note": "proposal only: the project is not changed; the app applies it after the user confirms",
    }))
}

#[cfg(test)]
mod tests {
    use crate::tools::call;
    use crate::tools::mission::tests::example;
    use jouleon_core::optimize::Spacing;
    use serde_json::{json, Value};

    fn doc(p: &Value) -> jouleon_io::ProjectDocument {
        jouleon_io::ProjectDocument::from_json(&p.to_string()).unwrap()
    }

    #[test]
    fn optimize_passes_the_io_result_through_and_keeps_the_project() {
        let project = example("buck-optimizer.jouleon");
        let before = project.clone();
        let r = call("optimize_design", &json!({ "project": project })).unwrap();
        assert_eq!(project, before);
        let d = doc(&project);
        let settings = d.project.optimizer.clone().unwrap();
        let o = jouleon_io::optimize(&d, &settings).unwrap();
        let p = &r["proposal"];
        assert_eq!(
            p["parameters"][0]["parameter"],
            json!("switching_frequency")
        );
        assert_eq!(p["parameters"][0]["value"], json!(o.result.x[0]));
        assert_eq!(p["parameters"][0]["unit"], json!("Hz"));
        assert_eq!(
            p["objective_value"],
            json!(o.result.evaluation.objectives[0])
        );
        assert_eq!(p["objective"], json!("total_loss"));
        assert_eq!(p["constraints"][0]["name"], json!("t_j_max"));
        assert_eq!(p["feasible"], json!(o.result.feasible));
        let proposed = doc(&r["project"]);
        assert_eq!(proposed.project, o.project);
        let predicted = jouleon_io::evaluate_document(&jouleon_io::ProjectDocument {
            project: o.project,
            components: d.components,
        })
        .unwrap();
        assert_eq!(r["predicted"]["total_loss_w"], json!(predicted.total_loss));
        assert_eq!(r["history"], json!([]));
    }

    #[test]
    fn sweep_passes_the_grid_through() {
        let project = example("buck-optimizer.jouleon");
        let r = call(
            "optimize_design",
            &json!({ "project": project, "mode": "sweep", "points": 5, "spacing": "log" }),
        )
        .unwrap();
        let d = doc(&project);
        let s =
            jouleon_io::sweep(&d, d.project.optimizer.as_ref().unwrap(), 5, Spacing::Log).unwrap();
        assert_eq!(r["axes"][0]["values"], json!(s.axis_values[0]));
        assert_eq!(r["points"].as_array().unwrap().len(), 5);
        assert_eq!(
            r["points"][2]["objective"],
            json!(s.points[2].evaluation.as_ref().unwrap().objectives[0])
        );
        // best_index is the feasible point with the lowest objective.
        let k = r["best_index"].as_u64().unwrap() as usize;
        for p in r["points"].as_array().unwrap() {
            if p["feasible"] == json!(true) {
                assert!(r["points"][k]["objective"].as_f64() <= p["objective"].as_f64());
            }
        }
    }

    #[test]
    fn sweep_returns_the_selected_outputs() {
        let project = example("buck-optimizer.jouleon");
        let plain = call(
            "optimize_design",
            &json!({ "project": project, "mode": "sweep", "points": 3 }),
        )
        .unwrap();
        assert!(plain.get("outputs").is_none());
        assert!(plain["points"][0].get("values").is_none());
        let r = call(
            "optimize_design",
            &json!({ "project": project, "mode": "sweep", "points": 3,
                     "outputs": ["total_loss", "p_out", "t_j:high_side"] }),
        )
        .unwrap();
        // Objective and constraints are unchanged by the extra outputs.
        assert_eq!(r["points"][1]["objective"], plain["points"][1]["objective"]);
        assert_eq!(
            r["outputs"],
            json!([
                { "key": "total_loss", "unit": "W" },
                { "key": "p_out", "unit": "W" },
                { "key": "t_j:high_side", "unit": "°C" }
            ])
        );
        // Objective total_loss: the same number as the output total_loss.
        assert_eq!(
            r["points"][1]["values"]["total_loss"],
            r["points"][1]["objective"]
        );
        // P_out = V_out·I_out = 12 V · 30 A = 360 W (by hand).
        assert_eq!(r["points"][1]["values"]["p_out"], json!(360.0));
        let e = call(
            "optimize_design",
            &json!({ "project": project, "mode": "sweep", "outputs": ["nope"] }),
        )
        .unwrap_err();
        assert!(e.contains("unknown output"), "{e}");
    }

    #[test]
    fn optimize_takes_inline_settings() {
        let mut project = example("buck-optimizer.jouleon");
        project.as_object_mut().unwrap().remove("optimizer");
        let r = call(
            "optimize_design",
            &json!({ "project": project, "mode": "sweep", "points": 3, "optimizer": {
                "parameters": [{ "parameter": "switching_frequency", "lower": 50000.0, "upper": 150000.0 }],
                "objective": "max_junction_temperature" } }),
        )
        .unwrap();
        assert_eq!(r["axes"][0]["values"], json!([50000.0, 100000.0, 150000.0]));
        assert_eq!(r["objective_unit"], json!("°C"));
    }

    #[test]
    fn optimize_rejects_bad_input() {
        let err = |a: Value| call("optimize_design", &a).unwrap_err();
        assert!(err(json!({})).contains("project"));
        let mut p = example("buck-optimizer.jouleon");
        p.as_object_mut().unwrap().remove("optimizer");
        assert!(err(json!({ "project": p })).contains("optimizer"));
        let p = example("buck-optimizer.jouleon");
        assert!(err(json!({ "project": p, "mode": "grid" })).contains("mode"));
        assert!(err(json!({ "project": p, "mode": "sweep", "points": 1 })).contains("points"));
        let e = err(json!({ "project": p, "optimizer": {
            "parameters": [{ "parameter": "modulation_index", "lower": 0.1, "upper": 0.9 }],
            "objective": "total_loss" } }));
        assert!(e.contains("modulation_index"), "{e}");
        let e =
            err(json!({ "project": p, "optimizer": { "parameters": [], "objective": "cost" } }));
        assert!(e.contains("optimizer"), "{e}");
    }
}
