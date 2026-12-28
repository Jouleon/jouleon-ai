//! `optimize_design`: optimizer and grid sweep of a project (V20-AI-01), JSON ↔
//! `jouleon_io::optimize` / `jouleon_io::sweep`, and since v2.13.0 with `surrogate: true`
//! `jouleon_io::surrogate_optimize` (docs/surrogate.md).
//!
//! Only mapping. The result is a **proposal**: parameter values and the predicted result of the
//! project with them (`jouleon_io::evaluate_document`); no project file is changed. The app
//! applies a proposal only after the user confirms it. The best sweep point is the feasible
//! point with the lowest objective value (selection, no arithmetic). With the surrogate every
//! reported number is a kernel run; the surrogate's prediction at a checked point is passed
//! through under `estimate`, next to the kernel value and never instead of it.

use jouleon_core::optimize::{Evaluation, EvaluationRecord, Spacing};
use jouleon_surrogate::{
    CheckRole, ModelKind, SurrogateEstimate, SurrogateOptions, SurrogateRecord,
};
use serde_json::{json, Value};

use super::cancel;
use super::mission::count;
use super::{project_arg, project_result_json, project_schema};

/// Default and largest number of sweep points per axis (count).
const DEFAULT_POINTS: usize = 11;
const MAX_POINTS: usize = 101;
/// Largest number of history records returned by `optimize` (count).
const MAX_HISTORY: usize = 10_000;
/// Default and largest number of surrogate rounds (count). The loop allows 100
/// (`SurrogateOptions::validate`); the tool keeps a call's kernel budget at about
/// max(10, 20·d) + 20 rounds × 20 points.
const DEFAULT_MAX_ROUNDS: usize = 5;
const MAX_ROUNDS: usize = 20;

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
     or null}. optimize with surrogate true (1 to 6 parameters, turns rounded): a surrogate \
     model (surrogate_model rbf, default, or mlp) learns objective and constraints from kernel \
     runs (a kernel run is one project evaluation; Latin hypercube start sample, then at \
     most max_rounds rounds of kernel checks) and proposes where the kernel looks next; the \
     proposal and every number except estimate are kernel runs (evaluations = kernel runs); \
     it adds surrogate {model, kernel_runs, \
     failed_runs, rounds, max_rounds, converged, initial_samples, best_round, best_role, \
     checked [{round, role, x, objective, constraints, feasible, error, estimate {objective, \
     objective_std, constraints, constraints_std} or null}]} with x in the order and units of \
     proposal.parameters, objective in objective_unit, constraints in their units; estimate is \
     the surrogate's prediction (mean and std) before the kernel run, an ESTIMATE, never quote \
     it as a result. Tell the user the proposal \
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
            "max_history": { "type": "integer", "description": "optimize: return the last evaluations as history [{x, objective, feasible, error}] (count)", "default": 0, "minimum": 0, "maximum": MAX_HISTORY },
            "surrogate": { "type": "boolean", "description": "optimize: surrogate-assisted search over 1 to 6 parameters; the result is still the best kernel run", "default": false },
            "surrogate_model": { "type": "string", "enum": ["rbf", "mlp"], "description": "surrogate: rbf (cubic radial basis functions) or mlp (ensemble of 5 small neural networks, slower)", "default": "rbf" },
            "max_rounds": { "type": "integer", "description": "surrogate: largest number of fit and kernel-check rounds (count), 1 to 20", "default": DEFAULT_MAX_ROUNDS, "minimum": 1, "maximum": MAX_ROUNDS }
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
    let surrogate = surrogate_options(args)?;
    if sweep && surrogate.is_some() {
        return Err("surrogate applies to mode optimize only, not to sweep".into());
    }
    let doc = project_arg(args)?;
    let settings: jouleon_io::OptimizerSettings = match args.get("optimizer") {
        Some(o) => serde_json::from_value(o.clone()).map_err(|e| format!("optimizer: {e}"))?,
        None => doc.project.optimizer.clone().ok_or(
            "the project has no optimizer section; give optimizer {parameters, objective}",
        )?,
    };
    if sweep {
        let constraint_units: Vec<Value> = constraint_names(&settings)
            .iter()
            .map(|(n, u)| json!({ "name": n, "unit": u }))
            .collect();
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
        let run = jouleon_io::sweep_run(&doc, &settings, points, spacing, &mut cancel::observer())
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
    if let Some(options) = surrogate {
        let run =
            jouleon_io::surrogate_optimize(&doc, &settings, &options, &mut cancel::observer())
                .map_err(|e| e.to_string())?;
        let r = &run.result;
        let mut out = proposal_json(
            &doc,
            &settings,
            run.project.clone(),
            Kernel {
                x: &r.x,
                evaluation: &r.evaluation,
                feasible: r.feasible,
                converged: r.converged,
                evaluations: r.kernel_runs,
                failed_evaluations: r.failed_runs,
            },
            &r.records(),
            max_history,
        )?;
        let best = r.history.get(r.best);
        out["surrogate"] = json!({
            "model": name(&r.model),
            "kernel_runs": r.kernel_runs,
            "failed_runs": r.failed_runs,
            "rounds": r.rounds,
            "max_rounds": options.max_rounds,
            "converged": r.converged,
            "initial_samples": r.history.iter().filter(|h| h.role == CheckRole::Initial).count(),
            "best_round": best.map(|b| b.round),
            "best_role": best.map_or(Value::Null, |b| name(&b.role)),
            "checked": r
                .history
                .iter()
                .filter(|h| h.role != CheckRole::Initial)
                .map(checked_json)
                .collect::<Vec<_>>(),
            "note": "every number is a kernel run except estimate: the surrogate's prediction (mean and std) before the kernel run, an estimate and never a result",
        });
        return Ok(out);
    }
    let o = jouleon_io::optimize_observed(&doc, &settings, &mut cancel::observer())
        .map_err(|e| e.to_string())?;
    let r = &o.result;
    proposal_json(
        &doc,
        &settings,
        o.project,
        Kernel {
            x: &r.x,
            evaluation: &r.evaluation,
            feasible: r.feasible,
            converged: r.converged,
            evaluations: r.evaluations,
            failed_evaluations: r.failed_evaluations,
        },
        &r.history,
        max_history,
    )
}

/// Options of the surrogate loop from `surrogate`, `surrogate_model` and `max_rounds`; `None`
/// without `surrogate: true`. The other options keep their defaults (docs/surrogate.md); the
/// objective and the constraint handling come from the optimizer settings in
/// `jouleon_io::surrogate_optimize`.
fn surrogate_options(args: &Value) -> Result<Option<SurrogateOptions>, String> {
    let on = match args.get("surrogate") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(v) => return Err(format!("surrogate must be true or false, got {v}")),
    };
    let model = match args.get("surrogate_model") {
        None | Some(Value::Null) => None,
        Some(v) => Some(match v.as_str() {
            Some("rbf") => ModelKind::Rbf,
            Some("mlp") => ModelKind::Mlp,
            _ => return Err(format!("surrogate_model must be rbf or mlp, got {v}")),
        }),
    };
    let max_rounds = match args.get("max_rounds") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .filter(|n| (1..=MAX_ROUNDS as u64).contains(n))
                .map(|n| n as usize)
                .ok_or_else(|| {
                    format!("max_rounds must be an integer 1 to {MAX_ROUNDS} (count), got {v}")
                })?,
        ),
    };
    if !on {
        if model.is_some() || max_rounds.is_some() {
            return Err("surrogate_model and max_rounds need surrogate: true".into());
        }
        return Ok(None);
    }
    Ok(Some(SurrogateOptions {
        model: model.unwrap_or_default(),
        max_rounds: max_rounds.unwrap_or(DEFAULT_MAX_ROUNDS),
        ..SurrogateOptions::default()
    }))
}

/// The kernel's best point of an optimisation run (Brent / Nelder-Mead or surrogate).
struct Kernel<'a> {
    /// Parameter values in the settings' order and units.
    x: &'a [f64],
    /// The kernel's objective and constraints at `x`.
    evaluation: &'a Evaluation,
    feasible: bool,
    converged: bool,
    /// Kernel runs, failed ones included (count).
    evaluations: usize,
    /// Failed kernel runs (count).
    failed_evaluations: usize,
}

/// The `optimize` result: the proposed project file, the proposal at the kernel point `best`,
/// the predicted result of the proposed project (`evaluate_project`) and the last
/// `max_history` records of `history`.
fn proposal_json(
    doc: &jouleon_io::ProjectDocument,
    settings: &jouleon_io::OptimizerSettings,
    proposed: jouleon_io::Project,
    best: Kernel<'_>,
    history: &[EvaluationRecord],
    max_history: usize,
) -> Result<Value, String> {
    let names = constraint_names(settings);
    let parameters: Vec<Value> = settings
        .parameters
        .iter()
        .zip(best.x)
        .map(|(p, x)| json!({ "parameter": p.parameter.name(), "value": x, "unit": p.parameter.unit() }))
        .collect();
    let constraints: Vec<Value> = names
        .iter()
        .zip(&best.evaluation.constraints)
        .map(|((n, u), v)| json!({ "name": n, "value": v, "unit": u }))
        .collect();
    let predicted_doc = jouleon_io::ProjectDocument {
        project: proposed,
        components: doc.components.clone(),
    };
    let predicted = jouleon_io::evaluate_document_with_waveforms_observed(
        &predicted_doc,
        &mut cancel::observer(),
    )
    .map_err(|e| e.to_string())?
    .result;
    let skip = history.len().saturating_sub(max_history);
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
            "objective_value": best.evaluation.objectives.first(),
            "objective_unit": objective_unit(settings.objective),
            "constraints": constraints,
            "feasible": best.feasible,
            "converged": best.converged,
            "evaluations": best.evaluations,
            "failed_evaluations": best.failed_evaluations,
        },
        "predicted": project_result_json(&predicted),
        "history": history.iter().skip(skip).map(record_json).collect::<Vec<_>>(),
        "note": "proposal only: the project is not changed; the app applies it after the user confirms",
    }))
}

/// A kernel-checked point of the surrogate loop: the kernel record ([`record_json`]), its
/// round and role, and the surrogate's estimate made before the kernel run.
fn checked_json(h: &SurrogateRecord) -> Value {
    let mut v = record_json(&h.record);
    v["round"] = json!(h.round);
    v["role"] = name(&h.role);
    v["estimate"] = h.estimate.as_ref().map_or(Value::Null, estimate_json);
    v
}

/// The surrogate's estimate at a point: objective 0 (the minimised one) and the constraints,
/// mean and std in their units. Passed through, never a result.
fn estimate_json(e: &SurrogateEstimate) -> Value {
    json!({
        "objective": e.objectives.first(),
        "objective_std": e.objectives_std.first(),
        "constraints": e.constraints,
        "constraints_std": e.constraints_std,
    })
}

#[cfg(test)]
mod tests {
    use crate::tools::call;
    use crate::tools::mission::tests::example;
    use jouleon_core::circuit::Control;
    use jouleon_core::optimize::Spacing;
    use jouleon_surrogate::SurrogateOptions;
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

    /// v2.13.0: `surrogate: true` on the buck example. Acceptance: the best objective is
    /// within 1 % of the kernel minimiser `jouleon_io::optimize` (Brent on the same project, an
    /// independent search path over the same kernel), and every reported number except the
    /// estimates is a kernel number: the proposal and every checked point give the same
    /// values, bit for bit, when the kernel (`jouleon_io::evaluate_point`) is run again at
    /// their parameters.
    #[test]
    fn surrogate_reports_kernel_numbers_within_one_percent_of_the_kernel_minimiser() {
        let project = example("buck-optimizer.jouleon");
        let before = project.clone();
        let r = call(
            "optimize_design",
            &json!({ "project": project, "surrogate": true, "max_history": 10000 }),
        )
        .unwrap();
        assert_eq!(project, before);
        let d = doc(&project);
        let settings = d.project.optimizer.clone().unwrap();
        let p = &r["proposal"];
        let s = &r["surrogate"];

        // Within 1 % of the kernel minimiser.
        let kernel = jouleon_io::optimize(&d, &settings).unwrap();
        let f_ref = kernel.result.evaluation.objectives[0];
        let f = p["objective_value"].as_f64().unwrap();
        assert!(
            (f - f_ref).abs() <= 0.01 * f_ref.abs(),
            "{f} W vs {f_ref} W"
        );

        // Passed through from jouleon_io::surrogate_optimize with the default options.
        let run = jouleon_io::surrogate_optimize(
            &d,
            &settings,
            &SurrogateOptions::default(),
            &mut |_| Control::Continue,
        )
        .unwrap();
        let direct = &run.result;
        // The proposed project file is the project with the best kernel point applied.
        assert_eq!(doc(&r["project"]).project, run.project);
        assert_eq!(
            p["parameters"][0]["parameter"],
            json!("switching_frequency")
        );
        assert_eq!(p["parameters"][0]["unit"], json!("Hz"));
        assert_eq!(p["parameters"][0]["value"], json!(direct.x[0]));
        assert_eq!(p["objective_value"], json!(direct.evaluation.objectives[0]));
        assert_eq!(p["feasible"], json!(direct.feasible));
        assert_eq!(p["converged"], json!(direct.converged));
        assert_eq!(p["evaluations"], json!(direct.kernel_runs));
        assert_eq!(p["failed_evaluations"], json!(direct.failed_runs));
        assert_eq!(s["model"], json!("rbf"));
        assert_eq!(s["kernel_runs"], json!(direct.kernel_runs));
        assert_eq!(s["failed_runs"], json!(direct.failed_runs));
        assert_eq!(s["rounds"], json!(direct.rounds));
        assert_eq!(s["converged"], json!(direct.converged));
        assert_eq!(s["max_rounds"], json!(5));
        assert_eq!(s["best_round"], json!(direct.history[direct.best].round));

        // The proposal is a kernel run: objective and constraints at its parameters.
        let x: Vec<f64> = p["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|q| q["value"].as_f64().unwrap())
            .collect();
        let e = jouleon_io::evaluate_point(&d, &settings, &x).unwrap();
        assert_eq!(p["objective_value"], json!(e.objectives[0]));
        assert_eq!(p["constraints"][0]["name"], json!("t_j_max"));
        assert_eq!(p["constraints"][0]["value"], json!(e.constraints[0]));
        // The predicted result is the proposed project's evaluation (objective total_loss).
        assert_eq!(r["predicted"]["total_loss_w"], p["objective_value"]);

        // The history holds every kernel run; the proposal is its best feasible point.
        let history = r["history"].as_array().unwrap();
        assert_eq!(history.len(), direct.kernel_runs);
        let best = history
            .iter()
            .filter(|h| h["feasible"] == json!(true))
            .filter_map(|h| h["objective"].as_f64())
            .fold(f64::INFINITY, f64::min);
        assert_eq!(json!(best), p["objective_value"]);

        // Checked points: kernel values (run again), round, role and a labelled estimate.
        let checked = s["checked"].as_array().unwrap();
        assert!(!checked.is_empty());
        assert_eq!(
            checked.len() + s["initial_samples"].as_u64().unwrap() as usize,
            direct.kernel_runs
        );
        for c in checked {
            let x: Vec<f64> = serde_json::from_value(c["x"].clone()).unwrap();
            match jouleon_io::evaluate_point(&d, &settings, &x) {
                Ok(e) => {
                    assert_eq!(c["objective"], json!(e.objectives[0]), "{c}");
                    assert_eq!(c["constraints"], json!(e.constraints), "{c}");
                    assert_eq!(c["error"], Value::Null, "{c}");
                }
                Err(_) => assert!(c["error"].is_string(), "{c}"),
            }
            assert!(c["round"].as_u64().unwrap() >= 1, "{c}");
            assert!(
                ["best", "uncertain", "pareto"].contains(&c["role"].as_str().unwrap()),
                "{c}"
            );
            let est = &c["estimate"];
            assert!(est["objective"].is_number(), "{c}");
            assert!(est["objective_std"].as_f64().unwrap() >= 0.0, "{c}");
            assert_eq!(est["constraints"].as_array().unwrap().len(), 1, "{c}");
            assert_eq!(est["constraints_std"].as_array().unwrap().len(), 1, "{c}");
        }
        assert!(s["note"].as_str().unwrap().contains("estimate"));
    }

    /// `surrogate_model` and `max_rounds` reach the loop; the MLP's proposal is a kernel run
    /// too.
    #[test]
    fn surrogate_takes_the_model_and_the_rounds() {
        let project = example("buck-optimizer.jouleon");
        let r = call(
            "optimize_design",
            &json!({ "project": project, "surrogate": true, "surrogate_model": "mlp",
                     "max_rounds": 1 }),
        )
        .unwrap();
        let s = &r["surrogate"];
        assert_eq!(s["model"], json!("mlp"));
        assert_eq!(s["max_rounds"], json!(1));
        assert_eq!(s["rounds"], json!(1));
        let d = doc(&project);
        let settings = d.project.optimizer.clone().unwrap();
        let x = r["proposal"]["parameters"][0]["value"].as_f64().unwrap();
        let e = jouleon_io::evaluate_point(&d, &settings, &[x]).unwrap();
        assert_eq!(r["proposal"]["objective_value"], json!(e.objectives[0]));
        // Without the surrogate the result has no surrogate section (unchanged tool).
        let plain = call(
            "optimize_design",
            &json!({ "project": project, "surrogate": false }),
        )
        .unwrap();
        assert!(plain.get("surrogate").is_none());
        assert_eq!(
            plain,
            call("optimize_design", &json!({ "project": project })).unwrap()
        );
    }

    #[test]
    fn surrogate_rejects_bad_input() {
        let p = example("buck-optimizer.jouleon");
        let err = |a: Value| call("optimize_design", &a).unwrap_err();
        let e = err(json!({ "project": p, "surrogate": "yes" }));
        assert!(e.contains("surrogate must be true or false"), "{e}");
        let e = err(json!({ "project": p, "surrogate": true, "surrogate_model": "kriging" }));
        assert!(e.contains("surrogate_model must be rbf or mlp"), "{e}");
        for rounds in [json!(0), json!(21), json!(2.5), json!("3")] {
            let e = err(json!({ "project": p, "surrogate": true, "max_rounds": rounds }));
            assert!(e.contains("max_rounds must be an integer"), "{e}");
            assert!(rounds.is_string() || e.contains("1 to 20"), "{e}");
        }
        let e = err(json!({ "project": p, "surrogate_model": "mlp" }));
        assert!(e.contains("need surrogate: true"), "{e}");
        let e = err(json!({ "project": p, "surrogate": false, "max_rounds": 3 }));
        assert!(e.contains("need surrogate: true"), "{e}");
        let e = err(json!({ "project": p, "mode": "sweep", "surrogate": true }));
        assert!(e.contains("mode optimize only"), "{e}");
        // jouleon-io's errors pass through (here: a parameter the project does not have).
        let e = err(json!({ "project": p, "surrogate": true, "optimizer": {
            "parameters": [{ "parameter": "modulation_index", "lower": 0.1, "upper": 0.9 }],
            "objective": "total_loss" } }));
        assert!(e.contains("modulation_index"), "{e}");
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
