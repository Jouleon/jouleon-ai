//! `field2d_transient`: JSON ↔ the transient magnetodynamics of jouleon-fem2d (F5,
//! [`jouleon_fem2d::transient`]) on a template or a custom model, current-driven or in a small
//! circuit (voltage step, series resistor, the field winding) through
//! `jouleon_core::circuit::Circuit::transient_coupled` (V12-AI-01).
//!
//! The field solution, port voltages, losses and energies come from jouleon-fem2d and the
//! circuit currents from jouleon-core. The tool only reads the sampled waveforms: it picks
//! display samples (core min/max decimation), interpolates them linearly at the requested
//! times, averages the per-step loss over a window, reads off the 63.2 % rise time of a step
//! response and takes the fundamental phasors of the last period of a sine run (discrete
//! Fourier sum over one period of the samples, the evaluation used by the F5 verification).

use std::f64::consts::PI;

use jouleon_core::circuit::waveform::{
    decimate_min_max, first_rising_crossing, fundamental_phasor, interpolate_linear,
};
use jouleon_core::circuit::{
    Circuit, CoupledDevice, InitialCondition, IntegrationMethod, NodeId, TransientOptions, Waveform,
};
use jouleon_fem2d::bh::BhCurve;
use jouleon_fem2d::custom::BuiltModel;
use jouleon_fem2d::templates::transient::TransientModel;
use jouleon_fem2d::templates::{solid_round_wire, stranded_coax_loop};
use jouleon_fem2d::transient::{drive, FieldCircuitDevice, TransientFieldResult};
use jouleon_fem2d::MaterialId;
use jouleon_fem2d::Mesh;
use serde_json::{json, Value};

use super::fem_input::{
    check_triangles, custom_model, model_schema, shape_name, MAX_STEPS, MAX_STEP_TRIANGLES,
};
use super::{cancel, num, refinement};

/// Templates of `field2d_transient`.
const TEMPLATES: [&str; 3] = ["solid_round_wire", "stranded_coax_loop", "custom"];
/// Largest number of `sample_times` (count).
const MAX_SAMPLES: usize = 64;
/// Default and largest number of returned waveform points (count).
const DEFAULT_MAX_POINTS: usize = 400;
const MAX_POINTS: usize = 5_000;
/// Largest number of PWL points (count).
const MAX_PWL: usize = 1_000;

/// Description of `field2d_transient`.
pub(super) const DESCRIPTION: &str = "2D transient magnetic field solver (FEM F5, planar or \
     axisymmetric, backward Euler, starts de-energised at t = 0) of one winding: solid conductors with eddy \
     currents and stranded turns. Templates: solid_round_wire (geometry radius, r_return = \
     coaxial return with A = 0; materials sigma, mu_r; mesh graded for the skin depth at \
     f_mesh), stranded_coax_loop (geometry r_inner, r_outer_inner, r_outer_outer, turns; \
     uniform current density, winding resistance r_dc), custom (model with conductors; coil \
     selects the winding, its stranded parts use r_dc; materials with a bh_curve [[H in A/m, B \
     in T], ...] are non-linear, each step solved by Newton; result nonlinear true; an axisymmetric custom \
     model (model_kind axisymmetric) is a body of revolution: conducting regions outside the \
     winding are closed rings with their own eddy current, values are whole-body (Wb, H, W), \
     result axisymmetric true and length_z_m null). length_z is the model depth (custom: \
     the model's). Modes: current_driven (default; the winding current follows waveform: \
     sine {amplitude, f, offset, phase}, step {value, t0} or pwl {points [[t, i]]}) and \
     voltage_step (DC source v_step switched on at t = 0 in series with r_series and the \
     winding, solved with the MNA circuit). Time step h and end time t_stop; at most 20 000 \
     steps, 100 000 triangles and 5e7 steps·triangles. Returns h_s, steps, waveforms {t_s, \
     i_a, v_v (port voltage, passive sign), p_w (ohmic loss of the step), w_j (magnetic \
     energy)} decimated to max_points, samples [{t_s, i_a, v_v}] linearly interpolated at \
     sample_times, p_mean_w (mean loss over t > average_from; default the last period of a \
     sine, else the whole run), i_end_a, v_end_v, w_end_j, w_num_end_j (numerical \
     dissipation of backward Euler); sine with a whole number of steps per period also \
     fundamental {f_hz, steps_per_period, i_peak_a, v_peak_v, z_re_ohm, z_im_ohm, \
     r_ohm_per_m = Re(Z)/length_z (contains the numerical damping of backward Euler, \
     about π·x/(N·r) relative for N steps per period), r_loss_ohm_per_m = 2·p_mean_w/(i_peak²·length_z) \
     (use this R'), x_ohm_per_m = Im(Z)/length_z (ωL'), l_h_per_m} of the last period (axisymmetric: \
     whole-body r_ohm, r_loss_ohm, x_ohm, l_h instead of the per-metre names); voltage_step also \
     i_final_a (last current) and tau_63_s (time at which i first \
     reaches 63.2 % of i_final_a; run long enough to settle). An axisymmetric model with \
     conducting regions outside the winding also returns ring_currents [{region (region id), \
     shape, i_a (at waveforms.t_s, along +phi), i_end_a}], one per closed ring. Units: m, S/m, \
     Hz, s, A, V, Ω, W, J, Ω/m, H/m.";

/// Input schema of `field2d_transient`.
pub(super) fn input_schema() -> Value {
    let mut schema = json!({
        "type": "object",
        "properties": {
            "template": { "type": "string", "enum": TEMPLATES, "description": "Model (see the tool description)" },
            "geometry": {
                "type": "object",
                "description": "Template dimensions in m",
                "properties": {
                    "radius": { "type": "number", "description": "solid_round_wire: wire radius in m" },
                    "r_return": { "type": "number", "description": "solid_round_wire: radius of the coaxial return (A = 0) in m" },
                    "r_inner": { "type": "number", "description": "stranded_coax_loop: radius of the inner conductor in m" },
                    "r_outer_inner": { "type": "number", "description": "stranded_coax_loop: inner radius of the return conductor in m" },
                    "r_outer_outer": { "type": "number", "description": "stranded_coax_loop: outer radius of the return conductor in m" },
                    "turns": { "type": "number", "description": "stranded_coax_loop: number of turns (count) of both conductors" }
                }
            },
            "materials": {
                "type": "object",
                "description": "solid_round_wire: conductor material",
                "properties": {
                    "sigma": { "type": "number", "description": "Conductivity in S/m" },
                    "mu_r": { "type": "number", "description": "Relative permeability of the wire (dimensionless)", "default": 1.0 }
                }
            },
            "length_z": { "type": "number", "description": "Templates: model depth in m (voltages, losses and energies are for this length)", "default": 1.0 },
            "r_dc": { "type": "number", "description": "DC resistance of the stranded turns and leads in Ω (stranded_coax_loop, custom), >= 0", "default": 0.0 },
            "f_mesh": { "type": "number", "description": "solid_round_wire: design frequency of the skin-depth graded mesh in Hz (default: f of a sine waveform, else 0)" },
            "coil": { "type": "string", "description": "custom: coil of the model that forms the winding (default: the first coil); conducting regions of other coils float" },
            "mode": { "type": "string", "enum": ["current_driven", "voltage_step"], "description": "current_driven: prescribed winding current; voltage_step: source v_step, resistor r_series and the winding in series", "default": "current_driven" },
            "waveform": {
                "type": "object",
                "description": "current_driven: winding current i(t)",
                "properties": {
                    "kind": { "type": "string", "enum": ["sine", "step", "pwl"], "description": "Waveform kind" },
                    "amplitude": { "type": "number", "description": "sine: peak current in A" },
                    "f": { "type": "number", "description": "sine: frequency in Hz, > 0" },
                    "offset": { "type": "number", "description": "sine: DC offset in A", "default": 0.0 },
                    "phase": { "type": "number", "description": "sine: phase angle in 1 (radian), i = offset + amplitude·sin(2πft + phase)", "default": 0.0 },
                    "value": { "type": "number", "description": "step: current after t0 in A" },
                    "t0": { "type": "number", "description": "step: switching time in s", "default": 0.0 },
                    "points": {
                        "type": "array",
                        "description": "pwl: [t, i] points, t in s strictly increasing, i in A; constant outside",
                        "maxItems": MAX_PWL,
                        "items": { "type": "array", "minItems": 2, "maxItems": 2, "items": { "type": "number", "description": "t in s or i in A" } }
                    }
                },
                "required": ["kind"]
            },
            "v_step": { "type": "number", "description": "voltage_step: source voltage in V from t = 0" },
            "r_series": { "type": "number", "description": "voltage_step: series resistance in Ω, >= 0", "default": 0.0 },
            "h": { "type": "number", "description": "Time step in s, > 0" },
            "t_stop": { "type": "number", "description": "End time in s, > 0 (rounded up to whole steps)" },
            "average_from": { "type": "number", "description": "Start of the averaging window of p_mean_w in s (steps with t > average_from)" },
            "sample_times": { "type": "array", "description": "Times in s at which i and v are returned in samples (at most 64, within [0, end time])", "maxItems": MAX_SAMPLES, "items": { "type": "number", "description": "Time in s" } },
            "max_points": { "type": "integer", "description": "Largest number of returned waveform points (count)", "default": DEFAULT_MAX_POINTS, "minimum": 4, "maximum": MAX_POINTS },
            "fineness": { "type": "number", "description": "Mesh fineness (dimensionless), 1 = default mesh; range (0, 16]; custom: replaces the model's fineness", "default": 1.0 },
            "refinement": { "type": "integer", "description": "Uniform refinements of the mesh (count), 0 to 3", "default": 0, "minimum": 0, "maximum": 3 }
        },
        "required": ["template", "h", "t_stop"],
        "allOf": [
            { "if": { "properties": { "template": { "const": "solid_round_wire" } }, "required": ["template"] },
              "then": { "properties": { "geometry": { "required": ["radius", "r_return"] }, "materials": { "required": ["sigma"] } }, "required": ["geometry", "materials"] } },
            { "if": { "properties": { "template": { "const": "stranded_coax_loop" } }, "required": ["template"] },
              "then": { "properties": { "geometry": { "required": ["r_inner", "r_outer_inner", "r_outer_outer", "turns"] } }, "required": ["geometry"] } },
            { "if": { "properties": { "template": { "const": "custom" } }, "required": ["template"] },
              "then": { "required": ["model"] } },
            { "if": { "properties": { "mode": { "const": "voltage_step" } }, "required": ["mode"] },
              "then": { "required": ["v_step"] } }
        ]
    });
    schema["properties"]["model"] =
        model_schema("F5 needs a coil (conductors) and a dirichlet A = 0 boundary.");
    schema
}

/// The model of a run: a template or a built custom model with its F5 data.
enum Model {
    Template(Box<(TransientModel, Mesh)>),
    Custom(Box<(BuiltModel, jouleon_fem2d::custom::CustomTransient)>),
    /// Axisymmetric custom model (v2.9.0): whole-body ports, ψ = r·A_φ.
    CustomAxi(Box<(BuiltModel, jouleon_fem2d::custom::CustomAxiTransient)>),
}

impl Model {
    fn mesh(&self) -> &Mesh {
        match self {
            Model::Template(t) => &t.1,
            Model::Custom(c) => c.0.mesh(),
            Model::CustomAxi(c) => c.0.mesh(),
        }
    }

    /// B-H curves of the model's materials (custom models only; empty: linear).
    fn bh(&self) -> &[(MaterialId, BhCurve)] {
        match self {
            Model::Template(_) => &[],
            Model::Custom(c) => &c.1.bh,
            Model::CustomAxi(c) => &c.1.bh,
        }
    }

    /// Name of the model shape of mesh region `id` (custom models only).
    fn shape_name(&self, id: u32) -> Option<String> {
        match self {
            Model::Template(_) => None,
            Model::Custom(c) => shape_name(&c.0, id),
            Model::CustomAxi(c) => shape_name(&c.0, id),
        }
    }

    /// Model depth l_z in m; `None` for an axisymmetric model (whole-body values).
    fn length_z(&self) -> Option<f64> {
        match self {
            Model::Template(t) => Some(t.0.problem(&t.1).length_z),
            Model::Custom(c) => Some(c.1.length_z),
            Model::CustomAxi(_) => None,
        }
    }

    /// The field-circuit device of the model (linear or with the B-H curves).
    fn device(&self, average_from: f64) -> Result<FieldCircuitDevice<'_>, String> {
        let fem = |e: jouleon_core::Error| e.to_string();
        match self {
            Model::Template(t) => {
                FieldCircuitDevice::new_nonlinear(&t.0.problem(&t.1), &[], average_from)
            }
            Model::Custom(c) => {
                FieldCircuitDevice::new_nonlinear(&c.1.problem(c.0.mesh()), &c.1.bh, average_from)
            }
            Model::CustomAxi(c) => FieldCircuitDevice::new_axisymmetric(
                &c.1.problem(c.0.mesh()),
                &c.1.bh,
                average_from,
            ),
        }
        .map_err(fem)
    }
}

fn waveform(args: &Value) -> Result<Waveform, String> {
    let w = args
        .get("waveform")
        .ok_or("mode current_driven needs the object waveform")?;
    let n = |key: &str, d: Option<f64>| {
        num(w, key, d).map_err(|_| format!("waveform: missing number: {key}"))
    };
    let wf = match w.get("kind").and_then(Value::as_str) {
        Some("sine") => Waveform::Sine {
            offset: n("offset", Some(0.0))?,
            amplitude: n("amplitude", None)?,
            f: n("f", None)?,
            phase: n("phase", Some(0.0))?,
        },
        Some("step") => Waveform::Step {
            v0: 0.0,
            v1: n("value", None)?,
            t0: n("t0", Some(0.0))?,
        },
        Some("pwl") => {
            let pts = w
                .get("points")
                .and_then(Value::as_array)
                .ok_or("waveform: pwl needs points [[t, i], ...]")?;
            if pts.is_empty() || pts.len() > MAX_PWL {
                return Err(format!(
                    "waveform.points: 1 to {MAX_PWL} entries, got {}",
                    pts.len()
                ));
            }
            Waveform::Pwl {
                points: pts
                    .iter()
                    .enumerate()
                    .map(|(k, p)| {
                        p.as_array()
                            .filter(|a| a.len() == 2)
                            .and_then(|a| Some((a[0].as_f64()?, a[1].as_f64()?)))
                            .ok_or_else(|| format!("waveform.points[{k}] must be [t, i] in s, A"))
                    })
                    .collect::<Result<Vec<_>, String>>()?,
            }
        }
        other => {
            return Err(format!(
                "waveform.kind must be sine, step or pwl, got {other:?}"
            ))
        }
    };
    wf.validate("waveform").map_err(|e| e.to_string())?;
    if let Waveform::Sine { f, .. } = wf {
        if f <= 0.0 {
            return Err(format!("waveform.f must be > 0 Hz, got {f}"));
        }
    }
    Ok(wf)
}

fn build(template: &str, args: &Value, f_default: f64) -> Result<Model, String> {
    let fem = |e: jouleon_core::Error| e.to_string();
    let r_dc = num(args, "r_dc", Some(0.0))?;
    if template == "custom" {
        let built = custom_model(args)?;
        let coil = match args.get("coil") {
            Some(c) => c
                .as_str()
                .ok_or("coil must be a string (coil name of the model)")?
                .to_string(),
            None => built
                .coil_names()
                .first()
                .cloned()
                .ok_or("model: the model has no conductors (F5 needs a coil)")?,
        };
        if let jouleon_fem2d::ModelKind::Axisymmetric = built.kind() {
            let tr = built
                .transient_axisymmetric(&[(coil, r_dc)])
                .map_err(|e| format!("model: {e}"))?;
            return Ok(Model::CustomAxi(Box::new((built, tr))));
        }
        let tr = built
            .transient(&[(coil, r_dc)])
            .map_err(|e| format!("model: {e}"))?;
        return Ok(Model::Custom(Box::new((built, tr))));
    }
    let empty = json!({});
    let g = args.get("geometry").ok_or("missing object: geometry")?;
    let gnum =
        |key: &str| num(g, key, None).map_err(|_| format!("geometry: missing number: {key}"));
    let length_z = num(args, "length_z", Some(1.0))?;
    let fineness = num(args, "fineness", Some(1.0))?;
    let model = match template {
        "solid_round_wire" => {
            let m = args.get("materials").unwrap_or(&empty);
            solid_round_wire(
                gnum("radius")?,
                gnum("r_return")?,
                num(m, "sigma", None).map_err(|_| "materials: missing number: sigma")?,
                num(m, "mu_r", Some(1.0))?,
                num(args, "f_mesh", Some(f_default))?,
                length_z,
                fineness,
            )
            .map_err(fem)?
        }
        "stranded_coax_loop" => stranded_coax_loop(
            gnum("r_inner")?,
            gnum("r_outer_inner")?,
            gnum("r_outer_outer")?,
            gnum("turns")?,
            r_dc,
            length_z,
            fineness,
        )
        .map_err(fem)?,
        other => {
            return Err(format!(
                "unknown template: {other} (supported: {})",
                TEMPLATES.join(", ")
            ))
        }
    };
    let mesh = model.mesh(refinement(args)?).map_err(fem)?;
    check_triangles(mesh.triangles.len())?;
    Ok(Model::Template(Box::new((model, mesh))))
}

/// `field2d_transient`.
pub(super) fn field2d_transient(args: &Value) -> Result<Value, String> {
    let template = args
        .get("template")
        .and_then(Value::as_str)
        .ok_or("missing string: template")?;
    if !TEMPLATES.contains(&template) {
        return Err(format!(
            "unknown template: {template} (supported: {})",
            TEMPLATES.join(", ")
        ));
    }
    let mode = match args
        .get("mode")
        .map_or(Some("current_driven"), Value::as_str)
    {
        Some(m @ ("current_driven" | "voltage_step")) => m,
        other => {
            return Err(format!(
                "mode must be \"current_driven\" or \"voltage_step\", got {other:?}"
            ))
        }
    };
    let h = num(args, "h", None)?;
    let t_stop = num(args, "t_stop", None)?;
    if !(h > 0.0 && h.is_finite() && t_stop > 0.0 && t_stop.is_finite()) {
        return Err(format!(
            "h and t_stop must be finite and > 0 s, got h = {h}, t_stop = {t_stop}"
        ));
    }
    let steps_f = (t_stop / h - 1e-9).ceil().max(1.0);
    if steps_f > MAX_STEPS as f64 {
        return Err(format!(
            "too many time steps: t_stop/h = {steps_f} (limit {MAX_STEPS}); use a larger h or \
             a shorter t_stop"
        ));
    }
    let steps = steps_f as usize;
    let max_points = match args.get("max_points") {
        None => DEFAULT_MAX_POINTS,
        Some(v) => v
            .as_u64()
            .filter(|n| (4..=MAX_POINTS as u64).contains(n))
            .ok_or_else(|| {
                format!("max_points must be an integer 4 to {MAX_POINTS} (count), got {v}")
            })? as usize,
    };
    let sample_times: Vec<f64> = match args.get("sample_times") {
        None => Vec::new(),
        Some(v) => {
            let a = v
                .as_array()
                .filter(|a| a.len() <= MAX_SAMPLES)
                .ok_or_else(|| {
                    format!("sample_times must be an array of at most {MAX_SAMPLES} times in s")
                })?;
            a.iter()
                .map(|x| {
                    x.as_f64()
                        .filter(|x| x.is_finite())
                        .ok_or("sample_times: every entry must be a finite time in s")
                })
                .collect::<Result<_, _>>()?
        }
    };
    let wf = if mode == "current_driven" {
        Some(waveform(args)?)
    } else {
        None
    };
    let sine_f = match &wf {
        Some(Waveform::Sine { f, .. }) => Some(*f),
        _ => None,
    };
    let (v_step, r_series) = if mode == "voltage_step" {
        let v = num(args, "v_step", None).map_err(|_| "voltage_step needs v_step in V")?;
        let r = num(args, "r_series", Some(0.0))?;
        if !(v.is_finite() && r >= 0.0 && r.is_finite()) {
            return Err(format!(
                "v_step must be finite V and r_series finite and >= 0 Ω, got {v}, {r}"
            ));
        }
        (v, r)
    } else {
        (0.0, 0.0)
    };
    let model = build(template, args, sine_f.unwrap_or(0.0))?;
    let triangles = model.mesh().triangles.len();
    if steps as f64 * triangles as f64 > MAX_STEP_TRIANGLES {
        return Err(format!(
            "run too large: {steps} steps × {triangles} triangles exceeds {MAX_STEP_TRIANGLES:e}; \
             use fewer steps or a coarser mesh"
        ));
    }
    let t_end = steps as f64 * h;
    let average_from = match (args.get("average_from"), sine_f) {
        (Some(_), _) => num(args, "average_from", None)?,
        (None, Some(f)) if t_end >= 1.0 / f => t_end - 1.0 / f + 0.5 * h,
        _ => 0.0,
    };
    let fem = |e: jouleon_core::Error| e.to_string();
    let mut observer = cancel::observer();
    let rec: TransientFieldResult = match &wf {
        Some(wf) => {
            let currents: Vec<Vec<f64>> =
                (1..=steps).map(|k| vec![wf.value(k as f64 * h)]).collect();
            let mut dev = model.device(average_from)?.observe(&mut observer, steps);
            drive(&mut dev, h, &currents).map_err(fem)?
        }
        None => {
            let mut dev = model.device(average_from)?.observe(&mut observer, steps);
            let mut circuit = Circuit::new();
            let n_in = circuit.add_node("in");
            circuit.voltage_source("V1", n_in, NodeId::GROUND, Waveform::Dc { value: v_step });
            let n_coil = if r_series > 0.0 {
                let n = circuit.add_node("coil");
                circuit.resistor("R1", n_in, n, r_series);
                n
            } else {
                n_in
            };
            let opts = TransientOptions {
                t_stop: t_end,
                h,
                method: IntegrationMethod::Trapezoidal,
                initial: InitialCondition::Elements,
            };
            let mut devs = [CoupledDevice {
                name: "winding".into(),
                ports: vec![(n_coil, NodeId::GROUND)],
                device: &mut dev,
            }];
            circuit
                .transient_coupled_observed(&opts, &mut devs, &mut cancel::observer())
                .map_err(fem)?;
            dev.result()
        }
    };
    let t = &rec.times_s;
    let (i, v) = (&rec.currents_a[0], &rec.voltages_v[0]);
    let mut keep = decimate_min_max(t, i, max_points / 2);
    keep.extend(decimate_min_max(t, v, max_points / 2));
    keep.sort_unstable();
    keep.dedup();
    let pick = |y: &[f64]| keep.iter().map(|&k| y[k]).collect::<Vec<f64>>();
    let samples = sample_times
        .iter()
        .map(
            |&x| match (interpolate_linear(t, i, x), interpolate_linear(t, v, x)) {
                (Some(ia), Some(vv)) => Ok(json!({ "t_s": x, "i_a": ia, "v_v": vv })),
                _ => Err(format!(
                    "sample time {x} s lies outside the run [0, {}] s",
                    t[t.len() - 1]
                )),
            },
        )
        .collect::<Result<Vec<Value>, String>>()?;
    let window: Vec<f64> = t
        .iter()
        .zip(&rec.p_ohm_w)
        .skip(1)
        .filter(|(tk, _)| **tk > average_from)
        .map(|(_, p)| *p)
        .collect();
    let p_mean_num = (!window.is_empty()).then(|| window.iter().sum::<f64>() / window.len() as f64);
    let p_mean = p_mean_num.map_or(Value::Null, |p| json!(p));
    let last = t.len() - 1;
    // Axisymmetric models give whole-body values: l_z = 1 and names without "per_m".
    let axisymmetric = model.length_z().is_none();
    let length_z = model.length_z().unwrap_or(1.0);
    let per_m = |name: &str| {
        if axisymmetric {
            name.to_string()
        } else {
            format!("{name}_per_m")
        }
    };
    let mut out = json!({
        "template": template,
        "axisymmetric": axisymmetric,
        "nonlinear": !model.bh().is_empty(),
        "mode": mode,
        "h_s": h,
        "steps": steps,
        "t_end_s": t[last],
        "length_z_m": model.length_z(),
        "vertices": rec.vertices,
        "triangles": rec.triangles,
        "waveforms": {
            "t_s": pick(t),
            "i_a": pick(i),
            "v_v": pick(v),
            "p_w": pick(&rec.p_ohm_w),
            "w_j": pick(&rec.w_mag_j),
        },
        "samples": samples,
        "average_from_s": average_from,
        "p_mean_w": p_mean,
        "i_end_a": i[last],
        "v_end_v": v[last],
        "w_end_j": rec.w_mag_j[last],
        "w_num_end_j": rec.w_num_j[last],
    });
    if let Some(f) = sine_f {
        let per = 1.0 / (f * h);
        let n = per.round();
        out["fundamental"] = if n >= 4.0 && (per - n).abs() <= 1e-6 * n && n as usize <= steps {
            let n = n as usize;
            let w = 2.0 * PI * f;
            let ip = fundamental_phasor(t, i, n, f).map_err(|e| e.to_string())?;
            let vp = fundamental_phasor(t, v, n, f).map_err(|e| e.to_string())?;
            let z = vp.div(&ip).map_err(|e| e.to_string())?;
            let (zr, zi) = (z.re, z.im);
            // R' from the mean loss over the averaging window, 2·P̄/(Î²·l_z): the real part of
            // the fundamental V/I of one backward-Euler run also contains the numerical
            // damping Re(s_h)·L' (s_h = (1 − e^(−jωh))/h), about π·X'/(N·R') relative, while
            // the loss itself converges at O(h) without it (review of V12-VER-01).
            let r_loss = p_mean_num
                .map(|p| 2.0 * p / (ip.abs().powi(2) * length_z))
                .unwrap_or(f64::NAN);
            let r_loss = if r_loss.is_finite() {
                json!(r_loss)
            } else {
                Value::Null
            };
            let mut fu = json!({
                "f_hz": f,
                "steps_per_period": n,
                "i_peak_a": ip.abs(),
                "v_peak_v": vp.abs(),
                "z_re_ohm": zr,
                "z_im_ohm": zi,
            });
            fu[per_m("r_ohm")] = json!(zr / length_z);
            fu[per_m("r_loss_ohm")] = r_loss;
            fu[per_m("x_ohm")] = json!(zi / length_z);
            fu[per_m("l_h")] = json!(zi / (w * length_z));
            fu
        } else {
            Value::Null
        };
    }
    if !rec.ring_regions.is_empty() {
        out["ring_currents"] = rec
            .ring_regions
            .iter()
            .zip(&rec.ring_currents_a)
            .map(|(r, ir)| {
                let mut v = json!({
                    "region": r.0,
                    "i_a": pick(ir),
                    "i_end_a": ir[last],
                });
                if let Some(n) = model.shape_name(r.0) {
                    v["shape"] = json!(n);
                }
                v
            })
            .collect();
    }
    if mode == "voltage_step" {
        let i_final = i[last];
        let target = (1.0 - (-1.0f64).exp()) * i_final;
        let tau = first_rising_crossing(t, i, target);
        out["i_final_a"] = json!(i_final);
        out["tau_63_s"] = json!(tau);
        // τ is read relative to the last current: warn when the current still changes by more
        // than 1 % of i_final over the last 10 % of the run (not settled).
        let i90 = interpolate_linear(t, i, 0.9 * t[last]).unwrap_or(i[last]);
        if (i[last] - i90).abs() > 0.01 * i_final.abs() {
            out["warnings"] = json!([format!(
                "the current has not settled (it changes by {:.3e} A over the last 10 % of the \
                 run, i_final = {:.3e} A): tau_63_s is relative to the last current; run longer",
                i[last] - i90,
                i_final
            )]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::call;
    use jouleon_fem2d::transient::run_current_driven;

    const MU0: f64 = 1.256_637_062_12e-6;

    fn coax_step() -> Value {
        json!({
            "template": "stranded_coax_loop",
            "geometry": { "r_inner": 1e-3, "r_outer_inner": 3e-3, "r_outer_outer": 4e-3, "turns": 10.0 },
            "r_dc": 0.01, "length_z": 0.5, "fineness": 0.5,
            "mode": "voltage_step", "v_step": 2.0, "r_series": 0.09,
            "h": 3e-6, "t_stop": 7.5e-4,
            "sample_times": [1.5e-4, 3e-4]
        })
    }

    #[test]
    fn voltage_step_passes_the_coupled_run_through() {
        let r = call("field2d_transient", &coax_step()).unwrap();
        // Direct run (as the F5 verification): same model, circuit and options.
        let model = stranded_coax_loop(1e-3, 3e-3, 4e-3, 10.0, 0.01, 0.5, 0.5).unwrap();
        let mesh = model.mesh(0).unwrap();
        let problem = model.problem(&mesh);
        let mut dev = FieldCircuitDevice::new(&problem, 0.0).unwrap();
        let mut c = Circuit::new();
        let n1 = c.add_node("in");
        let n2 = c.add_node("coil");
        c.voltage_source("V1", n1, NodeId::GROUND, Waveform::Dc { value: 2.0 });
        c.resistor("R1", n1, n2, 0.09);
        let opts = TransientOptions {
            t_stop: 250.0 * 3e-6,
            h: 3e-6,
            method: IntegrationMethod::Trapezoidal,
            initial: InitialCondition::Elements,
        };
        c.transient_coupled(
            &opts,
            &mut [CoupledDevice {
                name: "w".into(),
                ports: vec![(n2, NodeId::GROUND)],
                device: &mut dev,
            }],
        )
        .unwrap();
        let rec = dev.result();
        assert_eq!(r["steps"], json!(250));
        assert_eq!(r["i_final_a"], json!(rec.currents_a[0][250]));
        assert_eq!(r["w_end_j"], json!(rec.w_mag_j[250]));
        // Sample times on the grid return the samples unchanged.
        // (1e-4 s is k·h only up to rounding, so the interpolation may move the last digits.)
        let close = |x: &Value, y: f64| (x.as_f64().unwrap() / y - 1.0).abs() < 1e-9;
        assert!(close(&r["samples"][0]["i_a"], rec.currents_a[0][50]), "{r}");
        assert!(
            close(&r["samples"][1]["v_v"], rec.voltages_v[0][100]),
            "{r}"
        );
        assert!(r["waveforms"]["t_s"].as_array().unwrap().len() <= 400);
        // τ against the closed form L/R (coax L' of the template docs). The tool measures the
        // time to 63.2 % of the last current, i(t_end) = i_inf·(1 − e^(−t_end/τ)), so the
        // closed-form crossing is t* = −τ·ln(1 − 0.632·(1 − e^(−t_end/τ))). Within 2 % (mesh
        // and backward Euler at h ≈ τ/50, leading error h/(2τ)·e^(−1)).
        let (a, b, cc): (f64, f64, f64) = (1e-3, 3e-3, 4e-3);
        let (b2, c2) = (b * b, cc * cc);
        let lp = MU0 / (8.0 * PI)
            + MU0 / (2.0 * PI) * (b / a).ln()
            + MU0 / (2.0 * PI)
                * (c2 * c2 * (cc / b).ln() / (c2 - b2).powi(2)
                    - (3.0 * c2 - b2) / (4.0 * (c2 - b2)));
        let tau = 100.0 * 0.5 * lp / 0.1;
        let t_end = 250.0 * 3e-6;
        let expected = -tau * (1.0 - (1.0 - (-1.0f64).exp()) * (1.0 - (-t_end / tau).exp())).ln();
        let t63 = r["tau_63_s"].as_f64().unwrap();
        assert!((t63 / expected - 1.0).abs() < 0.02, "{t63} vs {expected}");
    }

    fn wire_sine() -> Value {
        // a/δ = 2 at 1 mm copper: f = 2²/(π·μ0·σ·a²).
        let f = 4.0 / (PI * MU0 * 5.8e7 * 1e-6);
        json!({
            "template": "solid_round_wire",
            "geometry": { "radius": 1e-3, "r_return": 1e-2 },
            "materials": { "sigma": 5.8e7 },
            "length_z": 0.5, "fineness": 0.3,
            "waveform": { "kind": "sine", "amplitude": 1.0, "f": f },
            "h": 1.0 / (16.0 * f), "t_stop": 2.0 / f
        })
    }

    #[test]
    fn sine_run_passes_waveforms_and_fundamental_through() {
        let a = wire_sine();
        let f = a["waveform"]["f"].as_f64().unwrap();
        let r = call("field2d_transient", &a).unwrap();
        let model = solid_round_wire(1e-3, 1e-2, 5.8e7, 1.0, f, 0.5, 0.3).unwrap();
        let mesh = model.mesh(0).unwrap();
        let h = 1.0 / (16.0 * f);
        let wf = Waveform::Sine {
            offset: 0.0,
            amplitude: 1.0,
            f,
            phase: 0.0,
        };
        let currents: Vec<Vec<f64>> = (1..=32).map(|k| vec![wf.value(k as f64 * h)]).collect();
        let avg = 32.0 * h - 1.0 / f + 0.5 * h;
        let rec = run_current_driven(&model.problem(&mesh), h, &currents, avg).unwrap();
        assert_eq!(r["steps"], json!(32));
        assert_eq!(r["v_end_v"], json!(rec.voltages_v[0][32]));
        let window = &rec.p_ohm_w[17..];
        assert_eq!(window.len(), 16);
        assert_eq!(r["p_mean_w"], json!(window.iter().sum::<f64>() / 16.0));
        let fu = &r["fundamental"];
        assert_eq!(fu["steps_per_period"], json!(16));
        assert!((fu["i_peak_a"].as_f64().unwrap() - 1.0).abs() < 1e-9);
        assert!(fu["l_h_per_m"].as_f64().unwrap() > 0.0);
        // No whole number of steps per period: no fundamental.
        let mut b = a.clone();
        b["h"] = json!(1.0 / (16.5 * f));
        b["t_stop"] = json!(1.0 / f);
        assert_eq!(
            call("field2d_transient", &b).unwrap()["fundamental"],
            Value::Null
        );
    }

    #[test]
    fn custom_model_runs_through_the_fem2d_builder() {
        let model = json!({
            "version": 1,
            "model_kind": { "kind": "planar", "length_z": 0.5 },
            "materials": [ { "name": "cu", "sigma": 5.8e7 }, { "name": "air" } ],
            "shapes": [
                { "name": "inner", "material": "cu", "type": "circle", "center": [0.0, 0.0], "radius": 1e-3 },
                { "name": "gap", "material": "air", "type": "circle", "center": [0.0, 0.0], "radius": 3e-3 },
                { "name": "shield", "material": "cu", "type": "circle", "center": [0.0, 0.0], "radius": 4e-3 }
            ],
            "boundary_conditions": [ { "name": "wall", "on": { "shape": "shield" }, "condition": { "type": "dirichlet", "value": 0.0 } } ],
            "conductors": [
                { "name": "go", "coil": "loop", "shapes": ["inner"], "direction": "positive", "kind": "stranded", "turns": 10.0 },
                { "name": "back", "coil": "loop", "shapes": ["shield"], "direction": "negative", "kind": "stranded", "turns": 10.0 }
            ],
            "mesh": { "max_element_size": 4e-4 }
        });
        let a = json!({
            "template": "custom", "model": model, "r_dc": 0.1,
            "waveform": { "kind": "step", "value": 2.0 }, "h": 1e-6, "t_stop": 3e-6
        });
        let r = call("field2d_transient", &a).unwrap();
        let built =
            serde_json::from_value::<jouleon_fem2d::custom::CustomModel>(a["model"].clone())
                .unwrap()
                .build()
                .unwrap();
        let tr = built.transient(&[("loop".into(), 0.1)]).unwrap();
        let rec =
            run_current_driven(&tr.problem(built.mesh()), 1e-6, &vec![vec![2.0]; 3], 0.0).unwrap();
        assert_eq!(r["w_end_j"], json!(rec.w_mag_j[3]));
        assert_eq!(r["length_z_m"], json!(0.5));
        assert_eq!(r["i_end_a"], json!(2.0));
        let mut b = a.clone();
        b["coil"] = json!("nope");
        assert!(call("field2d_transient", &b).unwrap_err().contains("nope"));
        assert_eq!(r["nonlinear"], json!(false));
        // A vacuum-line B-H curve on the air: the Newton path gives the linear energy.
        let mu0 = 4e-7 * std::f64::consts::PI;
        let mut c = a.clone();
        c["model"]["materials"][1]["bh_curve"] =
            json!([[0.0, 0.0], [1e6, mu0 * 1e6], [2e6, mu0 * 2e6]]);
        let rn = call("field2d_transient", &c).unwrap();
        assert_eq!(rn["nonlinear"], json!(true));
        let (wn, wl) = (rn["w_end_j"].as_f64().unwrap(), rec.w_mag_j[3]);
        assert!((wn - wl).abs() <= 1e-6 * wl, "{wn} vs {wl}");
    }

    /// One-turn stranded loop (R = 20 mm, a = 2 mm) in an air box r <= 60 mm, |z| <= 60 mm.
    fn axi_loop() -> Value {
        json!({
            "version": 1,
            "model_kind": { "kind": "axisymmetric" },
            "materials": [ { "name": "air" }, { "name": "cu", "sigma": 5.8e7 } ],
            "shapes": [
                { "name": "box", "material": "air", "type": "rectangle", "x0": 0.0, "y0": -0.06, "x1": 0.06, "y1": 0.06 },
                { "name": "wire", "material": "cu", "type": "circle", "center": [0.02, 0.0], "radius": 0.002 }
            ],
            "boundary_conditions": [ { "name": "wall", "on": { "shape": "box" }, "condition": { "type": "dirichlet", "value": 0.0 } } ],
            "conductors": [
                { "name": "loop", "coil": "loop", "shapes": ["wire"], "direction": "positive", "kind": "stranded", "turns": 1.0 }
            ],
            "mesh": { "max_element_size": 0.004 }
        })
    }

    #[test]
    fn axisymmetric_custom_model_gives_whole_body_energy() {
        // A stranded loop without conducting regions: the field follows the current step at
        // once, so W = L·I²/2 with L from the static axisymmetric F2 (independent path).
        let a = json!({
            "template": "custom", "model": axi_loop(), "r_dc": 0.0,
            "waveform": { "kind": "step", "value": 3.0 }, "h": 1e-6, "t_stop": 2e-6
        });
        let r = call("field2d_transient", &a).unwrap();
        assert_eq!(r["axisymmetric"], json!(true));
        assert_eq!(r["length_z_m"], Value::Null);
        let built = serde_json::from_value::<jouleon_fem2d::custom::CustomModel>(axi_loop())
            .unwrap()
            .build()
            .unwrap();
        let l = jouleon_fem2d::axisymmetric::axisymmetric_inductance_matrix(
            &built.axisymmetric_problem().unwrap(),
        )
        .unwrap()
        .l_h[0][0];
        let w = r["w_end_j"].as_f64().unwrap();
        let want = 0.5 * l * 9.0;
        assert!((w - want).abs() <= 1e-9 * want, "{w} vs {want}");
    }

    #[test]
    fn axisymmetric_run_returns_ring_currents_and_whole_body_names() {
        // The loop of axi_loop with a copper ring (not in a coil) next to it: the ring is a
        // closed ring with its own current. The tool passes the core's ring currents through.
        let mut model = axi_loop();
        model["shapes"].as_array_mut().unwrap().push(json!(
            { "name": "ring", "material": "cu", "type": "circle", "center": [0.03, 0.0], "radius": 0.002 }
        ));
        let f = 1e3;
        let h = 1.0 / (f * 40.0);
        let a = json!({
            "template": "custom", "model": model.clone(), "r_dc": 0.0,
            "waveform": { "kind": "sine", "amplitude": 2.0, "f": f },
            "h": h, "t_stop": 2.0 / f, "max_points": 5000
        });
        let r = call("field2d_transient", &a).unwrap();
        let fu = &r["fundamental"];
        for k in ["r_ohm", "r_loss_ohm", "x_ohm", "l_h"] {
            assert!(fu.get(k).is_some(), "{k} missing: {fu}");
            assert!(
                fu.get(format!("{k}_per_m")).is_none(),
                "{k}_per_m present: {fu}"
            );
        }
        assert!(fu["l_h"].as_f64().unwrap() > 0.0);
        let rings = r["ring_currents"].as_array().unwrap();
        assert_eq!(rings.len(), 1);
        assert_eq!(rings[0]["shape"], json!("ring"));
        let t = r["waveforms"]["t_s"].as_array().unwrap();
        assert_eq!(rings[0]["i_a"].as_array().unwrap().len(), t.len());
        // Same run directly on the core (independent of the tool's JSON handling).
        let built = serde_json::from_value::<jouleon_fem2d::custom::CustomModel>(model)
            .unwrap()
            .build()
            .unwrap();
        let tr = built
            .transient_axisymmetric(&[("loop".to_string(), 0.0)])
            .unwrap();
        let mut dev =
            FieldCircuitDevice::new_axisymmetric(&tr.problem(built.mesh()), &tr.bh, 0.0).unwrap();
        let steps = 80;
        let currents: Vec<Vec<f64>> = (1..=steps)
            .map(|k| vec![2.0 * (2.0 * PI * f * k as f64 * h).sin()])
            .collect();
        let rec = drive(&mut dev, h, &currents).unwrap();
        let ring = built.region_id("ring").unwrap();
        assert_eq!(rec.ring_regions, vec![ring]);
        assert_eq!(rings[0]["region"], json!(ring.0));
        let want = rec.ring_currents_a[0][steps];
        let got = rings[0]["i_end_a"].as_f64().unwrap();
        assert!(
            (got - want).abs() <= 1e-9 * want.abs().max(1e-12),
            "{got} vs {want}"
        );
        // Lenz: the ring current is not negligible and opposes the rising loop current early on.
        let amp = rec.ring_currents_a[0]
            .iter()
            .fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(amp > 1e-3 * 2.0, "ring current amplitude {amp} A");
        assert!(rec.ring_currents_a[0][1] < 0.0);
    }

    #[test]
    fn field2d_transient_rejects_bad_input() {
        let err = |a: &Value| call("field2d_transient", a).unwrap_err();
        let ok = coax_step();
        assert!(err(&json!({})).contains("template"));
        let mut a = ok.clone();
        a["template"] = json!("teapot");
        assert!(err(&a).contains("unknown template"));
        a = ok.clone();
        a["mode"] = json!("chaos");
        assert!(err(&a).contains("mode"));
        a = ok.clone();
        a["h"] = json!(1e-9);
        assert!(err(&a).contains("too many time steps"));
        a = ok.clone();
        a["h"] = json!(-1.0);
        assert!(err(&a).contains("h and t_stop"));
        a = ok.clone();
        a["fineness"] = json!(1.0);
        a["h"] = json!(7.5e-4 / 19_000.0);
        assert!(err(&a).contains("run too large"), "{}", err(&a));
        a = ok.clone();
        a.as_object_mut().unwrap().remove("v_step");
        assert!(err(&a).contains("v_step"));
        a = ok.clone();
        a["r_series"] = json!(-1.0);
        assert!(err(&a).contains("r_series"));
        a = ok.clone();
        a["sample_times"] = json!([1.0]);
        assert!(err(&a).contains("outside"));
        a = ok.clone();
        a["max_points"] = json!(2);
        assert!(err(&a).contains("max_points"));
        a = ok.clone();
        a["mode"] = json!("current_driven");
        assert!(err(&a).contains("waveform"));
        a["waveform"] = json!({ "kind": "sine", "amplitude": 1.0, "f": 0.0 });
        assert!(err(&a).contains("waveform.f"));
        a["waveform"] = json!({ "kind": "pwl", "points": [[1.0, 0.0], [0.5, 1.0]] });
        assert!(err(&a).contains("increasing"), "{}", err(&a));
        a["waveform"] = json!({ "kind": "square" });
        assert!(err(&a).contains("kind"));
        a = ok.clone();
        a["geometry"]["turns"] = json!(0.0);
        assert!(err(&a).contains("turns"));
        let c = json!({ "template": "custom", "h": 1e-6, "t_stop": 1e-6, "waveform": { "kind": "step", "value": 1.0 } });
        assert!(err(&c).contains("model"));
    }
}
