//! `controller_design`: gains and stability margins of a digital voltage controller. Only
//! mapping: every number comes from `jouleon_core::circuit::control_design`.

use jouleon_core::circuit::{
    ControlDesign, ControlGains, ControlLaw, ControlPlant, DesignTarget, LoopFigures, PlantKind,
};
use jouleon_io::{ControllerStep, ControllerTemplate};
use serde_json::{json, Value};

use super::{core_error, num};

/// Description of `controller_design`.
pub(super) const DESCRIPTION: &str =
    "Design the digital PI or PID voltage controller of a buck or \
     boost converter: the gains for the controller templates pi and pid of an own circuit \
     (duty = integral + kp·e - kd·slope, e = v_ref - v_out). Uses the exact discrete-time \
     small-signal model of the switched converter with sampling and computation delay, keeps \
     phase margin, gain margin and largest crossover frequency at i_out and at i_out_min, and \
     takes the gains with the fastest, least ringing recovery from a load step. With kp and ki \
     (and kd, t_f) given it designs nothing and returns the figures of these gains. Assumes \
     continuous conduction or a synchronous rectifier, a resistive load and small signals; \
     check the result by a simulation with a load step. Returns duty, law, gains {kp in 1/V, ki \
     in 1/(V·s), kd in s/V, t_f_s}, full_load and min_load (each i_out_a, stable, \
     f_crossover_hz, phase_margin_deg, gain_margin as a factor, m_s = maximum sensitivity, \
     deviation_v_per_a = largest output deviation per ampere of a load step, t_recovery_s until \
     the deviation is below 10 % of its largest value; null = none), changes (pass them \
     unchanged to app_change_project to put the controller into the open own circuit) and \
     warnings. Units: V, A, H, F, Ω, Hz, s.";

/// Input schema of `controller_design`.
pub(super) fn schema() -> Value {
    let n = |what: &str| json!({ "type": "number", "description": what });
    json!({
        "type": "object",
        "properties": {
            "topology": { "type": "string", "enum": ["buck", "boost"], "description": "Converter; a transformer-coupled buck (forward, push-pull, full bridge) is a buck with the voltage behind the transformer as v_in and the ripple frequency of its inductor as f_sw" },
            "law": { "type": "string", "enum": ["pid", "pi"], "description": "pid damps the output filter and is much faster; pi is simpler and slow", "default": "pid" },
            "v_in": n("Input voltage in V"),
            "v_out": n("Output voltage (set point) in V"),
            "i_out": n("Largest load current in A, > 0"),
            "i_out_min": n("Smallest load current in A, >= 0; the margins hold there too (less load damps less); default: i_out"),
            "l": n("Inductance in H"),
            "c_out": n("Output capacitance in F"),
            "r_l": { "type": "number", "description": "Resistance in series with the inductor in Ω: winding plus r_ds_on of a switch", "default": 0 },
            "r_esr": { "type": "number", "description": "Series resistance of the output capacitor in Ω", "default": 0 },
            "f_sw": n("Switching frequency in Hz"),
            "t_sample": n("Sampling period in s, a whole number of PWM periods; default 1/f_sw"),
            "t_delay": n("Computation delay from a sample to its duty cycle in s, 0 to 10 sampling periods; default t_sample"),
            "phase_margin_deg": { "type": "number", "description": "Smallest phase margin in °, between 0 and 90", "default": 60 },
            "gain_margin": { "type": "number", "description": "Smallest gain margin as a factor, dimensionless, > 1 (2 = 6 dB)", "default": 2 },
            "f_c_max": n("Largest crossover frequency in Hz; default a tenth of the sampling frequency"),
            "kp": n("Given proportional gain in V^-1 (only to check given gains, with ki)"),
            "ki": n("Given integral gain in V^-1·s^-1"),
            "kd": n("Given derivative gain in s/V, default 0"),
            "t_f": n("Time constant of the derivative filter in s; default half a sampling period")
        },
        "required": ["topology", "v_in", "v_out", "i_out", "l", "c_out", "f_sw"]
    })
}

/// An optional number; a value that is not a number is an error.
fn opt(args: &Value, key: &str) -> Result<Option<f64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("{key} must be a number")),
    }
}

fn figures_json(f: &LoopFigures) -> Value {
    json!({
        "i_out_a": f.i_out,
        "stable": f.stable,
        "f_crossover_hz": f.f_crossover,
        "phase_margin_deg": f.phase_margin_deg,
        "gain_margin": f.gain_margin,
        "m_s": f.m_s,
        "deviation_v_per_a": f.deviation_per_ampere,
        "t_recovery_s": f.t_recovery,
    })
}

/// `controller_design` (see [`DESCRIPTION`]).
pub(super) fn controller_design(args: &Value) -> Result<Value, String> {
    let text = |key: &str, default: Option<&'static str>| match args.get(key) {
        None | Some(Value::Null) => default
            .map(String::from)
            .ok_or_else(|| format!("missing string: {key}")),
        Some(v) => v
            .as_str()
            .map(String::from)
            .ok_or_else(|| format!("{key} must be a string")),
    };
    let kind = match text("topology", None)?.as_str() {
        "buck" => PlantKind::Buck,
        "boost" => PlantKind::Boost,
        other => return Err(format!("unknown topology: {other} (one of buck, boost)")),
    };
    let err = |e| core_error(e, &[]);
    let mut plant = ControlPlant::new(
        kind,
        num(args, "v_in", None)?,
        num(args, "v_out", None)?,
        num(args, "i_out", None)?,
        num(args, "l", None)?,
        num(args, "c_out", None)?,
        num(args, "f_sw", None)?,
    );
    plant.r_l = opt(args, "r_l")?.unwrap_or(0.0);
    plant.r_esr = opt(args, "r_esr")?.unwrap_or(0.0);
    let (t_sample, t_delay) = (opt(args, "t_sample")?, opt(args, "t_delay")?);
    plant.t_sample = t_sample.unwrap_or(plant.t_sample);
    plant.t_delay = t_delay.unwrap_or(plant.t_sample);
    plant.validate().map_err(err)?;

    let mut target = DesignTarget::new(&plant);
    for (key, field) in [
        ("phase_margin_deg", &mut target.phase_margin_deg),
        ("gain_margin", &mut target.gain_margin),
        ("f_c_max", &mut target.f_c_max),
        ("i_out_min", &mut target.i_out_min),
        ("t_f", &mut target.t_f),
    ] {
        if let Some(x) = opt(args, key)? {
            *field = x;
        }
    }
    let given = (opt(args, "kp")?, opt(args, "ki")?, opt(args, "kd")?);
    let (law, gains, full_load, min_load) = match given {
        (None, None, None) => {
            let law = match text("law", Some("pid"))?.as_str() {
                "pi" => ControlLaw::Pi,
                "pid" => ControlLaw::Pid,
                other => return Err(format!("unknown law: {other} (one of pi, pid)")),
            };
            let ControlDesign {
                gains,
                full_load,
                min_load,
                ..
            } = plant.design(law, &target).map_err(err)?;
            (law, gains, full_load, min_load)
        }
        (Some(kp), Some(ki), kd) => {
            if !(target.i_out_min >= 0.0 && target.i_out_min <= plant.i_out) {
                return Err("i_out_min must be between 0 A and i_out".into());
            }
            let kd = kd.unwrap_or(0.0);
            let law = if kd > 0.0 {
                ControlLaw::Pid
            } else {
                ControlLaw::Pi
            };
            let t_f = if kd > 0.0 { target.t_f } else { 0.0 };
            let gains = ControlGains { kp, ki, kd, t_f };
            (
                law,
                gains,
                plant.analyse(&gains, plant.i_out).map_err(err)?,
                plant.analyse(&gains, target.i_out_min).map_err(err)?,
            )
        }
        _ => return Err("give kp and ki together to check given gains".into()),
    };

    let template = match law {
        ControlLaw::Pi => ControllerTemplate::Pi,
        ControlLaw::Pid => ControllerTemplate::Pid,
    };
    let duty = plant.duty().map_err(err)?;
    let mut changes = vec![
        json!({ "parameter": "controller", "value": template.key() }),
        json!({ "parameter": "controller.v_ref", "value": plant.v_out }),
        json!({ "parameter": "controller.kp", "value": gains.kp }),
        json!({ "parameter": "controller.ki", "value": gains.ki }),
    ];
    if law == ControlLaw::Pid {
        changes.push(json!({ "parameter": "controller.kd", "value": gains.kd }));
        changes.push(json!({ "parameter": "controller.t_f", "value": gains.t_f }));
    }
    if let Some(t) = t_sample {
        changes.push(json!({ "parameter": "controller.t_sample", "value": t }));
    }
    if let Some(t) = t_delay {
        changes.push(json!({ "parameter": "controller.t_delay", "value": t }));
    }

    let mut warnings = Vec::new();
    let ccm = plant.i_out_ccm().map_err(err)?;
    if target.i_out_min < ccm {
        warnings.push(format!(
            "below a load of {ccm:.3} A a converter with a diode instead of a synchronous \
             rectifier leaves continuous conduction; the design does not hold there"
        ));
    }
    let d_max = template
        .parameters()
        .iter()
        .find(|p| p.name == "d_max")
        .map_or(1.0, |p| p.value);
    if duty >= d_max {
        warnings.push(format!(
            "the duty cycle {duty:.3} needs a larger limit than d_max = {d_max} of the template: \
             set controller.d_max"
        ));
    }
    if !plant.analyse(&gains, 0.0).map_err(err)?.stable {
        warnings.push(
            "without load this loop oscillates; give i_out_min = 0 if the converter runs there"
                .into(),
        );
    }
    Ok(json!({
        "duty": duty,
        "law": template.key(),
        "gains": { "kp": gains.kp, "ki": gains.ki, "kd": gains.kd, "t_f_s": gains.t_f },
        "full_load": figures_json(&full_load),
        "min_load": figures_json(&min_load),
        "changes": changes,
        "warnings": warnings,
    }))
}

/// The steps in a run with a controller (`jouleon_io::controller_steps`) for a result.
pub(super) fn steps_json(steps: &[ControllerStep]) -> Value {
    steps
        .iter()
        .map(|s| {
            json!({
                "t_s": s.t,
                "t_end_s": s.t_end,
                "caused_by": if s.symbols.is_empty() { json!("start") } else { json!(s.symbols) },
                "input": s.input,
                "unit": s.unit,
                "reference": s.reference,
                "overshoot": s.figures.overshoot,
                "undershoot": s.figures.undershoot,
                "t_peak_s": s.figures.t_peak,
                "band": s.band,
                "t_settling_s": s.figures.t_settling,
                "final_error": s.figures.final_error,
                "final_ripple": s.figures.final_ripple,
            })
        })
        .collect()
}
