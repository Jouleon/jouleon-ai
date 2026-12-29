//! `circuit_frequency_response`: Bode data, impedances and loop gain of the own circuit of a project
//! (jouleon/jouleon#427). Only mapping: the numbers come from [`jouleon_io::analyse_document_frequency`].

use jouleon_io::{
    analyse_document_frequency, new_frequency_analysis, new_loop_frequencies, FrequencyAnalysis,
    FrequencyNote, FrequencyRun, Study, MAX_FREQUENCY_POINTS,
};
use serde_json::{json, Map, Value};

use super::own_circuit::{exactly, read};
use super::{cancel, project_arg};

/// Default number of frequencies (count).
const DEFAULT_POINTS: usize = 50;

pub(super) const DESCRIPTION: &str = "Frequency response (Bode data) of the own circuit of a Jouleon \
     project (study type circuit), with real switching instead of an averaged model. quantity: response = \
     from a small sine at input to the signals outputs, around the periodic steady state at the drawn duty \
     cycles; input_impedance that a voltage source sees; output_impedance between two nets; loop_gain of \
     the enabled controller, measured in the simulation with a small test signal at one of its outputs, \
     with crossover and margins. Without quantity: the setting of the project (analysis.frequency_response), \
     else the response of the output voltage to the duty cycle, or of the load current to the firing angle of \
     thyristors. Every number of the circuit keeps its value, \
     so a switch that steps the load slowly makes the period long: remove it first. Returns quantity (the \
     settings used), f_hz, curves [{name, unit, db, phase_deg}] (unit of the magnitude; db = \
     20·log10(magnitude in this unit); phase continued without jumps), margins of a loop gain \
     {f_crossover_hz, phase_margin_deg, gain_margin as a factor, f_gain_margin_hz, m_s = maximum \
     sensitivity; null = none in the range; margins null if the loop had not settled} and notes. The loop is \
     stable with positive margins only if it also settles in the simulation. Units: Hz, dB, °, Ω, S, V, A.";

pub(super) fn schema(project: Value) -> Value {
    let text = |what: &str| json!({ "type": "string", "description": what });
    let names =
        |what: &str| json!({ "type": "array", "items": { "type": "string" }, "description": what });
    json!({
        "type": "object",
        "properties": {
            "project": project,
            "quantity": { "type": "string", "enum": ["response", "input_impedance", "output_impedance", "loop_gain"], "description": "What to calculate; default: the setting of the project" },
            "input": {
                "type": "object",
                "description": "response: where the small sine goes in",
                "properties": {
                    "type": { "type": "string", "enum": ["source", "duty", "phase", "frequency"], "description": "source: value of a voltage or current source; duty: duty cycle (per 1); phase: phase shift, or firing angle of thyristors (per period, 2*pi rad); frequency: switching frequency (per Hz)" },
                    "symbol": text("source: name of the source"),
                    "gates": names("duty, phase, frequency: names of the switches, both of a phase leg"),
                    "sampling": { "type": "string", "enum": ["natural", "period_start"], "description": "duty, phase: natural = comparison with a sawtooth at the edge, period_start = value taken at the start of the period (digital, without computation delay)", "default": "natural" }
                },
                "required": ["type"]
            },
            "outputs": names("response: signals v(net), v(net, net) in V or i(element) in A"),
            "source": text("input_impedance: name of the voltage source"),
            "at": text("output_impedance: the nets, v(net) or v(net, net)"),
            "output": text("loop_gain: name of the output of the controller"),
            "amplitude": { "type": "number", "description": "loop_gain: peak value of the test signal, > 0, about 1 % of the value of the output: duty cycle in 1, frequency in Hz, phase in periods, level in the unit of its signal" },
            "t_settle": { "type": "number", "description": "loop_gain: time in s, >= 0, until the loop has settled; default t_stop of the project" },
            "f_min": { "type": "number", "description": "Lowest frequency in Hz, > 0; default: that of the project, else a thousandth of the switching frequency" },
            "f_max": { "type": "number", "description": "Highest frequency in Hz, > f_min; default: that of the project, else 0.45 of the switching frequency. A loop gain has to end below half the sampling frequency, else an error; its default is at most 0.45 of the sampling frequency" },
            "points": { "type": "integer", "minimum": 2, "maximum": MAX_FREQUENCY_POINTS, "description": "Number of frequencies, evenly spaced on a logarithmic axis (count); a loop gain takes at most 200", "default": DEFAULT_POINTS }
        },
        "required": ["project"]
    })
}

/// Arguments that belong to each quantity.
const KEYS: [(&str, &[&str]); 4] = [
    ("response", &["input", "outputs"]),
    ("input_impedance", &["source"]),
    ("output_impedance", &["at"]),
    ("loop_gain", &["output", "amplitude", "t_settle"]),
];

/// `circuit_frequency_response`.
pub(super) fn circuit_frequency_response(args: &Value) -> Result<Value, String> {
    let args: Map<String, Value> = read(args)?;
    let doc = project_arg(&Value::Object(args.clone()))?;
    let Study::Circuit {
        schematic,
        analysis,
        ..
    } = &doc.project.study
    else {
        return Err("the project has no own circuit (study type circuit)".into());
    };
    let quantity = args.get("quantity").and_then(Value::as_str);
    let start = || match &analysis.controller {
        Some(c) if quantity == Some("loop_gain") => new_loop_frequencies(schematic, c),
        _ => new_frequency_analysis(schematic),
    };
    let mut a = (analysis.frequency_response.clone()).unwrap_or_else(start);
    let mut q = Map::new();
    for (name, keys) in KEYS {
        for key in keys {
            match args.get(*key) {
                Some(v) if quantity == Some(name) => q.insert((*key).into(), v.clone()),
                Some(_) => return Err(format!("{key} belongs to quantity {name}")),
                None => None,
            };
        }
    }
    if let Some(name) = quantity {
        q.insert("type".into(), json!(name));
        a.quantity = exactly(&Value::Object(q), "quantity")?;
    }
    let number = |key: &str| args.get(key).and_then(Value::as_f64);
    a.f_min = number("f_min").unwrap_or(a.f_min);
    a.f_max = number("f_max").unwrap_or(a.f_max);
    a.points = number("points").map_or(DEFAULT_POINTS, |n| n as usize);
    let r = analyse_document_frequency(&doc, Some(&a), &mut cancel::observer())
        .map_err(|e| e.to_string())?;
    result(&a, &r)
}

fn result(a: &FrequencyAnalysis, r: &FrequencyRun) -> Result<Value, String> {
    let curves: Vec<Value> = (r.curves.iter())
        .map(
            |c| json!({ "name": c.name, "unit": c.unit, "db": c.db(), "phase_deg": c.phase_deg() }),
        )
        .collect();
    let margins = r.margins.as_ref().map(|m| {
        json!({
            "f_crossover_hz": m.f_crossover, "phase_margin_deg": m.phase_margin_deg,
            "gain_margin": m.gain_margin, "f_gain_margin_hz": m.f_gain_margin, "m_s": m.m_s,
        })
    });
    Ok(json!({
        "quantity": serde_json::to_value(&a.quantity).map_err(|e| e.to_string())?,
        "f_hz": r.f,
        "curves": curves,
        "margins": margins,
        "notes": r.notes.iter().map(note).collect::<Vec<_>>(),
    }))
}

fn note(n: &FrequencyNote) -> String {
    match n {
        FrequencyNote::ControllerIgnored => {
            "the controller of the project is not part of this quantity: the switches keep their \
             drawn duty cycles"
                .into()
        }
        FrequencyNote::AboveHalfSwitchingFrequency { f_sw } => format!(
            "points above half the switching frequency ({f_sw} Hz): sidebands of the switching \
             lie in this range"
        ),
        FrequencyNote::NotSettled { change } => format!(
            "the loop gain still changed by {:.1} % at the end of the measurement: the loop had \
             not settled (longer t_settle) or is not linear (a limit cycle)",
            100.0 * change
        ),
        FrequencyNote::SlowSwitch { name, f_sw } => format!(
            "{name} switches at only {f_sw} Hz: that makes the period long, and steps of the load disturb a \
             loop gain. If it steps the load, take it out for this calculation, with its load resistor"
        ),
        _ => format!("{n:?}"),
    }
}
