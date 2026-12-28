//! `signal_analysis`: harmonics, distortion and power of signals of a simulated circuit, and the mains
//! current against the limits of IEC 61000-3-2 and IEC 61000-3-12.
//!
//! Only mapping: [`jouleon_io`] simulates the circuit and evaluates the mains current, the figures are
//! those of `jouleon_core::power` and `jouleon_core::mains`.

use jouleon_core::circuit::Control;
use jouleon_core::power::{signal_spectrum, MAINS_ORDERS};
use jouleon_io::mains::{analyse_mains, fundamental_frequency, MainsPhase, MainsSettings};
use jouleon_io::schematic::Schematic;
use jouleon_io::{
    simulate_circuit_project, simulate_schematic, CircuitAnalysis, CircuitAnalysisMode, CircuitRun,
    ProjectDocument, Study,
};
use jouleon_library::{builtin_harmonic_limits, find_harmonic_limit};
use serde::Deserialize;
use serde_json::{json, Value};

use super::emission::PROJECT_IGNORED;

pub(super) const DESCRIPTION: &str =
    "Harmonics, distortion and power of signals of a circuit: simulates a schematic (or the own \
     circuit of project) and evaluates whole periods at the end of the run. `signals` gives per \
     expression mean, RMS, the RMS value of every order and THD: thd_f refers to the fundamental \
     (√(Σ Y_h²)/Y_1), thd_r to the RMS value of the whole signal. `phases` gives per pair of voltage and current \
     active power P, apparent power S, fundamental reactive power Q_1, displacement factor cos φ_1, \
     power factor λ = P/S and the harmonics, and the sums over all phases. With `limit` the currents \
     of the orders 2 to 40 are compared with IEC 61000-3-2 (up to 16 A per phase) or IEC 61000-3-12 \
     (16 A to 75 A): current, limit, margin (negative = above the limit) and share used per order. \
     Which class or table applies is a question for the user. It is a calculation, not a \
     measurement: never say that a limit is met or a test passed. Expressions: V(node), \
     I(element), + - * / and functions, e.g. V(a) - V(b). A source counts its current into its \
     positive terminal, so the current that a device draws from the mains source V1 is -I(V1). The \
     fundamental f_1 is the lowest sine frequency of the circuit unless given; let the run cover \
     the start-up and some periods more, and pass the notes on. Units: V, A, W, VA, var, Hz, s, rad.";

/// Highest order in one call (count).
const MAX_ORDERS: usize = 1000;
/// Most signals, and most phases, in one call (count).
const MAX_SIGNALS: usize = 16;

pub(super) fn input_schema(schematic: &Value, project: Value) -> Value {
    let positive = |d: &str| json!({ "type": "number", "exclusiveMinimum": 0, "description": d });
    let limits: Vec<_> = builtin_harmonic_limits()
        .into_iter()
        .map(|l| l.id)
        .collect();
    json!({
        "type": "object",
        "properties": {
            "schematic": schematic,
            "project": project,
            "t_stop": positive("End of the simulation in s; default that of the project"),
            "dt_max": positive("Largest time step in s; default that of the project"),
            "dc_start": { "type": "boolean", "description": "Start from the DC operating point; default that of the project, else false" },
            "signals": {
                "type": "array", "maxItems": MAX_SIGNALS,
                "description": "Signals whose harmonics are wanted",
                "items": { "type": "string", "description": "Expression, e.g. V(out) in V or I(L1) in A" }
            },
            "phases": {
                "type": "array", "maxItems": MAX_SIGNALS,
                "description": "Pairs of voltage and current whose power is wanted: one for a single-phase device, three for a three-phase device (voltages from line to neutral)",
                "items": { "type": "object", "properties": {
                    "v": { "type": "string", "description": "Expression of the voltage in V, e.g. V(line) - V(neutral)" },
                    "i": { "type": "string", "description": "Expression of the current into the device in A, e.g. -I(V1)" }
                }, "required": ["v", "i"] }
            },
            "f_1": positive("Fundamental frequency in Hz; default the lowest one of the sine sources and sine PWM gates; needed for a circuit without them, unless range is one period"),
            "range": {
                "type": "array", "minItems": 2, "maxItems": 2,
                "description": "Start and end in s of the evaluated time; the last whole periods in it count. Default: the last `periods` periods of the run",
                "items": { "type": "number", "description": "Time in s" }
            },
            "periods": { "type": "integer", "minimum": 1, "description": "Periods of f_1 to evaluate at the end of the run (count)", "default": 2 },
            "orders": { "type": "integer", "minimum": 1, "maximum": MAX_ORDERS, "description": "Highest order of the harmonics of signals (count)", "default": MAINS_ORDERS },
            "limit": { "type": "string", "enum": limits, "description": "Limits to compare the currents of phases with" },
            "r_sce": positive("Short-circuit ratio of the point of connection (1), for IEC 61000-3-12; default the lowest one of the table")
        }
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PhaseArgs {
    v: String,
    i: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    schematic: Option<Value>,
    project: Option<Value>,
    t_stop: Option<f64>,
    dt_max: Option<f64>,
    dc_start: Option<bool>,
    #[serde(default)]
    signals: Vec<String>,
    #[serde(default)]
    phases: Vec<PhaseArgs>,
    f_1: Option<f64>,
    range: Option<[f64; 2]>,
    periods: Option<u32>,
    orders: Option<usize>,
    limit: Option<String>,
    r_sce: Option<f64>,
}

impl Args {
    /// Takes over the times that are given.
    fn times(&self, analysis: &mut CircuitAnalysis) {
        analysis.t_stop = self.t_stop.unwrap_or(analysis.t_stop);
        analysis.h_max = self.dt_max.unwrap_or(analysis.h_max);
        analysis.dc_start = self.dc_start.unwrap_or(analysis.dc_start);
        if self.t_stop.is_some() {
            analysis.mode = CircuitAnalysisMode::Transient;
        }
    }

    /// Simulates the circuit.
    fn run(&self, notes: &mut Vec<String>) -> Result<CircuitRun, String> {
        let observer = &mut |_: jouleon_core::circuit::Progress| Control::Continue;
        if let Some(s) = &self.schematic {
            if self.project.is_some() {
                notes.push(PROJECT_IGNORED.into());
            }
            if self.t_stop.is_none() || self.dt_max.is_none() {
                return Err("with schematic give t_stop and dt_max in s".into());
            }
            let s = Schematic::from_json(&s.to_string()).map_err(|e| e.to_string())?;
            let mut analysis = CircuitAnalysis::default();
            self.times(&mut analysis);
            return simulate_schematic(&s, &analysis, observer).map_err(|e| e.to_string());
        }
        let p = self.project.as_ref().ok_or("give schematic or project")?;
        let mut p = ProjectDocument::from_json(&p.to_string()).map_err(|e| e.to_string())?;
        let Study::Circuit { analysis, .. } = &mut p.project.study else {
            return Err("the project has no own circuit: give a schematic".into());
        };
        self.times(analysis);
        simulate_circuit_project(&p.project, &p.components, observer)
            .map(|r| r.run)
            .map_err(|e| e.to_string())
    }
}

/// The signal `text` and its unit; an error names the nodes and elements that there are.
fn signal(run: &CircuitRun, text: &str) -> Result<(Vec<f64>, String), String> {
    run.signal(text).map_err(|e| {
        let c = &run.netlist.circuit;
        let elements: Vec<&str> = c.elements.iter().map(|e| e.name.as_str()).collect();
        format!(
            "{e}; nodes: {}; elements: {}",
            c.nodes.join(", "),
            elements.join(", ")
        )
    })
}

/// `signal_analysis`: `{f_1, range, signals, phases, total, limit, notes, units}`.
pub(super) fn signal_analysis(args: &Value) -> Result<Value, String> {
    let given: serde_json::Map<_, _> = args
        .as_object()
        .ok_or("the arguments must be an object")?
        .iter()
        .filter(|(_, v)| !v.is_null())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let a: Args = serde_json::from_value(Value::Object(given)).map_err(|e| e.to_string())?;
    if a.signals.is_empty() && a.phases.is_empty() {
        return Err("give signals or phases".into());
    }
    if a.signals.len() > MAX_SIGNALS || a.phases.len() > MAX_SIGNALS {
        return Err(format!("at most {MAX_SIGNALS} signals and phases"));
    }
    let orders = a.orders.unwrap_or(MAINS_ORDERS);
    if !(1..=MAX_ORDERS).contains(&orders) {
        return Err(format!("orders must be 1 to {MAX_ORDERS}"));
    }
    if a.phases.is_empty() && (a.limit.is_some() || a.r_sce.is_some()) {
        return Err("limit and r_sce need phases".into());
    }
    let limit = a
        .limit
        .as_ref()
        .map(|id| find_harmonic_limit(id).ok_or_else(|| format!("no built-in limit \"{id}\"")))
        .transpose()?;
    let mut notes = vec!["calculated, not measured; it does not show that a limit is met".into()];
    let run = a.run(&mut notes)?;
    let f_1 = a
        .f_1
        .or_else(|| fundamental_frequency(&run.netlist.circuit));
    if f_1.is_some_and(|f| !(f.is_finite() && f > 0.0)) {
        return Err("f_1 must be > 0 Hz".into());
    }
    let range = match (a.range, f_1) {
        (Some(r), _) => r,
        (None, Some(f)) => {
            // A little more than the periods, so that rounding does not lose one.
            let time = (f64::from(a.periods.unwrap_or(2).max(1)) + 1e-6) / f;
            [(run.t_end - time).max(0.0), run.t_end]
        }
        (None, None) => {
            return Err(
                "the circuit has no sine source: give f_1 in Hz, or range in s with \
                        one period"
                    .into(),
            )
        }
    };
    let t = &run.waveforms.times;
    let e = |e: jouleon_core::Error| e.to_string();
    let mut signals = Vec::new();
    for name in &a.signals {
        let (y, unit) = signal(&run, name)?;
        let s = signal_spectrum(t, &y, range, f_1, orders).map_err(e)?;
        signals.push(json!({ "expression": name, "unit": unit, "spectrum": s }));
    }
    let mut out = json!({ "f_1": f_1, "range": range, "signals": signals });
    if !a.phases.is_empty() {
        let mut samples = Vec::new();
        for p in &a.phases {
            for (name, text, want) in [("v", &p.v, "V"), ("i", &p.i, "A")] {
                let (y, unit) = signal(&run, text)?;
                if unit != want {
                    return Err(format!(
                        "phases: {name} = {text} is in \"{unit}\", not in {want}"
                    ));
                }
                samples.push(y);
            }
        }
        let phases: Vec<MainsPhase> = samples
            .as_chunks()
            .0
            .iter()
            .map(|[v, i]| MainsPhase { v, i })
            .collect();
        let settings = MainsSettings {
            range,
            f_1,
            limit,
            r_sce: a.r_sce,
        };
        let r = analyse_mains(t, &phases, &settings).map_err(e)?;
        notes.extend(r.notes.iter().map(ToString::to_string));
        if r.total.p < 0.0 {
            notes.push(
                "the active power is negative: the circuit feeds power back, or the current is \
                 counted in the other direction (the current drawn from a source V1 is -I(V1))"
                    .into(),
            );
        }
        out["f_1"] = json!(r.phases[0].current.f_1);
        let mut phases = json!(r.phases);
        for p in phases.as_array_mut().into_iter().flatten() {
            // The orders 2 to 40 with their number.
            let rows = p.pointer_mut("/comparison/orders");
            let rows = rows.and_then(Value::as_array_mut);
            for (k, row) in rows.into_iter().flatten().enumerate() {
                row["order"] = json!(k + 2);
            }
        }
        out["phases"] = phases;
        out["total"] = json!(r.total);
        if let Some(l) = &r.limit {
            out["limit"] = json!({ "id": l.id, "name": l.name, "note": l.note, "source": l.source,
                                   "input_current": l.input_current });
        }
    }
    out["notes"] = json!(notes);
    out["units"] = json!({
        "f_1": "Hz", "range, start": "s", "mean, rms": "unit of the signal",
        "harmonics": "unit of the signal (RMS), order 1 first", "phase, phi_1": "rad",
        "thd_f, thd_r, thd_v, thd_i, cos_phi_1, power_factor, used": "1",
        "v_rms, v_1": "V", "i_rms, i_1, current, limit, margin, input_current": "A", "p": "W",
        "s": "VA", "q_1": "var",
    });
    Ok(out)
}
