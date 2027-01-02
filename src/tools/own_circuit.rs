//! `circuit_losses` and `nonlinear_characteristic`: the own circuit of a project with its library
//! parts, and the characteristics of saturating inductors and voltage-dependent capacitors.
//!
//! Only mapping: [`jouleon_io::simulate_circuit_project`] runs the circuit with losses and temperatures,
//! the characteristics are those of `jouleon_core::circuit::ReactiveCurve`.

use jouleon_core::circuit::ReactiveCurve;
use jouleon_core::losses::AirGap;
use jouleon_io::schematic::{inductor_from_core, SymbolData};
use jouleon_io::{
    simulate_circuit_document, CircuitAnalysisMode, CircuitProjectRun, JunctionOverTime, Study,
    ThyristorHoldOff,
};
use serde::Deserialize;
use serde_json::{json, Value};

use super::mission::{count, decimated_indices};
use super::{cancel, project_arg, ResultWarnings};

/// Most signals in one call (count).
const MAX_SIGNALS: usize = 32;
/// Default and largest number of points per signal (count).
const DEFAULT_MAX_POINTS: usize = 200;
const MAX_POINTS: usize = 100_000;
/// Default and largest number of points of a characteristic (count).
const DEFAULT_TABLE: usize = 21;
const MAX_TABLE: usize = 1_000;

pub(super) const LOSSES_DESCRIPTION: &str = "Simulates the own circuit of a Jouleon project (study \
     type circuit: a schematic whose switches have library parts) and returns the losses and junction \
     temperatures of its semiconductors. Without junction_over_time the temperatures are the steady \
     state of the mean losses. With junction_over_time the circuit runs as a transient and every \
     junction temperature follows the losses over time: conduction loss at every step, switching \
     energies at the edges, transient thermal network of the parts and the heat sink; the on-state \
     values follow the temperature after every update_interval. The heat sink is that of the project, \
     or the thermal network drawn in the schematic (kinds thermal_resistor, thermal_capacitor, \
     heat_source, fixed_temperature, thermal_ambient, device_heat). A device_heat symbol can also name a \
     resistor, which needs no library part: its loss heats the drawn network, and with a temperature \
     coefficient its resistance follows its temperature. A drawn network without \
     device_heat, also one without any circuit, gives its temperatures over time in every transient \
     (without a circuit t_stop can be hours and dt_max does not matter). Returns devices [{name, library_id, \
     conduction_w, switching_w, reverse_recovery_w, total_w, turn_on (how the turn-on energy fits the \
     freewheeling device, null without a hard turn-on), recovery_free (the part has no recovery), t_j_c (steady state, over time the mean \
     of the averaging window), t_j_peak_c (over time: highest value in the window, else null), \
     t_j_max_c (limit of the part)}], resistors [{name, loss_w, r_ohm (at t_c), t_c, t_peak_c (both as of \
     devices)}] that heat the drawn network, device_loss_w (semiconductors only), passive_loss_w, source_power_w, t_sink_c, \
     thermal_nodes [{name, t_c}] of a drawn thermal network (as t_j_c; without device_heat always the \
     steady state, which the run may not have reached: its end is the last value of the series), thyristors [{name, hold_off_s \
     (shortest time from the end of the current to the next forward voltage, null = none), t_q_s, \
     violations}] (count of turn-offs with a hold-off time below t_q: a real thyristor would conduct again), window_s (averaging window), warnings and \
     series {t_s, signals: {expression: {unit, values}}}. signals are expressions of V(node), \
     I(element), and with temperatures over time T(name) in °C, P(name) in W of a device or resistor and T(name) of a net \
     or probe of the drawn thermal network; default: every T and P. Heating \
     takes much longer than a switching period: a short run of a switched circuit shows the ripple, for \
     its warm-up over seconds use load_profile_simulate. Units: s, °C, K, W, J/K.";

pub(super) fn losses_schema(project: Value) -> Value {
    json!({
        "type": "object",
        "properties": {
            "project": project,
            "t_stop": { "type": "number", "description": "End of a transient in s, > 0; default that of the project" },
            "dt_max": { "type": "number", "description": "Largest time step in s, > 0; default that of the project" },
            "period": { "type": "number", "description": "Period in s, > 0, whose last one is the averaging window; default that of the project" },
            "junction_over_time": {
                "type": "object",
                "description": "Junction temperatures over time; {} uses the defaults. Default: the setting of the project. Not with a fixed junction temperature of the project. Without device_heat and library part only start counts",
                "properties": {
                    "start": {
                        "type": "object",
                        "description": "Temperatures at the start: ambient (default), steady_state of the mean losses, or temperature with t",
                        "properties": {
                            "type": { "type": "string", "enum": ["ambient", "steady_state", "temperature"], "description": "Kind of start" },
                            "t": { "type": "number", "description": "temperature: start temperature of everything in °C" }
                        },
                        "required": ["type"]
                    },
                    "update_interval": { "type": "number", "description": "Time in s, > 0, after which the on-state values follow the temperature again; default one period of the highest switching frequency" },
                    "c_sink": { "type": "number", "description": "Heat capacity of the shared heat sink of the project in J/K, >= 0; default 0. A drawn heat sink has its own" }
                }
            },
            "signals": { "type": "array", "maxItems": MAX_SIGNALS, "description": "Signals for series", "items": { "type": "string", "description": "Expression, e.g. T(M1) in °C, P(M1) in W, V(out) in V or I(L1) in A" } },
            "max_points": { "type": "integer", "description": "Points of series (count), min/max-decimated; 0 = no series, else >= 4", "default": DEFAULT_MAX_POINTS, "minimum": 0, "maximum": MAX_POINTS }
        },
        "required": ["project"]
    })
}

/// [`JunctionOverTime`] without unknown keys.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OverTime {
    start: Option<Value>,
    update_interval: Option<f64>,
    c_sink: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LossArgs {
    #[serde(rename = "project")]
    _project: Value,
    t_stop: Option<f64>,
    dt_max: Option<f64>,
    period: Option<f64>,
    junction_over_time: Option<OverTime>,
    #[serde(default)]
    signals: Vec<String>,
    #[serde(rename = "max_points")]
    _max_points: Option<u64>,
}

/// The arguments without `null` entries.
pub(super) fn read<T: serde::de::DeserializeOwned>(args: &Value) -> Result<T, String> {
    let given: serde_json::Map<_, _> = args
        .as_object()
        .ok_or("the arguments must be an object")?
        .iter()
        .filter(|(_, v)| !v.is_null())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    serde_json::from_value(Value::Object(given)).map_err(|e| e.to_string())
}

/// `circuit_losses`.
pub(super) fn circuit_losses(args: &Value) -> Result<Value, String> {
    let a: LossArgs = read(args)?;
    let max_points = count(args, "max_points", DEFAULT_MAX_POINTS, MAX_POINTS)?;
    if (1..4).contains(&max_points) {
        return Err(format!(
            "max_points must be 0 (no series) or >= 4 (count), got {max_points}"
        ));
    }
    if a.signals.len() > MAX_SIGNALS {
        return Err(format!("at most {MAX_SIGNALS} signals"));
    }
    let mut doc = project_arg(args)?;
    let Study::Circuit { analysis, .. } = &mut doc.project.study else {
        return Err("the project has no own circuit; use evaluate_project".into());
    };
    if let Some(t) = a.t_stop {
        analysis.t_stop = t;
        analysis.mode = CircuitAnalysisMode::Transient;
    }
    analysis.h_max = a.dt_max.unwrap_or(analysis.h_max);
    analysis.period = a.period.or(analysis.period);
    if let Some(j) = &a.junction_over_time {
        analysis.junction_over_time = Some(JunctionOverTime {
            start: (j.start.as_ref())
                .map(|s| exactly(s, "start"))
                .transpose()?
                .unwrap_or_default(),
            update_interval: j.update_interval,
            c_sink: j.c_sink,
        });
        analysis.mode = CircuitAnalysisMode::Transient;
    }
    doc.project.validate().map_err(|e| e.to_string())?;
    let r = simulate_circuit_document(&doc, &mut cancel::observer()).map_err(|e| e.to_string())?;
    if a.junction_over_time.is_some() && r.run.thermal.is_none() {
        return Err(
            "no junction temperatures over time: they need a switch with a library part or a \
             resistor with a device_heat symbol, and a \
             thermal setup instead of a fixed junction temperature (study.junction_temperature)"
                .into(),
        );
    }
    let mut out = run_json(&r);
    let signals = match a.signals.is_empty() {
        true => {
            let all = r.run.thermal_signals().into_iter().map(|s| s.0);
            all.take(MAX_SIGNALS).collect()
        }
        false => a.signals,
    };
    if max_points > 0 && !signals.is_empty() {
        out["series"] = series(&r, &signals, max_points)?;
    }
    ResultWarnings::from_losses(&r.warnings).insert_into(&mut out);
    Ok(out)
}

/// The numbers of a run.
fn run_json(r: &CircuitProjectRun) -> Value {
    let devices: Vec<Value> = r
        .devices
        .iter()
        .map(|d| {
            json!({
                "name": d.name, "library_id": d.library_id,
                "conduction_w": d.conduction, "switching_w": d.switching,
                "reverse_recovery_w": d.reverse_recovery, "total_w": d.total(),
                "turn_on": d.turn_on, "recovery_free": d.recovery_free,
                "t_j_c": d.t_j, "t_j_peak_c": d.t_j_peak, "t_j_max_c": d.t_j_max,
            })
        })
        .collect();
    json!({
        "devices": devices,
        "resistors": resistors(r),
        "device_loss_w": r.device_loss(),
        "passive_loss_w": r.passive_loss(),
        "source_power_w": r.p_sources,
        "t_sink_c": r.t_sink,
        "thermal_nodes": thermal_nodes(r),
        "thyristors": thyristors(&r.run.thyristors),
        "window_s": [r.run.window_start, r.run.window_end],
    })
}

/// Resistors that heat the thermal network drawn in the schematic.
pub(crate) fn resistors(r: &CircuitProjectRun) -> Vec<Value> {
    let row = |x: &jouleon_io::CircuitResistorResult| json!({ "name": x.name, "loss_w": x.p, "r_ohm": x.r, "t_c": x.t, "t_peak_c": x.t_peak });
    r.resistors.iter().map(row).collect()
}

/// Hold-off times of the thyristors of a run.
pub(crate) fn thyristors(all: &[ThyristorHoldOff]) -> Vec<Value> {
    all.iter()
        .map(|t| {
            json!({ "name": t.name, "hold_off_s": t.hold_off, "t_q_s": t.t_q, "violations": t.violations })
        })
        .collect()
}

/// Temperatures of the thermal network drawn in the schematic: `[{name, t_c}]`.
pub(crate) fn thermal_nodes(r: &CircuitProjectRun) -> Vec<Value> {
    let node = |n: &jouleon_io::CircuitNodeTemperature| json!({ "name": n.name, "t_c": n.t });
    r.thermal_nodes.iter().map(node).collect()
}

fn series(r: &CircuitProjectRun, signals: &[String], max_points: usize) -> Result<Value, String> {
    let t = &r.run.waveforms.times;
    let mut all = Vec::new();
    for name in signals {
        let (y, unit) = r.run.signal(name).map_err(|e| {
            let thermal: Vec<_> = r.run.thermal_signals().into_iter().map(|s| s.0).collect();
            match thermal.is_empty() {
                true => format!("{e}; T(...) and P(...) need junction_over_time"),
                false => format!("{e}; temperatures and losses: {}", thermal.join(", ")),
            }
        })?;
        all.push((name, y, unit));
    }
    let ys: Vec<&[f64]> = all.iter().map(|s| s.1.as_slice()).collect();
    let keep = decimated_indices(t, &ys, max_points);
    let pick = |y: &[f64]| -> Vec<f64> { keep.iter().filter_map(|&k| y.get(k).copied()).collect() };
    let signals: serde_json::Map<String, Value> = all
        .iter()
        .map(|(name, y, unit)| ((*name).clone(), json!({ "unit": unit, "values": pick(y) })))
        .collect();
    Ok(json!({ "t_s": pick(t), "signals": signals }))
}

pub(super) const CHARACTERISTIC_DESCRIPTION: &str = "Characteristic of an inductor that saturates or \
     of a capacitor whose capacitance falls with the voltage. Give one of: core (library core, \
     material, turns and air gap; the inductance follows), l with saturation, or c with bias. Returns \
     symbol {kind, params}: the params to put at the inductor or capacitor symbol of a schematic, or \
     at the element of transient_simulate and schematic_create; and table over the current (inductor: \
     i in A, l_incremental and l_apparent in H, psi in Wb) or the voltage (capacitor: v in V, \
     c_incremental and c_apparent in F, q in C). The incremental value dψ/di sets the ripple, the \
     apparent value is ψ/i. A curve is continued with its last slope beyond its last point. The \
     inductance over the current of a 2D field solution goes into saturation type apparent. Units: A, \
     V, H, F, Wb, C, m, °C.";

/// Schema of a list of numbers in `unit`.
fn numbers(what: &str, unit: &str) -> Value {
    json!({ "type": "array", "minItems": 2, "description": what,
            "items": { "type": "number", "description": format!("Value in {unit}") } })
}

/// Schema of the parameter `saturation` of an inductor.
pub(super) fn saturation_schema() -> Value {
    json!({
        "type": "object",
        "description": "inductor: saturation; the inductor follows this characteristic instead of l. soft_knee {i_sat, drop, l_min}: data sheet values; incremental {i, l}: dψ/di over the bias current as in data sheets; apparent {i, l}: ψ/i, e.g. of a 2D field solution; flux {i, psi}. The type core comes from nonlinear_characteristic, pass it unchanged",
        "properties": {
            "type": { "type": "string", "enum": ["soft_knee", "incremental", "apparent", "flux", "core"], "description": "Kind of data" },
            "i_sat": { "type": "number", "description": "soft_knee: saturation current in A, > 0" },
            "drop": { "type": "number", "description": "soft_knee: relative drop of the inductance at i_sat in 1, 0 to 1, usually 0.1 to 0.3" },
            "l_min": { "type": "number", "description": "soft_knee: inductance of the saturated coil in H, > 0 and < l" },
            "i": numbers("incremental, apparent, flux: currents in A, strictly increasing, from 0", "A"),
            "l": numbers("incremental, apparent: inductance at i in H, > 0", "H"),
            "psi": numbers("flux: flux linkage at i in Wb, strictly increasing", "Wb"),
            "path": { "type": "object", "description": "core: magnetic path" },
            "turns": { "type": "integer", "minimum": 1, "description": "core: turns (count)" },
            "bias": { "type": "object", "description": "core: permeability over the field strength" },
            "i_max": { "type": "number", "description": "core: end of the table in A" }
        },
        "required": ["type"]
    })
}

/// Schema of the parameter `bias` of a capacitor.
pub(super) fn bias_schema() -> Value {
    json!({
        "type": "object",
        "description": "capacitor: capacitance that depends on the voltage, instead of a constant c. derating {v, ratio}: C(V)/c of a ceramic capacitor (X7R, X5R) from its data sheet; incremental {v, c}: dq/dv, e.g. C_oss; charge {v, q}",
        "properties": {
            "type": { "type": "string", "enum": ["derating", "incremental", "charge"], "description": "Kind of data" },
            "v": numbers("Voltages in V, strictly increasing, from 0", "V"),
            "ratio": numbers("derating: C(V)/c at v in 1, > 0, first value 1", "1"),
            "c": numbers("incremental: capacitance at v in F, > 0", "F"),
            "q": numbers("charge: charge at v in C, strictly increasing", "C")
        },
        "required": ["type", "v"]
    })
}

pub(super) fn characteristic_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "core": {
                "type": "object",
                "description": "Inductor on a library core",
                "properties": {
                    "core": { "type": "string", "description": "Id of a library core, as in magnetics_design" },
                    "material": { "type": "string", "description": "Id of a library material" },
                    "turns": { "type": "integer", "minimum": 1, "description": "Turns (count)" },
                    "gap": { "type": "number", "description": "Total air gap length in m, >= 0", "default": 0.0 },
                    "fringing": { "type": "boolean", "description": "Count the fringing field of the gap (not for a toroid)", "default": true },
                    "t_core": { "type": "number", "description": "Core temperature in °C, for the saturation flux density", "default": 100.0 },
                    "i_max": { "type": "number", "description": "End of the characteristic in A, > 0: above the highest current of the run" }
                },
                "required": ["core", "material", "turns", "i_max"]
            },
            "l": { "type": "number", "description": "Inductance without current in H, > 0, with saturation" },
            "saturation": saturation_schema(),
            "c": { "type": "number", "description": "Capacitance without voltage in F, > 0, with bias" },
            "bias": bias_schema(),
            "up_to": { "type": "number", "description": "End of table in A (inductor) or V (capacitor), > 0; default the end of the data" },
            "points": { "type": "integer", "minimum": 2, "maximum": MAX_TABLE, "description": "Points of table (count)", "default": DEFAULT_TABLE }
        }
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CoreArgs {
    core: String,
    material: String,
    turns: f64,
    #[serde(default)]
    gap: f64,
    fringing: Option<bool>,
    t_core: Option<f64>,
    i_max: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CharacteristicArgs {
    core: Option<CoreArgs>,
    l: Option<f64>,
    saturation: Option<Value>,
    c: Option<f64>,
    bias: Option<Value>,
    up_to: Option<f64>,
    #[serde(rename = "points")]
    _points: Option<u64>,
}

/// `v` as a `T`, named `what` in errors. A key that `T` does not have is an error: the types of the project
/// file ignore it.
pub(super) fn exactly<T: serde::de::DeserializeOwned + serde::Serialize>(
    v: &Value,
    what: &str,
) -> Result<T, String> {
    let x: T = serde_json::from_value(v.clone()).map_err(|e| format!("{what}: {e}"))?;
    let known = serde_json::to_value(&x).map_err(|e| e.to_string())?;
    match unknown_key(v, &known) {
        Some(key) => Err(format!("{what}: unknown field {key}")),
        None => Ok(x),
    }
}

/// Path of the first key with a value in `given` that `known` does not have.
fn unknown_key(given: &Value, known: &Value) -> Option<String> {
    let given = given.as_object()?;
    given
        .iter()
        .filter(|(_, v)| !v.is_null())
        .find_map(|(k, v)| {
            let Some(known) = known.get(k) else {
                return Some(k.clone());
            };
            unknown_key(v, known).map(|rest| format!("{k}.{rest}"))
        })
}

/// Inductor symbol data from its inductance `l` in H, start current `i0` in A and `saturation`.
pub(super) fn inductor(l: f64, i0: f64, saturation: Option<&Value>) -> Result<SymbolData, String> {
    let saturation = saturation.map(|s| exactly(s, "saturation")).transpose()?;
    Ok(SymbolData::Inductor { l, i0, saturation })
}

/// Capacitor symbol data from its capacitance `c` in F, start voltage `v0` in V and `bias`.
pub(super) fn capacitor(c: f64, v0: f64, bias: Option<&Value>) -> Result<SymbolData, String> {
    let bias = bias.map(|b| exactly(b, "bias")).transpose()?;
    Ok(SymbolData::Capacitor { c, v0, bias })
}

/// `nonlinear_characteristic`.
pub(super) fn nonlinear_characteristic(args: &Value) -> Result<Value, String> {
    const ONE: &str = "give one of: core, l with saturation, c with bias";
    let a: CharacteristicArgs = read(args)?;
    let points = count(args, "points", DEFAULT_TABLE, MAX_TABLE)?.max(2);
    let data = match (a.core, a.l, a.saturation, a.c, a.bias) {
        (Some(k), None, None, None, None) => {
            let gap = AirGap {
                l_g: k.gap,
                fringing: k.fringing.unwrap_or(true),
            };
            let t_core = k.t_core.unwrap_or(100.0);
            // JSON has one kind of number: 10.0 is the integer 10.
            if !(k.turns >= 1.0 && k.turns <= f64::from(u32::MAX) && k.turns.fract() == 0.0) {
                return Err(format!("turns must be an integer >= 1, got {}", k.turns));
            }
            let turns = k.turns as u32;
            let r = inductor_from_core(&k.core, &k.material, turns, &gap, t_core, k.i_max)
                .map_err(|e| e.to_string())?;
            SymbolData::Inductor {
                l: r.l,
                i0: 0.0,
                saturation: Some(r.saturation),
            }
        }
        (None, Some(l), Some(s), None, None) => inductor(l, 0.0, Some(&s))?,
        (None, None, None, Some(c), Some(b)) => capacitor(c, 0.0, Some(&b))?,
        _ => return Err(ONE.into()),
    };
    let curve = data
        .characteristic()
        .map_err(|e| e.to_string())?
        .ok_or(ONE)?;
    let end = a.up_to.unwrap_or(curve.x[curve.x.len() - 1]);
    if !(end.is_finite() && end > 0.0) {
        return Err(format!("up_to must be > 0, got {end}"));
    }
    let table = table(&curve, end, points);
    let (rows, units) = match data {
        SymbolData::Inductor { .. } => (
            json!({ "i": table[0], "l_incremental": table[1], "l_apparent": table[2], "psi": table[3] }),
            json!({ "i": "A", "l_incremental, l_apparent": "H", "psi": "Wb" }),
        ),
        _ => (
            json!({ "v": table[0], "c_incremental": table[1], "c_apparent": table[2], "q": table[3] }),
            json!({ "v": "V", "c_incremental, c_apparent": "F", "q": "C" }),
        ),
    };
    Ok(json!({
        "symbol": serde_json::to_value(&data).map_err(|e| e.to_string())?,
        "table": rows,
        "units": units,
    }))
}

/// `x`, incremental value, apparent value and `y` of `curve` at `n` even points from 0 to `end`.
fn table(curve: &ReactiveCurve, end: f64, n: usize) -> [Vec<f64>; 4] {
    let x: Vec<f64> = (0..n).map(|k| end * k as f64 / (n - 1) as f64).collect();
    let of = |f: &dyn Fn(f64) -> f64| x.iter().map(|&x| f(x)).collect();
    [
        of(&|x| x),
        of(&|x| curve.incremental(x)),
        of(&|x| match x == 0.0 {
            true => curve.incremental(0.0),
            false => (curve.value(x) - curve.value(0.0)) / x,
        }),
        of(&|x| curve.value(x)),
    ]
}
