//! `conducted_emission`: disturbance voltage of a drawn circuit at an artificial network (LISN),
//! compared with limits.
//!
//! Only mapping: [`jouleon_io::emc`] builds the circuit, the core calculates the spectrum.

use std::collections::BTreeMap;

use jouleon_core::circuit::Control;
use jouleon_core::emc::{ArtificialNetwork, Disturbance, LimitLine, LimitPoint, Trace};
use jouleon_io::emc::{
    analyse_emission, has_network, insert_network, EmcSettings, EmissionEdges, EmissionNote,
};
use jouleon_io::schematic::{set_parasitic_parameter, Schematic};
use jouleon_io::{ProjectDocument, Study};
use jouleon_library::{builtin_emission_limits, EmissionLimit};
use serde::Deserialize;
use serde_json::{json, Value};

use super::edge::{device, device_notes, device_schema, drive_schema, room, Choice, Drive};

pub(super) const DESCRIPTION: &str =
    "Conducted emission (EMC): disturbance voltage of a drawn converter at an artificial network \
     (LISN) from 150 kHz to 30 MHz in dBµV, with common and differential mode, and the distance to \
     limit lines. Give schematic, or project (an own circuit with its EMC settings). If the \
     schematic has no artificial network, `network` puts one between the DC supply and the rest; \
     its reference is the net PE. `parasitics` gives what decides the result above 1 MHz: ESR and \
     ESL of the capacitors, winding capacitance of the inductors, capacitance of the \
     semiconductors to the heat sink (main path of the common mode). Ask the user for these values \
     or estimate them openly; never present invented values as data of a part. Without `drive` and \
     `device` the switches are ideal and ESL does not act: from some MHz on the levels can be far too \
     high or far too low, so use real edges for a filter or a margin there. The result \
     lists the smallest margins (limit - level, negative = above the limit), the highest lines of \
     the spectrum and notes on what is missing; pass the notes on. It is a calculation of one \
     periodic operating point, not a measurement: never say that a limit is met or a test passed. \
     Not possible: gates with sine PWM and switching below 9 kHz (they need a model of the \
     receiver). Units: V, A, Ω, F, H, s, Hz, °C, dBµV.";

/// Most lines of the spectrum in the result (count).
const MAX_LINES: usize = 100;

/// Most limits in one call (count).
const MAX_LIMITS: usize = 8;

fn default_lines() -> usize {
    20
}

pub(super) fn input_schema(schematic: &Value, project: Value) -> Value {
    let num = |d: &str| json!({ "type": "number", "exclusiveMinimum": 0, "description": d });
    let line = |d: &str| {
        json!({
            "type": "array", "minItems": 2, "description": d,
            "items": { "type": "object", "properties": {
                "f": num("Frequency in Hz"),
                "level": { "type": "number", "description": "Limit in dBµV" }
            }, "required": ["f", "level"] }
        })
    };
    let ids: Vec<_> = builtin_emission_limits()
        .into_iter()
        .map(|l| l.id)
        .collect();
    json!({
        "type": "object",
        "properties": {
            "schematic": schematic,
            "project": project,
            "network": {
                "type": "object",
                "description": "Artificial network to insert if the schematic has none; {} for 50 µH",
                "properties": {
                    "source": { "type": "string", "description": "Name of the DC voltage source that is the supply; default the only one" },
                    "l": num("Inductance per line in H: 5e-5 (mains, industry) or 5e-6 (vehicle); default 5e-5"),
                    "c_supply": num("Capacitor at the supply side in F, default 1e-6"),
                    "c_couple": num("Coupling capacitor to the receiver in F, default 1e-7"),
                    "r_measure": num("Input resistance of the receiver in Ω, default 50"),
                    "r_bleed": num("Discharge resistor in Ω, default 1e6")
                }
            },
            "parasitics": {
                "type": "object",
                "description": "Parasitics by part name, e.g. {\"C1\": {\"esr\": 0.005, \"esl\": 2e-8}, \"L1\": {\"c_par\": 2e-11}, \"Q2\": {\"c_case\": 1e-10}}; they are added to those of the schematic",
                "additionalProperties": {
                    "type": "object",
                    "description": "Parasitics of the part; 0 removes one",
                    "properties": {
                        "esr": { "type": "number", "minimum": 0, "description": "Capacitor: series resistance in Ω" },
                        "esl": { "type": "number", "minimum": 0, "description": "Capacitor: series inductance in H" },
                        "c_par": { "type": "number", "minimum": 0, "description": "Inductor: winding capacitance in F" },
                        "c_case": { "type": "number", "minimum": 0, "description": "Switch, diode, MOSFET, IGBT: capacitance from drain, collector or cathode to the heat sink in F; the heat sink is taken as connected to the reference" }
                    }
                }
            },
            "limits": {
                "type": "array", "maxItems": MAX_LIMITS,
                "items": { "type": "string", "enum": ids, "description": "Id of a built-in limit" },
                "description": "Built-in limits to compare with; which one applies is a question for the user"
            },
            "own_limits": {
                "type": "array", "maxItems": MAX_LIMITS,
                "description": "Limits given by the user, e.g. of a vehicle standard; never from memory",
                "items": { "type": "object", "properties": {
                    "name": { "type": "string", "description": "Name of the limit" },
                    "quasi_peak": line("Quasi-peak limit; straight lines over log f, two points at one frequency are a step"),
                    "average": line("Average limit")
                }, "required": ["name"] }
            },
            "drive": drive_schema(),
            "device": device_schema("Every MOSFET that devices does not name; with drive: real switching edges"),
            "devices": {
                "type": "array",
                "description": "MOSFETs with values of their own",
                "items": { "type": "object", "properties": { "element": { "type": "string", "description": "Name in the schematic" }, "device": { "type": ["string", "object"], "description": "Id or object as device" } }, "required": ["element", "device"] }
            },
            "t_dead": { "type": "number", "minimum": 0, "description": "Extra delay of every turn-on in s, for a bridge drawn without dead time; with real edges", "default": 0 },
            "t_j": { "type": "number", "description": "Junction temperature of all devices in °C; with real edges", "default": 25 },
            "l_stray": { "type": "number", "minimum": 0, "description": "Stray inductance in the drain lead of every MOSFET in H, half of the commutation loop of a half bridge; with real edges", "default": 0 },
            "settle_periods": { "type": "integer", "minimum": 1, "maximum": EmcSettings::MAX_SETTLE_PERIODS, "description": "Periods calculated before the evaluated one (count)", "default": 2 },
            "max_lines": { "type": "integer", "minimum": 0, "maximum": MAX_LINES, "description": "Lines of the spectrum in the result (count): the highest one of equal parts of the logarithmic frequency axis", "default": default_lines() },
            "with_schematic": { "type": "boolean", "description": "Return the schematic with network and parasitics, to save it or pass it on", "default": false }
        }
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NetworkArgs {
    source: Option<String>,
    l: Option<f64>,
    c_supply: Option<f64>,
    c_couple: Option<f64>,
    r_measure: Option<f64>,
    r_bleed: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LimitArgs {
    name: String,
    quasi_peak: Option<Vec<LimitPoint>>,
    average: Option<Vec<LimitPoint>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    schematic: Option<Value>,
    project: Option<Value>,
    network: Option<NetworkArgs>,
    #[serde(default)]
    parasitics: BTreeMap<String, BTreeMap<String, f64>>,
    limits: Option<Vec<String>>,
    #[serde(default)]
    own_limits: Vec<LimitArgs>,
    drive: Option<Drive>,
    device: Option<Value>,
    #[serde(default)]
    devices: Vec<Choice>,
    t_dead: Option<f64>,
    t_j: Option<f64>,
    l_stray: Option<f64>,
    settle_periods: Option<usize>,
    #[serde(default = "default_lines")]
    max_lines: usize,
    #[serde(default)]
    with_schematic: bool,
}

/// The highest line of each of `n` equal parts of the logarithmic frequency axis.
fn highest_lines(d: &Disturbance, n: usize) -> Vec<Value> {
    let (Some(&first), Some(&last)) = (d.f.first(), d.f.last()) else {
        return vec![];
    };
    let levels = [
        Trace::Line1,
        Trace::Line2,
        Trace::Common,
        Trace::Differential,
    ]
    .map(|t| d.levels(t));
    let line = |k: usize| levels[0][k].max(levels[1][k]);
    let part = |f: f64| {
        let x = (f / first).ln() / (last / first).ln().max(f64::MIN_POSITIVE);
        ((x * n as f64) as usize).min(n.saturating_sub(1))
    };
    let mut best: Vec<Option<usize>> = vec![None; n];
    if n > 0 {
        for k in 0..d.f.len() {
            let b = &mut best[part(d.f[k])];
            if b.is_none_or(|j| line(k) > line(j)) {
                *b = Some(k);
            }
        }
    }
    best.into_iter()
        .flatten()
        .map(|k| {
            json!({
                "f": d.f[k], "line_1": levels[0][k], "line_2": levels[1][k],
                "common": levels[2][k], "differential": levels[3][k],
            })
        })
        .collect()
}

/// Circuit, EMC settings, and whether a controller is on, of the schematic or project of the call.
fn circuit(a: &Args) -> Result<(Schematic, EmcSettings, bool), String> {
    if let Some(s) = &a.schematic {
        let s = Schematic::from_json(&s.to_string()).map_err(|e| e.to_string())?;
        return Ok((s, EmcSettings::default(), false));
    }
    let p = a.project.as_ref().ok_or("give schematic or project")?;
    let d = ProjectDocument::from_json(&p.to_string()).map_err(|e| e.to_string())?;
    match d.project.study {
        Study::Circuit {
            schematic,
            analysis,
            ..
        } => Ok((
            schematic,
            analysis.emc.unwrap_or_default(),
            analysis.controller.is_some_and(|c| c.enabled),
        )),
        _ => Err("the project has no own circuit: give a schematic".into()),
    }
}

/// `conducted_emission`: `{f_0, lines_in_range, margins, lines, limits,
/// change_from_the_period_before, notes, units}`, with `schematic` if asked for.
pub(super) fn conducted_emission(args: &Value) -> Result<Value, String> {
    // A null argument is a missing one.
    let args: serde_json::Map<String, Value> = args
        .as_object()
        .ok_or("the arguments must be an object")?
        .iter()
        .filter(|(_, v)| !v.is_null())
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let a = Args::deserialize(Value::Object(args)).map_err(|e| e.to_string())?;
    if a.max_lines > MAX_LINES {
        return Err(format!("max_lines must be at most {MAX_LINES}"));
    }
    if a.own_limits.len() > MAX_LIMITS || a.limits.as_ref().is_some_and(|l| l.len() > MAX_LIMITS) {
        return Err(format!("at most {MAX_LIMITS} limits"));
    }
    let (mut schematic, mut emc, controller) = circuit(&a)?;
    let mut notes = vec![
        "calculated for one periodic operating point, not measured; it does not show that a limit \
         is met"
            .to_owned(),
    ];
    if let Some(n) = &a.network {
        if has_network(&schematic) {
            return Err(
                "the schematic already has an artificial network: leave out network, or change \
                 the values of the symbol"
                    .into(),
            );
        }
        let d = ArtificialNetwork::LINE_50_UH;
        let an = ArtificialNetwork {
            l: n.l.unwrap_or(d.l),
            c_supply: n.c_supply.unwrap_or(d.c_supply),
            c_couple: n.c_couple.unwrap_or(d.c_couple),
            r_measure: n.r_measure.unwrap_or(d.r_measure),
            r_bleed: n.r_bleed.unwrap_or(d.r_bleed),
        };
        let name = insert_network(&mut schematic, n.source.as_deref(), an)?;
        notes.push(format!(
            "{name} was inserted at the supply; connect capacitors to protective earth with the \
             net label PE"
        ));
    }
    for (part, values) in &a.parasitics {
        let s = schematic
            .symbols
            .iter_mut()
            .find(|s| s.name == *part)
            .ok_or_else(|| format!("parasitics: the schematic has no part \"{part}\""))?;
        for (key, x) in values {
            set_parasitic_parameter(s, key, *x).map_err(|e| format!("parasitics: {e}"))?;
        }
    }
    if let Some(l) = a.limits {
        emc.limits = l;
    }
    for (k, l) in a.own_limits.into_iter().enumerate() {
        let line = |p: Option<Vec<LimitPoint>>| p.map(|points| LimitLine { points });
        emc.own_limits.push(EmissionLimit {
            id: format!("own-{}", k + 1),
            name: l.name,
            quasi_peak: line(l.quasi_peak),
            average: line(l.average),
            network_l: None,
            note: String::new(),
            source: None,
        });
    }
    if let Some(n) = a.settle_periods {
        emc.settle_periods = n;
    }
    match (a.drive, &a.device) {
        (Some(drive), Some(d)) => {
            emc.edges = Some(EmissionEdges {
                t_dead: 0.0,
                t_j: room(),
                l_stray: 0.0,
                drive: drive.into(),
                device: device("device", d)?,
                devices: a
                    .devices
                    .iter()
                    .map(Choice::device)
                    .collect::<Result<_, String>>()?,
            });
        }
        (None, None) if a.devices.is_empty() => {}
        _ => return Err("real switching edges need drive and device".into()),
    }
    match &mut emc.edges {
        Some(e) => {
            e.t_dead = a.t_dead.unwrap_or(e.t_dead);
            e.t_j = a.t_j.unwrap_or(e.t_j);
            e.l_stray = a.l_stray.unwrap_or(e.l_stray);
        }
        None if a.t_dead.or(a.t_j).or(a.l_stray).is_some() => {
            return Err("t_dead, t_j and l_stray act with real edges: give drive and device".into())
        }
        None => {}
    }
    let r = analyse_emission(&schematic, &emc, &mut |_| Control::Continue)
        .map_err(|e| e.to_string())?;
    notes.extend(r.notes.iter().map(ToString::to_string));
    if controller {
        notes.push(EmissionNote::ControllerIgnored.to_string());
    }
    if let Some(e) = &emc.edges {
        notes.extend(device_notes(
            [&e.device]
                .into_iter()
                .chain(e.devices.iter().map(|c| &c.device)),
        ));
    }
    let mut out = json!({
        "f_0": r.disturbance.f_0,
        "lines_in_range": r.disturbance.f.len(),
        "margins": r.margins,
        "lines": highest_lines(&r.disturbance, a.max_lines),
        "limits": r.limits.iter().map(|l| json!({
            "id": l.id, "name": l.name, "note": l.note, "source": l.source,
        })).collect::<Vec<_>>(),
        "change_from_the_period_before": r.repeat_change,
        "notes": notes,
        "units": {
            "f, f_0": "Hz", "line_1, line_2, common, differential, level, limit": "dBµV (RMS)",
            "margin, change_from_the_period_before": "dB",
        },
    });
    if a.with_schematic {
        out["schematic"] = serde_json::from_str(&schematic.to_json()).map_err(|e| e.to_string())?;
    }
    Ok(out)
}
