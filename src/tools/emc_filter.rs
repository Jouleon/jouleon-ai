//! `emc_filter_response`, `emc_filter_design` and `emc_trade_off`: line filter against the disturbance
//! voltage, and disturbance against switching losses.
//!
//! Only mapping: [`jouleon_io::emc`] finds, designs and draws the filter, the core calculates it. The
//! circuit and the limits are the arguments of `conducted_emission` ([`super::emission`]).

use jouleon_core::emc::{AttenuationPoint, FilterTerminations, SeriesImpedance};
use jouleon_io::emc::{
    analyse_filter, propose_filter, trade_off, AssistantSettings, EmissionAnalysis, FilterAnalysis,
    FilterSettings, SupplyPower, TradeOffSettings, YLimit, MAX_TRADE_OFF_POINTS, STABILITY_RESERVE,
};
use jouleon_library::builtin_choke_materials;
use serde::Deserialize;
use serde_json::{json, Value};

use super::cancel;
use super::emission::{case_schema, losses, schematic_json, split, Case, PROJECT_IGNORED};

pub(super) const RESPONSE_DESCRIPTION: &str =
    "Frequency response of the EMC filter drawn in a schematic, 1 kHz to 30 MHz, with the \
     parasitics of its parts: insertion loss in dB for the common and the differential mode \
     (negative: the filter amplifies), output impedance in Ω at the converter, and the resonances. \
     The filter is what lies between the artificial network and the nets `converter`. With \
     operating_point it compares the output impedance with the input resistance V²/P of the \
     converter: a stability_margin below 6 dB means that the filter can make the control of the \
     converter oscillate. The insertion loss holds for the resistances of the terminations (50 Ω as \
     in data sheets); the converter has another impedance, so it is not the reduction of the \
     disturbance voltage: conducted_emission calculates that. Units: Hz, dB, Ω, V, W.";

pub(super) const DESIGN_DESCRIPTION: &str =
    "Filter assistant: designs an EMC filter for a drawn converter whose disturbance voltage is \
     above a limit. It calculates the levels without a filter, derives the needed attenuation of \
     both modes, chooses common-mode choke, inductors and capacitors, draws them with assumed \
     parasitics between the artificial network and the converter and calculates the levels again \
     with the same edges. Takes the arguments of conducted_emission, needs a limit, and real edges \
     to say anything above some MHz. Give leakage (largest leakage current at the mains) or \
     c_y_max; ask the user for it, because it is a safety requirement. This takes up to a minute. \
     Result: values, margins before and after, stability margin, notes. The parasitics and the \
     core material (example-*) are assumptions, not data of real parts: say so. with_schematic \
     returns the schematic with the filter. It is a calculation: never say that a limit is met or a \
     test passed; layout, coupling between the parts and radiation are not in it. Units: V, A, Ω, F, \
     H, s, Hz, °C, dB, dBµV.";

pub(super) const TRADE_OFF_DESCRIPTION: &str =
    "Compares disturbance voltage and semiconductor losses of a drawn converter over the gate \
     resistance and the switching frequency: for every combination the smallest margin to the \
     limits in dB, the losses of all devices in W and the highest junction temperature in °C. \
     pareto marks the points that no other point beats in both. Takes the arguments of \
     conducted_emission, needs a limit and real edges; give r_th for the junction temperature. The \
     losses of the filter and the passive parts are not in it, and the inductances stay the same at \
     another frequency, so the ripple changes. One point takes some seconds. Units: Ω, Hz, W, °C, dB, \
     dBµV.";

/// Most points of a curve in the result (count).
const MAX_POINTS: usize = 200;

/// Points of the needed attenuation in the result, for each mode (count).
const NEEDED: usize = 5;

fn default_points() -> usize {
    40
}

fn impedance_schema(what: &str) -> Value {
    json!({
        "type": "object",
        "description": format!("{what}: r, l and c in series"),
        "properties": {
            "r": { "type": "number", "minimum": 0, "description": "Resistance in Ω" },
            "l": { "type": "number", "minimum": 0, "description": "Inductance in H", "default": 0 },
            "c": { "type": "number", "exclusiveMinimum": 0, "description": "Capacitance in F; omit for none" }
        },
        "required": ["r"]
    })
}

pub(super) fn response_schema(schematic: &Value, project: Value) -> Value {
    json!({
        "type": "object",
        "properties": {
            "schematic": schematic,
            "project": project,
            "converter": { "type": "array", "minItems": 2, "maxItems": 2, "items": { "type": "string", "description": "Name of a net: net label, n1, n2, … or 0 for the ground" }, "description": "The nets of line 1 and line 2 on the converter side of the filter; default those of the project" },
            "parts": { "type": "array", "items": { "type": "string", "description": "Name of a part" }, "description": "Parts of the filter; default all resistors, inductors, capacitors and common-mode chokes between the artificial network and converter" },
            "source_cm": impedance_schema("Common mode, impedance at the converter side; default 50 Ω"),
            "load_cm": impedance_schema("Common mode, impedance at the network side; default 50 Ω"),
            "source_dm": impedance_schema("Differential mode, impedance at the converter side; default 50 Ω"),
            "load_dm": impedance_schema("Differential mode, impedance at the network side; default 50 Ω"),
            "supply": impedance_schema("Impedance of the supply for the output impedance; default 0 Ω"),
            "operating_point": {
                "type": "object",
                "description": "Operating point of the converter at its input, for stability_margin",
                "properties": {
                    "v": { "type": "number", "exclusiveMinimum": 0, "description": "Input voltage in V" },
                    "p": { "type": "number", "exclusiveMinimum": 0, "description": "Input power in W" }
                },
                "required": ["v", "p"]
            },
            "points": { "type": "integer", "minimum": 0, "maximum": MAX_POINTS, "default": default_points(), "description": "Points of each curve (count), equally spaced on the logarithmic frequency axis" }
        }
    })
}

pub(super) fn design_schema(schematic: &Value, project: Value) -> Value {
    let num = |d: &str| json!({ "type": "number", "minimum": 0, "description": d });
    let positive = |d: &str| json!({ "type": "number", "exclusiveMinimum": 0, "description": d });
    let materials: Vec<_> = builtin_choke_materials()
        .into_iter()
        .map(|m| m.id)
        .collect();
    case_schema(
        schematic,
        project,
        json!({
            "leakage": {
                "type": "object",
                "description": "Largest leakage current to protective earth, which limits the capacitors to the reference",
                "properties": {
                    "i": { "type": "number", "exclusiveMinimum": 0, "description": "Current in A (RMS)" },
                    "v": { "type": "number", "exclusiveMinimum": 0, "description": "Mains voltage from line to earth in V (RMS)" },
                    "f": { "type": "number", "exclusiveMinimum": 0, "description": "Mains frequency in Hz" }
                },
                "required": ["i", "v", "f"]
            },
            "c_y_max": { "type": "number", "exclusiveMinimum": 0, "description": "Instead of leakage: largest capacitance from one line to the reference in F, all stages together and with the capacitors that are already drawn" },
            "reserve": num("Distance to keep from the limits in dB, default 6"),
            "stages": { "type": "integer", "minimum": 1, "maximum": 2, "description": "LC stages (count); default one, and two if one is not enough" },
            "c_x": positive("Capacitance between the lines of each stage in F, default 1e-6"),
            "leakage_ratio": { "type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1, "description": "Stray inductance of the choke as a part of its inductance [1], default 0.01" },
            "material": { "type": "string", "enum": materials, "description": "Core material of the choke, default example-mnzn-5000" },
            "r_choke": num("Assumed resistance of each winding of the choke in Ω, default 0.005"),
            "c_par": num("Assumed winding capacitance of the choke and the inductors in F, default 2e-11"),
            "q_self": positive("Assumed quality factor of the inductors at the resonance with c_par [1], default 10"),
            "esr_x": num("Assumed series resistance of the capacitors between the lines in Ω, default 0.01"),
            "esl_x": num("Assumed series inductance of the capacitors between the lines in H, default 1.5e-8"),
            "esr_y": num("Assumed series resistance of the capacitors to the reference in Ω, default 0.05"),
            "esl_y": num("Assumed series inductance of the capacitors to the reference in H, default 8e-9"),
            "damping": { "type": "boolean", "description": "Add a damping branch if the filter could make the converter oscillate", "default": true },
            "with_schematic": { "type": "boolean", "description": "Return the schematic with the filter, to save it or pass it on", "default": false }
        }),
    )
}

/// The arguments of [`design_schema`] that belong to the assistant.
const DESIGN_KEYS: [&str; 16] = [
    "leakage",
    "c_y_max",
    "reserve",
    "stages",
    "c_x",
    "leakage_ratio",
    "material",
    "r_choke",
    "c_par",
    "q_self",
    "esr_x",
    "esl_x",
    "esr_y",
    "esl_y",
    "damping",
    "with_schematic",
];

pub(super) fn trade_off_schema(schematic: &Value, project: Value) -> Value {
    let list = |d: &str, item: &str| {
        json!({
            "type": "array", "maxItems": MAX_TRADE_OFF_POINTS, "description": d,
            "items": { "type": "number", "exclusiveMinimum": 0, "description": item }
        })
    };
    case_schema(
        schematic,
        project,
        json!({
            "r_g_on": list("Turn-on gate resistances to compare; the turn-off resistance keeps its ratio to it. Default the present one", "Gate resistance outside the device in Ω"),
            "f_sw": list("Switching frequencies to compare, of the fastest gate; the others keep their ratio to it, dead times stay. Default the present one", "Frequency in Hz")
        }),
    )
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResponseArgs {
    schematic: Option<Value>,
    project: Option<Value>,
    converter: Option<[String; 2]>,
    parts: Option<Vec<String>>,
    source_cm: Option<Impedance>,
    load_cm: Option<Impedance>,
    source_dm: Option<Impedance>,
    load_dm: Option<Impedance>,
    supply: Option<Impedance>,
    operating_point: Option<OperatingPoint>,
    #[serde(default = "default_points")]
    points: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Impedance {
    r: f64,
    #[serde(default)]
    l: f64,
    c: Option<f64>,
}

impl From<Impedance> for SeriesImpedance {
    fn from(z: Impedance) -> Self {
        Self {
            r: z.r,
            l: z.l,
            c: z.c,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OperatingPoint {
    v: f64,
    p: f64,
}

/// `n` equally spaced indices of `len` points, the first and the last included.
fn sample(len: usize, n: usize) -> Vec<usize> {
    match (len, n) {
        (0, _) | (_, 0) => vec![],
        (_, 1) => vec![0],
        _ if n >= len => (0..len).collect(),
        _ => (0..n).map(|k| k * (len - 1) / (n - 1)).collect(),
    }
}

fn response_json(r: &FilterAnalysis, points: usize) -> Value {
    let (l, z) = (&r.loss, &r.impedance);
    json!({
        "parts": r.parts,
        "link": r.link,
        "insertion_loss": sample(l.f.len(), points).into_iter().map(|k| json!({
            "f": l.f[k], "cm": l.cm[k], "dm": l.dm[k],
        })).collect::<Vec<_>>(),
        "cm_minima": l.cm_minima,
        "dm_minima": l.dm_minima,
        "output_impedance": sample(z.f.len(), points).into_iter().map(|k| json!({
            "f": z.f[k], "z": z.z[k].abs(),
        })).collect::<Vec<_>>(),
        "impedance_maxima": z.maxima,
        "stability_margin": r.stability_margin,
        "stability_reserve": STABILITY_RESERVE,
    })
}

fn message(e: impl ToString) -> String {
    e.to_string()
}

/// `emc_filter_response`: `{parts, link, insertion_loss, cm_minima, dm_minima, output_impedance,
/// impedance_maxima, stability_margin, stability_reserve, notes, units}`.
pub(super) fn emc_filter_response(args: &Value) -> Result<Value, String> {
    // A null argument is a missing one.
    let (NoArgs {}, args) = split(args, &[])?;
    let a = ResponseArgs::deserialize(args).map_err(message)?;
    if a.points > MAX_POINTS {
        return Err(format!("points must be at most {MAX_POINTS}"));
    }
    let both = a.schematic.is_some() && a.project.is_some();
    let mut circuit = serde_json::Map::new();
    circuit.extend(a.schematic.map(|s| ("schematic".into(), s)));
    circuit.extend(a.project.map(|p| ("project".into(), p)));
    let case = Case::new(Value::Object(circuit))?;
    let mut f = match (a.converter, case.emc.filter) {
        (Some(c), Some(f)) if f.converter == c => f,
        (Some(c), _) => FilterSettings::new(c),
        (None, Some(f)) => f,
        (None, None) => {
            return Err("give converter: the two nets on the converter side of the filter".into())
        }
    };
    f.parts = a.parts.unwrap_or(f.parts);
    let t = f.terminations;
    let z = |new: Option<Impedance>, old| new.map_or(old, SeriesImpedance::from);
    f.terminations = FilterTerminations {
        source_cm: z(a.source_cm, t.source_cm),
        load_cm: z(a.load_cm, t.load_cm),
        source_dm: z(a.source_dm, t.source_dm),
        load_dm: z(a.load_dm, t.load_dm),
    };
    f.supply = z(a.supply, f.supply);
    let positive = |x: f64| x.is_finite() && x > 0.0;
    if (a.operating_point.as_ref()).is_some_and(|o| !(positive(o.v) && positive(o.p))) {
        return Err("operating_point: v and p must be > 0".into());
    }
    let at = a.operating_point.map(|o| SupplyPower { v: o.v, p: o.p });
    let r = analyse_filter(&case.schematic, &f, at).map_err(message)?;
    let mut out = response_json(&r, a.points);
    let mut notes: Vec<_> = r.notes.iter().map(ToString::to_string).collect();
    if both {
        notes.push(PROJECT_IGNORED.into());
    }
    out["notes"] = json!(notes);
    out["units"] = json!({
        "f": "Hz", "cm, dm, cm_minima.value, dm_minima.value": "dB",
        "z, impedance_maxima.value": "Ω", "stability_margin, stability_reserve": "dB",
    });
    Ok(out)
}

/// No arguments of its own.
#[derive(Deserialize)]
struct NoArgs {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Leakage {
    i: f64,
    v: f64,
    f: f64,
}

/// The points with the largest needed attenuation, by frequency.
fn largest(points: &[AttenuationPoint]) -> Vec<&AttenuationPoint> {
    let mut p: Vec<_> = points.iter().collect();
    p.sort_by(|a, b| b.a.total_cmp(&a.a));
    p.truncate(NEEDED);
    p.sort_by(|a, b| a.f.total_cmp(&b.f));
    p
}

fn levels(r: &EmissionAnalysis) -> Value {
    let worst: Vec<_> = r
        .margins
        .iter()
        .map(|m| json!({ "limit": m.name, "detector": m.detector, "worst": m.worst.first() }))
        .collect();
    json!({ "smallest_margin": r.smallest_margin(), "margins": worst, "losses": losses(r) })
}

/// `emc_filter_design`: `{keeps_the_reserve, before, after, needed_attenuation, values, c_y_max,
/// c_y_drawn, c_y_elsewhere, c_converter, damping, parts, filter, stability_margin, designs, notes,
/// units}`, with `schematic` if asked for.
pub(super) fn emc_filter_design(args: &Value) -> Result<Value, String> {
    let (mut own, case): (serde_json::Map<String, Value>, _) = split(args, &DESIGN_KEYS)?;
    let y_limit = match (own.remove("leakage"), own.remove("c_y_max")) {
        (Some(l), None) => {
            let Leakage { i, v, f } =
                Leakage::deserialize(l).map_err(|e| format!("leakage: {e}"))?;
            YLimit::Leakage { i, v, f }
        }
        (None, Some(c)) => YLimit::Capacitance(c.as_f64().ok_or("c_y_max must be a number in F")?),
        _ => return Err("give either leakage or c_y_max".into()),
    };
    let with_schematic = match own.remove("with_schematic") {
        None => false,
        Some(v) => v.as_bool().ok_or("with_schematic must be true or false")?,
    };
    own.insert(
        "y_limit".into(),
        serde_json::to_value(y_limit).map_err(message)?,
    );
    let x = AssistantSettings::deserialize(Value::Object(own)).map_err(message)?;
    let case = Case::new(case)?;
    let p = propose_filter(
        &case.schematic,
        &case.emc,
        &case.context(),
        &x,
        &mut cancel::observer(),
    )
    .map_err(message)?;
    let mut notes = case.notes_on(Some(&p.after));
    notes.push(format!(
        "the parasitics of the filter parts are assumed and the core material {} has example \
         values: replace them by the data of the chosen parts and calculate again",
        x.material
    ));
    if !p.c_y_elsewhere.is_empty() {
        notes.push(format!(
            "not counted for the leakage current, because they are not at a line: the capacitances \
             to the reference of {}; check whether they add to it",
            p.c_y_elsewhere.join(", ")
        ));
    }
    if !p.keeps(x.reserve) {
        notes.push(format!(
            "no design kept {} dB from the limits; this is the best one",
            x.reserve
        ));
    }
    if (p.response.stability_margin).is_some_and(|m| m < STABILITY_RESERVE) {
        notes.push("the filter can make the control of the converter oscillate".into());
    }
    let mut out = json!({
        "keeps_the_reserve": p.keeps(x.reserve),
        "before": levels(&p.before),
        "after": levels(&p.after),
        "needed_attenuation": {
            "common_mode": largest(&p.needed.common_mode),
            "differential_mode": largest(&p.needed.differential_mode),
        },
        "values": p.values,
        "c_y_max": p.c_y_max,
        "c_y_drawn": p.c_y_drawn,
        "c_y_elsewhere": p.c_y_elsewhere,
        "c_converter": p.c_converter,
        "damping": p.damping,
        "parts": p.parts,
        "filter": p.filter,
        "stability_margin": p.response.stability_margin,
        "designs": p.rounds,
        "notes": notes,
        "units": {
            "f, f_c_cm, f_c_dm": "Hz", "a, margin, smallest_margin, stability_margin": "dB",
            "level, limit": "dBµV (RMS)", "l_cm, l_dm_choke, l_dm_line": "H",
            "c_x, c_y, c_y_max, c_y_drawn, c_converter, c_d": "F", "r_d, z_max": "Ω",
            "p, devices_total, total, input_power, winding, core, esr": "W", "t, t_j": "°C", "i_rms": "A",
            "b_max, b_sat": "T", "v": "V", "loss_share": "1",
        },
    });
    if with_schematic {
        out["schematic"] = schematic_json(&p.schematic)?;
    }
    Ok(out)
}

/// `emc_trade_off`: `{points, notes, units}`.
pub(super) fn emc_trade_off(args: &Value) -> Result<Value, String> {
    let (x, case): (TradeOffSettings, _) = split(args, &["r_g_on", "f_sw"])?;
    if x.r_g_on.is_empty() && x.f_sw.is_empty() {
        return Err("give r_g_on or f_sw, the values to compare".into());
    }
    let case = Case::new(case)?;
    let points = trade_off(
        &case.schematic,
        &case.emc,
        &case.context(),
        &x,
        &mut cancel::observer(),
        &mut |_, _| cancel::observer()(()),
    )
    .map_err(message)?;
    Ok(json!({
        "points": points,
        "notes": case.notes_on(None),
        "units": {
            "r_g_on, r_g_off": "Ω", "f_sw, f": "Hz", "level, limit": "dBµV (RMS)", "margin": "dB",
            "p_devices": "W", "t_j_max": "°C",
        },
    }))
}
