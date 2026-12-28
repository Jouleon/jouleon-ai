//! `radiated_emission`: estimate of the field strength of cables and loops, compared with limits.
//!
//! Only mapping: [`jouleon_io::emc::analyse_project_radiated`] checks the input, the core calculates.

use jouleon_core::circuit::Control;
use jouleon_core::emc::radiated::{
    AllowedCurrent, AntennaSetup, FieldStrength, Site, MAX_LENGTH, MIN_HEIGHT, MIN_LENGTH,
};
use jouleon_core::emc::{LimitLine, LimitPoint};
use jouleon_io::emc::{
    analyse_project_radiated, analyse_radiated, CalculatedCurrent, EmcSettings, RadiatedSettings,
    RadiatedSource, MAX_CURRENT_POINTS, MAX_SETUPS, MAX_SOURCES,
};
use jouleon_io::{Project, ProjectDocument, Study};
use jouleon_library::{builtin_radiated_limits, RadiatedLimit};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

pub(super) const DESCRIPTION: &str =
    "Radiated emission (EMC), estimate from 30 MHz to 300 MHz: field strength at an antenna in 1 m (bench of \
     component tests), 3 m or 10 m (test site) from the common-mode current of a cable or the current of a \
     small loop. For every source it gives the allowed current up to a limit (low = cautious), and with a \
     given current the field strength and the margins (limit - highest field, negative = above). No \
     schematic is needed, unless `circuit` takes the current from that of the project; this needs its \
     artificial network and real switching edges and can take minutes. Else the current comes from the user, e.g. from a current probe: total of all \
     conductors of the cable, RMS, the largest along it, read with 120 kHz bandwidth like the limits (a \
     smaller bandwidth reads too low); never invent one, leave it out and give the \
     allowed current instead. Leave out height, route and far_end if they are not known: the result is then \
     a band over all cases. Without sources the project's own settings are used. Limits hold only at \
     their own distance and are never converted to another one, because 1 m is not far field. The \
     estimate leaves out enclosure, shields and other cables and can be 10 dB or more away: pass the notes \
     on and never say that a limit is met or a test passed. Units: m, m², Hz, dBµA, dBµV/m, dB.";

/// Most limits in one call (count).
const MAX_LIMITS: usize = 8;
/// Most rows of a curve in the result (count).
const MAX_ROWS: usize = 100;

fn default_rows() -> usize {
    12
}

fn setup_schema(what: &str) -> Value {
    json!({ "type": "object", "description": what, "properties": {
        "distance": { "type": "number", "minimum": 0.5, "maximum": 30, "description": "Distance of the antenna in m, e.g. 1, 3 or 10" },
        "site": { "type": "string", "enum": ["bench", "test_site"], "description": "bench: equipment and cable over a metal table (UN R10, CISPR 25, 1 m); test_site: over a reflecting floor (3 m, 10 m)" }
    }, "required": ["distance", "site"] })
}

pub(super) fn input_schema(project: Value) -> Value {
    let positive = |d: &str| json!({ "type": "number", "exclusiveMinimum": 0, "description": d });
    let line = |d: &str| {
        json!({ "type": "array", "minItems": 2, "description": d,
            "items": { "type": "object", "properties": {
                "f": positive("Frequency in Hz"),
                "level": { "type": "number", "description": "Limit in dBµV/m" }
            }, "required": ["f", "level"] } })
    };
    let ids: Vec<_> = builtin_radiated_limits()
        .into_iter()
        .map(|l| l.id)
        .collect();
    json!({
        "type": "object",
        "properties": {
            "sources": {
                "type": "array", "minItems": 1, "maxItems": MAX_SOURCES,
                "description": "Cables and loops, each calculated for itself; default those of the project",
                "items": { "type": "object", "properties": {
                    "name": { "type": "string", "description": "Unique name, e.g. DC input" },
                    "type": { "type": "string", "enum": ["cable", "loop"], "description": "cable: straight cable with common-mode current; loop: small loop with differential-mode current" },
                    "length": { "type": "number", "minimum": MIN_LENGTH, "maximum": MAX_LENGTH, "description": "cable: length in m" },
                    "area": positive("loop: area in m²"),
                    "height": { "type": "number", "minimum": MIN_HEIGHT, "maximum": 4, "description": "Height above the floor or the bench plane in m; default 0.05 on a bench, 0.8 on a test site" },
                    "route": { "type": "string", "enum": ["horizontal", "down"], "description": "cable on a test site: horizontal or hanging down to the floor; leave out if not known" },
                    "far_end": { "type": "string", "enum": ["low", "open", "matched"], "description": "cable: far end earthed or with a low impedance, open, or matched; leave out if not known" },
                    "current": {
                        "type": "object",
                        "description": "Current of the source, if the user has one",
                        "properties": {
                            "detector": { "type": "string", "enum": ["peak", "quasi_peak", "average"], "description": "Detector of the readings", "default": "peak" },
                            "f": { "type": "array", "minItems": 1, "maxItems": MAX_CURRENT_POINTS, "description": "Frequencies, ascending", "items": positive("Frequency in Hz") },
                            "level": { "type": "array", "minItems": 1, "maxItems": MAX_CURRENT_POINTS, "description": "One level per frequency; straight lines over log f between them", "items": { "type": "number", "description": "Current (RMS) in dBµA" } }
                        },
                        "required": ["f", "level"]
                    },
                    "circuit": {
                        "type": "object",
                        "description": "Instead of current: calculate it from the circuit of the project, as readings of a CISPR 16 receiver with 120 kHz",
                        "properties": {
                            "from": { "type": "string", "enum": ["supply_cable", "element"], "description": "supply_cable: common-mode current of the cable between the artificial network and the converter, for one source of type cable; element: current of a part, for a loop" },
                            "element": { "type": "string", "description": "element: name of the part in the schematic, no switch or diode, e.g. the capacitor of the commutation loop" }
                        },
                        "required": ["from"]
                    }
                }, "required": ["name", "type"] }
            },
            "setups": {
                "type": "array", "minItems": 1, "maxItems": MAX_SETUPS,
                "description": "Antenna setups; default 1 m on a bench, 3 m and 10 m on a test site",
                "items": setup_schema("Distance and kind of the site")
            },
            "limits": {
                "type": "array", "maxItems": MAX_LIMITS,
                "items": { "type": "string", "enum": ids, "description": "Id of a built-in limit" },
                "description": "Built-in limits to compare with; which one applies is a question for the user"
            },
            "own_limits": {
                "type": "array", "maxItems": MAX_LIMITS,
                "description": "Limits given by the user, e.g. of CISPR 25; never from memory",
                "items": { "type": "object", "properties": {
                    "name": { "type": "string", "description": "Name of the limit" },
                    "setup": setup_schema("Distance and kind of the site that the limit belongs to"),
                    "quasi_peak": line("Quasi-peak limit; straight lines over log f, two points at one frequency are a step"),
                    "average": line("Average limit")
                }, "required": ["name", "setup"] }
            },
            "project": project,
            "max_rows": { "type": "integer", "minimum": 1, "maximum": MAX_ROWS, "description": "Rows of every curve in the result (count): the worst one of equal parts of the logarithmic frequency axis", "default": default_rows() }
        }
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LimitArgs {
    name: String,
    #[serde(deserialize_with = "one_setup")]
    setup: AntennaSetup,
    quasi_peak: Option<Vec<LimitPoint>>,
    average: Option<Vec<LimitPoint>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    sources: Option<Vec<Value>>,
    setups: Option<Vec<SetupArgs>>,
    limits: Option<Vec<String>>,
    #[serde(default)]
    own_limits: Vec<LimitArgs>,
    project: Option<Value>,
    #[serde(default = "default_rows")]
    max_rows: usize,
}

/// [`AntennaSetup`] without keys that would silently be ignored.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SetupArgs {
    distance: f64,
    site: Site,
}

impl From<SetupArgs> for AntennaSetup {
    fn from(s: SetupArgs) -> Self {
        Self {
            distance: s.distance,
            site: s.site,
        }
    }
}

fn one_setup<'de, D: serde::Deserializer<'de>>(d: D) -> Result<AntennaSetup, D::Error> {
    SetupArgs::deserialize(d).map(Into::into)
}

/// A source, without keys that would silently be ignored.
fn source(v: &Value) -> Result<RadiatedSource, String> {
    let o = v.as_object().ok_or("sources: every source is an object")?;
    let kind = o.get("type").and_then(Value::as_str);
    let own: &[&str] = match kind {
        Some("cable") => &["length", "route", "far_end"],
        Some("loop") => &["area"],
        _ => return Err("sources: type must be cable or loop".into()),
    };
    let common = ["name", "type", "height", "current", "circuit"];
    if let Some(k) = o
        .keys()
        .find(|k| !common.contains(&k.as_str()) && !own.contains(&k.as_str()))
    {
        return Err(format!(
            "sources: a {} has no \"{k}\"",
            kind.unwrap_or("source")
        ));
    }
    let current = o.get("current").and_then(Value::as_object);
    if let Some(k) = current
        .into_iter()
        .flat_map(|c| c.keys())
        .find(|k| !["detector", "f", "level"].contains(&k.as_str()))
    {
        return Err(format!("sources: a current has no \"{k}\""));
    }
    let circuit = o.get("circuit").and_then(Value::as_object);
    let element = circuit.is_some_and(|c| c.get("from").is_some_and(|f| f == "element"));
    if let Some(k) = circuit
        .into_iter()
        .flat_map(|c| c.keys())
        .find(|k| *k != "from" && !(element && *k == "element"))
    {
        return Err(format!("sources: this circuit has no \"{k}\""));
    }
    serde_json::from_value(v.clone()).map_err(|e| format!("sources: {e}"))
}

/// Whether `args` need the open project: no sources, or a current from its circuit.
pub(super) fn needs_project(args: &Value) -> bool {
    match args.get("sources") {
        None | Some(Value::Null) => true,
        Some(s) => s.as_array().is_some_and(|s| {
            s.iter()
                .any(|s| s.get("circuit").is_some_and(|c| !c.is_null()))
        }),
    }
}

fn read_project(p: &Value) -> Result<Project, String> {
    let doc = ProjectDocument::from_json(&p.to_string()).map_err(|e| e.to_string())?;
    Ok(doc.project)
}

/// The EMC settings of `p`.
fn emc_settings(p: &Project) -> Option<&EmcSettings> {
    match &p.study {
        Study::Circuit { analysis, .. } => analysis.emc.as_ref(),
        _ => None,
    }
}

/// The row with the largest `weight` of each of `n` equal parts of the logarithmic frequency axis.
fn rows<T: Serialize>(
    points: Vec<T>,
    n: usize,
    f: impl Fn(&T) -> f64,
    weight: impl Fn(&T) -> f64,
) -> Vec<T> {
    let (Some(first), Some(last)) = (points.first().map(&f), points.last().map(&f)) else {
        return points;
    };
    let mut best: Vec<Option<T>> = (0..n).map(|_| None).collect();
    for p in points {
        let x = (f(&p) / first).ln() / (last / first).ln().max(f64::MIN_POSITIVE);
        let b = &mut best[((x * n as f64) as usize).min(n - 1)];
        if b.as_ref().is_none_or(|old| weight(&p) > weight(old)) {
            *b = Some(p);
        }
    }
    best.into_iter().flatten().collect()
}

fn curve_rows(f: &[f64], low: &[f64], high: &[f64], n: usize) -> Value {
    let points = f.iter().zip(low).zip(high).map(|((&f, &l), &h)| [f, l, h]);
    let kept = rows(points.collect(), n, |p| p[0], |p| p[2]);
    kept.iter()
        .map(|[f, l, h]| json!({ "f": f, "low": l, "high": h }))
        .collect()
}

/// The rows of a calculated current with the highest peak readings.
fn current_rows(c: &CalculatedCurrent, n: usize) -> Value {
    let r = &c.readings;
    let points = (0..c.f.len()).map(|k| [c.f[k], r.peak[k], r.quasi_peak[k], r.average[k]]);
    rows(points.collect(), n, |p| p[0], |p| p[1])
        .iter()
        .map(|[f, p, q, a]| json!({ "f": f, "peak": p, "quasi_peak": q, "average": a }))
        .collect()
}

/// `radiated_emission`: `{setups: [{distance, site, limits, sources: [{source, field_per_current, allowed,
/// field, margins}]}], notes, units}`; with a current from the circuit also `calculated_current` and
/// `average_field` of a source.
pub(super) fn radiated_emission(args: &Value) -> Result<Value, String> {
    let (a, _): (Args, _) = super::emission::split(
        args,
        &[
            "sources",
            "setups",
            "limits",
            "own_limits",
            "project",
            "max_rows",
        ],
    )
    .and_then(
        |(a, rest)| match rest.as_object().and_then(|r| r.keys().next()) {
            Some(k) => Err(format!("unknown field `{k}`")),
            None => Ok((a, rest)),
        },
    )?;
    if !(1..=MAX_ROWS).contains(&a.max_rows) {
        return Err(format!("max_rows must be 1 to {MAX_ROWS}"));
    }
    if a.own_limits.len() > MAX_LIMITS || a.limits.as_ref().is_some_and(|l| l.len() > MAX_LIMITS) {
        return Err(format!("at most {MAX_LIMITS} limits"));
    }
    let mut notes = Vec::new();
    let sources: Option<Vec<RadiatedSource>> = match &a.sources {
        Some(s) => Some(s.iter().map(source).collect::<Result<_, _>>()?),
        None => None,
    };
    let from_circuit = args.get("sources").is_some_and(|_| needs_project(args));
    let project = match &a.project {
        Some(p) if a.sources.is_none() || from_circuit => Some(read_project(p)?),
        None if from_circuit => {
            return Err("a current from the circuit needs a project with this circuit".into())
        }
        _ => None,
    };
    let own = project.as_ref().and_then(emc_settings);
    let mut settings = match (sources, &a.project) {
        (Some(sources), p) => {
            if p.is_some() && project.is_none() {
                notes.push("project was ignored, because sources were given".to_string());
            }
            RadiatedSettings {
                sources,
                ..Default::default()
            }
        }
        (None, Some(_)) => own
            .and_then(|e| e.radiated.clone())
            .ok_or("the project has no estimate of the radiated emission: give sources")?,
        (None, None) => return Err("give sources or a project with an estimate".into()),
    };
    if let Some(s) = a.setups {
        settings.setups = s.into_iter().map(Into::into).collect();
    }
    if let Some(l) = a.limits {
        settings.limits = l;
    }
    for (k, l) in a.own_limits.into_iter().enumerate() {
        let line = |p: Option<Vec<LimitPoint>>| p.map(|points| LimitLine { points });
        settings.own_limits.push(RadiatedLimit {
            id: format!("own-{}", k + 1),
            name: l.name,
            setup: l.setup,
            quasi_peak: line(l.quasi_peak),
            average: line(l.average),
            note: String::new(),
            source: None,
        });
    }
    let r = match &project {
        Some(p) => {
            let emc = EmcSettings {
                radiated: Some(settings),
                ..own.cloned().unwrap_or_default()
            };
            analyse_project_radiated(p, Some(&emc), &mut |_| Control::Continue)
                .map_err(|e| e.to_string())?
        }
        None => analyse_radiated(&settings)?,
    };
    notes.extend(r.notes.iter().map(ToString::to_string));
    notes.extend(r.circuit_notes.iter().map(ToString::to_string));
    let n = a.max_rows;
    let setups: Vec<Value> = r
        .setups
        .iter()
        .map(|s| {
            let sources = s.sources.iter().map(|x| {
                let allowed = x.allowed.iter().map(|l| {
                    let worst = |p: &AllowedCurrent| -p.low;
                    json!({ "limit": l.limit, "detector": l.detector, "smallest": l.smallest(),
                            "rows": rows(l.points.clone(), n, |p| p.f, worst) })
                });
                let field = |f: &FieldStrength| curve_rows(&f.f, &f.low, &f.high, n);
                let t = &x.transfer;
                let mut out = json!({
                    "source": x.source,
                    "field_per_current": curve_rows(&t.f, &t.low, &t.high, n),
                    "allowed_current": allowed.collect::<Vec<_>>(),
                    "field": x.field.as_ref().map(field),
                    "margins": x.margins.iter().map(|m| json!({
                        "limit": m.limit, "detector": m.detector, "worst": m.worst,
                    })).collect::<Vec<_>>(),
                });
                if let Some(c) = &x.calculated {
                    out["calculated_current"] = current_rows(c, n);
                }
                // `field` is that of the quasi-peak readings.
                if let Some(f) = &x.average_field {
                    out["average_field"] = field(f);
                }
                out
            });
            json!({
                "distance": s.setup.distance, "site": s.setup.site,
                "limits": s.limits.iter().map(|l| json!({
                    "id": l.id, "name": l.name, "note": l.note, "source": l.source,
                })).collect::<Vec<_>>(),
                "sources": sources.collect::<Vec<_>>(),
            })
        })
        .collect();
    Ok(json!({
        "setups": setups,
        "notes": notes,
        "units": {
            "distance": "m", "f": "Hz",
            "field_per_current": "dB(Ω/m), field in dBµV/m minus current in dBµA",
            "allowed_current, calculated_current": "dBµA (RMS)",
            "field, average_field, level, limit": "dBµV/m (RMS)",
            "margin": "dB",
        },
    }))
}
