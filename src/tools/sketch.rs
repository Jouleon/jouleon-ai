//! `propose_schematic`: a circuit read from a drawing by a language model → an unconfirmed
//! schematic (jouleon/jouleon#408).
//!
//! Only mapping: the arguments become a [`SketchDraft`]; pins, nets, values, open questions, the
//! placed schematic and the recognised converters are `jouleon_io::sketch` and
//! `jouleon_io::recognise_templates`. The model says what it sees; it decides nothing for the
//! user and writes nothing.

use jouleon_io::schematic::{pin_offsets, transformer_pin_offsets, SymbolKind};
use jouleon_io::sketch::{
    review, DraftPart, PinRef, Rect, Side, SketchDraft, MAX_ENTRIES, MAX_PARTS,
};
use std::collections::BTreeSet;

use serde::Deserialize;
use serde_json::{json, Value};

/// Tool name.
pub(crate) const NAME: &str = "propose_schematic";

/// Tool description.
pub(super) const DESCRIPTION: &str =
    "Turn a circuit you see in a picture (hand-drawn or printed) into a schematic proposal. Give \
     every symbol with its box in the picture, its kind, the writing next to it exactly as \
     written, and the connections you see. Report what is drawn: never complete, correct or guess \
     a part, a value or a connection; leave out what you cannot read, use kind unknown for a \
     symbol that has no kind here. Returns the parts with their values in SI units (value_source \
     read or default: default is only a starting value), the nets, issues (level question: ask the \
     user, then call again with the answer), the placed schematic (*.jsch.json object for \
     schematic_to_netlist and schematic_simulate) and templates (converters such as buck or boost \
     that the circuit matches, with differences). Nothing is saved: the user has to compare the \
     result with the drawing. Coordinates: px of the picture, origin at the top left, x to the \
     right, y downwards.";

/// Note returned with every result.
const NOTE: &str = "read from a picture and not confirmed: the user compares parts, values and \
                    connections with the drawing; not saved";

/// Largest side of a picture, px.
const MAX_PICTURE: u32 = 100_000;

/// Kind for a symbol without a counterpart in Jouleon.
const UNKNOWN: &str = "unknown";

fn kind_name(kind: SymbolKind) -> String {
    serde_json::to_value(kind)
        .ok()
        .and_then(|v| v.as_str().map(String::from))
        .unwrap_or_default()
}

/// The kinds of a drawn circuit. A thermal network is added in the schematic editor: its resistances look
/// like the electrical ones.
fn drawn_kinds() -> impl Iterator<Item = SymbolKind> {
    SymbolKind::ALL.into_iter().filter(|k| !k.is_thermal())
}

/// The pin names of every kind, for the description of `nets`.
fn pin_table() -> String {
    // Kinds with the same pins share an entry.
    let mut rows: Vec<(Vec<&str>, Vec<String>)> = Vec::new();
    for kind in drawn_kinds() {
        if kind == SymbolKind::Transformer {
            continue;
        }
        let pins: Vec<&str> = pin_offsets(kind).iter().map(|p| p.name).collect();
        match rows.iter_mut().find(|r| r.0 == pins) {
            Some(r) => r.1.push(kind_name(kind)),
            None => rows.push((pins, vec![kind_name(kind)])),
        }
    }
    let rows: Vec<String> = rows
        .iter()
        .map(|(pins, kinds)| format!("{}: {}", kinds.join(", "), pins.join(" ")))
        .collect();
    format!(
        "{}; transformer: a1 b1 a2 b2 (a3 b3, a4 b4), windings counted from left to right, then \
         from top to bottom, a = dotted end, without dots the upper end",
        rows.join("; ")
    )
}

/// JSON schema of the tool input.
pub(super) fn input_schema() -> Value {
    let mut kinds: Vec<String> = drawn_kinds().map(kind_name).collect();
    kinds.push(UNKNOWN.into());
    let area = |what: &str| {
        json!({
            "type": "array",
            "description": what,
            "items": { "type": "number", "description": "Edge in px (a count of pixels)" },
            "minItems": 4,
            "maxItems": 4
        })
    };
    json!({
        "type": "object",
        "properties": {
            "title": { "type": "string", "description": "Title written on the drawing, if any" },
            "image_width": { "type": "integer", "minimum": 1, "description": "Width of the picture the boxes refer to in px (a count of pixels)" },
            "image_height": { "type": "integer", "minimum": 1, "description": "Height of that picture in px (a count of pixels)" },
            "parts": {
                "type": "array",
                "maxItems": MAX_PARTS,
                "description": "Every symbol of the circuit, also ground symbols (each one) and terminals or named wire ends (net_label)",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "description": "Name as written (R1, Lb); number the parts without a name (C1, C2, GND1). Every name once" },
                        "kind": { "type": "string", "enum": kinds, "description": "Kind of symbol. mosfet also for a drawn transistor with body diode; switch for a plain switch; voltage_source also for a battery or an input marked with a voltage between two terminals" },
                        "box": area("Tight box around the symbol without its leads and without its writing: [left, top, right, bottom]"),
                        "first_pin": { "type": "string", "enum": ["top", "right", "bottom", "left"], "description": "Side of the box with the first pin: + of a source, anode of a diode, drain, collector, the tail of a current arrow, the output of an amplifier. Leave out if the drawing does not show it" },
                        "dots_reversed": { "type": "array", "items": { "type": "boolean" }, "description": "transformer with drawn dots only: per winding true if the dot is at the lower (or right) end" },
                        "text": { "type": "string", "description": "Value or type exactly as written (4k7, 10 µF, 10:1, C3M0075120K), for net_label its name; after a question also the value the user told you. Leave out if nothing is written" },
                        "looks_like": { "type": "string", "description": "What an unknown symbol looks like, e.g. relay" },
                        "confidence": { "type": "number", "minimum": 0, "maximum": 1, "description": "How sure you are of kind and text, a ratio from 0 to 1" }
                    },
                    "required": ["name", "kind", "box"]
                }
            },
            "texts": {
                "type": "array",
                "description": "Boxes around all writing (names, values, notes), so that it is not taken for wires",
                "items": area("Box around one piece of writing: [left, top, right, bottom]")
            },
            "nets": {
                "type": "array",
                "description": format!("Connections as drawn: one list per net with every pin on it as \"part.pin\", e.g. [\"V1.plus\", \"M1.drain\"]. Crossing wires without a dot are not connected. The gate of a transistor is no pin. Pins: {}", pin_table()),
                "items": { "type": "array", "items": { "type": "string" } }
            },
            "ground": { "type": "string", "description": "Only after the user named the reference of a drawing without a ground symbol: a pin on it as \"part.pin\"" }
        },
        "required": ["image_width", "image_height", "parts", "nets"]
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PartArg {
    name: String,
    kind: String,
    #[serde(rename = "box")]
    area: [f32; 4],
    #[serde(default)]
    first_pin: Option<Side>,
    #[serde(default)]
    dots_reversed: Vec<bool>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    looks_like: Option<String>,
    #[serde(default)]
    confidence: Option<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    #[serde(default)]
    title: Option<String>,
    image_width: f64,
    image_height: f64,
    parts: Vec<Value>,
    #[serde(default)]
    texts: Vec<[f32; 4]>,
    nets: Vec<Vec<String>>,
    #[serde(default)]
    ground: Option<String>,
}

/// `v` without entries that are null: models write them for what they leave out.
fn without_null(v: &Value) -> Value {
    match v {
        Value::Object(m) => m
            .iter()
            .filter(|(_, v)| !v.is_null())
            .map(|(k, v)| (k.clone(), without_null(v)))
            .collect(),
        Value::Array(a) => a.iter().map(without_null).collect(),
        v => v.clone(),
    }
}

fn rect(b: [f32; 4]) -> Rect {
    Rect::new(b[0], b[1], b[2], b[3])
}

/// Pin names of a part; empty for an unknown symbol.
fn pins_of(part: &DraftPart) -> Vec<&'static str> {
    match part.kind {
        // The number of windings follows from the drawing.
        Some(SymbolKind::Transformer) => {
            transformer_pin_offsets(4).iter().map(|p| p.name).collect()
        }
        Some(k) => pin_offsets(k).iter().map(|p| p.name).collect(),
        None => Vec::new(),
    }
}

/// `"part.pin"` as a reference to a pin that exists; `None` for a pin of an unknown symbol, which
/// is left out of the schematic.
fn pin_ref(text: &str, parts: &[DraftPart]) -> Result<Option<PinRef>, String> {
    let bad = |why: String| format!("nets: \"{text}\": {why}");
    // A part name may hold a dot itself (`C1.2`).
    let (part, pin) = text
        .rsplit_once('.')
        .ok_or_else(|| bad("expected \"part.pin\"".into()))?;
    let (part, pin) = (part.trim(), pin.trim());
    let p = parts
        .iter()
        .find(|p| p.name == part)
        .ok_or_else(|| bad(format!("no part is named \"{part}\"")))?;
    if p.kind.is_none() {
        return Ok(None);
    }
    let pins = pins_of(p);
    if !pins.contains(&pin) {
        return Err(bad(format!("the pins of {part} are {}", pins.join(", "))));
    }
    Ok(Some(PinRef {
        part: part.into(),
        pin: pin.into(),
    }))
}

/// The draft described by the arguments of `propose_schematic`, and the title.
///
/// Only what the picture shows goes into the draft: decisions of the user (accepted issues, closed
/// gaps, crossings, entered values) have no argument.
///
/// Errors name the argument, so that a model can correct its call.
pub(crate) fn draft(args: &Value) -> Result<(SketchDraft, String), String> {
    let a: Args = serde_json::from_value(without_null(args))
        .map_err(|e| format!("invalid arguments: {e}"))?;
    let px = |name: &str, v: f64| {
        let ok = (1.0..=f64::from(MAX_PICTURE)).contains(&v);
        ok.then(|| v.round() as u32)
            .ok_or_else(|| format!("{name} must be 1 to {MAX_PICTURE} px"))
    };
    let (width, height) = (
        px("image_width", a.image_width)?,
        px("image_height", a.image_height)?,
    );
    // Before the work, not after it.
    let pins: usize = a.nets.iter().map(Vec::len).sum();
    for (name, n, most) in [
        ("parts", a.parts.len(), MAX_PARTS),
        ("texts", a.texts.len(), MAX_ENTRIES),
        ("nets", a.nets.len().max(pins), MAX_ENTRIES),
    ] {
        if n > most {
            return Err(format!("{name}: {n} entries, at most {most} are possible"));
        }
    }
    let mut d = SketchDraft::default();
    (d.width, d.height) = (width, height);
    let (w, h) = (width as f32, height as f32);
    // A box may stick out a little; one that lies elsewhere means another scale.
    let inside = |b: &[f32; 4]| {
        b.iter().all(|v| v.is_finite())
            && b[0] <= b[2]
            && b[1] <= b[3]
            && b[0] >= -0.02 * w
            && b[1] >= -0.02 * h
            && b[2] <= 1.02 * w
            && b[3] <= 1.02 * h
    };
    for (i, p) in a.parts.into_iter().enumerate() {
        let name = p["name"].as_str().unwrap_or("without a name").to_string();
        let p: PartArg = serde_json::from_value(p)
            .map_err(|e| format!("parts: entry {} ({name}): {e}", i + 1))?;
        if !inside(&p.area) {
            return Err(format!(
                "parts: the box of {} must be [left, top, right, bottom] in px inside {} x {}",
                p.name, width, height
            ));
        }
        let kind = if p.kind == UNKNOWN {
            None
        } else {
            let kind = serde_json::from_value(json!(p.kind));
            Some(kind.map_err(|_| format!("parts: {}: unknown kind \"{}\"", p.name, p.kind))?)
        };
        let mut part = DraftPart::new(p.name.trim(), kind, rect(p.area));
        part.first_pin = p.first_pin;
        part.dots_reversed = p.dots_reversed;
        part.text = p.text.filter(|t| !t.trim().is_empty());
        part.label = p.looks_like.filter(|t| !t.trim().is_empty());
        part.confidence = p.confidence.map(|c| c.clamp(0.0, 1.0));
        d.parts.push(part);
    }
    if let Some(b) = a.texts.iter().find(|b| !inside(b)) {
        return Err(format!(
            "texts: {b:?} must be [left, top, right, bottom] in px inside {} x {}",
            width, height
        ));
    }
    d.texts = a.texts.into_iter().map(rect).collect();
    let mut seen = BTreeSet::new();
    for net in &a.nets {
        let mut pins = Vec::with_capacity(net.len());
        for p in net {
            if let Some(r) = pin_ref(p, &d.parts)? {
                // Joining the two lists would be a correction nobody sees.
                if !seen.insert(r.clone()) {
                    return Err(format!(
                        "nets: \"{p}\" is listed twice; a pin is on one net, and one list holds \
                         all pins of a net"
                    ));
                }
                pins.push(r);
            }
        }
        if !pins.is_empty() {
            d.read_nets.push(pins);
        }
    }
    if let Some(g) = &a.ground {
        d.ground = pin_ref(g, &d.parts).map_err(|e| e.replacen("nets", "ground", 1))?;
    }
    // The limits of a draft file hold for a call, too.
    let text = serde_json::to_string(&d).map_err(|e| e.to_string())?;
    let d = SketchDraft::from_json(&text).map_err(|e| e.to_string())?;
    Ok((d, a.title.unwrap_or_default()))
}

/// `propose_schematic`: returns `{status: "unconfirmed", saved: false, note, parts, nets, issues,
/// questions, schematic, templates}`. Errors name the argument that cannot be used.
pub(super) fn propose_schematic(args: &Value) -> Result<Value, String> {
    let (draft, title) = draft(args)?;
    // On another net it would connect that net to the drawn ground, which nobody drew; on the
    // same net it says nothing new.
    if let (Some(g), Some(s)) = (
        &draft.ground,
        draft
            .parts
            .iter()
            .find(|p| p.kind == Some(SymbolKind::Ground)),
    ) {
        return Err(format!(
            "ground: {}.{} cannot be the reference, the drawing has the ground symbol {}",
            g.part, g.pin, s.name
        ));
    }
    let r = review(&draft, None);
    let schematic = r.to_schematic(title.trim());
    // The file text, as the schematic tools and the editor take it.
    let file: Value = serde_json::from_str(&schematic.to_json()).map_err(|e| e.to_string())?;
    let templates =
        jouleon_io::recognise_templates(&schematic, &|part, parameter| r.assumed(part, parameter));
    let parts: Vec<Value> = r
        .parts
        .iter()
        .map(|p| {
            json!({
                "name": p.name,
                "kind": p.kind,
                "value": p.value,
                "unit": p.unit,
                "value_source": p.value_source,
            })
        })
        .collect();
    let nets: Vec<Value> = r
        .nets
        .iter()
        .map(|n| {
            let pins: Vec<String> = n
                .pins
                .iter()
                .map(|p| format!("{}.{}", p.part, p.pin))
                .collect();
            json!({ "name": n.name, "pins": pins })
        })
        .collect();
    let mut issues: Vec<Value> = r
        .issues
        .iter()
        .map(|i| {
            json!({
                "code": i.code,
                "level": i.level,
                "message": i.message,
                "part": i.part,
            })
        })
        .collect();
    if let Some(g) = &draft.ground {
        issues.push(json!({
            "code": "ground_given",
            "level": "info",
            "message": format!("{}.{} is the reference because the call says so, not the drawing", g.part, g.pin),
            "part": g.part,
        }));
    }
    Ok(json!({
        "status": "unconfirmed",
        "saved": false,
        "note": NOTE,
        "parts": parts,
        "nets": nets,
        "issues": issues,
        "questions": r.questions(),
        "schematic": file,
        "templates": templates,
    }))
}
