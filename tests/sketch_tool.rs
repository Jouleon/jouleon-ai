//! `propose_schematic` through `tools::call`: circuits as a model reports them from a picture.
//! Expected nets and converters follow from the drawings described here, by hand.

use jouleon_ai::tools::call;
use serde_json::{json, Value};

/// A buck converter with a MOSFET and a diode, 1000 x 600 px.
fn buck() -> Value {
    json!({
        "title": "Buck",
        "image_width": 1000,
        "image_height": 600,
        "parts": [
            { "name": "V1", "kind": "voltage_source", "box": [80, 250, 140, 330], "first_pin": "top", "text": "48V", "confidence": 0.9 },
            { "name": "Q1", "kind": "mosfet", "box": [250, 80, 330, 140], "first_pin": "left", "text": "C3M0075120K" },
            { "name": "D1", "kind": "diode", "box": [400, 250, 450, 320], "first_pin": "bottom" },
            { "name": "L1", "kind": "inductor", "box": [520, 90, 640, 130], "text": "47 µH" },
            { "name": "C1", "kind": "capacitor", "box": [700, 260, 760, 300], "text": "100u" },
            { "name": "R1", "kind": "resistor", "box": [860, 240, 900, 330], "text": "2R4" },
            { "name": "GND1", "kind": "ground", "box": [400, 520, 450, 560] }
        ],
        "texts": [[150, 270, 200, 300]],
        "nets": [
            ["V1.plus", "Q1.drain"],
            ["Q1.source", "D1.cathode", "L1.a"],
            ["L1.b", "C1.a", "R1.a"],
            ["V1.minus", "D1.anode", "C1.b", "R1.b", "GND1.gnd"]
        ]
    })
}

fn propose(args: &Value) -> Value {
    call("propose_schematic", args).unwrap()
}

fn error(args: &Value) -> String {
    call("propose_schematic", args).unwrap_err()
}

fn codes(r: &Value) -> Vec<&str> {
    let issues = r["issues"].as_array().unwrap();
    issues.iter().filter_map(|i| i["code"].as_str()).collect()
}

#[test]
fn a_drawn_buck_becomes_a_schematic_and_is_recognised() {
    let r = propose(&buck());
    assert_eq!(r["status"], "unconfirmed");
    assert_eq!(r["saved"], false);
    let part = |name: &str| {
        let parts = r["parts"].as_array().unwrap();
        parts.iter().find(|p| p["name"] == name).unwrap().clone()
    };
    let close = |v: &Value, want: f64| (v.as_f64().unwrap() / want - 1.0).abs() < 1e-9;
    assert!(close(&part("V1")["value"], 48.0));
    assert!(close(&part("L1")["value"], 47e-6));
    assert!(close(&part("C1")["value"], 100e-6));
    assert!(close(&part("R1")["value"], 2.4));
    assert_eq!(part("L1")["unit"], "H");
    assert_eq!(part("L1")["value_source"], "read");
    // The type name is not looked up.
    assert_eq!(part("Q1")["value_source"], "default");

    let nets = r["nets"].as_array().unwrap();
    assert_eq!(nets.len(), 4);
    let ground = nets.iter().find(|n| n["name"] == "0").unwrap();
    let mut pins: Vec<&str> = ground["pins"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p.as_str().unwrap())
        .collect();
    pins.sort_unstable();
    assert_eq!(pins, ["C1.b", "D1.anode", "GND1.gnd", "R1.b", "V1.minus"]);

    assert!(codes(&r).contains(&"unchecked"));
    assert!(codes(&r).contains(&"starting_parameters"));
    let templates = r["templates"].as_array().unwrap();
    assert_eq!(templates[0]["topology"], "buck");
    assert_eq!(templates[0]["differences"], json!([]));

    // The schematic is one that the schematic tools take: three nodes besides ground.
    let n = call(
        "schematic_to_netlist",
        &json!({ "schematic": r["schematic"] }),
    )
    .unwrap();
    assert_eq!(n["title"], "Buck");
    // Ground is not listed.
    assert_eq!(n["nodes"].as_array().unwrap().len(), 3, "{}", n["nodes"]);
}

#[test]
fn what_is_missing_becomes_a_question_and_nothing_is_filled_in() {
    let mut a = buck();
    // No ground, no value at the inductor, an unreadable one at the capacitor.
    a["parts"].as_array_mut().unwrap().pop();
    a["parts"][3].as_object_mut().unwrap().remove("text");
    a["parts"][4]["text"] = json!("10 ?F");
    a["nets"][3].as_array_mut().unwrap().pop();
    let r = propose(&a);
    let c = codes(&r);
    assert!(c.contains(&"no_ground"), "{c:?}");
    assert!(c.contains(&"value_missing"), "{c:?}");
    assert!(c.contains(&"value_unreadable"), "{c:?}");
    assert_eq!(r["parts"][3]["value_source"], "default");

    // The user names the reference; the result says where it comes from.
    a["ground"] = json!("V1.minus");
    let r = propose(&a);
    assert!(!codes(&r).contains(&"no_ground") && codes(&r).contains(&"ground_given"));

    // With a drawn ground symbol it would join two nets that nobody connected.
    let mut b = buck();
    b["ground"] = json!("V1.plus");
    let e = call("propose_schematic", &b).unwrap_err().to_string();
    assert!(e.contains("GND1"), "{e}");
}

#[test]
fn an_unknown_symbol_is_left_out_and_named() {
    let mut a = buck();
    a["parts"].as_array_mut().unwrap().push(json!({
        "name": "K1", "kind": "unknown", "looks_like": "relay", "box": [700, 80, 760, 130]
    }));
    a["nets"][2].as_array_mut().unwrap().push(json!("K1.1"));
    let r = propose(&a);
    let i = r["issues"].as_array().unwrap();
    let unknown = i.iter().find(|i| i["code"] == "unknown_part").unwrap();
    assert!(unknown["message"].as_str().unwrap().contains("relay"));
    assert!(!r["schematic"].to_string().contains("K1"));
}

#[test]
fn a_transformer_takes_as_many_windings_as_are_connected() {
    let r = propose(&json!({
        "image_width": 800, "image_height": 600,
        "parts": [
            { "name": "V1", "kind": "voltage_source", "box": [80, 250, 140, 330], "first_pin": "top", "text": "10 V" },
            { "name": "T1", "kind": "transformer", "box": [300, 200, 400, 380], "text": "2:1" },
            { "name": "R1", "kind": "resistor", "box": [600, 240, 640, 330], "text": "1k" },
            { "name": "GND1", "kind": "ground", "box": [90, 500, 130, 530] },
            { "name": "GND2", "kind": "ground", "box": [600, 500, 640, 530] }
        ],
        "nets": [["V1.plus", "T1.a1"], ["V1.minus", "T1.b1", "GND1.gnd"],
                 ["T1.a2", "R1.a"], ["T1.b2", "R1.b", "GND2.gnd"]]
    }));
    let symbols = r["schematic"]["symbols"].as_array().unwrap();
    let t = symbols.iter().find(|s| s["name"] == "T1").unwrap();
    assert_eq!(t["params"]["windings"].as_array().unwrap().len(), 2);
    assert!(!codes(&r).contains(&"windings"), "{r}");
}

#[test]
fn a_call_that_does_not_fit_names_the_reason() {
    let with = |path: &str, v: Value| {
        let mut a = buck();
        *a.pointer_mut(path).unwrap() = v;
        error(&a)
    };
    assert!(with("/nets/0/0", json!("V9.plus")).contains("no part is named \"V9\""));
    assert!(with("/nets/0/0", json!("V1.a")).contains("the pins of V1 are plus, minus"));
    assert!(with("/nets/0/0", json!("V1")).contains("part.pin"));
    assert!(with("/parts/0/kind", json!("battery")).contains("unknown kind \"battery\""));
    assert!(with("/parts/0/box", json!([80, 250, 1400, 330])).contains("box of V1"));
    assert!(with("/parts/0/box", json!([140, 250, 80, 330])).contains("box of V1"));
    assert!(with("/texts/0", json!([0, 0, 1, 9999])).contains("texts"));
    assert!(with("/image_width", json!(0)).contains("image_width must be 1 to"));
    // The part and the argument are named.
    let e = with("/parts/4/box", json!([1, 2, 3]));
    assert!(e.contains("entry 5 (C1)") && e.contains("length 3"), "{e}");
    // Two lists with the same pin contradict each other; they are not joined.
    assert!(with("/nets/0/1", json!("D1.cathode")).contains("\"D1.cathode\" is listed twice"));
    assert!(with("/nets/0", json!(vec!["V1.plus"; 5001])).contains("at most 5000"));
    let mut a = buck();
    a["accepted"] = json!(["unchecked:"]);
    assert!(error(&a).contains("accepted"), "decisions are the user's");
    a = buck();
    a["ground"] = json!("V1.x");
    assert!(error(&a).starts_with("ground:"));
    let part = buck()["parts"][1].clone();
    a = buck();
    a["parts"] = json!(vec![part; 301]);
    a["nets"] = json!([]);
    assert!(error(&a).contains("at most 300"), "{}", error(&a));
}

#[test]
fn what_the_model_is_not_sure_of_is_an_issue() {
    let mut a = buck();
    a["parts"][1]["confidence"] = json!(0.4);
    let r = propose(&a);
    let issues = r["issues"].as_array().unwrap();
    let unsure: Vec<_> = issues.iter().filter(|i| i["code"] == "unsure").collect();
    assert_eq!(unsure.len(), 1);
    assert_eq!(unsure[0]["part"], "Q1");
}

/// Models write null for what they leave out and sizes with a decimal point.
#[test]
fn null_is_left_out() {
    let mut a = buck();
    a["texts"] = json!(null);
    a["title"] = json!(null);
    a["parts"][0]["dots_reversed"] = json!(null);
    a["image_width"] = json!(1000.0);
    assert_eq!(propose(&a)["parts"], propose(&buck())["parts"]);
}
