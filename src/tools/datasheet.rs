//! `propose_component`: values read from a datasheet by the assistant → an unconfirmed
//! [`DatasheetCandidate`] (P6-LIB-01).
//!
//! Only mapping: the arguments are deserialised into [`ProposalInput`] and checked and converted
//! by [`jouleon_library::datasheet::propose`] (keys, units, plausible ranges, page and quote).
//! The tool never writes to any library: the candidate goes to the import dialog, where the
//! user confirms every value against the datasheet (AGENTS.md rule 9).

use jouleon_library::datasheet::{propose, DatasheetCandidate, FieldKey, ProposalInput};
use serde_json::{json, Value};

/// Tool description.
pub(super) const DESCRIPTION: &str =
    "Propose a component from values you read in a datasheet. Give every value exactly as \
     printed with its unit, the 1-based page and the quoted line; never estimate or fill in a \
     value that the datasheet does not print (leave the key out instead). The tool checks keys, \
     units (SI prefixes: mΩ, nC, µJ/uJ, mJ, K/W, °C/W, …) and plausible ranges, converts to SI \
     (V, A, Ω, C, J, K/W, °C, s, 1/K, V/K) and returns the candidate with every value unconfirmed \
     plus a checklist of the values still needed. It does not save anything: the user confirms \
     the values in the import dialog. Keys: ratings v_ds_max / v_ces_max, i_d_nom / i_c_nom; \
     r_ds_on_25 (T_j = 25 °C, typ), r_ds_on_hot; v_ce_sat, q_g, v_f, q_rr; e_on, e_off, e_ts, \
     e_rec and their test point e_test_current, e_test_voltage, e_test_t_j, e_test_r_g; r_th_jc, \
     r_th_jc_diode; model parameters that need a fit by the user (r_ds_on_tc, tau_th_jc, \
     igbt_v_ce0, …) only if the datasheet prints them.";

/// Note returned with every result.
const NOTE: &str = "requires confirmation by the user in the import dialog; not saved";

/// JSON schema of the tool input.
pub(super) fn input_schema() -> Value {
    let keys: Vec<String> = FieldKey::all().map(|k| k.as_str()).collect();
    json!({
        "type": "object",
        "properties": {
            "device_kind": { "type": "string", "enum": ["mosfet", "igbt"], "description": "mosfet (Si/SiC MOSFET, GaN HEMT) or igbt (IGBT with antiparallel diode)" },
            "part_number": { "type": "string", "description": "Part number as printed" },
            "manufacturer": { "type": "string", "description": "Manufacturer as printed" },
            "document_title": { "type": "string", "description": "Datasheet title as printed" },
            "document_number": { "type": "string", "description": "Manufacturer document number, if printed" },
            "revision": { "type": "string", "description": "Revision or version string as printed" },
            "fields": {
                "type": "array",
                "description": "Values read from the datasheet, at most one per key",
                "maxItems": jouleon_library::datasheet::MAX_PROPOSED_FIELDS,
                "items": {
                    "type": "object",
                    "properties": {
                        "key": { "type": "string", "enum": keys, "description": "What the value is" },
                        "value": { "type": "number", "description": "Number as printed, a ratio to the unit given in unit (e.g. 45 for 45 mΩ)" },
                        "unit": { "type": "string", "description": "Unit as printed, e.g. mΩ, nC, µJ, °C/W; empty for dimensionless keys", "default": "" },
                        "page": { "type": "integer", "minimum": 1, "description": "1-based page number (count) the value is printed on" },
                        "quote": { "type": "string", "description": "The table row or sentence the value was read from, verbatim" },
                        "statistic": { "type": "string", "enum": ["min", "typ", "max", "rating", "unknown"], "description": "Column of the value", "default": "unknown" },
                        "conditions": {
                            "type": "array",
                            "description": "Test conditions printed with the value (e.g. T_j, V_GS, I_D for R_DS(on); V, I, R_G, T_j for E_on/E_off)",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "symbol": { "type": "string", "description": "Symbol as printed, e.g. V_GS, T_j" },
                                    "value": { "type": "number", "description": "Number as printed, a ratio to the unit given in unit" },
                                    "unit": { "type": "string", "description": "Unit as printed, e.g. V, A, Ω, °C, A/µs" }
                                },
                                "required": ["symbol", "value", "unit"]
                            }
                        }
                    },
                    "required": ["key", "value", "page", "quote"]
                }
            }
        },
        "required": ["device_kind", "part_number", "manufacturer", "document_title", "revision", "fields"]
    })
}

/// `propose_component`: returns `{status: "unconfirmed", saved: false, note, candidate,
/// checklist}`. Errors name the offending key (unknown key, wrong unit, implausible value,
/// missing page or quote).
pub(super) fn propose_component(args: &Value) -> Result<Value, String> {
    let input: ProposalInput =
        serde_json::from_value(args.clone()).map_err(|e| format!("invalid arguments: {e}"))?;
    let candidate: DatasheetCandidate = propose(&input).map_err(|e| e.to_string())?;
    Ok(json!({
        "status": "unconfirmed",
        "saved": false,
        "note": NOTE,
        "candidate": candidate,
        "checklist": candidate.checklist(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FIXTURE: values of the fictional `example-mosfet-650v` test datasheet (made up).
    fn args() -> Value {
        json!({
            "device_kind": "mosfet",
            "part_number": "example-mosfet-650v",
            "manufacturer": "Example Semiconductors (fictional)",
            "document_title": "example-mosfet-650v 650 V N-channel power MOSFET",
            "revision": "Revision 1.2",
            "fields": [
                { "key": "r_ds_on_25", "value": 45, "unit": "mΩ", "page": 2, "statistic": "typ",
                  "quote": "Drain-source on-state resistance RDS(on) VGS = 10 V, ID = 15 A, Tj = 25 °C – 45 60 mΩ",
                  "conditions": [ { "symbol": "VGS", "value": 10, "unit": "V" },
                                  { "symbol": "Tj", "value": 25, "unit": "°C" } ] },
                { "key": "e_on", "value": 120, "unit": "uJ", "page": 3,
                  "quote": "Turn-on energy Eon VDS = 400 V, ID = 15 A – 120 – µJ" }
            ]
        })
    }

    #[test]
    fn returns_an_unconfirmed_candidate_and_saves_nothing() {
        let before = jouleon_library::builtin();
        let v = propose_component(&args()).unwrap();
        assert_eq!(v["status"], "unconfirmed");
        assert_eq!(v["saved"], false);
        assert_eq!(v["note"], NOTE);
        let fields = v["candidate"]["fields"].as_array().unwrap();
        assert!(fields.iter().all(|f| f["status"] == "unconfirmed"));
        assert!(fields.iter().all(|f| f["origin"] == "assistant"));
        let r = fields.iter().find(|f| f["key"] == "r_ds_on_25").unwrap();
        assert_eq!(r["value_si"], 0.045);
        assert_eq!(r["page"], 2);
        let e = fields.iter().find(|f| f["key"] == "e_on").unwrap();
        assert_eq!(e["value_si"], 120e-6);
        let missing: Vec<&str> = v["checklist"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|i| i["required"] == true && i["state"] == "missing")
            .map(|i| i["key"].as_str().unwrap())
            .collect();
        assert!(missing.contains(&"r_ds_on_tc") && missing.contains(&"v_ds_max"));
        assert_eq!(jouleon_library::builtin(), before);
    }

    #[test]
    fn rejects_wrong_units_and_implausible_values() {
        let mut a = args();
        a["fields"][0]["unit"] = json!("mJ");
        assert!(propose_component(&a).unwrap_err().contains("r_ds_on_25"));
        let mut a = args();
        a["fields"][1]["unit"] = json!("J"); // 120 J: prefix lost
        assert!(propose_component(&a)
            .unwrap_err()
            .contains("plausible range"));
        let mut a = args();
        a["fields"][1]["quote"] = json!("  ");
        assert!(propose_component(&a).unwrap_err().contains("page"));
        assert!(propose_component(&json!({}))
            .unwrap_err()
            .starts_with("invalid arguments"));
    }
}
