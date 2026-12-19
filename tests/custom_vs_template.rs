//! Free geometry = template (issue #293, follow-up of #279): the template `round_wire` and the
//! same wire drawn by the user as a 256-gon in the free geometry
//! (`tests/reference/field2d/custom-round-wire-rdc`) give the same R' and L' through
//! `field2d_extract_rl`.
//!
//! At f = 0 the current density is uniform, so R' = 1/(σ·S) holds exactly for both meshes; the
//! template uses the same 256-gon outline, so both agree to rounding. L' and the AC values
//! depend on the meshes (graded for the skin depth in the template, uniform fineness 0.3 in the
//! custom model) and are compared to the mesh error of the two models.

use jouleon_ai::tools::call;
use serde_json::{json, Value};

/// The custom model of the reference case, with the frequencies replaced.
fn custom(frequencies: &[f64]) -> Value {
    let case: Value = serde_json::from_str(include_str!(
        "../../../tests/reference/field2d/custom-round-wire-rdc/case.json"
    ))
    .unwrap();
    let mut input = case["input"].clone();
    input["frequencies"] = json!(frequencies);
    input
}

fn template(frequencies: &[f64]) -> Value {
    json!({
        "template": "round_wire",
        "geometry": { "radius": 0.001, "r_return": 0.01 },
        "materials": { "sigma": 5.8e7, "mu_r": 1.0 },
        "frequencies": frequencies
    })
}

fn rl(input: &Value, k: usize) -> (f64, f64) {
    let r = call("field2d_extract_rl", input).unwrap();
    let e = &r["results"][k];
    (
        e["r_ohm_per_m"].as_f64().unwrap(),
        e["l_h_per_m"].as_f64().unwrap(),
    )
}

#[test]
fn custom_256_gon_matches_the_round_wire_template_at_dc() {
    let f = [0.0];
    let (r_c, l_c) = rl(&custom(&f), 0);
    let (r_t, l_t) = rl(&template(&f), 0);
    // Same 256-gon area, P1 exact for uniform J: rounding only.
    assert!(
        (r_c / r_t - 1.0).abs() < 1e-9,
        "R' custom {r_c} vs template {r_t}"
    );
    // L' from two different meshes of the same geometry: mesh error of the coarser custom
    // mesh, 0.26 % today (the reference case checks it against the closed form to 1 %).
    assert!(
        (l_c / l_t - 1.0).abs() < 5e-3,
        "L' custom {l_c} vs template {l_t}"
    );
}

#[test]
fn custom_256_gon_matches_the_round_wire_template_with_skin_effect() {
    // 10 kHz: a/δ = 1.5. The custom mesh (fineness 0.3) resolves δ = 0.66 mm coarsely, the
    // template mesh is graded for δ; the two differ by 0.23 % (R') and 0.24 % (L') today,
    // 1 % leaves room for a change of the mesher without hiding a wrong model.
    let f = [1e4];
    let (r_c, l_c) = rl(&custom(&f), 0);
    let (r_t, l_t) = rl(&template(&f), 0);
    assert!(
        (r_c / r_t - 1.0).abs() < 1e-2,
        "R' custom {r_c} vs template {r_t}"
    );
    assert!(
        (l_c / l_t - 1.0).abs() < 1e-2,
        "L' custom {l_c} vs template {l_t}"
    );
}
