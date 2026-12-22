//! Unit tests: the grammar of the compact tool set (#287). `field2d_extract_rl` must name its
//! frequencies (no silent DC default when the question names one), `magnetics_design` its
//! action, `thermal_step_response` its ambient, and the example calls of the prompt files fit
//! the pruned schemas of the compact set.

use jouleon_ai::assistant::context::specs_with_project;
use jouleon_ai::assistant::ToolSet;
use jouleon_ai::tools::ToolSpec;

use crate::gbnf_match::Gbnf;
use crate::protocol::grammar_for;

fn compact(name: &str) -> ToolSpec {
    ToolSet::Compact
        .specs()
        .into_iter()
        .find(|s| s.name == name)
        .unwrap()
}

fn full(name: &str) -> ToolSpec {
    ToolSet::Full
        .specs()
        .into_iter()
        .find(|s| s.name == name)
        .unwrap()
}

/// A tool call as the grammar orders it: `tool` first; `args` written by hand in the
/// grammar's member order (required members first, then optional ones in schema order; for
/// an object with variants the discriminator first, then schema order).
fn call_json(tool: &str, args: &str) -> String {
    format!(r#"{{"tool":"{tool}","arguments":{args}}}"#)
}

fn accepts(spec: &ToolSpec, args: &str) -> bool {
    Gbnf::parse(&grammar_for(std::slice::from_ref(spec), true)).accepts(&call_json(spec.name, args))
}

/// The `busbar-rl` example call of `crates/jouleon-ai/tests/assistant/prompts.json` (members in grammar order).
const BUSBAR: &str = r#"{"template":"busbar","frequencies":[0,100000],"geometry":{"width":0.01,"thickness":0.002,"r_return":0.05},"materials":{"sigma":58000000.0}}"#;
const BUSBAR_WITHOUT_FREQUENCIES: &str = r#"{"template":"busbar","geometry":{"width":0.01,"thickness":0.002,"r_return":0.05},"materials":{"sigma":58000000.0}}"#;

#[test]
fn compact_field2d_extract_rl_requires_frequencies() {
    let spec = compact("field2d_extract_rl");
    assert!(accepts(&spec, BUSBAR));
    assert!(!accepts(&spec, BUSBAR_WITHOUT_FREQUENCIES));
    assert!(accepts(
        &spec,
        r#"{"template":"two_wire","frequencies":[0],"geometry":{"radius":0.001,"distance":0.01},"materials":{"sigma":5.8e7}}"#
    ));
    assert!(!accepts(
        &spec,
        r#"{"template":"two_wire","geometry":{"radius":0.001,"distance":0.01},"materials":{"sigma":5.8e7}}"#
    ));
    // The full schema (MCP contract) keeps frequencies optional.
    let full = full("field2d_extract_rl");
    assert!(accepts(&full, BUSBAR));
    assert!(accepts(&full, BUSBAR_WITHOUT_FREQUENCIES));
}

#[test]
fn compact_grammar_admits_the_v2_example_calls() {
    // inductor-design (standalone, no project).
    let design = compact("magnetics_design");
    let conductor = r#""conductor":{"type":"round","d":0.001,"d_outer":0.0011}"#;
    let excitation = r#""excitation":{"type":"buck","f_sw":200000.0,"i_out":20.0,"i_ripple":4.0,"v_in":48.0,"v_out":12.0}"#;
    let tail = r#""material":"example-ferrite","t_ambient":40.0,"target":{"l_target":2.2e-05}"#;
    let args = |c: &str| {
        format!(r#"{{"action":"propose",{c},"core":"example-ee-core",{excitation},{tail}}}"#)
    };
    assert!(accepts(&design, &args(conductor)));
    // action is required in the compact set (v2.12.0 review finding 4), optional in the full
    // schema (MCP contract, default evaluate).
    let without_action = format!(r#"{{{conductor},"core":"example-ee-core",{excitation},{tail}}}"#);
    assert!(!accepts(&design, &without_action));
    assert!(accepts(&full("magnetics_design"), &without_action));
    // Variants the compact set leaves out: litz wire.
    assert!(!accepts(
        &design,
        &args(r#""conductor":{"type":"litz","d_outer":0.0011}"#)
    ));
    // optimise-f-sw and igbt-drive-cycle with the open project (project optional).
    let with_project = specs_with_project(ToolSet::Compact.specs());
    let spec = |name: &str| {
        with_project
            .iter()
            .find(|s| s.name == name)
            .unwrap()
            .clone()
    };
    assert!(accepts(
        &spec("optimize_design"),
        r#"{"optimizer":{"parameters":[{"parameter":"switching_frequency","lower":16000.0,"upper":200000.0}],"objective":"total_loss"}}"#
    ));
    assert!(accepts(
        &spec("load_profile_simulate"),
        r#"{"max_points":50}"#
    ));
    // Without an open project the compact optimizer still needs one.
    assert!(!accepts(
        &compact("optimize_design"),
        r#"{"optimizer":{"parameters":[{"parameter":"switching_frequency","lower":16000.0,"upper":200000.0}],"objective":"total_loss"}}"#
    ));
}

/// The `tj-step` example call of `crates/jouleon-ai/tests/assistant/prompts.json` (members in grammar order:
/// required `power_w`, `times`, then `t_ambient` required by the compact set, then `foster`).
const TJ_STEP: &str = r#"{"power_w":10,"times":[0.001,0.01,1],"t_ambient":40,"foster":[{"r_th":0.05,"tau":0.0001},{"r_th":0.15,"tau":0.002},{"r_th":0.3,"tau":0.05}]}"#;
const TJ_STEP_WITHOUT_AMBIENT: &str = r#"{"power_w":10,"times":[0.001,0.01,1],"foster":[{"r_th":0.05,"tau":0.0001},{"r_th":0.15,"tau":0.002},{"r_th":0.3,"tau":0.05}]}"#;

#[test]
fn compact_thermal_step_response_requires_t_ambient() {
    // v2.12.0 eval (tj-step): the 7B model left out the ambient the question gave.
    let spec = compact("thermal_step_response");
    assert!(accepts(&spec, TJ_STEP));
    assert!(!accepts(&spec, TJ_STEP_WITHOUT_AMBIENT));
    // The full schema (MCP contract) keeps t_ambient optional (default 25 °C).
    assert!(accepts(
        &full("thermal_step_response"),
        TJ_STEP_WITHOUT_AMBIENT
    ));
}

#[test]
fn compact_magnetics_losses_admits_the_inductor_example_with_steinmetz() {
    // The `inductor-losses` example call: inline Steinmetz parameters, not a library material
    // (members of a variant in schema order after its discriminator).
    let spec = compact("magnetics_losses");
    let flux = r#""flux":{"kind":"triangle","delta_b":0.1,"duty":0.25,"f":200000}"#;
    let winding = r#""winding":{"r_dc_20":0.01,"conductor":"copper","t_winding":80,"current":{"kind":"triangle","delta_i":4,"duty":0.25,"f":200000,"i_dc":10}}"#;
    let steinmetz = r#""steinmetz":{"k":3,"alpha":1.45,"beta":2.6}"#;
    let args = |core: &str| format!(r#"{{"core":{{"v_e":5e-6,{flux},{core}}},{winding}}}"#);
    assert!(accepts(&spec, &args(steinmetz)));
    assert!(accepts(&spec, &args(r#""material":"example-ferrite""#)));
    // Exactly one of steinmetz and material.
    assert!(!accepts(
        &spec,
        &args(&format!(r#""material":"example-ferrite",{steinmetz}"#))
    ));
}

/// The app actions (jouleon/jouleon#380) with the grammar of a local model: a change takes a
/// number or a text, an unknown key is not possible.
#[test]
fn app_actions_fit_the_grammar() {
    let spec = |name: &str| {
        ToolSet::Compact
            .specs_with_app()
            .into_iter()
            .find(|s| s.name == name)
            .unwrap()
    };
    let change = spec("app_change_project");
    assert!(accepts(
        &change,
        r#"{"changes":[{"parameter":"f_sw","value":400000},{"parameter":"low_side","value":"example-gan-650v"}]}"#
    ));
    assert!(!accepts(&change, r#"{"changes":[{"parameter":"f_sw"}]}"#));
    assert!(accepts(
        &spec("app_new_project"),
        r#"{"template":"buck","values":[{"parameter":"v_in","value":36}]}"#
    ));
    assert!(!accepts(&spec("app_new_project"), r#"{"template":"zeta"}"#));
    assert!(accepts(&spec("app_open_view"), r#"{"view":"schematic"}"#));
    assert!(!accepts(&spec("app_open_view"), r#"{"view":"terminal"}"#));
    assert!(accepts(&spec("app_calculate"), "{}"));
    assert!(accepts(&spec("app_undo"), "{}"));
}
