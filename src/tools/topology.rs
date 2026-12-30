//! Mode-1 loss tools of the v2.3.0 topologies: `boost_losses`, `dab_losses`,
//! `full_bridge_losses`, `flyback_losses`, `push_pull_losses` (V23-AI-01), `cllc_losses` and
//! `bidirectional_cll_losses` (V23-AI-03).
//!
//! Every tool builds the core operating point from its arguments and calls the core's
//! `losses()`; the result is the core's waveform quantities and losses in the case convention
//! of `tests/reference/topology/README.md` (signed switch currents: MOSFETs drain to source,
//! diodes anode to cathode; `i_on_a` / `i_off_a` are the currents at the turn-on / turn-off
//! instant). The sign flips (synchronous rectifiers carry a negative drain to source current,
//! a switch turning on against its body diode carries minus its transition current) and the
//! mapping of the core's per-leg currents to switch positions are bookkeeping of core
//! results; every current, voltage and energy comes from the core (V23-AI-02: no physics in
//! this file).
//!
//! The argument parsing is shared with the `periodic_steady_state` templates (mode 3) of the
//! same topologies ([`BoostArgs`] and friends).

use jouleon_core::circuit::templates::{PeriodicResult, RESONANT_SWITCH_NAMES};
use jouleon_core::circuit::transformer_losses;
use jouleon_core::losses::{
    DiodeParams, EnergyScaling, FreewheelKind, Losses, MosfetParams, TurnOnBasis,
};
use jouleon_core::topology::{
    efficiency, BidirectionalCllOperatingPoint, BoostOperatingPoint, BoostRectifier, BoostWaveform,
    CllcOperatingPoint, DabOperatingPoint, FlybackMode, FlybackOperatingPoint,
    FullBridgeOperatingPoint, PowerDirection, PushPullOperatingPoint, ResonantExactLosses,
    ResonantLosses, ResonantSwitch, ZvsResult, DAB_SWITCHES, FULL_BRIDGE_POSITIONS,
    RESONANT_SWITCHES,
};
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::{buck_switch, core_error, num, ResultWarnings};

/// Names of the four positions of a full bridge, in the core's order.
pub(super) const POSITIONS: [&str; 4] = ["a_upper", "a_lower", "b_upper", "b_lower"];

// ---------------------------------------------------------------------------------------------
// Schemas
// ---------------------------------------------------------------------------------------------

/// Schema of an inline or library MOSFET argument of the v2.3.0 loss tools.
pub(super) fn mosfet_schema(description: &str) -> Value {
    let mut s = super::buck_mosfet_schema(description);
    s["type"] = json!(["object", "string"]);
    s["description"] = json!(format!(
        "{description}. Inline values (object: r_ds_on_25 in Ω, r_ds_on_tc in 1/K, e_on_ref and \
         e_off_ref in J at i_ref in A and v_ref in V, their temperature coefficients e_on_tc and \
         e_off_tc in 1/K, freewheel: the diode of the E_on test and a second E_on) or a library MOSFET id (string, see \
         list_components)"
    ));
    s
}

/// Schema of an inline diode argument.
pub(super) fn diode_schema(description: &str) -> Value {
    json!({
        "type": "object",
        "description": description,
        "properties": {
            "v_f0": { "type": "number", "description": "Forward threshold voltage V_F0 in V, >= 0" },
            "r_f": { "type": "number", "description": "Forward slope resistance r_F in Ω, >= 0" },
            "v_f0_tc": { "type": "number", "description": "Temperature coefficient of V_F0 in V/K (usually < 0)", "default": 0 },
            "r_f_tc": { "type": "number", "description": "Relative temperature coefficient of r_F in K^-1", "default": 0 },
            "t_j_ref": { "type": "number", "description": "Reference junction temperature of V_F0 and r_F in °C", "default": 25 },
            "e_rec_ref": { "type": "number", "description": "Reverse-recovery energy at i_ref and v_ref in J, >= 0", "default": 0 },
            "i_ref": { "type": "number", "description": "Test current of e_rec_ref in A, > 0 (required with e_rec_ref > 0)" },
            "v_ref": { "type": "number", "description": "Test voltage of e_rec_ref in V, > 0 (required with e_rec_ref > 0)" },
            "recovery": { "type": "string", "enum": ["with_recovery", "without_recovery"], "description": "Kind of the diode, decides which turn-on energy of the switch counts: with_recovery = pn diode, without_recovery = SiC Schottky diode. Default: with_recovery if e_rec_ref > 0, else unknown" }
        },
        "required": ["v_f0", "r_f"]
    })
}

fn t_j_schema() -> Value {
    json!({ "type": "number", "description": "Junction temperature of every device in °C (no thermal coupling)", "default": 25 })
}

fn num_prop(description: &str) -> Value {
    json!({ "type": "number", "description": description })
}

/// Result description shared by the loss tools (appended to each description).
const RESULT_CONVENTION: &str = "Switch currents are signed (MOSFET drain to source, diode anode \
    to cathode): i_avg_a, i_rms_a, i_on_a and i_off_a (currents at the turn-on / turn-off \
    instant; a MOSFET with i_on_a <= 0 turns on at zero voltage, i_on_a > 0 is hard switching), \
    plus v_block_v where defined, conduction_w and switching_w per position, total_w, \
    efficiency_switches_only (null without power flow), warnings and warning_details. turn_on per \
    position says how the turn-on energy fits the freewheeling device: includes_recovery, no_recovery, \
    not_stated (the data name no test diode, taken as the usual body diode), too_high, too_low, maybe_too_high, \
    maybe_too_low (these four with a warning, warning_details code turn_on_energy_mismatch with basis), null without a hard turn-on. Ideal model: no dead time, \
    output capacitances or winding losses. Units: V, A, Ω, H, F, J, s, Hz, W, °C.";

pub(super) fn boost_description() -> String {
    format!(
        "Mode-1 losses of a boost converter (V_out > V_in) with a synchronous MOSFET rectifier \
         (high_side_device: forced CCM, a negative valley current gives ZVS of Q) or a boost diode \
         (high_side_diode: DCM below the CCM boundary). The ripple is i_ripple (CCM) or follows \
         from the inductance l. Returns mode (ccm / dcm), duty, i_l_avg_a, i_l_valley_a, \
         i_l_peak_a, i_in_avg_a, p_out_w and per position low_side / high_side the switch \
         quantities. {RESULT_CONVENTION}"
    )
}

pub(super) fn boost_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "v_in": num_prop("Input voltage in V, > 0"),
            "v_out": num_prop("Output voltage in V, > v_in"),
            "i_out": num_prop("Output current in A, >= 0"),
            "i_ripple": { "type": "number", "description": "Peak-to-peak CCM inductor ripple in A, >= 0 (default 0 when l is not given either)", "default": 0 },
            "l": num_prop("Inductance in H, > 0; alternative to i_ripple (CCM ripple V_in·D/(L·f_sw)); with both they must agree (rel 1e-3)"),
            "f_sw": num_prop("Switching frequency in Hz, > 0"),
            "high_side_device": mosfet_schema("Synchronous high-side MOSFET (alternative to high_side_diode)"),
            "high_side_diode": diode_schema("Boost diode (alternative to high_side_device)"),
            "low_side_device": mosfet_schema("Low-side main switch Q"),
            "t_j": t_j_schema()
        },
        "required": ["v_in", "v_out", "i_out", "f_sw", "low_side_device"]
    })
}

pub(super) fn dab_description() -> String {
    format!(
        "Mode-1 losses of a dual active bridge with single phase shift (primary and secondary \
         full bridge, series inductance l_s referred to the primary). phase_shift > 0 in rad: \
         power flows primary to secondary, < 0 back. Returns power_w (signed, into the secondary \
         port), i_in_avg_a, i_out_avg_a, i_l_rms_a, i_l_peak_a, transformer_secondary_rms_a, \
         zvs_primary / zvs_secondary and the positions primary.{{a_upper,a_lower,b_upper,b_lower}} \
         and secondary.*. {RESULT_CONVENTION}"
    )
}

pub(super) fn dab_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "v_in": num_prop("Primary DC voltage in V, > 0"),
            "v_out": num_prop("Secondary DC voltage in V, > 0"),
            "n": num_prop("Turns ratio N_p/N_s in 1, > 0"),
            "l_s": num_prop("Series inductance referred to the primary in H, > 0"),
            "phase_shift": num_prop("Phase shift of the secondary bridge in radians (dimensionless), between -pi/2 and pi/2 (> 0: primary to secondary)"),
            "f_sw": num_prop("Switching frequency in Hz, > 0"),
            "primary_device": mosfet_schema("MOSFET of the four primary switches"),
            "secondary_device": mosfet_schema("MOSFET of the four secondary switches"),
            "t_j": t_j_schema()
        },
        "required": ["v_in", "v_out", "n", "l_s", "phase_shift", "f_sw", "primary_device", "secondary_device"]
    })
}

pub(super) fn full_bridge_description() -> String {
    format!(
        "Mode-1 losses of an isolated phase-shifted full bridge (PSFB: primary full bridge, \
         transformer with leakage l_lk referred to the primary, full-bridge rectifier, output \
         inductor in CCM). Returns duty (primary), duty_eff (power-transfer fraction t_p/T_h; \
         n·V_out/V_in without leakage), duty_loss, i_in_avg_a, \
         i_l_valley_a / i_l_peak_a (output inductor), transformer_primary_rms_a, \
         lagging_zvs_energy_j (½·l_lk·i² available for ZVS of the lagging leg, J), zvs_leading / \
         zvs_lagging (only meaningful with c_oss > 0), primary.{{a_upper,a_lower,b_upper,b_lower}} \
         (leg a leads, leg b lags) and rectifier.* with i_avg_a, i_rms_a, conduction_w and \
         switching_w (recovery). The primary switches turn on at zero voltage or with the energy of \
         c_oss: e_on_ref and freewheel are not used, turn_on is null. {RESULT_CONVENTION}"
    )
}

pub(super) fn full_bridge_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "v_in": num_prop("Input voltage in V, > 0"),
            "v_out": num_prop("Output voltage in V, > 0, n·v_out < v_in"),
            "i_out": num_prop("Output current in A, >= 0 (>= i_ripple/2: CCM)"),
            "n": num_prop("Turns ratio N_p/N_s in 1, > 0"),
            "l_lk": num_prop("Leakage plus external inductance referred to the primary in H, >= 0"),
            "i_ripple": num_prop("Peak-to-peak output inductor ripple in A, >= 0"),
            "f_sw": num_prop("Switching frequency of each leg in Hz, > 0"),
            "c_oss": { "type": "number", "description": "Energy-equivalent output capacitance of each primary switch in F, >= 0 (0: lossless transitions)", "default": 0 },
            "primary_device": mosfet_schema("MOSFET of the four primary switches"),
            "rectifier_diode": diode_schema("Rectifier diode (alternative to rectifier_device)"),
            "rectifier_device": mosfet_schema("Synchronous rectifier MOSFET (alternative to rectifier_diode)"),
            "t_j": t_j_schema()
        },
        "required": ["v_in", "v_out", "i_out", "n", "l_lk", "i_ripple", "f_sw", "primary_device"]
    })
}

pub(super) fn flyback_description() -> String {
    format!(
        "Mode-1 losses of a flyback converter, CCM or DCM from l_m, with an optional leakage \
         inductance l_lk and RCD clamp at v_clamp (clamp voltage across the clamp capacitor, > \
         n·v_out; the drain peaks at v_in + v_clamp). Returns mode, duty, i_m_on_avg_a (mean \
         primary magnetizing current during the on-time), i_m_valley_a, i_m_peak_a, duty_eff \
         (power-transfer fraction), t_commutation_s (CCM turn-on commutation of the leakage), \
         i_m_turn_on_a (magnetizing current at the switch turn-on), clamp_w and \
         per position switch and rectifier the switch quantities. In CCM the \
         leakage slows the turn-on: the switch has the part of e_on_ref and the rectifier diode the \
         part of e_rec_ref that are left, none in DCM. c_oss adds the energy of the output \
         capacitance that e_off_ref does not contain. {RESULT_CONVENTION}"
    )
}

pub(super) fn flyback_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "v_in": num_prop("Input voltage in V, > 0"),
            "v_out": num_prop("Output voltage in V, > 0"),
            "i_out": num_prop("Output current in A, >= 0"),
            "n": num_prop("Turns ratio N_p/N_s in 1, > 0"),
            "l_m": num_prop("Magnetizing inductance referred to the primary in H, > 0"),
            "l_lk": { "type": "number", "description": "Leakage inductance referred to the primary in H, >= 0", "default": 0 },
            "v_clamp": { "type": "number", "description": "RCD clamp voltage in V, > n·v_out (unused for l_lk = 0)", "default": 0 },
            "f_sw": num_prop("Switching frequency in Hz, > 0"),
            "c_oss": { "type": "number", "description": "Energy-equivalent output capacitance of the switch in F, >= 0 (0: no capacitive turn-on loss)", "default": 0 },
            "switch_device": mosfet_schema("Primary switch"),
            "rectifier_diode": diode_schema("Output rectifier diode (alternative to rectifier_device)"),
            "rectifier_device": mosfet_schema("Synchronous rectifier MOSFET (alternative to rectifier_diode)"),
            "t_j": t_j_schema()
        },
        "required": ["v_in", "v_out", "i_out", "n", "l_m", "f_sw", "switch_device"]
    })
}

pub(super) fn push_pull_description() -> String {
    format!(
        "Mode-1 losses of a push-pull converter with centre-tapped secondary and an output \
         inductor in CCM: V_out = 2·D·V_in/n, n = N_p/N_s of one half winding. Rectifier: diodes \
         (rectifier_diode) or synchronous MOSFETs (rectifier_device, negative drain to source \
         current). Returns duty, i_in_avg_a (lossless P_out/V_in), switches.{{a,b}} and \
         rectifier.{{a,b}}, l_lk_h (the leakage used in H) and clamp_w (loss of the drain clamps at \
         3·v_in, not in total_w). The turn-on energy is lowered by the leakage: \
         E_on/(1 + 0.75·l_lk·(di/dt)/v_in) with di/dt from the datasheet energy (an estimate). \
         {RESULT_CONVENTION}"
    )
}

pub(super) fn push_pull_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "v_in": num_prop("Input voltage in V, > 0"),
            "v_out": num_prop("Output voltage in V, > 0, below v_in/n (D < 1/2)"),
            "i_out": num_prop("Output current in A, >= i_ripple/2 (CCM)"),
            "n": num_prop("Turns ratio N_p/N_s of one half winding in 1, > 0"),
            "i_ripple": num_prop("Peak-to-peak output inductor ripple in A, >= 0"),
            "f_sw": num_prop("Switching frequency of each switch in Hz, > 0 (the output inductor sees 2·f_sw)"),
            "l_lk": num_prop("Total leakage inductance of the transformer in H, > 0, referred to one primary half; it lowers the turn-on energy and raises the clamp loss (default: a small assumed value, 1e-3·n²·L_out or less; measure it)"),
            "switches_device": mosfet_schema("MOSFET of both primary switches"),
            "rectifier_diode": diode_schema("Rectifier diode (alternative to rectifier_device)"),
            "rectifier_device": mosfet_schema("Synchronous rectifier MOSFET (alternative to rectifier_diode)"),
            "t_j": t_j_schema()
        },
        "required": ["v_in", "v_out", "i_out", "n", "i_ripple", "f_sw", "switches_device"]
    })
}

/// Schema of the `direction` argument of the resonant tools.
fn direction_schema() -> Value {
    json!({
        "type": "string",
        "enum": ["forward", "reverse"],
        "description": "Power flow direction: forward = primary DC side v_in to secondary DC side v_out (the primary bridge drives, the secondary bridge rectifies synchronously), reverse = v_out to v_in",
        "default": "forward"
    })
}

/// Schema of the `method` argument of the resonant tools.
fn method_schema() -> Value {
    json!({
        "type": "string",
        "enum": ["exact", "fha"],
        "description": "Model: exact = steady state of the switched circuit with R_DS(on) in the tank (default); fha = first-harmonic approximation with a lossless tank, an estimate that can be off by more than a factor of two in the losses away from the series resonance",
        "default": "exact"
    })
}

const RESONANT_RESULT: &str = "Both DC voltages are fixed, so f_sw sets the power; an operating \
    point at which no power flows is an error. method exact (default) solves the switched circuit \
    with the on-resistances of both bridges and ideal edges, as periodic_steady_state simulates it; \
    method fha is the first-harmonic approximation (an estimate, good only near the series \
    resonance). Returns method, direction, f_r_hz (primary series resonance), gain (n·v_out/v_in \
    forward, v_in/(n·v_out) reverse), zvs (the driving bridge turns on with a negative current), \
    p_out_w (into port 2, signed: < 0 in reverse), i_out_a and i_in_avg_a (DC currents of v_out and \
    v_in, positive = delivered to v_out / drawn from v_in), the winding RMS currents, \
    magnetizing_rms_a (referred to the primary), and per position \
    primary.{a_upper,a_lower,b_upper,b_lower} and secondary.* (primary / secondary bridge) i_rms_a, \
    i_on_a (drain to source current at turn-on; <= 0 is zero-voltage turn-on, the receiving bridge \
    switches at zero current), i_off_a (current at the turn-off, > 0 is a hard turn-off; a hard \
    turn-on loss when i_on_a > 0; 0 for the receiving bridge), v_block_v (DC voltage of the bridge), \
    conduction_w, switching_w; plus total_w, efficiency_switches_only (null without power flow) and \
    warnings. Only exact: conduction (part of the period in which the receiving bridge conducts, 0 to \
    1). Only fha: r_ac_ohm (load resistance referred to the primary, 8·n²·R_load/π²), q (Z_0/r_ac), \
    phi_rad (phase of the driving current behind the bridge voltage). Not included: winding and core \
    losses; dead time and output capacitance only with c_oss and t_dead > 0, then the result has \
    zvs_transition {q_required_c, q_available_c, zvs_margin, t_transition_s (null: swing \
    incomplete), v_residual_v, e_on_j} with the charge of the tank current (fha: a warning when the \
    margin is within its error). Without zvs e_on_j is informative only, the hard turn-on uses \
    e_on_ref. t_dead must be below 1/(2·f_sw). Units: V, A, Ω, H, F, J, s, Hz, rad, W, °C.";

pub(super) fn cllc_description() -> String {
    format!(
        "Mode-1 losses of a symmetric bidirectional CLLC resonant converter (two full bridges, \
         primary tank C_r1–L_r1, magnetizing inductance l_m, secondary tank L_r2–C_r2 on the \
         secondary side; turns ratio n = N_p/N_s). direction forward or reverse. Extra results: \
         f_r2_hz (secondary series resonance), primary_tank_rms_a (primary winding), \
         secondary_tank_rms_a (secondary winding, secondary side). {RESONANT_RESULT}"
    )
}

pub(super) fn cllc_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "v_in": num_prop("Primary DC voltage in V, > 0"),
            "v_out": num_prop("Secondary DC voltage in V, > 0"),
            "n": num_prop("Turns ratio N_p/N_s in 1, > 0"),
            "l_r1": num_prop("Primary resonant inductance in H, > 0"),
            "c_r1": num_prop("Primary resonant capacitance in F, > 0"),
            "l_r2": num_prop("Secondary resonant inductance in H, on the secondary side (not referred), > 0"),
            "c_r2": num_prop("Secondary resonant capacitance in F, on the secondary side (not referred), > 0"),
            "l_m": num_prop("Magnetizing inductance referred to the primary in H, > 0"),
            "f_sw": num_prop("Switching frequency in Hz, > 0 (sets the power: frequency control)"),
            "direction": direction_schema(),
            "method": method_schema(),
            "primary_device": mosfet_schema("MOSFET of the four primary switches"),
            "secondary_device": mosfet_schema("MOSFET of the four secondary switches"),
            "c_oss": num_prop("Charge-equivalent output capacitance per switch of the driving bridge in F, >= 0 (default 0: ideal, no ZVS transition model)"),
            "t_dead": num_prop("Dead time of the driving bridge in s, >= 0 (default 0: ideal, no ZVS transition model)"),
            "t_j": t_j_schema()
        },
        "required": ["v_in", "v_out", "n", "l_r1", "c_r1", "l_r2", "c_r2", "l_m", "f_sw", "primary_device", "secondary_device"]
    })
}

pub(super) fn bidirectional_cll_description() -> String {
    format!(
        "Mode-1 losses of a bidirectional CLL resonant converter (LLC with series capacitor: \
         tank C_s–L_s on the primary, magnetizing inductance l_p across the primary, two full \
         bridges; the tank of Hillers, Christen and Biela, EPE-PEMC 2012; turns ratio n = \
         N_p/N_s). direction forward (gain eq. 3) or reverse (eq. 6). Extra results: \
         tank_rms_a (series tank, primary winding), transformer_secondary_rms_a (secondary \
         winding, secondary side). {RESONANT_RESULT}"
    )
}

pub(super) fn bidirectional_cll_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "v_in": num_prop("Primary DC voltage (DC link) in V, > 0"),
            "v_out": num_prop("Secondary DC voltage (battery) in V, > 0"),
            "n": num_prop("Turns ratio N_p/N_s in 1, > 0"),
            "c_s": num_prop("Series resonant capacitance in F, primary side, > 0"),
            "l_s": num_prop("Series resonant inductance in H, primary side, > 0"),
            "l_p": num_prop("Parallel (magnetizing) inductance referred to the primary in H, > 0"),
            "f_sw": num_prop("Switching frequency in Hz, > 0 (sets the power: frequency control)"),
            "direction": direction_schema(),
            "method": method_schema(),
            "primary_device": mosfet_schema("MOSFET of the four primary switches"),
            "secondary_device": mosfet_schema("MOSFET of the four secondary switches"),
            "c_oss": num_prop("Charge-equivalent output capacitance per switch of the driving bridge in F, >= 0 (default 0: ideal, no ZVS transition model)"),
            "t_dead": num_prop("Dead time of the driving bridge in s, >= 0 (default 0: ideal, no ZVS transition model)"),
            "t_j": t_j_schema()
        },
        "required": ["v_in", "v_out", "n", "c_s", "l_s", "l_p", "f_sw", "primary_device", "secondary_device"]
    })
}

/// The tool specs (descriptions are built once and kept for the life of the process).
pub(super) fn specs() -> Vec<super::ToolSpec> {
    static SPECS: std::sync::OnceLock<Vec<super::ToolSpec>> = std::sync::OnceLock::new();
    SPECS
        .get_or_init(|| {
            let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
            vec![
                super::ToolSpec {
                    name: "boost_losses",
                    description: leak(boost_description()),
                    input_schema: boost_schema(),
                },
                super::ToolSpec {
                    name: "dab_losses",
                    description: leak(dab_description()),
                    input_schema: dab_schema(),
                },
                super::ToolSpec {
                    name: "full_bridge_losses",
                    description: leak(full_bridge_description()),
                    input_schema: full_bridge_schema(),
                },
                super::ToolSpec {
                    name: "flyback_losses",
                    description: leak(flyback_description()),
                    input_schema: flyback_schema(),
                },
                super::ToolSpec {
                    name: "push_pull_losses",
                    description: leak(push_pull_description()),
                    input_schema: push_pull_schema(),
                },
                super::ToolSpec {
                    name: "cllc_losses",
                    description: leak(cllc_description()),
                    input_schema: cllc_schema(),
                },
                super::ToolSpec {
                    name: "bidirectional_cll_losses",
                    description: leak(bidirectional_cll_description()),
                    input_schema: bidirectional_cll_schema(),
                },
            ]
        })
        .clone()
}

// ---------------------------------------------------------------------------------------------
// Argument parsing (shared with the mode-3 templates)
// ---------------------------------------------------------------------------------------------

/// A MOSFET from `args[key]` (inline object or library id).
pub(super) fn mosfet_arg(args: &Value, key: &str) -> Result<MosfetParams, String> {
    let v = args
        .get(key)
        .ok_or_else(|| format!("missing {key}: inline MOSFET values (object) or a library id"))?;
    if !(v.is_object() || v.is_string()) {
        return Err(format!("{key} must be an object or a library MOSFET id"));
    }
    buck_switch(key, v).map(|(m, _)| m)
}

fn opt(args: &Value, key: &str) -> Result<Option<f64>, String> {
    match args.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("{key} must be a number, got {v}")),
    }
}

/// A diode from `args[key]` (object `{v_f0, r_f, ...}`).
pub(super) fn diode_arg(args: &Value, key: &str) -> Result<DiodeParams, String> {
    let v = args
        .get(key)
        .filter(|v| v.is_object())
        .ok_or_else(|| format!("missing object: {key} ({{v_f0 in V, r_f in Ω}})"))?;
    let f = |k: &str, d: Option<f64>| num(v, k, d).map_err(|e| format!("{key}: {e}"));
    let t_j_ref = f("t_j_ref", Some(25.0))?;
    let e_rec_ref = f("e_rec_ref", Some(0.0))?;
    let scaling = if e_rec_ref > 0.0 {
        EnergyScaling::linear(f("i_ref", None)?, f("v_ref", None)?, t_j_ref)
    } else {
        EnergyScaling::linear(1.0, 1.0, t_j_ref)
    };
    Ok(DiodeParams {
        t_j_ref,
        v_f0_ref: f("v_f0", None)?,
        v_f0_tc: f("v_f0_tc", Some(0.0))?,
        r_f_ref: f("r_f", None)?,
        r_f_tc: f("r_f_tc", Some(0.0))?,
        e_rec_ref,
        e_scaling: scaling,
        recovery: match v.get("recovery") {
            None | Some(Value::Null) => None,
            Some(k) => {
                Some(FreewheelKind::deserialize(k).map_err(|e| format!("{key}: recovery: {e}"))?)
            }
        },
    })
}

/// The rectifier of `role` (`<role>_diode` or `<role>_device`) as a diode model, and whether it
/// is a synchronous MOSFET (negative drain to source current).
fn rectifier_arg(args: &Value, role: &str) -> Result<(DiodeParams, bool), String> {
    let (d, m) = (format!("{role}_diode"), format!("{role}_device"));
    match (args.get(&d), args.get(&m)) {
        (Some(_), Some(_)) => Err(format!("give either {d} or {m}, not both")),
        (Some(_), None) => Ok((diode_arg(args, &d)?, false)),
        (None, Some(_)) => Ok((
            DiodeParams::synchronous_rectifier(&mosfet_arg(args, &m)?),
            true,
        )),
        (None, None) => Err(format!("missing {d} (diode) or {m} (synchronous MOSFET)")),
    }
}

fn t_j(args: &Value) -> Result<f64, String> {
    num(args, "t_j", Some(25.0))
}

/// Boost: operating point, rectifier, low-side switch and the warnings of the argument handling.
pub(super) struct BoostArgs {
    pub op: BoostOperatingPoint,
    pub rectifier: BoostRectifier,
    pub low_side: MosfetParams,
    pub t_j: f64,
    pub warnings: Vec<String>,
}

pub(super) fn boost_args(args: &Value) -> Result<BoostArgs, String> {
    let (v_in, v_out) = (num(args, "v_in", None)?, num(args, "v_out", None)?);
    let (i_out, f_sw) = (num(args, "i_out", None)?, num(args, "f_sw", None)?);
    let (i_ripple, l) = (opt(args, "i_ripple")?, opt(args, "l")?);
    let mut warnings = Vec::new();
    // The core derives ΔI from l (and checks that both agree when both are given).
    let i_ripple = if i_ripple.is_none() && l.is_none() {
        warnings.push(
            "neither l nor i_ripple given: i_ripple = 0 A assumed (ideal DC inductor current)"
                .into(),
        );
        Some(0.0)
    } else {
        i_ripple
    };
    let op = BoostOperatingPoint::from_ripple_or_inductance(v_in, v_out, i_out, f_sw, i_ripple, l)
        .map_err(|e| core_error(e, &[]))?;
    let rectifier = match (
        args.get("high_side_device").is_some(),
        args.get("high_side_diode").is_some(),
    ) {
        (true, false) => BoostRectifier::Synchronous(mosfet_arg(args, "high_side_device")?),
        (false, true) => BoostRectifier::Diode(diode_arg(args, "high_side_diode")?),
        (true, true) => {
            return Err("give either high_side_device or high_side_diode, not both".into())
        }
        (false, false) => {
            return Err("missing high_side_device (synchronous MOSFET) or high_side_diode".into())
        }
    };
    Ok(BoostArgs {
        op,
        rectifier,
        low_side: mosfet_arg(args, "low_side_device")?,
        t_j: t_j(args)?,
        warnings,
    })
}

/// DAB: operating point and the two bridge devices.
pub(super) struct DabArgs {
    pub op: DabOperatingPoint,
    pub primary: MosfetParams,
    pub secondary: MosfetParams,
    pub t_j: f64,
}

pub(super) fn dab_args(args: &Value) -> Result<DabArgs, String> {
    Ok(DabArgs {
        op: DabOperatingPoint {
            v_in: num(args, "v_in", None)?,
            v_out: num(args, "v_out", None)?,
            n: num(args, "n", None)?,
            l_s: num(args, "l_s", None)?,
            phase_shift: num(args, "phase_shift", None)?,
            f_sw: num(args, "f_sw", None)?,
        },
        primary: mosfet_arg(args, "primary_device")?,
        secondary: mosfet_arg(args, "secondary_device")?,
        t_j: t_j(args)?,
    })
}

/// Full bridge: operating point, primary switch and rectifier.
pub(super) struct FullBridgeArgs {
    pub op: FullBridgeOperatingPoint,
    pub primary: MosfetParams,
    pub rectifier: DiodeParams,
    pub t_j: f64,
}

pub(super) fn full_bridge_args(args: &Value) -> Result<FullBridgeArgs, String> {
    Ok(FullBridgeArgs {
        op: FullBridgeOperatingPoint {
            v_in: num(args, "v_in", None)?,
            v_out: num(args, "v_out", None)?,
            i_out: num(args, "i_out", None)?,
            n: num(args, "n", None)?,
            l_lk: num(args, "l_lk", None)?,
            i_ripple: num(args, "i_ripple", None)?,
            f_sw: num(args, "f_sw", None)?,
            c_oss: num(args, "c_oss", Some(0.0))?,
        },
        primary: mosfet_arg(args, "primary_device")?,
        rectifier: rectifier_arg(args, "rectifier")?.0,
        t_j: t_j(args)?,
    })
}

/// Flyback: operating point, switch and rectifier.
pub(super) struct FlybackArgs {
    pub op: FlybackOperatingPoint,
    pub switch: MosfetParams,
    pub rectifier: DiodeParams,
    pub synchronous: bool,
    pub t_j: f64,
}

pub(super) fn flyback_args(args: &Value) -> Result<FlybackArgs, String> {
    let (rectifier, synchronous) = rectifier_arg(args, "rectifier")?;
    Ok(FlybackArgs {
        op: FlybackOperatingPoint {
            v_in: num(args, "v_in", None)?,
            v_out: num(args, "v_out", None)?,
            i_out: num(args, "i_out", None)?,
            n: num(args, "n", None)?,
            l_m: num(args, "l_m", None)?,
            l_lk: num(args, "l_lk", Some(0.0))?,
            v_clamp: num(args, "v_clamp", Some(0.0))?,
            f_sw: num(args, "f_sw", None)?,
            c_oss: num(args, "c_oss", Some(0.0))?,
        },
        switch: mosfet_arg(args, "switch_device")?,
        rectifier,
        synchronous,
        t_j: t_j(args)?,
    })
}

/// Push-pull: operating point, switches and rectifier.
pub(super) struct PushPullArgs {
    pub op: PushPullOperatingPoint,
    /// Leakage inductance in H, given or assumed by the core.
    pub l_lk: f64,
    pub switches: MosfetParams,
    pub rectifier: DiodeParams,
    pub synchronous: bool,
    pub t_j: f64,
}

pub(super) fn push_pull_args(args: &Value) -> Result<PushPullArgs, String> {
    let (rectifier, synchronous) = rectifier_arg(args, "rectifier")?;
    let op = PushPullOperatingPoint {
        v_in: num(args, "v_in", None)?,
        v_out: num(args, "v_out", None)?,
        i_out: num(args, "i_out", None)?,
        n: num(args, "n", None)?,
        i_ripple: num(args, "i_ripple", None)?,
        f_sw: num(args, "f_sw", None)?,
    };
    let l_lk = match args.get("l_lk") {
        Some(v) if !v.is_null() => {
            let l = num(args, "l_lk", None)?;
            if l <= 0.0 {
                return Err(format!("l_lk = {l} H must be > 0"));
            }
            l
        }
        _ => op.assumed_leakage().map_err(|e| core_error(e, &[]))?,
    };
    Ok(PushPullArgs {
        op,
        l_lk,
        switches: mosfet_arg(args, "switches_device")?,
        rectifier,
        synchronous,
        t_j: t_j(args)?,
    })
}

/// The power direction from `args["direction"]` (`"forward"` by default).
pub(super) fn direction_arg(args: &Value) -> Result<PowerDirection, String> {
    match args.get("direction") {
        None => Ok(PowerDirection::Forward),
        Some(v) => match v.as_str() {
            Some("forward") => Ok(PowerDirection::Forward),
            Some("reverse") => Ok(PowerDirection::Reverse),
            _ => Err(format!(
                "direction must be \"forward\" or \"reverse\", got {v}"
            )),
        },
    }
}

/// CLLC: operating point and the two bridge devices.
pub(super) struct CllcArgs {
    pub op: CllcOperatingPoint,
    pub primary: MosfetParams,
    pub secondary: MosfetParams,
    pub t_j: f64,
}

pub(super) fn cllc_args(args: &Value) -> Result<CllcArgs, String> {
    Ok(CllcArgs {
        op: CllcOperatingPoint {
            v_in: num(args, "v_in", None)?,
            v_out: num(args, "v_out", None)?,
            n: num(args, "n", None)?,
            l_r1: num(args, "l_r1", None)?,
            c_r1: num(args, "c_r1", None)?,
            l_r2: num(args, "l_r2", None)?,
            c_r2: num(args, "c_r2", None)?,
            l_m: num(args, "l_m", None)?,
            f_sw: num(args, "f_sw", None)?,
            direction: direction_arg(args)?,
            c_oss: num(args, "c_oss", Some(0.0))?,
            t_dead: num(args, "t_dead", Some(0.0))?,
        },
        primary: mosfet_arg(args, "primary_device")?,
        secondary: mosfet_arg(args, "secondary_device")?,
        t_j: t_j(args)?,
    })
}

/// Bidirectional CLL: operating point and the two bridge devices.
pub(super) struct BidirectionalCllArgs {
    pub op: BidirectionalCllOperatingPoint,
    pub primary: MosfetParams,
    pub secondary: MosfetParams,
    pub t_j: f64,
}

pub(super) fn bidirectional_cll_args(args: &Value) -> Result<BidirectionalCllArgs, String> {
    Ok(BidirectionalCllArgs {
        op: BidirectionalCllOperatingPoint {
            v_in: num(args, "v_in", None)?,
            v_out: num(args, "v_out", None)?,
            n: num(args, "n", None)?,
            c_s: num(args, "c_s", None)?,
            l_s: num(args, "l_s", None)?,
            l_p: num(args, "l_p", None)?,
            f_sw: num(args, "f_sw", None)?,
            direction: direction_arg(args)?,
            c_oss: num(args, "c_oss", Some(0.0))?,
            t_dead: num(args, "t_dead", Some(0.0))?,
        },
        primary: mosfet_arg(args, "primary_device")?,
        secondary: mosfet_arg(args, "secondary_device")?,
        t_j: t_j(args)?,
    })
}

// ---------------------------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------------------------

/// One switch position in the case convention; `v_block` and `switching` are left out when
/// `None`.
fn position(
    i_avg: f64,
    i_rms: f64,
    i_on: f64,
    i_off: f64,
    v_block: Option<f64>,
    l: &Losses,
    turn_on: Option<TurnOnBasis>,
) -> Value {
    let mut m = Map::new();
    m.insert("i_avg_a".into(), json!(i_avg));
    m.insert("i_rms_a".into(), json!(i_rms));
    m.insert("i_on_a".into(), json!(i_on));
    m.insert("i_off_a".into(), json!(i_off));
    if let Some(v) = v_block {
        m.insert("v_block_v".into(), json!(v));
    }
    m.insert("conduction_w".into(), json!(l.conduction));
    m.insert("switching_w".into(), json!(l.switching));
    m.insert("turn_on".into(), json!(turn_on));
    Value::Object(m)
}

/// Warnings of a loss tool: the texts of the argument handling, then those of the turn-on energies.
fn warnings(texts: Vec<String>, turn_on: &[Option<TurnOnBasis>]) -> ResultWarnings {
    let mut w = ResultWarnings::default();
    texts.into_iter().for_each(|t| w.text(t));
    w.losses(&jouleon_io::turn_on_warnings(turn_on.iter().copied()));
    w
}

/// `null` when the efficiency is undefined (no power flow, losses above the input).
fn eff(p_out: f64, p_loss: f64) -> Value {
    efficiency(p_out, p_loss).map_or(Value::Null, |e| json!(e))
}

pub(super) fn boost_losses(args: &Value) -> Result<Value, String> {
    let a = boost_args(args)?;
    let sync = matches!(a.rectifier, BoostRectifier::Synchronous(_));
    let l =
        a.op.losses(&a.rectifier, &a.low_side, (a.t_j, a.t_j))
            .map_err(|e| core_error(e, &["high_side", "low_side"]))?;
    let w = a.op.waveform(sync).map_err(|e| core_error(e, &[]))?;
    let p_out = a.op.p_out().map_err(|e| core_error(e, &[]))?;
    let turn_on =
        a.op.turn_on_basis(&a.rectifier, &a.low_side)
            .map_err(|e| core_error(e, &[]))?;
    let mut out = boost_result(&a.op, &w, &l, sync, p_out, turn_on);
    warnings(a.warnings, &[turn_on.0, turn_on.1]).insert_into(&mut out);
    Ok(out)
}

fn boost_result(
    op: &BoostOperatingPoint,
    w: &BoostWaveform,
    l: &jouleon_core::topology::BoostLosses,
    sync: bool,
    p_out: f64,
    (on_hs, on_ls): (Option<TurnOnBasis>, Option<TurnOnBasis>),
) -> Value {
    // Q: drain to source; the synchronous rectifier carries its current source to drain
    // (negative); the diode anode to cathode.
    let s = if sync { -1.0 } else { 1.0 };
    let (i_on_hs, i_off_hs) = (s * w.i_peak, s * w.i_valley);
    json!({
        "mode": match w.mode { jouleon_core::topology::BoostMode::Ccm => "ccm", _ => "dcm" },
        "duty": w.duty,
        "i_l_avg_a": w.i_l_avg,
        "i_l_valley_a": w.i_valley,
        "i_l_peak_a": w.i_peak,
        "i_in_avg_a": w.i_l_avg,
        "p_out_w": p_out,
        "low_side": position(w.i_avg_switch, w.i_rms_switch, w.i_valley, w.i_peak, Some(op.v_out), &l.low_side, on_ls),
        "high_side": position(s * w.i_avg_rectifier, w.i_rms_rectifier, i_on_hs, i_off_hs, Some(op.v_out), &l.high_side, on_hs),
        "total_w": l.total(),
        "efficiency_switches_only": eff(p_out, l.total()),
    })
}

pub(super) fn dab_losses(args: &Value) -> Result<Value, String> {
    let a = dab_args(args)?;
    let switches = vec![a.primary.clone(); 4]
        .into_iter()
        .chain(vec![a.secondary.clone(); 4])
        .collect::<Vec<_>>();
    let r =
        a.op.losses(&switches, &[a.t_j; DAB_SWITCHES])
            .map_err(|e| core_error(e, &[]))?;
    let p = a.op.p_out().map_err(|e| core_error(e, &[]))?;
    let (i_in, i_out) = (
        a.op.i_in_avg().map_err(|e| core_error(e, &[]))?,
        a.op.i_out_avg().map_err(|e| core_error(e, &[]))?,
    );
    let c = &r.currents;
    // The switched current of a bridge is what its legs commutate (core); the switch that
    // turns on carries -i_switched (drain to source), the one that turns off +i_switched.
    let bridge = |first: usize, i_switched: f64| {
        let mut m = Map::new();
        for (k, name) in POSITIONS.iter().enumerate() {
            let s = &r.switches[first + k];
            m.insert(
                (*name).into(),
                position(
                    s.i_avg,
                    s.i_rms,
                    -i_switched,
                    i_switched,
                    None,
                    &s.losses,
                    s.turn_on,
                ),
            );
        }
        Value::Object(m)
    };
    let mut out = json!({
        "power_w": p,
        "i_in_avg_a": i_in,
        "i_out_avg_a": i_out,
        "i_l_start_a": c.i_0,
        "i_l_rms_a": c.i_rms,
        "i_l_peak_a": c.i_peak,
        "transformer_secondary_rms_a": c.i_rms_secondary,
        "zvs_primary": c.zvs_primary,
        "zvs_secondary": c.zvs_secondary,
        "primary": bridge(0, c.i_switched_primary),
        "secondary": bridge(4, c.i_switched_secondary),
        "total_w": r.total(),
        "efficiency_switches_only": eff(p, r.total()),
    });
    let turn_on: Vec<_> = r.switches.iter().map(|s| s.turn_on).collect();
    warnings(Vec::new(), &turn_on).insert_into(&mut out);
    Ok(out)
}

pub(super) fn full_bridge_losses(args: &Value) -> Result<Value, String> {
    let a = full_bridge_args(args)?;
    let r = jouleon_core::topology::full_bridge_losses(
        &a.op,
        &std::array::from_fn::<_, FULL_BRIDGE_POSITIONS, _>(|_| a.primary.clone()),
        &std::array::from_fn::<_, FULL_BRIDGE_POSITIONS, _>(|_| a.rectifier.clone()),
        &[a.t_j; 2 * FULL_BRIDGE_POSITIONS],
    )
    .map_err(|e| core_error(e, &[]))?;
    let p = a.op.p_out().map_err(|e| core_error(e, &[]))?;
    let w = &r.waveforms;
    let mut primary = Map::new();
    let mut rectifier = Map::new();
    for (k, name) in POSITIONS.iter().enumerate() {
        // Leg a leads, leg b lags; the switch turning on carries minus the leg's transition
        // current (zero-voltage turn-on against the body diode), the one turning off plus it.
        let (i_avg, i_tr) = if k < 2 {
            (w.i_switch_avg_leading, w.i_leading)
        } else {
            (w.i_switch_avg_lagging, w.i_lagging)
        };
        primary.insert(
            (*name).into(),
            position(
                i_avg,
                w.i_switch_rms,
                -i_tr,
                i_tr,
                None,
                &r.primary[k],
                None,
            ),
        );
        rectifier.insert(
            (*name).into(),
            json!({
                "i_avg_a": w.i_rectifier_avg,
                "i_rms_a": w.i_rectifier_rms,
                "conduction_w": r.rectifier[k].conduction,
                "switching_w": r.rectifier[k].switching,
            }),
        );
    }
    Ok(json!({
        "duty": w.duty,
        "duty_eff": w.duty_eff,
        "duty_loss": w.duty_loss,
        "t_commutation_s": w.t_commutation,
        "i_in_avg_a": w.i_in_avg,
        "i_l_valley_a": w.i_valley,
        "i_l_peak_a": w.i_peak,
        "transformer_primary_rms_a": w.i_primary_rms,
        "lagging_zvs_energy_j": w.e_zvs_lagging,
        "zvs_leading": w.zvs_leading,
        "zvs_lagging": w.zvs_lagging,
        "primary": Value::Object(primary),
        "rectifier": Value::Object(rectifier),
        "total_w": r.total(),
        "efficiency_switches_only": eff(p, r.total()),
        "warnings": Vec::<String>::new(),
    }))
}

pub(super) fn flyback_losses(args: &Value) -> Result<Value, String> {
    let a = flyback_args(args)?;
    let w = a.op.waveforms().map_err(|e| core_error(e, &[]))?;
    let l =
        a.op.losses(&a.switch, &a.rectifier, (a.t_j, a.t_j))
            .map_err(|e| core_error(e, &["switch", "rectifier"]))?;
    let p = a.op.p_out().map_err(|e| core_error(e, &[]))?;
    let s = if a.synchronous { -1.0 } else { 1.0 };
    let turn_on =
        a.op.turn_on_basis(&a.switch, &a.rectifier)
            .map_err(|e| core_error(e, &[]))?;
    let mut out = json!({
        "mode": match w.mode { FlybackMode::Continuous => "ccm", FlybackMode::Discontinuous => "dcm" },
        "duty": w.duty,
        "i_m_on_avg_a": w.i_m_on_avg,
        "i_m_valley_a": w.i_valley,
        "i_m_peak_a": w.i_peak,
        "duty_eff": w.duty_eff,
        "t_commutation_s": w.t_commutation,
        "i_m_turn_on_a": w.i_m_turn_on,
        "clamp_w": l.p_clamp,
        "switch": position(
            w.i_switch_avg,
            w.i_switch_rms,
            w.i_switch_on,
            w.i_switch_off,
            Some(w.v_switch_off),
            &l.switch,
            turn_on,
        ),
        "rectifier": position(
            s * w.i_rectifier_avg,
            w.i_rectifier_rms,
            s * w.i_rectifier_on,
            s * w.i_rectifier_off,
            Some(w.v_rectifier_off),
            &l.rectifier,
            None,
        ),
        "total_w": l.total(),
        "efficiency_switches_only": eff(p, l.total()),
    });
    warnings(Vec::new(), &[turn_on]).insert_into(&mut out);
    Ok(out)
}

pub(super) fn push_pull_losses(args: &Value) -> Result<Value, String> {
    let a = push_pull_args(args)?;
    let l =
        a.op.losses_with_leakage(
            [&a.switches, &a.switches],
            [&a.rectifier, &a.rectifier],
            [a.t_j; 4],
            a.l_lk,
        )
        .map_err(|e| core_error(e, &[]))?;
    let p = a.op.p_out().map_err(|e| core_error(e, &[]))?;
    let w = a.op.waveforms().map_err(|e| core_error(e, &[]))?;
    let s = if a.synchronous { -1.0 } else { 1.0 };
    let turn_on =
        a.op.turn_on_basis([&a.switches; 2], [&a.rectifier; 2])
            .map_err(|e| core_error(e, &[]))?;
    let side = |k: usize| {
        (
            position(
                w.i_switch_avg,
                w.i_switch_rms,
                w.i_switch_on,
                w.i_switch_off,
                Some(w.v_switch_off),
                &l.switches[k],
                turn_on[k],
            ),
            position(
                s * w.i_rectifier_avg,
                w.i_rectifier_rms,
                s * w.i_rectifier_on,
                s * w.i_rectifier_off,
                Some(w.v_rectifier_off),
                &l.rectifiers[k],
                None,
            ),
        )
    };
    let ((sa, ra), (sb, rb)) = (side(0), side(1));
    let mut out = json!({
        "duty": w.duty,
        "i_in_avg_a": w.i_in_avg,
        "l_lk_h": a.l_lk,
        "clamp_w": a.op.clamp_loss(a.l_lk).map_err(|e| core_error(e, &[]))?,
        "switches": { "a": sa, "b": sb },
        "rectifier": { "a": ra, "b": rb },
        "total_w": l.total(),
        "efficiency_switches_only": eff(p, l.total()),
    });
    warnings(Vec::new(), &turn_on).insert_into(&mut out);
    Ok(out)
}

/// The model of the resonant tools from `args["method"]`: `true` for the first-harmonic approximation.
fn is_fha(args: &Value) -> Result<bool, String> {
    match args.get("method").map(|v| (v, v.as_str())) {
        None | Some((_, Some("exact"))) => Ok(false),
        Some((_, Some("fha"))) => Ok(true),
        Some((v, _)) => Err(format!("method must be \"exact\" or \"fha\", got {v}")),
    }
}

/// The quantities that both models of a resonant converter have, as the core gives them.
struct Resonant<'a> {
    direction: PowerDirection,
    gain: f64,
    zvs: bool,
    p_out: f64,
    i_out: f64,
    i_in: f64,
    i_1_rms: f64,
    i_2_rms: f64,
    i_m_rms: f64,
    switches: &'a [ResonantSwitch],
    total: f64,
    transition: Option<&'a ZvsResult>,
    /// Keys and values of this model only, first the method.
    own: Vec<(&'static str, Value)>,
}

macro_rules! resonant {
    ($r:expr, $s:expr, $own:expr) => {
        Resonant {
            direction: $s.direction,
            gain: $s.gain,
            zvs: $s.zvs,
            p_out: $s.p_out,
            i_out: $s.i_out,
            i_in: $s.i_in,
            i_1_rms: $s.i_1_rms,
            i_2_rms: $s.i_2_rms,
            i_m_rms: $s.i_m_rms,
            switches: &$r.switches,
            total: $r.total(),
            transition: $r.zvs.as_ref(),
            own: $own,
        }
    };
}

impl<'a> From<&'a ResonantLosses> for Resonant<'a> {
    fn from(r: &'a ResonantLosses) -> Self {
        let f = &r.fha;
        let own = vec![
            ("method", json!("fha")),
            ("r_ac_ohm", json!(f.r_ac)),
            ("q", json!(f.q)),
            ("phi_rad", json!(f.phi)),
        ];
        resonant!(r, f, own)
    }
}

impl<'a> From<&'a ResonantExactLosses> for Resonant<'a> {
    fn from(r: &'a ResonantExactLosses) -> Self {
        let s = &r.state;
        let own = vec![
            ("method", json!("exact")),
            ("conduction", json!(s.conduction)),
        ];
        resonant!(r, s, own)
    }
}

/// Result of a resonant converter: `cllc` is the CLLC operating point (CLLC keys), `None` for
/// the CLL; every number is a field of the core's result.
fn resonant_result(
    r: Resonant,
    v_in: f64,
    v_out: f64,
    cllc: Option<&CllcOperatingPoint>,
    f_r_hz: f64,
) -> Value {
    let mut m = Map::new();
    let fha = r.own.iter().any(|(_, v)| v == "fha");
    for (key, value) in r.own {
        m.insert(key.into(), value);
    }
    m.insert(
        "direction".into(),
        json!(match r.direction {
            PowerDirection::Forward => "forward",
            PowerDirection::Reverse => "reverse",
        }),
    );
    m.insert("f_r_hz".into(), json!(f_r_hz));
    if let Some(o) = cllc {
        m.insert("f_r2_hz".into(), json!(o.f_r2()));
    }
    m.insert("gain".into(), json!(r.gain));
    m.insert("zvs".into(), json!(r.zvs));
    m.insert("p_out_w".into(), json!(r.p_out));
    m.insert("i_out_a".into(), json!(r.i_out));
    m.insert("i_in_avg_a".into(), json!(r.i_in));
    let (tank, secondary) = if cllc.is_some() {
        ("primary_tank_rms_a", "secondary_tank_rms_a")
    } else {
        ("tank_rms_a", "transformer_secondary_rms_a")
    };
    m.insert(tank.into(), json!(r.i_1_rms));
    m.insert(secondary.into(), json!(r.i_2_rms));
    m.insert("magnetizing_rms_a".into(), json!(r.i_m_rms));
    let bridge = |first: usize, v_dc: f64| {
        let mut b = Map::new();
        for (k, name) in POSITIONS.iter().enumerate() {
            let s = &r.switches[first + k];
            b.insert(
                (*name).into(),
                json!({
                    "i_rms_a": s.i_rms,
                    "i_on_a": s.i_turn_on,
                    "i_off_a": s.i_turn_off,
                    "v_block_v": v_dc,
                    "conduction_w": s.losses.conduction,
                    "switching_w": s.losses.switching,
                    "turn_on": s.turn_on,
                }),
            );
        }
        Value::Object(b)
    };
    m.insert("primary".into(), bridge(0, v_in));
    m.insert("secondary".into(), bridge(4, v_out));
    m.insert("total_w".into(), json!(r.total));
    m.insert("efficiency_switches_only".into(), eff(r.p_out, r.total));
    let mut texts = Vec::<String>::new();
    if fha {
        texts.push(
            "first-harmonic approximation: power and losses can be off by more than a factor of two \
             away from the series resonance; method \"exact\" has no such error"
                .into(),
        );
    }
    if !r.zvs {
        texts.push(
            "the current at the turn-on of the driving bridge is not negative: it does not turn on at \
             zero voltage"
                .into(),
        );
    }
    if let Some(z) = r.transition {
        m.insert(
            "zvs_transition".into(),
            json!({
                "q_required_c": z.q_required,
                "q_available_c": z.q_available,
                "zvs_margin": z.zvs_margin,
                "t_transition_s": z.t_transition,
                "v_residual_v": z.v_residual,
                "e_on_j": z.e_on,
            }),
        );
        if let Some(w) = z.warning() {
            texts.push(w);
        }
    }
    let turn_on: Vec<_> = r.switches.iter().map(|s| s.turn_on).collect();
    let mut out = Value::Object(m);
    warnings(texts, &turn_on).insert_into(&mut out);
    out
}

/// The eight switches of a resonant converter: four primary, four secondary.
fn bridges(primary: &MosfetParams, secondary: &MosfetParams) -> Vec<MosfetParams> {
    [primary, secondary]
        .iter()
        .flat_map(|m| vec![(*m).clone(); 4])
        .collect()
}

pub(super) fn cllc_losses(args: &Value) -> Result<Value, String> {
    let a = cllc_args(args)?;
    let (o, sw) = (&a.op, bridges(&a.primary, &a.secondary));
    let t_j = [a.t_j; RESONANT_SWITCHES];
    let result = |r: Resonant| resonant_result(r, o.v_in, o.v_out, Some(o), o.f_r1());
    let error = |e| core_error(e, &[]);
    Ok(if is_fha(args)? {
        result((&o.losses(&sw, &t_j).map_err(error)?).into())
    } else {
        result((&o.exact_losses(&sw, &t_j).map_err(error)?).into())
    })
}

pub(super) fn bidirectional_cll_losses(args: &Value) -> Result<Value, String> {
    let a = bidirectional_cll_args(args)?;
    let (o, sw) = (&a.op, bridges(&a.primary, &a.secondary));
    let t_j = [a.t_j; RESONANT_SWITCHES];
    let result = |r: Resonant| resonant_result(r, o.v_in, o.v_out, None, o.f_r());
    let error = |e| core_error(e, &[]);
    Ok(if is_fha(args)? {
        result((&o.losses(&sw, &t_j).map_err(error)?).into())
    } else {
        result((&o.exact_losses(&sw, &t_j).map_err(error)?).into())
    })
}

/// Result keys of a resonant `periodic_steady_state` (mode 3) in the case convention of the
/// mode-1 tools (`cllc_losses`, `bidirectional_cll_losses`), read from the core's periodic
/// steady state: DC port powers and currents from the sources V_1 / V_2, winding and switch
/// currents from the element waveforms, the magnetizing current from the core's
/// `transformer_losses`, and the switch currents at turn-on / turn-off from the core's
/// switching events of the period (null when the switch does not change state).
pub(super) fn resonant_period_result(
    r: &PeriodicResult,
    cllc: bool,
    f_r_hz: f64,
    f_r2_hz: Option<f64>,
    v_in: f64,
    v_out: f64,
    direction: PowerDirection,
) -> Result<Map<String, Value>, String> {
    let stats = |name: &str| {
        r.current_stats(name)
            .ok_or_else(|| format!("internal: template has no element {name}"))
    };
    let p_out = r.power("V_2").unwrap_or(0.0);
    let mut m = Map::new();
    m.insert(
        "direction".into(),
        json!(match direction {
            PowerDirection::Forward => "forward",
            PowerDirection::Reverse => "reverse",
        }),
    );
    m.insert("f_r_hz".into(), json!(f_r_hz));
    if let Some(f) = f_r2_hz {
        m.insert("f_r2_hz".into(), json!(f));
    }
    // Absorbed power of V_2 (> 0 forward); V_2 absorbs, V_1 delivers (current a → b of the
    // source is the current into its positive terminal).
    m.insert("p_out_w".into(), json!(p_out));
    m.insert("i_out_a".into(), json!(stats("V_2")?.avg));
    m.insert("i_in_avg_a".into(), json!(-stats("V_1")?.avg));
    if cllc {
        m.insert("primary_tank_rms_a".into(), json!(stats("C_r1")?.rms));
        m.insert("secondary_tank_rms_a".into(), json!(stats("C_r2")?.rms));
    } else {
        m.insert("tank_rms_a".into(), json!(stats("C_s")?.rms));
        m.insert(
            "transformer_secondary_rms_a".into(),
            json!(stats("T.2")?.rms),
        );
    }
    let w = &r.solution.waveforms;
    let t_a = w.times.first().copied().unwrap_or(0.0);
    let tl = transformer_losses(&r.template.circuit, w, (t_a, t_a + r.solution.period))
        .map_err(|e| core_error(e, &[]))?;
    let i_m = tl
        .first()
        .ok_or("internal: template has no transformer")?
        .i_m_rms;
    m.insert("magnetizing_rms_a".into(), json!(i_m));
    let c = &r.template.circuit;
    // Last state change of the period per element (the periodic steady state repeats them).
    let event_current = |name: &str, on: bool| {
        let j = c.elements.iter().position(|e| e.name == name)?;
        w.events
            .iter()
            .rev()
            .find(|e| e.element == j && e.on == on)
            .map(|e| e.current)
    };
    let bridge = |first: usize, v_dc: f64| -> Result<Value, String> {
        let mut b = Map::new();
        for (k, pos) in POSITIONS.iter().enumerate() {
            let name = RESONANT_SWITCH_NAMES[first + k];
            let s = stats(name)?;
            let l = &r.losses.devices[first + k].losses;
            b.insert(
                (*pos).into(),
                json!({
                    "i_avg_a": s.avg,
                    "i_rms_a": s.rms,
                    "i_on_a": event_current(name, true),
                    "i_off_a": event_current(name, false),
                    "v_block_v": v_dc,
                    "conduction_w": l.conduction,
                    "switching_w": l.switching,
                    "turn_on": r.losses.devices[first + k].turn_on,
                }),
            );
        }
        Ok(Value::Object(b))
    };
    m.insert("primary".into(), bridge(0, v_in)?);
    m.insert("secondary".into(), bridge(4, v_out)?);
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fet() -> Value {
        json!({ "r_ds_on_25": 0.004, "e_on_ref": 6e-5, "e_off_ref": 4e-5, "i_ref": 50.0, "v_ref": 50.0 })
    }

    fn boost() -> Value {
        json!({ "v_in": 12.0, "v_out": 48.0, "i_out": 5.0, "i_ripple": 4.0, "f_sw": 2e5,
                "high_side_device": fet(), "low_side_device": fet() })
    }

    #[test]
    fn boost_inductance_and_ripple_must_agree() {
        // L for 4 A at D = 0.75: 12·0.75/(4·2e5) = 11.25 µH.
        let mut a = boost();
        a["l"] = json!(11.25e-6);
        assert!(boost_losses(&a).is_ok());
        a["l"] = json!(22.5e-6);
        let e = boost_losses(&a).unwrap_err();
        assert!(e.contains("disagree"), "{e}");
        let mut b = boost();
        b.as_object_mut().unwrap().remove("i_ripple");
        b["l"] = json!(11.25e-6);
        let r = boost_losses(&b).unwrap();
        assert!((r["i_l_peak_a"].as_f64().unwrap() - 22.0).abs() < 1e-9);
    }

    #[test]
    fn rectifier_and_device_errors_are_clear() {
        let mut a = boost();
        a["high_side_diode"] = json!({ "v_f0": 0.4, "r_f": 0.01 });
        assert!(boost_losses(&a).unwrap_err().contains("not both"));
        let mut b = boost();
        b.as_object_mut().unwrap().remove("high_side_device");
        assert!(boost_losses(&b).unwrap_err().contains("high_side"));
        let mut c = boost();
        c["low_side_device"] = json!("no-such-part");
        assert!(boost_losses(&c).unwrap_err().contains("unknown component"));
    }

    #[test]
    fn core_errors_pass_through() {
        let mut a = boost();
        a["v_out"] = json!(6.0);
        assert!(boost_losses(&a).is_err());
        let d = json!({ "v_in": 800.0, "v_out": 400.0, "n": 2.0, "l_s": 6e-5, "phase_shift": 2.0,
                        "f_sw": 1e5, "primary_device": fet(), "secondary_device": fet() });
        assert!(dab_losses(&d).is_err());
    }

    #[test]
    fn push_pull_needs_a_rectifier() {
        let a = json!({ "v_in": 48.0, "v_out": 5.0, "i_out": 20.0, "n": 4.0, "i_ripple": 6.0,
                        "f_sw": 2e5, "switches_device": fet() });
        assert!(push_pull_losses(&a).unwrap_err().contains("rectifier"));
    }
}
