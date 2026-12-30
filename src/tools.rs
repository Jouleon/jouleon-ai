//! Tool definitions shared by the AI assistant and the MCP server.
//!
//! Every tool only translates JSON arguments into `jouleon-core` calls and core results back into
//! JSON. No physics is computed here (AGENTS.md rules 1 and 2). Core errors become tool errors
//! that keep the core's message (see [`core_error`]).

use jouleon_core::circuit::templates::TEMPLATE_R_OFF;
use jouleon_core::coupling::FixedPointOptions;
use jouleon_core::losses::{
    DiodeParams, EnergyScaling, FreewheelData, IgbtParams, LossWarning, Losses, MosfetParams,
};
use jouleon_core::thermal::{
    Cauer, CauerElement, Foster, FosterElement, HeatsinkDevice, SharedHeatsink,
};
use jouleon_core::topology::{
    efficiency, B6OperatingPoint, BuckOperatingPoint, HalfBridgeOperatingPoint,
};
use serde::Deserialize;
use serde_json::{json, Value};

mod arguments;
mod cancel;
mod circuit;
pub(crate) mod controller;
mod custom2d;
mod datasheet;
mod design;
mod edge;
mod emc_filter;
mod emission;
mod fem_input;
mod field2d;
mod frequency;
#[cfg(not(target_arch = "wasm32"))]
mod local_path;
mod magnetics;
mod measurement;
mod mission;
mod optimizer;
pub(crate) mod own_circuit;
mod passives;
mod plecs;
mod probe;
mod radiated;
mod schematic;
mod signals;
pub(crate) mod sketch;
mod stray2d;
mod thermal2d;
mod topology;
mod transformer;
mod transient2d;
mod workspace;

pub use cancel::cancellable;

pub(crate) use schematic::controller_json;

/// Description of a tool with a JSON schema for its input.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
    pub name: &'static str,
    pub description: &'static str,
    pub input_schema: Value,
}

/// Top-level JSON Schema keywords that [`ToolSpec::client_input_schema`] removes.
pub const TOP_LEVEL_COMBINATORS: &[&str] = &["allOf", "anyOf", "oneOf", "if", "then", "else"];

impl ToolSpec {
    /// The input schema as sent to tool-use APIs and MCP clients: [`ToolSpec::input_schema`]
    /// without the top-level combinators [`TOP_LEVEL_COMBINATORS`].
    ///
    /// Some tool-use APIs reject `allOf`/`anyOf`/`oneOf` at the top level of a tool schema. The
    /// tools that carry them (template-dependent `required` of the field tools) state the same
    /// rules in their description, and `tools::call` checks them, so nothing is lost for a
    /// client. Combinators below the top level (e.g. `core.oneOf` of `magnetics_losses`) stay.
    /// The local backend's grammar uses the full [`ToolSpec::input_schema`].
    pub fn client_input_schema(&self) -> Value {
        let mut schema = self.input_schema.clone();
        if let Value::Object(m) = &mut schema {
            for k in TOP_LEVEL_COMBINATORS {
                m.remove(*k);
            }
        }
        schema
    }
}

/// All tools that Jouleon offers.
pub fn specs() -> Vec<ToolSpec> {
    let mut specs = base_specs();
    let transient = specs
        .iter()
        .find(|s| s.name == "transient_simulate")
        .map(|s| s.input_schema.clone())
        .unwrap_or_default();
    specs.extend(topology::specs());
    specs.extend([
        ToolSpec {
            name: "workspace_changes_since_tag",
            description: workspace::DESCRIPTION,
            input_schema: workspace::schema(),
        },
        ToolSpec {
            name: "load_profile_simulate",
            description: mission::DESCRIPTION,
            input_schema: mission::input_schema(),
        },
        ToolSpec {
            name: "circuit_losses",
            description: own_circuit::LOSSES_DESCRIPTION,
            input_schema: own_circuit::losses_schema(project_schema()),
        },
        ToolSpec {
            name: "circuit_frequency_response",
            description: frequency::DESCRIPTION,
            input_schema: frequency::schema(project_schema()),
        },
        ToolSpec {
            name: "nonlinear_characteristic",
            description: own_circuit::CHARACTERISTIC_DESCRIPTION,
            input_schema: own_circuit::characteristic_schema(),
        },
        ToolSpec {
            name: "magnetics_design",
            description: design::DESCRIPTION,
            input_schema: design::input_schema(),
        },
        ToolSpec {
            name: "optimize_design",
            description: optimizer::DESCRIPTION,
            input_schema: optimizer::input_schema(),
        },
        ToolSpec {
            name: "schematic_create",
            description: schematic::CREATE_DESCRIPTION,
            input_schema: schematic::create_schema(&transient),
        },
        ToolSpec {
            name: "schematic_to_netlist",
            description: schematic::NETLIST_DESCRIPTION,
            input_schema: schematic::netlist_schema(),
        },
        ToolSpec {
            name: "schematic_simulate",
            description: schematic::SIMULATE_DESCRIPTION,
            input_schema: schematic::simulate_schema(&transient),
        },
        ToolSpec {
            name: "switching_edge",
            description: edge::EDGE_DESCRIPTION,
            input_schema: edge::edge_schema(&schematic::simulate_schema(&transient)),
        },
        ToolSpec {
            name: "signal_analysis",
            description: signals::DESCRIPTION,
            input_schema: signals::input_schema(&schematic::schematic_schema(), project_schema()),
        },
        ToolSpec {
            name: "conducted_emission",
            description: emission::DESCRIPTION,
            input_schema: emission::input_schema(&schematic::schematic_schema(), project_schema()),
        },
        ToolSpec {
            name: "radiated_emission",
            description: radiated::DESCRIPTION,
            input_schema: radiated::input_schema(project_schema()),
        },
        ToolSpec {
            name: "emc_filter_response",
            description: emc_filter::RESPONSE_DESCRIPTION,
            input_schema: emc_filter::response_schema(
                &schematic::schematic_schema(),
                project_schema(),
            ),
        },
        ToolSpec {
            name: "emc_filter_design",
            description: emc_filter::DESIGN_DESCRIPTION,
            input_schema: emc_filter::design_schema(
                &schematic::schematic_schema(),
                project_schema(),
            ),
        },
        ToolSpec {
            name: "emc_trade_off",
            description: emc_filter::TRADE_OFF_DESCRIPTION,
            input_schema: emc_filter::trade_off_schema(
                &schematic::schematic_schema(),
                project_schema(),
            ),
        },
        ToolSpec {
            name: "simulate_mission",
            description: mission::SIMULATE_MISSION_DESCRIPTION,
            input_schema: mission::simulate_mission_schema(),
        },
        ToolSpec {
            name: "rainflow",
            description: mission::RAINFLOW_DESCRIPTION,
            input_schema: mission::rainflow_schema(),
        },
        ToolSpec {
            name: "lifetime_estimate",
            description: mission::LIFETIME_DESCRIPTION,
            input_schema: mission::lifetime_schema(),
        },
        ToolSpec {
            name: "transformer_design",
            description: transformer::DESCRIPTION,
            input_schema: transformer::input_schema(),
        },
        ToolSpec {
            name: "measurement_chain",
            description: measurement::DESCRIPTION,
            input_schema: measurement::input_schema(),
        },
        ToolSpec {
            name: "lc_from_parameters",
            description: passives::LC_DESCRIPTION,
            input_schema: passives::lc_schema(),
        },
        ToolSpec {
            name: "converter_filter_design",
            description: passives::FILTER_DESCRIPTION,
            input_schema: passives::filter_schema(),
        },
        ToolSpec {
            name: "controller_design",
            description: controller::DESCRIPTION,
            input_schema: controller::schema(),
        },
    ]);
    specs
}

/// The tools of Jouleon 1.x (order and content unchanged).
fn base_specs() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            name: "list_components",
            description: "List the semiconductor switches in the Jouleon component library: \
                          MOSFET-like switches first (kind mosfet: v_ds_max in V, r_ds_on_25 in Ω, \
                          r_th_jc in K/W), then IGBT switch positions with antiparallel diode \
                          (kind igbt: v_ces_max in V, i_c_nom in A, r_th_jc of the IGBT and \
                          r_th_jc_diode in K/W), then thyristors for a schematic (kind thyristor: v_drm in V, \
                          i_t_av in A, t_q in s, r_th_jc in K/W). Every entry has source: {kind: example} for \
                          generic example parts or {kind: datasheet, title, manufacturer, \
                          document_number, revision, page, url} to cite a real part. Full \
                          records: get_component.",
            input_schema: json!({ "type": "object", "properties": {} }),
        },
        ToolSpec {
            name: "buck_losses",
            description: "Calculate conduction and switching losses and junction temperatures of a \
                          synchronous buck converter with electro-thermal coupling. The ripple is \
                          i_ripple or follows from the inductance l (CCM: (v_in - v_out)·D/(l·f_sw)); \
                          with both they must agree (rel 1e-3). Returns duty, i_ripple_a, per switch \
                          conduction_w, switching_w, turn_on (how the turn-on energy fits the freewheeling device: includes_recovery, no_recovery, \
                          not_stated, too_high, too_low, maybe_too_high, maybe_too_low; null without a hard turn-on), t_j_c, t_j_max_c (the part's maximum junction temperature in °C from the library, null if unknown), total_w, \
                          efficiency_switches_only and warnings (e.g. t_j_c above t_j_max_c, beyond the CCM boundary i_ripple/2 > i_out, or i_ripple = 0 \
                          assumed because neither l nor i_ripple was given) and \
                          warning_details (one object per loss-model warning in warnings, same order: code plus the raw values with their unit in the key, {code: buck_discontinuous_conduction, i_out_a, half_ripple_a}, {code: junction_temperature_above_maximum, t_j_c, t_j_max_c} or {code: turn_on_energy_mismatch, basis} (basis: the turn_on value); text-only warnings have none). \
                          Units: V, A, H, Hz, °C, K/W, W.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "v_in": { "type": "number", "description": "Input voltage in V" },
                    "v_out": { "type": "number", "description": "Output voltage in V" },
                    "i_out": { "type": "number", "description": "Output current in A" },
                    "i_ripple": { "type": "number", "description": "Peak-to-peak inductor ripple in A (default 0 when l is not given either)", "default": 0 },
                    "l": { "type": "number", "description": "Output inductance in H, > 0; alternative to i_ripple (ripple from the CCM volt-second balance)" },
                    "f_sw": { "type": "number", "description": "Switching frequency in Hz" },
                    "high_side": { "type": "string", "description": "Component id of the high-side switch" },
                    "low_side": { "type": "string", "description": "Component id of the low-side switch" },
                    "t_ambient": { "type": "number", "description": "Ambient temperature in °C", "default": 25 },
                    "r_th_case_ambient": { "type": "number", "description": "Case to ambient thermal resistance per switch in K/W" }
                },
                "required": ["v_in", "v_out", "i_out", "f_sw", "high_side", "low_side", "r_th_case_ambient"]
            }),
        },
        ToolSpec {
            name: "buck_thermal",
            description: "Electro-thermal steady state of a synchronous buck converter with both \
                          switches on one shared heat sink (junction -R_th,jc- case -R_th,cs- sink \
                          -R_th,sa- ambient). Each switch's losses are evaluated at its own junction \
                          temperature and the coupled fixed point is solved; thermal runaway is an \
                          error. Switches: device_id (library MOSFET) or device (inline values) for \
                          both, or per switch high_side_id / high_side_device and low_side_id / \
                          low_side_device. Ripple: i_ripple or the inductance l (as buck_losses). \
                          Also returns the output power, the efficiency counting only the switch \
                          losses, i_ripple_a, per switch turn_on (as buck_losses), t_j_max_c (the part's maximum junction temperature in °C from the library, null if unknown) and warnings (as buck_losses, \
                          including t_j_c above t_j_max_c) and \
                          warning_details (one object per loss-model warning in warnings, same order: code plus the raw values with their unit in the key, {code: buck_discontinuous_conduction, i_out_a, half_ripple_a}, {code: junction_temperature_above_maximum, t_j_c, t_j_max_c} or {code: turn_on_energy_mismatch, basis} (basis: the turn_on value); text-only warnings have none). \
                          Units: V, A, H, Hz, °C, K/W, Ω, J, W.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "v_in": { "type": "number", "description": "Input voltage in V, > 0" },
                    "v_out": { "type": "number", "description": "Output voltage in V, 0 < v_out < v_in" },
                    "i_out": { "type": "number", "description": "Output current in A, >= 0" },
                    "i_ripple": { "type": "number", "description": "Peak-to-peak inductor ripple in A, >= 0 (default 0 when l is not given either)", "default": 0 },
                    "l": { "type": "number", "description": "Output inductance in H, > 0; alternative to i_ripple (ripple from the CCM volt-second balance)" },
                    "f_sw": { "type": "number", "description": "Switching frequency in Hz" },
                    "device_id": { "type": "string", "description": "Component id of a library MOSFET used for both switches (e.g. example-si-100v); alternative to device and the per-switch fields" },
                    "device": buck_mosfet_schema("Inline MOSFET used for both switches; alternative to device_id and the per-switch fields"),
                    "high_side_id": buck_switch_id_schema("high-side"),
                    "high_side_device": buck_mosfet_schema("Inline high-side MOSFET; alternative to high_side_id, device_id, device"),
                    "low_side_id": buck_switch_id_schema("low-side"),
                    "low_side_device": buck_mosfet_schema("Inline low-side MOSFET; alternative to low_side_id, device_id, device"),
                    "t_ambient": { "type": "number", "description": "Ambient temperature in °C", "default": 25 },
                    "r_th_sink_ambient": { "type": "number", "description": "Heat sink to ambient thermal resistance in K/W, > 0" },
                    "high_side_thermal": buck_thermal_path_schema("high-side"),
                    "low_side_thermal": buck_thermal_path_schema("low-side")
                },
                "required": ["v_in", "v_out", "i_out", "f_sw", "r_th_sink_ambient", "high_side_thermal", "low_side_thermal"]
            }),
        },
        ToolSpec {
            name: "half_bridge_losses",
            description: "Calculate conduction and switching losses and junction temperatures of a \
                          synchronous DC-DC half bridge (MOSFET leg with inductor) in buck or boost \
                          mode, with electro-thermal coupling. The sign of the inductor current at \
                          each commutation decides which switch switches hard. Per switch also turn_on (as buck_losses) and \
                          t_j_max_c (the part's maximum junction temperature in °C from the library, null if unknown); warnings list junction temperatures above it, \
                          warning_details (one object per loss-model warning in warnings, same order: code plus the raw values with their unit in the key, {code: junction_temperature_above_maximum, t_j_c, t_j_max_c} or {code: turn_on_energy_mismatch, basis} (basis: the turn_on value); text-only warnings have none). \
                          Units: V, A, Hz, °C, K/W.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "v_dc": { "type": "number", "description": "DC-link (high-side) voltage in V, > 0" },
                    "v_out": { "type": "number", "description": "Voltage at the inductor's far terminal in V, 0 < v_out < v_dc" },
                    "i_l_avg": { "type": "number", "description": "Signed average inductor current in A, positive out of the switch node (buck mode), negative for boost mode" },
                    "i_ripple": { "type": "number", "description": "Peak-to-peak inductor ripple in A, >= 0", "default": 0 },
                    "f_sw": { "type": "number", "description": "Switching frequency in Hz" },
                    "high_side": { "type": "string", "description": "Component id of the high-side switch" },
                    "low_side": { "type": "string", "description": "Component id of the low-side switch" },
                    "t_ambient": { "type": "number", "description": "Ambient temperature in °C", "default": 25 },
                    "r_th_case_ambient": { "type": "number", "description": "Case to ambient thermal resistance per switch in K/W" }
                },
                "required": ["v_dc", "v_out", "i_l_avg", "f_sw", "high_side", "low_side", "r_th_case_ambient"]
            }),
        },
        ToolSpec {
            name: "b6_losses",
            description: "Calculate the conduction and switching losses of one IGBT and one diode of a \
                          two-level three-phase B6 inverter with sinusoidal PWM (m <= 1) at a given \
                          junction temperature, and the bridge total 6·(P_IGBT + P_diode). Device: \
                          inline values (device: linear on-state characteristics, switching \
                          energies scaled linearly with current and voltage) or a library IGBT \
                          (device_id: its own temperature coefficients and energy scaling). \
                          The diode's recovery loss is reverse_recovery_w (switching_w repeats \
                          it, deprecated, removed after one release). Units: V, A, Hz, °C, Ω, J, W.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "v_dc": { "type": "number", "description": "DC-link voltage in V, > 0" },
                    "i_peak": { "type": "number", "description": "Peak phase current in A, >= 0" },
                    "m": { "type": "number", "description": "Modulation index in 1, 0 <= m <= 1" },
                    "cos_phi": { "type": "number", "description": "Displacement power factor cos φ in 1, -1 <= cos φ <= 1 (negative: generator mode)" },
                    "f_sw": { "type": "number", "description": "Switching frequency in Hz" },
                    "t_j": { "type": "number", "description": "Junction temperature of IGBT and diode in °C" },
                    "device_id": b6_device_id_schema(),
                    "device": b6_device_schema("datasheet values at t_j")
                },
                "required": ["v_dc", "i_peak", "m", "cos_phi", "f_sw", "t_j"]
            }),
        },
        ToolSpec {
            name: "b6_thermal",
            description: "Electro-thermal steady state of a two-level three-phase B6 inverter with \
                          sinusoidal PWM (m <= 1): all 6 IGBTs and 6 diodes on one shared heat \
                          sink (junction -R_th,jc- case -R_th,cs- sink -R_th,sa- ambient). Each \
                          device's losses are evaluated at its own junction temperature and the \
                          fixed point is solved; thermal runaway is an error. Device: a library \
                          IGBT (device_id, with its temperature coefficients) or inline values \
                          (device, temperature-independent). Per device conduction_w, \
                          switching_w (turn-on + turn-off) and reverse_recovery_w in W as in \
                          evaluate_project; for the diodes switching_w still repeats \
                          reverse_recovery_w (deprecated, removed after one release). Per device also \
                          t_j_max_c (the part's maximum junction temperature in °C from the library, null if unknown); warnings list junction temperatures above it, \
                          warning_details (one object per loss-model warning in warnings, same order: code plus the raw values with their unit in the key, {code: junction_temperature_above_maximum, t_j_c, t_j_max_c}; text-only warnings have none). \
                          Units: V, A, Hz, °C, K/W, W.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "v_dc": { "type": "number", "description": "DC-link voltage in V, > 0" },
                    "i_peak": { "type": "number", "description": "Peak phase current in A, >= 0" },
                    "m": { "type": "number", "description": "Modulation index in 1, 0 <= m <= 1" },
                    "cos_phi": { "type": "number", "description": "Displacement power factor cos φ in 1, -1 <= cos φ <= 1 (negative: generator mode)" },
                    "f_sw": { "type": "number", "description": "Switching frequency in Hz" },
                    "device_id": b6_device_id_schema(),
                    "device": b6_device_schema("temperature-independent; reference temperature of the values is irrelevant"),
                    "t_ambient": { "type": "number", "description": "Ambient temperature in °C", "default": 25 },
                    "r_th_sink_ambient": { "type": "number", "description": "Heat sink to ambient thermal resistance in K/W, > 0" },
                    "igbt_thermal": b6_thermal_path_schema("IGBT"),
                    "diode_thermal": b6_thermal_path_schema("diode")
                },
                "required": ["v_dc", "i_peak", "m", "cos_phi", "f_sw", "r_th_sink_ambient", "igbt_thermal", "diode_thermal"]
            }),
        },
        ToolSpec {
            name: "thermal_impedance",
            description: "Transient thermal impedance Z_th(t) of a Foster network, \
                          Z_th(t) = sum R_i·(1 - exp(-t/tau_i)), for a power step at t = 0, and the \
                          steady-state thermal resistance R_th. Units: K/W, s.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "foster": foster_schema(),
                    "times": times_schema()
                },
                "required": ["foster", "times"]
            }),
        },
        ToolSpec {
            name: "thermal_step_response",
            description: "Junction temperature after a power step at t = 0 into a thermal network \
                          (Cauer ladder or Foster network) that starts at ambient temperature: \
                          T_j(t) = T_ambient + P·Z_th(t). Give exactly one of `cauer` or `foster`. \
                          Units: W, °C, K/W, J/K, s.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "power_w": { "type": "number", "description": "Step power into the junction in W, from t = 0 on" },
                    "t_ambient": { "type": "number", "description": "Ambient (reference and initial) temperature in °C", "default": 25 },
                    "cauer": cauer_schema(),
                    "foster": foster_schema(),
                    "times": times_schema()
                },
                "required": ["power_w", "times"]
            }),
        },
        ToolSpec {
            name: "foster_to_cauer",
            description: "Convert a Foster network to the equivalent Cauer ladder (same Z(s), Z_th(t) \
                          and R_th). Returns the ladder stages ordered from the junction (stage k: \
                          capacitance from node k to the reference, resistance from node k to node \
                          k+1, the last resistance to the reference), R_th, and Z_th(t) of the \
                          ladder at the given times. Units: K/W, J/K, s.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "foster": foster_schema(),
                    "times": times_schema()
                },
                "required": ["foster"]
            }),
        },
        ToolSpec {
            name: "shared_heatsink_temperatures",
            description: "Steady-state junction, case and heat-sink temperatures of several devices \
                          on one heat sink (junction -R_th,jc- case -R_th,cs- sink -R_th,sa- ambient). \
                          Device loss P = p_fixed_w + p_cond_25_w·(1 + alpha_per_k·(T_j - 25 °C)); \
                          with temperature-dependent losses the electro-thermal fixed point is \
                          solved and thermal runaway is reported as an error. \
                          Units: W, °C, K/W, 1/K.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "t_ambient": { "type": "number", "description": "Ambient temperature in °C", "default": 25 },
                    "r_th_sink_ambient": { "type": "number", "description": "Heat sink to ambient thermal resistance in K/W, > 0" },
                    "devices": {
                        "type": "array",
                        "description": "Devices mounted on the heat sink (at least one)",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string", "description": "Name of the device, echoed in the result and in errors" },
                                "p_fixed_w": { "type": "number", "description": "Temperature-independent loss (e.g. switching loss) in W, >= 0", "default": 0 },
                                "p_cond_25_w": { "type": "number", "description": "Conduction loss at T_j = 25 °C in W, >= 0", "default": 0 },
                                "alpha_per_k": { "type": "number", "description": "Linear temperature coefficient of the conduction loss (of R_DS(on)) in K^-1", "default": 0 },
                                "r_th_jc": { "type": "number", "description": "Junction to case thermal resistance in K/W, > 0" },
                                "r_th_case_sink": { "type": "number", "description": "Case to heat sink thermal resistance (interface material) in K/W, > 0" }
                            },
                            "required": ["r_th_jc", "r_th_case_sink"]
                        }
                    }
                },
                "required": ["r_th_sink_ambient", "devices"]
            }),
        },
        ToolSpec {
            name: "field2d_convergence",
            description: "Self-check of the 2D field solver, two input forms. (1) problem + h: \
                          solves a problem with a known exact solution on a sequence of \
                          uniformly refined meshes and returns the observed convergence orders \
                          of the last two levels (P1 theory: L2 error order 2, H1-seminorm \
                          order 1) plus the errors per level. Problem laplace_manufactured: \
                          Laplace equation on the unit square (1 m x 1 m), u = sin(pi x)·\
                          sinh(pi y)/sinh(pi). (2) tool + input + quantity + levels: mesh \
                          convergence study of any field result. Runs the field tool `tool` \
                          with `input` on its mesh (input.fineness, default 1) and on \
                          levels - 1 uniform refinements of it (refinement 0, 1, 2, ...: h, \
                          h/2, h/4, ...; new vertices on circles moved onto the true circle), \
                          reads the number at the JSON pointer `quantity` of each result and \
                          returns observed_order p = log2((q1 - q2)/(q2 - q3)) of the last \
                          three levels (P1 theory for energy-type quantities C, L, R: 2), the \
                          Richardson value extrapolated = q3 + (q3 - q2)/(2^p - 1) with the \
                          observed p, and per level refinement, h_relative (element size / \
                          element size of the first level), value, vertices, triangles. The \
                          quantity keeps the unit of the field tool's result. Units: m (form \
                          1); unit of the quantity (form 2).",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "problem": { "type": "string", "enum": ["laplace_manufactured"], "description": "Verification problem" },
                    "element": { "type": "string", "enum": ["p1"], "description": "Element type", "default": "p1" },
                    "h": {
                        "type": "array",
                        "description": "Form 1: mesh sizes in m, coarse to fine, each half of the previous one (uniform refinement), 0 < h <= 0.5 m",
                        "minItems": 2,
                        "maxItems": 8,
                        "items": { "type": "number", "description": "Mesh size in m" }
                    },
                    "tool": { "type": "string", "enum": FIELD_CONVERGENCE_TOOLS, "description": "Form 2: field tool to refine (its input takes refinement)" },
                    "input": { "type": "object", "description": "Form 2: input of the field tool, as for a direct call (units as in that tool); its fineness sets the first mesh, refinement must be absent" },
                    "quantity": { "type": "string", "description": "Form 2: JSON pointer (RFC 6901) to a number in the field tool's result, e.g. /c_matrix_f_per_m/0/0 (unit of that result field)" },
                    "levels": { "type": "integer", "minimum": 3, "maximum": 4, "description": "Form 2: number of meshes (count), 3 to 4; the finest mesh has 4^(levels-1) times the triangles of the first, at most 2 000 000" }
                }
            }),
        },
        ToolSpec {
            name: "field2d_capacitance",
            description: "2D electrostatic field solver (FEM, planar cross-section, per unit \
                          length; custom models also axisymmetric): Maxwell capacitance matrix \
                          of conductors over ground, Q_i = sum_j C_ij·V_j, in F/m. Templates: coax (inner conductor 0, \
                          outer conductor ground; geometry r_inner, r_outer; materials.eps_r), \
                          concentric_shells (rod 0, shell 1, grounded outer boundary; geometry \
                          r_inner, r_shell_inner, r_shell_outer, r_ground; materials.eps_r_gap1, \
                          eps_r_gap2), parallel_plate (top plate 0 over grounded bottom plate, \
                          insulating sides without fringing; geometry width and layers bottom up), \
                          microstrip (zero-thickness strip of width w on a substrate of height h \
                          and materials.eps_r over an infinite ground plane, air above, open \
                          domain with an asymptotic boundary; also returns c_air_f_per_m (substrate \
                          replaced by air), eps_eff = C/C_air and the quasi-TEM z0_ohm = \
                          1/(c0·sqrt(C·C_air))), custom (free geometry in model with electrodes; result \
                          also electrodes, the names in matrix order; an axisymmetric model, \
                          x = r >= 0 and y = z, gives whole bodies of revolution: model_kind, \
                          c_matrix_f in F and energy_j in J instead of the per-length keys, \
                          and points [[r, z], ...] return r_m, z_m, e_r_v_per_m, e_z_v_per_m \
                          with E_r = 0 on the axis). points [[x, y], ...] \
                          (all templates except microstrip) adds the field at these points with \
                          the conductors at voltages (V, matrix order; default 1 V on conductor \
                          0 and 0 V on the others, template custom: the voltage of the model's \
                          electrodes) and ground at 0 V: voltages_v and points [{x_m, y_m, \
                          region (region id; template custom also shape), phi_v (potential), \
                          e_x_v_per_m, e_y_v_per_m (E = -grad phi), e_abs_v_per_m}]. Point \
                          values use a recovered gradient (quadratic fit to the nodal \
                          potentials inside one material, never across a conductor surface): \
                          at the default mesh E typically within 0.2 to 2 % and the potential \
                          within 0.5 % of the applied voltage in smooth field regions (worst \
                          next to a curved conductor surface), about a third of that after \
                          one refinement; a layer needs two to three elements across it; not \
                          meaningful at a field singularity (sharp conductor edge or corner), \
                          probe a few elements away. A point outside the mesh is an error. \
                          Units: m, F/m, ohm, V, V/m.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "template": { "type": "string", "enum": ["coax", "concentric_shells", "parallel_plate", "microstrip", "custom"], "description": "Geometry template; custom = free geometry in model (geometry is then not used, pass {})" },
                    "model": fem_input::model_schema("Capacitance: the non-ground electrodes are the matrix conductors (order of the model), ground electrodes the 0 V reference; eps_r per material."),
                    "geometry": {
                        "type": "object",
                        "description": "Template dimensions in m (fields per template, see the tool description)",
                        "properties": {
                            "r_inner": { "type": "number", "description": "Radius of the inner conductor (rod) in m" },
                            "r_outer": { "type": "number", "description": "coax: inner radius of the outer (ground) conductor in m" },
                            "r_shell_inner": { "type": "number", "description": "concentric_shells: inner radius of the shell in m" },
                            "r_shell_outer": { "type": "number", "description": "concentric_shells: outer radius of the shell in m" },
                            "r_ground": { "type": "number", "description": "concentric_shells: radius of the grounded outer boundary in m" },
                            "width": { "type": "number", "description": "parallel_plate: plate width in m; microstrip: strip width in m" },
                            "height": { "type": "number", "description": "microstrip: substrate thickness (strip above ground) in m" },
                            "strip_thickness": { "type": "number", "description": "microstrip: strip thickness in m; only 0 (zero-thickness strip) is supported", "default": 0.0 },
                            "layers": {
                                "type": "array",
                                "description": "parallel_plate: dielectric layers from the bottom plate up",
                                "minItems": 1,
                                "maxItems": 32,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "thickness": { "type": "number", "description": "Layer thickness in m" },
                                        "eps_r": { "type": "number", "description": "Relative permittivity of the layer (dimensionless)" }
                                    },
                                    "required": ["thickness", "eps_r"]
                                }
                            }
                        }
                    },
                    "materials": {
                        "type": "object",
                        "description": "Dielectric constants of coax and concentric_shells",
                        "properties": {
                            "eps_r": { "type": "number", "description": "coax: relative permittivity of the filling; microstrip: of the substrate (dimensionless)" },
                            "eps_r_gap1": { "type": "number", "description": "concentric_shells: relative permittivity rod-shell (dimensionless)" },
                            "eps_r_gap2": { "type": "number", "description": "concentric_shells: relative permittivity shell-ground (dimensionless)" }
                        }
                    },
                    "side_boundary": { "type": "string", "enum": ["neumann"], "description": "parallel_plate side boundary: neumann = insulating, no fringing", "default": "neumann" },
                    "points": fem_input::points_schema("potential and electric field there are returned in points (not for microstrip)"),
                    "voltages": { "type": "array", "description": "Conductor potentials in V for points, one per conductor in matrix order, not all 0; default 1 V on conductor 0 and 0 V on the others (template custom: the voltage of the model's electrodes)", "maxItems": 64, "items": { "type": "number", "description": "Conductor potential in V" } },
                    "fineness": { "type": "number", "description": "Mesh fineness (dimensionless), 1 = default mesh, 2 = half the element size; range (0, 16]", "default": 1.0 },
                    "refinement": { "type": "integer", "minimum": 0, "maximum": 3, "description": "Number of uniform (red) refinements of the fineness mesh (count), 0 to 3, each halves every element exactly; new vertices on circles are moved onto the true circle; at most 2 000 000 triangles", "default": 0 }
                },
                "required": ["template", "geometry"]
            }),
        },
        ToolSpec {
            name: "field2d_current_flow",
            description: "2D stationary current flow solver (FEM, planar sheet, in-plane DC \
                          current, thickness = model depth): resistance between two electrodes \
                          and the ohmic loss at a given DC current, P = I^2·R. Template bar: \
                          straight bar of in-plane length (current direction) and width, sheet \
                          thickness, end faces are equipotential electrodes, long sides \
                          insulating. Units: m, S/m, A, ohm, W.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "template": { "type": "string", "enum": ["bar"], "description": "Geometry template" },
                    "geometry": {
                        "type": "object",
                        "description": "Template dimensions in m",
                        "properties": {
                            "length": { "type": "number", "description": "bar: in-plane length in current direction in m" },
                            "width": { "type": "number", "description": "bar: in-plane width in m" },
                            "thickness": { "type": "number", "description": "bar: sheet thickness (model depth) in m" }
                        },
                        "required": ["length", "width", "thickness"]
                    },
                    "materials": {
                        "type": "object",
                        "description": "Conductor material",
                        "properties": {
                            "sigma": { "type": "number", "description": "Electrical conductivity in S/m" }
                        },
                        "required": ["sigma"]
                    },
                    "current": { "type": "number", "description": "DC current through the electrodes in A, for power_w" },
                    "fineness": { "type": "number", "description": "Mesh fineness (dimensionless), 1 = default mesh, 2 = half the element size; range (0, 16]", "default": 1.0 },
                    "refinement": { "type": "integer", "minimum": 0, "maximum": 3, "description": "Number of uniform (red) refinements of the fineness mesh (count), 0 to 3, each halves every element exactly; at most 2 000 000 triangles", "default": 0 }
                },
                "required": ["template", "geometry", "materials", "current"]
            }),
        },
        ToolSpec {
            name: "field2d_extract_rl",
            description: "2D magnetic field solver (FEM, planar cross-section, per unit length): \
                          resistance and inductance of a conductor loop, static (f = 0) or time \
                          harmonic with eddy currents (f > 0: skin and proximity effect, \
                          R_ac(f), L(f); peak phasors, R = 2P/|I|^2, L = 4W/|I|^2). Templates: \
                          coax (f = 0 only; solid inner conductor +I, outer return conductor -I; \
                          geometry r_inner, r_outer_inner, r_outer_outer; materials.sigma, \
                          mu_r), toroid_top_view (f = 0 only; ring core seen from above, length_z \
                          = core height, N turns as uniform current layers; geometry \
                          r_core_inner, r_core_outer, height, winding_thickness, turns; \
                          materials.mu_r_core; result also l_h), round_wire (solid wire, \
                          coaxial thin return with A = 0 at r_return; geometry radius, \
                          r_return), tube (tube wall carries I, hole is air, coaxial return at \
                          r_return; geometry r_inner, r_outer, r_return), slot_conductor \
                          (conductor filling a slot of ideal iron, mu -> infinity, slot opening \
                          on top; geometry height, width; materials.iron = ideal; L is the \
                          internal inductance), two_wire (two parallel wires +I and -I in open \
                          space; geometry radius, distance centre to centre; loop R and L of \
                          both wires), foil_winding (m foils in an ideal core window, Dowell's 1D \
                          arrangement; geometry layers, thickness, gap, width), busbar \
                          (rectangular bar, coaxial return; geometry width, thickness, \
                          r_return), busbar_pair (two bars facing each other across gap, +I and -I, \
                          open space; geometry width, thickness, gap). Axisymmetric (formulation = axisymmetric, r-z plane, \
                          f = 0 only): template coaxial_coils (air coils on one axis in open \
                          space; coils list of r_min, r_max, z_min, z_max, turns, stranded \
                          windings with uniform current density; no geometry object; result \
                          l_matrix_h, the inductance matrix in H). Template custom: free \
                          geometry in model (conductors grouped into coils; planar: per entry \
                          f = 0 l_matrix_h_per_m and per coil r_ohm_per_m (DC), l_h_per_m; f > 0 \
                          the F3 R', L', Z' of every coil in coils, the first coil also at the \
                          entry's top level; axisymmetric: l_matrix_h, f = 0 only); result also \
                          coils (names in matrix order). Non-linear materials (custom planar \
                          model with bh_curve materials, [[H in A/m, B in T], ...]): \
                          bh_currents (A) adds inductance_curves [{coil, points [{current_a, \
                          flux_linkage_wb_per_m, l_apparent_h_per_m, \
                          l_differential_h_per_m, and the same for the model depth length_z: \
                          flux_linkage_wb, l_apparent_h, l_differential_h}], newton_iterations}], \
                          the saturating L(I) \
                          of every coil from the non-linear F2 (Newton). points [[x, y], ...] \
                          (planar; templates round_wire, tube, slot_conductor, two_wire, \
                          foil_winding, busbar, busbar_pair and custom) adds to every results entry the \
                          field of a loop current of 1 A at these points, so b_abs_t is the \
                          coupling in T/A at a sensor position: f = 0 with template custom \
                          points [{x_m, y_m, region (region id), shape, a_z_wb_per_m, b_x_t, \
                          b_y_t (B = (dA_z/dy, -dA_z/dx)), b_abs_t}]; otherwise peak phasors \
                          [{x_m, y_m, region, a_z_re_wb_per_m, a_z_im_wb_per_m, b_x_re_t, \
                          b_x_im_t, b_y_re_t, b_y_im_t, b_abs_t = sqrt(|B_x|^2 + |B_y|^2) = \
                          sqrt(2)·B_rms}], time dependence e^(jωt), phase relative to the loop \
                          current (negative imaginary part = lagging). Template custom: points \
                          inside every coils entry (1 A in that coil, the others open), the \
                          first coil's also at the entry's top level; the fields of several \
                          coils superpose linearly (points use the linear mu_r, never a \
                          bh_curve). Point values use a recovered gradient (quadratic fit to \
                          the nodal potentials inside one material): at the default mesh \
                          typically within 0.2 to 1 % in air (worst at a conductor surface) \
                          and, inside a conductor with skin effect, up to about 5 % of the \
                          surface field, about 1.5 % after one refinement; a layer needs two \
                          to three elements across it; not meaningful at a field singularity \
                          (sharp conductor edge or corner), probe a few elements away. A point \
                          outside the mesh is an error. Units: m, S/m, Hz, H/m, H, Ω/m, A, \
                          Wb/m, T.",
            input_schema: field2d::with_template_conditions(json!({
                "type": "object",
                "properties": {
                    "bh_currents": { "type": "array", "description": "template custom: coil currents in A for the non-linear L(I) table of every coil (B-H curves of the model's materials); planar models give per-metre values and values for length_z, axisymmetric models whole-body values (Wb, H); 1 to 64 entries", "maxItems": 64, "items": { "type": "number", "description": "Coil current in A" } },
                    "template": { "type": "string", "enum": ["coax", "toroid_top_view", "round_wire", "tube", "slot_conductor", "two_wire", "foil_winding", "busbar", "busbar_pair", "coaxial_coils", "custom"], "description": "Geometry template (coaxial_coils needs formulation = axisymmetric); custom = free geometry in model (planar or axisymmetric by its model_kind)" },
                    "model": fem_input::model_schema("Inductance: every coil of the conductors is one row of the matrix; needs a dirichlet A = 0 boundary; sigma and mu_r per material."),
                    "formulation": { "type": "string", "enum": ["planar", "axisymmetric"], "description": "planar: cross-section, per unit length (all templates except coaxial_coils); axisymmetric: r-z half plane of a body of revolution (coaxial_coils)", "default": "planar" },
                    "coils": coils_schema(),
                    "geometry": {
                        "type": "object",
                        "description": "Template dimensions in m (fields per template, see the tool description)",
                        "properties": {
                            "r_inner": { "type": "number", "description": "coax: radius of the solid inner conductor in m; tube: inner radius of the tube in m" },
                            "r_outer_inner": { "type": "number", "description": "coax: inner radius of the return conductor in m" },
                            "r_outer_outer": { "type": "number", "description": "coax: outer radius of the return conductor in m" },
                            "r_outer": { "type": "number", "description": "tube: outer radius of the tube in m" },
                            "r_return": { "type": "number", "description": "round_wire, tube, busbar: radius of the coaxial thin return conductor (A = 0) in m" },
                            "radius": { "type": "number", "description": "round_wire, two_wire: wire radius in m" },
                            "distance": { "type": "number", "description": "two_wire: centre-to-centre distance in m (> 2·radius)" },
                            "height": { "type": "number", "description": "toroid_top_view: core height (model depth) in m; slot_conductor: conductor height (slot bottom to opening) in m" },
                            "width": { "type": "number", "description": "slot_conductor: conductor (= slot) width in m; foil_winding: foil width = window height in m; busbar: bar width in m" },
                            "layers": { "type": "integer", "description": "foil_winding: number of foil layers (count), 1 to 32", "minimum": 1, "maximum": 32 },
                            "thickness": { "type": "number", "description": "foil_winding: foil thickness in m; busbar: bar thickness in m" },
                            "gap": { "type": "number", "description": "foil_winding, busbar_pair (> 0): gap in m, >= 0", "default": 0.0 },
                            "r_core_inner": { "type": "number", "description": "toroid_top_view: inner core radius in m" },
                            "r_core_outer": { "type": "number", "description": "toroid_top_view: outer core radius in m" },
                            "winding_thickness": { "type": "number", "description": "toroid_top_view: thickness of each winding layer in m" },
                            "turns": { "type": "number", "description": "toroid_top_view: number of turns (count)" }
                        }
                    },
                    "materials": {
                        "type": "object",
                        "description": "Material constants",
                        "properties": {
                            "sigma": { "type": "number", "description": "Conductivity of the conductor(s) in S/m (all templates except toroid_top_view)" },
                            "mu_r": { "type": "number", "description": "Relative permeability of the conductor(s) (dimensionless); surrounding air has 1", "default": 1.0 },
                            "mu_r_core": { "type": "number", "description": "toroid_top_view: relative permeability of the linear core (dimensionless)" },
                            "iron": { "type": "string", "enum": ["ideal"], "description": "slot_conductor: slot iron model; ideal = mu -> infinity (natural boundary dA/dn = 0 on slot bottom and sides)", "default": "ideal" }
                        }
                    },
                    "frequencies": {
                        "type": "array",
                        "description": "Frequencies in Hz, >= 0; 0 = static solution; f > 0 for round_wire, tube, slot_conductor, two_wire, foil_winding, busbar, busbar_pair. One result per entry",
                        "minItems": 1,
                        "maxItems": 64,
                        "items": { "type": "number", "description": "Frequency in Hz" },
                        "default": [0.0]
                    },
                    "points": fem_input::points_schema("A_z and B of a loop current of 1 A there are returned in points of every results entry (planar; not for coax, toroid_top_view, coaxial_coils)"),
                    "fineness": { "type": "number", "description": "Mesh fineness (dimensionless), 1 = default mesh, 2 = half the element size (new mesh); range (0, 16]", "default": 1.0 },
                    "refinement": { "type": "integer", "description": "Number of uniform refinements of the fineness mesh (count), 0 to 3; each splits every triangle into four (h halves exactly, nested meshes, boundary nodes on the true circles); for convergence studies; at most 2 000 000 triangles", "default": 0, "minimum": 0, "maximum": 3 }
                },
                "required": ["template"]
            }), &["coax", "toroid_top_view", "round_wire", "tube", "slot_conductor", "two_wire", "foil_winding", "busbar", "busbar_pair"]),
        },
        ToolSpec {
            name: "get_component",
            description: "Full record of one component of the Jouleon library by id: MOSFET-like \
                          switches (kind mosfet), IGBT switch positions with antiparallel diode \
                          (kind igbt) and thyristors (kind thyristor). Returns {kind, component, units}: component is the library \
                          record unchanged (electrical parameters, temperature coefficients, \
                          Z_th,jc Foster elements, source/provenance), units maps every numeric \
                          key of the record to its SI unit (V, A, Ω, J, K/W, s, °C, 1/K, V/K; 1 = \
                          dimensionless).",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Library id, e.g. example-si-100v or example-igbt-1200v (see list_components)" }
                },
                "required": ["id"]
            }),
        },
        ToolSpec {
            name: "validate_project",
            description: "Check a Jouleon project (the JSON object of a .jouleon file, current \
                          format version 7; versions 1 to 6 are migrated) without evaluating it. \
                          Structural checks only: schema, part ids unique and resolved, every \
                          number finite, embedded components (format 7 `components`) valid. \
                          Library ids and the thermal setup are checked by \
                          evaluate_project. Returns {ok: true, format_version, name} or a tool \
                          error with the reason. Project numbers are SI: V, A, Hz, °C, K/W, s.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project": project_schema()
                },
                "required": ["project"]
            }),
        },
        ToolSpec {
            name: "evaluate_project",
            description: "Evaluate the study of a Jouleon project (the JSON object of a .jouleon \
                          file, format version 7; versions 1 to 6 are migrated) at its \
                          electro-thermal steady state, exactly as the app does: parts from the \
                          project's embedded components (format 7) or the built-in library, buck / half bridge / B6 with per-device or shared \
                          heat-sink thermal setup. Returns per device (study order) conduction_w, \
                          switching_w, reverse_recovery_w in W, turn_on (how the turn-on energy of a MOSFET fits the \
                          freewheeling device: includes_recovery = the recovery of that device is in switching_w, no_recovery, \
                          not_stated, or with a warning too_high, too_low, maybe_too_high, maybe_too_low; null without a hard \
                          turn-on), recovery_free (true: the part has no recovery), t_j_c in °C and t_j_max_c in °C (part \
                          rating, null if unknown), plus total_loss_w \
                          in W, efficiency (dimensionless, with every loss in total_loss_w; null where \
                          undefined) and t_sink_c in °C (null for per-device thermal paths), \
                          and for a study with an inductor (buck; since format version 15 also half bridge, boost, full bridge and push-pull) inductor \
                          {p_core_w, p_winding_w, p_winding_extrapolated_w, \
                          winding_extrapolated (F_R table clamped: show as a warning), \
                          t_winding_c, t_ref_c, iterations, warnings, warning_details} (null without an inductor; \
                          total_loss_w includes it), capacitor {i_rms_a, p_esr_w, v_ripple_v} of the \
                          output capacitor (RMS current in A; loss in W with simulation.esr in Ω, else 0, \
                          included in total_loss_w; peak-to-peak output ripple in V, null without \
                          simulation.c_out; the whole object null for a topology without an output capacitor), \
                          and warnings (format version 6 and later: list of \
                          texts, e.g. junction temperature above T_j,max, inductor core saturated \
                          (peak flux density above B_sat) or outside its Steinmetz fit range, buck beyond \
                          the CCM boundary; the values are computed anyway) and \
                          warning_details (one object per loss-model warning in warnings, same order: code plus the raw values with their unit in the key, e.g. {code: flux_density_above_saturation, b_max_t, b_sat_t}; text-only warnings have none). Format version 6 \
                          allows the buck ripple as the inductance operating_point.l (H). \
                          Use this tool (not buck_losses / half_bridge_losses / b6_losses) \
                          whenever a message contains a Jouleon project JSON: pass it unchanged \
                          as project. Units: V, A, H, Hz, °C, K/W, W.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project": project_schema()
                },
                "required": ["project"]
            }),
        },
        ToolSpec {
            name: "transient_simulate",
            description: "Time-domain simulation (mode 2/3) of a netlist from the element initial \
                          conditions (v0, i0, SPICE UIC) or from the DC operating point \
                          (initial_state dc_operating_point): adaptive \
                          trapezoidal steps up to dt_max (fourth-order SDIRK steps where the error control sets a shorter step in a circuit without switches and diodes with DC or sine sources) with exact switching events of switches, \
                          IGBTs, thyristors and diodes (piecewise linear). Node \"0\" is ground. Returns the \
                          probes at sample_times or a uniform sample_grid {t_start, t_stop, n} (samples.<probe>[k], local cubic interpolation between steps within the segment between two events, linear with a step, pulse or PWL source; at most 1e6 points x probes), \
                          ringdown measures (measures.<name>.omega_d_rad_s in rad/s, alpha_per_s \
                          in 1/s), optional min/max-decimated waveforms (max_points), switching \
                          events (t_s, element, on, current_a, voltage_v), final_state per \
                          capacitor (V) and inductor (A), thyristors [{name, hold_off_s (shortest time from the end of \
                          the current to the next forward voltage, null = none), t_q_s, violations (turn-offs with less than t_q)}], step counts, solver_stats {factorizations, \
                          linear_solves, matrix_dim, nnz_lu, steps_sdirk} (counts of the linear solver; steps_sdirk = fourth-order SDIRK steps of a circuit without switches and diodes) and warnings. Element \
                          current direction: from nodes[0] through the element to nodes[1]. \
                          Controlled elements for amplifiers and signal chains: vcvs (v = gain · \
                          control voltage), vccs (i = gm · control voltage) and op_amp. An \
                          op_amp without a_ol and gbw is ideal (it holds v(inputs[0]) = \
                          v(inputs[1]) through the feedback network; without feedback the \
                          matrix is singular); with a_ol and gbw it has one pole and is built \
                          from the elements <name>.gm, <name>.r, <name>.c (final_state lists \
                          <name>.c), <name>.buf (its current is the output current; probe it \
                          instead of <name>) and <name>.ro, with the internal nodes <name>.x \
                          and <name>.o (usable in probes). No supply rails, no output or \
                          slew-rate limit: the ideal op_amp cannot tell negative from positive \
                          feedback (comparators, Schmitt triggers and single-diode rectifiers \
                          do not work; with a_ol and gbw positive feedback diverges to huge \
                          values without an error). Loops of only capacitors, or of \
                          capacitors with voltage sources, vcvs and the virtual short of \
                          ideal op_amp inputs, are solved (capacitive divider, capacitance \
                          matrix, capacitor across a source, differentiator, charge \
                          amplifier). Capacitor start values that violate the loop voltage \
                          law are replaced at t = 0 by the values after the charges have \
                          redistributed (a warning says so); a step or pulse edge of a \
                          source in such a loop redistributes them at the edge (waveforms \
                          hold both values at that time, samples the value after it). Still \
                          a singular matrix: a load capacitor at an ideal op_amp or vcvs \
                          whose output voltage is set by resistors, e.g. an inverting \
                          amplifier (use a_ol and gbw, or a series resistor), and a loop \
                          through an ideal on-state switch or diode (r_on = 0). \
                          Units: V, A, Ω, H, F, s, Hz, S.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "circuit": {
                        "type": "object",
                        "description": "Netlist",
                        "properties": {
                            "elements": {
                                "type": "array",
                                "description": "Two-terminal elements in netlist order",
                                "minItems": 1,
                                "maxItems": circuit::MAX_ELEMENTS,
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "kind": { "type": "string", "enum": ["resistor", "capacitor", "inductor", "voltage_source", "current_source", "switch", "diode", "igbt", "thyristor", "vcvs", "vccs", "op_amp"], "description": "Element kind; the fields below say which kind uses them" },
                                        "name": { "type": "string", "description": "Unique element name (probes, events)" },
                                        "nodes": { "type": "array", "description": "[n_plus, n_minus] node names; \"0\" is ground. Diode, thyristor: [anode, cathode]; switch / igbt: [drain or collector, source or emitter]; vcvs / vccs: the output terminals; op_amp: [output, output reference (usually \"0\")]", "minItems": 2, "maxItems": 2, "items": { "type": "string" } },
                                        "control": { "type": "array", "description": "vcvs / vccs: [c_plus, c_minus] control node names (two different nodes); the control voltage is v(c_plus) - v(c_minus) in V, no current flows into them", "minItems": 2, "maxItems": 2, "items": { "type": "string" } },
                                        "gain": { "type": "number", "description": "vcvs: voltage gain in 1 (V/V): v(n_plus) - v(n_minus) = gain · control voltage" },
                                        "gm": { "type": "number", "description": "vccs: transconductance in S: gm · control voltage flows from n_plus through the source into n_minus" },
                                        "inputs": { "type": "array", "description": "op_amp: [non-inverting, inverting] input node names (two different nodes), no input current", "minItems": 2, "maxItems": 2, "items": { "type": "string" } },
                                        "a_ol": { "type": "number", "description": "op_amp: DC open-loop gain in 1, > 0; with gbw instead of the ideal amplifier" },
                                        "gbw": { "type": "number", "description": "op_amp: gain-bandwidth product in Hz, > 0; with a_ol: open-loop gain a_ol/(1 + j·f·a_ol/gbw)" },
                                        "r_out": { "type": "number", "description": "op_amp with a_ol and gbw only (a value > 0 is rejected on the ideal op_amp): output resistance in Ω, >= 0", "default": 0 },
                                        "r": { "type": "number", "description": "resistor: resistance in Ω, > 0" },
                                        "c": { "type": "number", "description": "capacitor: capacitance in F, > 0" },
                                        "bias": own_circuit::bias_schema(),
                                        "v0": { "type": "number", "description": "capacitor: initial voltage v(n_plus) - v(n_minus) at t = 0 in V", "default": 0 },
                                        "l": { "type": "number", "description": "inductor: inductance in H, > 0" },
                                        "saturation": own_circuit::saturation_schema(),
                                        "i0": { "type": "number", "description": "inductor: initial current n_plus -> n_minus at t = 0 in A", "default": 0 },
                                        "v": { "type": "number", "description": "voltage_source: DC voltage v(n_plus) - v(n_minus) in V, active from t = 0 (alternative: waveform)" },
                                        "i": { "type": "number", "description": "current_source: DC current from n_plus through the source into n_minus in A (alternative: waveform)" },
                                        "waveform": {
                                            "type": "object",
                                            "description": "Source time function instead of v / i; values in V (voltage source) or A (current source)",
                                            "properties": {
                                                "kind": { "type": "string", "enum": ["dc", "step", "pulse", "pwl", "sine"], "description": "dc {value}; step {v0, v1, t0}; pulse {v_low, v_high, delay, width, period}; pwl {points}; sine {offset, amplitude, f, phase}" },
                                                "value": { "type": "number", "description": "dc: value in V or A" },
                                                "v0": { "type": "number", "description": "step: value before t0 in V or A" },
                                                "v1": { "type": "number", "description": "step: value from t0 on in V or A" },
                                                "t0": { "type": "number", "description": "step: step time in s" },
                                                "v_low": { "type": "number", "description": "pulse: low value in V or A" },
                                                "v_high": { "type": "number", "description": "pulse: high value in V or A" },
                                                "delay": { "type": "number", "description": "pulse: first rising edge in s, >= 0", "default": 0 },
                                                "width": { "type": "number", "description": "pulse: high time in s, 0 <= width <= period" },
                                                "period": { "type": "number", "description": "pulse: period in s, > 0" },
                                                "points": { "type": "array", "description": "pwl: [t in s, value in V or A] pairs, t strictly increasing", "items": { "type": "array", "items": { "type": "number", "description": "t in s, then the value in V or A" } } },
                                                "offset": { "type": "number", "description": "sine: offset in V or A", "default": 0 },
                                                "amplitude": { "type": "number", "description": "sine: amplitude in V or A" },
                                                "f": { "type": "number", "description": "sine: frequency in Hz, >= 0" },
                                                "phase": { "type": "number", "description": "sine: phase at t = 0, radians (dimensionless)", "default": 0 }
                                            },
                                            "required": ["kind"]
                                        },
                                        "r_on": { "type": "number", "description": "switch / diode / igbt / thyristor: on-state (slope) resistance in Ω, >= 0 (0 = ideal)", "default": 0 },
                                        "r_off": { "type": "number", "description": "switch / diode / igbt / thyristor: off-state resistance in Ω, > r_on", "default": TEMPLATE_R_OFF },
                                        "v_f0": { "type": "number", "description": "diode: forward threshold voltage in V, >= 0", "default": 0 },
                                        "v_ce0": { "type": "number", "description": "igbt: collector-emitter threshold voltage in V, >= 0 (forward conduction only)", "default": 0 },
                                        "v_t0": { "type": "number", "description": "thyristor: on-state threshold voltage in V, >= 0", "default": 0 },
                                        "t_q": { "type": "number", "description": "thyristor: turn-off time in s, >= 0; the result thyristors compares it with the hold-off time (0 = no check)", "default": 0 },
                                        "firing": {
                                            "type": "object",
                                            "description": "thyristor: gate pulse once per line period, from the angle natural + alpha for width, angles in rad of the source voltage sin(2·π·f_line·t), in a three-phase bridge that of phase a to neutral; it conducts from the pulse until its current ends",
                                            "properties": {
                                                "f_line": { "type": "number", "description": "Line frequency in Hz, > 0" },
                                                "natural": { "type": "number", "description": "Natural commutation point in rad: 0 and pi in a single-phase bridge; pi/6 + (k-1)*pi/3 for thyristor k = 1..6 of a three-phase bridge", "default": 0 },
                                                "alpha": { "type": "number", "description": "Firing angle in rad, 0 to pi" },
                                                "width": { "type": "number", "description": "Pulse width in rad, > 0 and < 2*pi; more than pi/3 in a three-phase bridge", "default": std::f64::consts::FRAC_PI_3 * 2.0 }
                                            },
                                            "required": ["f_line", "alpha"]
                                        },
                                        "gate": {
                                            "type": "object",
                                            "description": "switch / igbt: PWM gate, on during [phase·T + t_dead, phase·T + duty·T) of every period T = 1/f_sw (complementary: the rest of the period, turn-on delayed by t_dead)",
                                            "properties": {
                                                "f_sw": { "type": "number", "description": "Switching frequency in Hz, > 0" },
                                                "duty": { "type": "number", "description": "Duty cycle of the reference signal in 1, 0 < duty < 1" },
                                                "phase": { "type": "number", "description": "Period start as fraction of T in 1, 0 <= phase < 1", "default": 0 },
                                                "t_dead": { "type": "number", "description": "Turn-on delay (dead time) in s, 0 or in [1e-6·T, shortest on-time)", "default": 0 },
                                                "complementary": { "type": "boolean", "description": "Inverted (low-side) signal", "default": false }
                                            },
                                            "required": ["f_sw", "duty"]
                                        }
                                    },
                                    "required": ["kind", "name", "nodes"]
                                }
                            }
                        },
                        "required": ["elements"]
                    },
                    "initial_state": { "type": "string", "enum": ["element_ic", "dc_operating_point"], "description": "element_ic: start from the elements' v0 / i0 (SPICE UIC); dc_operating_point: start from the DC operating point at t = 0 (capacitors open, inductors shorted, sources, gates and diodes at t = 0; v0 / i0 ignored), no start transient with constant sources", "default": "element_ic" },
                    "t_stop": { "type": "number", "description": "End time in s, > 0 (start at 0 s)" },
                    "dt_max": { "type": "number", "description": "Largest time step in s, > 0" },
                    "rel_tol": { "type": "number", "description": "Relative local truncation error tolerance in 1, > 0", "default": 1e-4 },
                    "abs_tol": { "type": "number", "description": "Absolute local truncation error tolerance and switching hysteresis in V or A, > 0", "default": 1e-9 },
                    "probes": {
                        "type": "array",
                        "maxItems": circuit::MAX_PROBES,
                        "description": "Signals to report: kind voltage {nodes: [a, b]} gives v(a) - v(b) in V, kind current {element} the element current n_plus -> n_minus in A",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": { "type": "string", "description": "Unique probe name (key in samples, waveforms, measures)" },
                                "kind": { "type": "string", "enum": ["voltage", "current"], "description": "voltage or current" },
                                "nodes": { "type": "array", "description": "voltage: [a, b] node names", "minItems": 2, "maxItems": 2, "items": { "type": "string" } },
                                "element": { "type": "string", "description": "current: element name" }
                            },
                            "required": ["name", "kind"]
                        }
                    },
                    "sample_times": { "type": "array", "description": "Times at which every probe is reported, each in [0, t_stop] s. Alternative to sample_grid (give at most one); points x probes must be at most 1000000", "maxItems": MAX_SAMPLE_VALUES, "items": { "type": "number", "description": "Sample time in s" } },
                    "sample_grid": {
                        "type": "object",
                        "description": "Uniform sample grid, alternative to sample_times (give at most one): n points from t_start to t_stop inclusive; points x probes must be at most 1000000",
                        "properties": {
                            "t_start": { "type": "number", "description": "First sample time in s, in [0, t_stop of the run]" },
                            "t_stop": { "type": "number", "description": "Last sample time in s, >= t_start and <= t_stop of the run" },
                            "n": { "type": "integer", "description": "Number of points (count), >= 1; n = 1 gives t_start only", "minimum": 1, "maximum": MAX_SAMPLE_VALUES }
                        },
                        "required": ["t_start", "t_stop", "n"]
                    },
                    "measures": {
                        "type": "array",
                        "description": "Waveform measures. ringdown: d = probe - final_value; omega_d = π / mean spacing of the zero crossings of d (rad/s), alpha = -slope of ln|d| at the extrema of d (1/s)",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": { "type": "string", "description": "Measure name (key in measures)" },
                                "kind": { "type": "string", "enum": ["ringdown"], "description": "Measure kind" },
                                "probe": { "type": "string", "description": "Probe name" },
                                "final_value": { "type": "number", "description": "Value the probe settles to in V (voltage probe) or A (current probe)", "default": 0 }
                            },
                            "required": ["name", "kind", "probe"]
                        }
                    },
                    "max_points": { "type": "integer", "description": "Return every probe as a min/max-decimated waveform {t_s, values} of at most this many points (count); 0 = no waveforms, else >= 4", "default": 0, "minimum": 0, "maximum": circuit::MAX_POINTS },
                    "max_events": { "type": "integer", "description": "Largest number of switching events returned (count); events_total gives the full number", "default": circuit::DEFAULT_MAX_EVENTS, "minimum": 0, "maximum": circuit::MAX_EVENTS }
                },
                "required": ["circuit", "t_stop", "dt_max"]
            }),
        },
        ToolSpec {
            name: "periodic_steady_state",
            description: "Periodic steady state (mode 3) of a converter template: boost, dab, full_bridge, flyback, push_pull, cllc, bidirectional_cll (see the template argument) or buck, half_bridge \
                          (split DC link, series R-L load from the switch node to the midpoint) or \
                          b6 (IGBT/diode inverter, sine PWM, R-L load per phase to the DC-link \
                          midpoint), found by Newton shooting (default) or brute-force period \
                          integration, with device losses from the waveforms and optionally the \
                          electro-thermal T_j (R_th,ja = library R_th,jc + r_th_case_ambient, \
                          thermal time constants >> T). Switches of buck / half_bridge: {r_on} \
                          resistive (0 = ideal, conduction loss only) or a library MOSFET id \
                          (R_DS(on)(T_j), E_on/E_off scaled at the DC-link voltage like mode 1). \
                          Returns period_s, signals.<name>.{avg, rms, min, max, pp} (buck: i_l, \
                          v_out, i_hs, i_ls; half_bridge: i_l, i_hs, i_ls, i_ls from the \
                          negative rail into the switch node; b6: i_a, i_b, i_c), power.{p_in_w, \
                          p_out_w, energy_residual_w = p_in_w - p_out_w - losses.total_w}, \
                          losses (high_side / low_side {conduction_w, switching_w, t_j_c, turn_on (as buck_losses)}, \
                          inductor_w, esr_w, total_w; b6: devices[] with reverse_recovery_w), \
                          element_losses[] (per switch / diode element: element, device, \
                          conduction_w, switching_w, reverse_recovery_w), circuit_balance (sources, dissipation, stored energy change in W), \
                          iterations, solver_stats {factorizations, linear_solves, matrix_dim, nnz_lu, steps_sdirk} \
                          (factorizations, linear_solves and steps_sdirk of all period integrations of the \
                          search, with coupled T_j of the last one) and, also in the optional inductor result, warnings and \
                          warning_details (one object per loss-model warning in warnings, same order: code plus the raw values with their unit in the key, e.g. {code: flux_density_above_saturation, b_max_t, b_sat_t} or {code: turn_on_energy_mismatch, basis}; text-only warnings have none). Switching energies are evaluated on the \
                          waveforms and not drawn from the circuit, so with library parts \
                          energy_residual_w is minus their switching loss. Units: V, A, Ω, H, \
                          F, s, Hz, °C, K/W, W.",
            input_schema: json!({
                "type": "object",
                "properties": {
                    "template": { "type": "string", "enum": ["buck", "half_bridge", "b6", "boost", "dab", "full_bridge", "flyback", "push_pull", "cllc", "bidirectional_cll"], "description": "Converter template. boost, dab, full_bridge, flyback, push_pull, cllc, bidirectional_cll take the operating-point fields and inline devices of boost_losses, dab_losses, full_bridge_losses, flyback_losses, push_pull_losses, cllc_losses, bidirectional_cll_losses (no load / duty) plus c_out in F (boost, full_bridge, flyback: output capacitance, > 0; push_pull: optional, default the template's nominal value) and t_j in °C; result: signals.<element> current statistics, power, losses.devices[] and clamp_w (flyback, push_pull), flyback needs l_lk > 0 and CCM, push_pull has the turn-on energy that its l_lk leaves. cllc and bidirectional_cll (circuit of the mode-1 tools, both bridges between two DC sources, direction forward or reverse, f_sw sets the power) additionally return, in the case convention of the mode-1 tools, f_r_hz, p_out_w (into v_out, signed), i_out_a, i_in_avg_a, primary_tank_rms_a / secondary_tank_rms_a (cllc) or tank_rms_a / transformer_secondary_rms_a (bidirectional_cll), magnetizing_rms_a and primary.* / secondary.* {i_avg_a, i_rms_a, i_on_a, i_off_a (A at the switching events of the period, null without event), v_block_v, conduction_w, switching_w}, plus losses.snubber_w (numerical snubber, see k_snubber); t_dead must be 0" },
                    "direction": { "type": "string", "enum": ["forward", "reverse"], "description": "cllc / bidirectional_cll: power flow direction, forward = v_in to v_out (primary bridge drives), reverse = v_out to v_in", "default": "forward" },
                    "secondary_leakage_rel": { "type": "number", "description": "bidirectional_cll: part of the series inductance l_s that the template places on the secondary winding (its transformer needs a leakage on every winding), referred, in 1, in (0, 1); default 1e-4 (core CLL_SECONDARY_LEAKAGE_REL). A numerical parameter: the tank has none, and at a tank-sensitive point it shifts the power by about 0.1 % at 1e-4; lower it (e.g. 1e-6) together with k_snubber for accuracy" },
                    "k_snubber": { "type": "number", "description": "cllc / bidirectional_cll: capacitance of the numerical snubber across the receiving bridge, referred to the primary, as a fraction of the primary resonant capacitance in 1, > 0 (core default 1e-4). It delays each rectifier commutation by about the square root of k_snubber and so raises the power of a tank-sensitive operating point (about 7 % at k = 1e-4 for the symmetric CLLC 400 V to 380 V at 162 kHz); a smaller value is more accurate and stiffer (smaller steps, longer run)" },
                    "v_in": { "type": "number", "description": "buck: input voltage in V, > 0" },
                    "v_dc": { "type": "number", "description": "half_bridge / b6: DC-link voltage in V, > 0 (rails at ±v_dc/2)" },
                    "duty": { "type": "number", "description": "buck / half_bridge: high-side duty cycle in 1, 0 < duty < 1, on-time first in the period" },
                    "f_sw": { "type": "number", "description": "Switching (carrier) frequency in Hz, > 0; b6: integer multiple of f_out" },
                    "t_dead": { "type": "number", "description": "Dead time before each turn-on in s (0, or >= 1e-6·T; needs antiparallel diodes: b6 only, library MOSFETs here have no body diode)", "default": 0 },
                    "l": { "type": "number", "description": "buck: output inductance in H, > 0" },
                    "r_l": { "type": "number", "description": "buck: inductor series resistance in Ω, >= 0", "default": 0 },
                    "c_out": { "type": "number", "description": "buck: output capacitance in F, > 0" },
                    "esr": { "type": "number", "description": "buck: output capacitor ESR in Ω, >= 0", "default": 0 },
                    "load": {
                        "type": "object",
                        "description": "buck: {r} resistor or {i} constant current sink across the output; half_bridge: {to: midpoint, r, l, v_emf} series R-L(-EMF) from the switch node to the midpoint; b6: {r, l} per phase",
                        "properties": {
                            "r": { "type": "number", "description": "Load resistance in Ω, > 0" },
                            "i": { "type": "number", "description": "buck: load sink current in A" },
                            "l": { "type": "number", "description": "half_bridge / b6: load inductance in H, > 0" },
                            "v_emf": { "type": "number", "description": "half_bridge: back-EMF against the midpoint in V", "default": 0 },
                            "to": { "type": "string", "enum": ["midpoint"], "description": "half_bridge: load return node", "default": "midpoint" }
                        }
                    },
                    "inductor": {
                        "type": "object",
                        "description": "buck / half_bridge: optional core and winding loss model of the inductor L, keys of the project file's study.inductor (format version 6): v_e in m³, a_e in m², turns, core {type: steinmetz, k in W/m³, alpha, beta, fit_range?} or {type: library, material}, winding {r_dc_20 in Ω, alpha_t in 1/K, ac_factor {type: none | table {frequencies in Hz, factors} | dowell {layers, thickness in m, porosity, rho_20 in Ω·m}}}, thermal {r_th in K/W to t_ambient, default 25 °C}. Result inductor {p_core_w, p_winding_w, p_winding_extrapolated_w, winding_extrapolated, total_w, t_winding_c, iterations, f_0_hz, b_peak_t, b_max_t (peak |B| in T), i_rms_a, warnings (fit range, DC bias, saturation against the library material's B_sat(T) at t_winding)}: iGSE of the simulated flux L·i/(N·A_e) and winding loss of the spectrum of the simulated current"
                    },
                    "high_side": { "type": ["string", "object"], "description": "buck / half_bridge: library MOSFET id (e.g. example-si-100v) or {\"r_on\": on-state resistance in Ω, >= 0, 0 = ideal}" },
                    "low_side": { "type": ["string", "object"], "description": "buck / half_bridge: library MOSFET id or {\"r_on\": on-state resistance in Ω}; both sides library parts or both resistive" },
                    "m": { "type": "number", "description": "b6: modulation index in 1, 0 <= m < 1" },
                    "f_out": { "type": "number", "description": "b6: output (fundamental) frequency in Hz, > 0; the period is 1/f_out" },
                    "angle": { "type": "number", "description": "b6: modulation angle of leg a, radians (dimensionless)", "default": 0 },
                    "device_id": b6_device_id_schema(),
                    "device": b6_device_schema("b6, at t_j"),
                    "t_ambient": { "type": "number", "description": "Ambient temperature in °C (with r_th_case_ambient)", "default": 25 },
                    "r_th_case_ambient": { "type": "number", "description": "Case to ambient thermal resistance per device in K/W, > 0; library parts only; enables the electro-thermal steady state" },
                    "t_j": { "type": "number", "description": "Fixed junction temperature of every device in °C (library parts or b6 device; alternative to r_th_case_ambient)", "default": 25 },
                    "dt_max": { "type": "number", "description": "Largest time step in s, > 0" },
                    "mode": { "type": "string", "enum": ["shooting", "brute_force"], "description": "Newton shooting or brute-force period integration", "default": "shooting" },
                    "ss_tol": { "type": "number", "description": "Steady-state tolerance on max|x(T) - x(0)| / max(|x|, 1) over the states in 1, > 0; when omitted the template's recommendation (core PeriodicTemplate::recommended_options): 1e-7 for full_bridge, push_pull, cllc and bidirectional_cll, else 1e-9", "default": 1e-9 },
                    "rel_tol": { "type": "number", "description": "Relative local truncation error tolerance in 1, > 0", "default": 1e-4 },
                    "abs_tol": { "type": "number", "description": "Absolute local truncation error tolerance in V or A, > 0", "default": 1e-9 },
                    "loss_tol": { "type": "number", "description": "Tolerance on the relative change of the dissipated power between two periods in 1, > 0; when omitted the template's recommendation: 1e-5 for full_bridge, 1e-4 for push_pull, else 1e-6", "default": 1e-6 },
                    "max_periods": { "type": "integer", "description": "brute_force: maximum number of periods (count)", "default": 100000, "minimum": 1 },
                    "max_newton": { "type": "integer", "description": "shooting: maximum number of Newton iterations (count)", "default": 20, "minimum": 1 }
                },
                "required": ["template", "f_sw", "dt_max"]
            }),
        },
        ToolSpec {
            name: "magnetics_losses",
            description: magnetics::DESCRIPTION,
            input_schema: magnetics::input_schema(),
        },
        ToolSpec {
            name: "field2d_rac_sweep",
            description: field2d::RAC_SWEEP_DESCRIPTION,
            input_schema: field2d::rac_sweep_schema(),
        },
        ToolSpec {
            name: "field2d_field_map",
            description: field2d::FIELD_MAP_DESCRIPTION,
            input_schema: field2d::field_map_schema(),
        },
        ToolSpec {
            name: "field2d_stray_field",
            description: stray2d::DESCRIPTION,
            input_schema: stray2d::input_schema(),
        },
        ToolSpec {
            name: "field2d_thermal",
            description: thermal2d::DESCRIPTION,
            input_schema: thermal2d::input_schema(),
        },
        ToolSpec {
            name: "field2d_transient",
            description: transient2d::DESCRIPTION,
            input_schema: transient2d::input_schema(),
        },
        ToolSpec {
            name: "propose_component",
            description: datasheet::DESCRIPTION,
            input_schema: datasheet::input_schema(),
        },
        ToolSpec {
            name: sketch::NAME,
            description: sketch::DESCRIPTION,
            input_schema: sketch::input_schema(),
        },
        ToolSpec {
            name: "import_plecs_model",
            description: plecs::DESCRIPTION,
            input_schema: plecs::input_schema(),
        },
        ToolSpec {
            name: "double_pulse_test",
            description: edge::DOUBLE_PULSE_DESCRIPTION,
            input_schema: edge::double_pulse_schema(),
        },
    ]
}

/// Schema of a project argument: the JSON object of a `.jouleon` file (format in `jouleon-io`).
fn project_schema() -> Value {
    let newest = jouleon_io::FORMAT_VERSION;
    json!({
        "type": "object",
        "description": format!("Project file content as JSON object with integer format_version (1 to {newest}; format 4 and later may carry a `simulation` section with mode analytic | switching | shooting, format 7 a `components` section with own part records, format 8 load_profile, optimizer and study.inductor.design, format 9 a study of type `circuit` with an embedded schematic, which runs with circuit_losses and circuit_frequency_response instead), \
                        name, units (si), parts, thermal and study; all numbers in SI units \
                        (V, A, H, Hz, °C, K/W, s). Pass a project from the user's message \
                        unchanged")
    })
}

/// Schema of a Foster network: list of `{ r_th, tau }`.
fn foster_schema() -> Value {
    json!({
        "type": "array",
        "description": "Foster network elements (e.g. Z_th,jc from a datasheet)",
        "items": {
            "type": "object",
            "properties": {
                "r_th": { "type": "number", "description": "Thermal resistance of the element in K/W, >= 0" },
                "tau": { "type": "number", "description": "Time constant of the element in s, > 0" }
            },
            "required": ["r_th", "tau"]
        }
    })
}

/// Schema of a Cauer ladder: list of `{ r_th, c_th }`, ordered from the junction.
fn cauer_schema() -> Value {
    json!({
        "type": "array",
        "description": "Cauer ladder stages ordered from the junction; stage k has c_th from node k to the reference and r_th from node k to node k+1 (last stage: to the reference)",
        "items": {
            "type": "object",
            "properties": {
                "r_th": { "type": "number", "description": "Thermal resistance of the stage in K/W, > 0" },
                "c_th": { "type": "number", "description": "Thermal capacitance of the stage node in J/K, > 0" }
            },
            "required": ["r_th", "c_th"]
        }
    })
}

/// Schema of a list of time points.
fn times_schema() -> Value {
    json!({
        "type": "array",
        "description": "Time points after the power step in s (each finite and >= 0)",
        "maxItems": MAX_TIMES,
        "items": { "type": "number", "description": "Time after the power step in s" }
    })
}

/// Schema of a library IGBT id (alternative to an inline device).
fn b6_device_id_schema() -> Value {
    json!({ "type": "string", "description": "Id of an IGBT/diode record of the component library (e.g. example-igbt-1200v); alternative to device" })
}

/// Schema of an inline IGBT + diode device; `values` says at which temperature the values hold.
fn b6_device_schema(values: &str) -> Value {
    json!({
        "type": "object",
        "description": format!("IGBT with antiparallel diode given inline ({values}); alternative to device_id"),
        "properties": {
            "id": { "type": "string", "description": "Name of the device (informational)" },
            "u_ce0": { "type": "number", "description": "IGBT collector-emitter threshold voltage V_CE0 in V, >= 0" },
            "r_ce": { "type": "number", "description": "IGBT slope resistance r_CE in Ω, >= 0" },
            "u_f0": { "type": "number", "description": "Diode forward threshold voltage V_F0 in V, >= 0" },
            "r_f": { "type": "number", "description": "Diode forward slope resistance r_F in Ω, >= 0" },
            "e_on_ref": { "type": "number", "description": "IGBT turn-on energy at i_ref and v_ref in J, >= 0" },
            "e_off_ref": { "type": "number", "description": "IGBT turn-off energy at i_ref and v_ref in J, >= 0" },
            "e_rec_ref": { "type": "number", "description": "Diode reverse-recovery energy at i_ref and v_ref in J, >= 0" },
            "i_ref": { "type": "number", "description": "Test current of the switching energies in A, > 0" },
            "v_ref": { "type": "number", "description": "Test voltage of the switching energies in V, > 0" }
        },
        "required": ["u_ce0", "r_ce", "u_f0", "r_f", "e_on_ref", "e_off_ref", "e_rec_ref", "i_ref", "v_ref"]
    })
}

/// Schema of the thermal path of one device class on the shared heat sink.
fn b6_thermal_path_schema(class: &str) -> Value {
    json!({
        "type": "object",
        "description": format!("Thermal path of each {class} (all six identical)"),
        "properties": {
            "r_th_jc": { "type": "number", "description": "Junction to case thermal resistance in K/W, > 0" },
            "r_th_case_sink": { "type": "number", "description": "Case to heat sink thermal resistance (interface material) in K/W, > 0" }
        },
        "required": ["r_th_jc", "r_th_case_sink"]
    })
}

/// Schema of `freewheel` of an inline MOSFET: the shape of `electrical.freewheel` in a library record.
fn freewheel_schema() -> Value {
    json!({
        "type": "object",
        "description": "What the datasheet says about freewheeling and recovery. Leave out what it does not state, never guess",
        "properties": {
            "e_on_diode": { "type": "string", "enum": ["with_recovery", "without_recovery"], "description": "Freewheeling device of the test that gave e_on_ref: with_recovery = body diode or another pn diode (the usual test), without_recovery = SiC Schottky diode or GaN HEMT" },
            "e_on_other": {
                "type": "object",
                "description": "Second turn-on energy of the datasheet, measured at i_ref and v_ref with the other kind of freewheeling device; needs e_on_diode",
                "properties": {
                    "e_ref": { "type": "number", "description": "Turn-on energy at 25 °C in J, >= 0" },
                    "tc": { "type": "number", "description": "Relative temperature coefficient above 25 °C in K^-1", "default": 0 }
                },
                "required": ["e_ref"]
            },
            "recovery_free": { "type": "boolean", "description": "true: the part conducts in reverse without stored charge (GaN HEMT); false: it has a body diode", "default": false }
        }
    })
}

/// The data of `freewheel` ([`freewheel_schema`]). An unknown name is an error: the calculation would run without the
/// value. `null` counts as not given.
fn freewheel_arg(v: &Value) -> Result<FreewheelData, String> {
    fn given(v: &Value, schema: &Value) -> Result<Value, String> {
        let (Some(o), Some(known)) = (v.as_object(), schema["properties"].as_object()) else {
            return Ok(v.clone());
        };
        let mut out = serde_json::Map::new();
        for (k, x) in o {
            let Some(s) = known.get(k) else {
                let names: Vec<&str> = known.keys().map(String::as_str).collect();
                return Err(format!(
                    "unknown argument: {k} (known: {})",
                    names.join(", ")
                ));
            };
            if !x.is_null() {
                out.insert(k.clone(), given(x, s)?);
            }
        }
        Ok(Value::Object(out))
    }
    FreewheelData::deserialize(given(v, &freewheel_schema())?).map_err(|e| e.to_string())
}

/// Schema of an inline MOSFET (`description` says what it is used for).
fn buck_mosfet_schema(description: &str) -> Value {
    json!({
        "type": "object",
        "description": description,
        "properties": {
            "id": { "type": "string", "description": "Name of the device (informational)" },
            "r_ds_on_25": { "type": "number", "description": "On-state resistance R_DS(on) at 25 °C in Ω, >= 0" },
            "r_ds_on_tc": { "type": "number", "description": "Linear temperature coefficient of R_DS(on) in K^-1 (e.g. 0.006)", "default": 0 },
            "e_on_ref": { "type": "number", "description": "Turn-on energy at i_ref, v_ref and 25 °C in J, >= 0. It contains the recovery of the freewheeling device of the datasheet test; name that device in freewheel" },
            "e_off_ref": { "type": "number", "description": "Turn-off energy at i_ref, v_ref and 25 °C in J, >= 0" },
            "e_on_tc": { "type": "number", "description": "Relative temperature coefficient of the turn-on energy above 25 °C in K^-1 (e.g. 0.0036 for a 1200 V SiC MOSFET, from the datasheet curve over T_j)", "default": 0 },
            "e_off_tc": { "type": "number", "description": "Relative temperature coefficient of the turn-off energy above 25 °C in K^-1", "default": 0 },
            "i_ref": { "type": "number", "description": "Test current of the switching energies in A, > 0 (energies scale linearly with current)" },
            "v_ref": { "type": "number", "description": "Test voltage of the switching energies in V, > 0 (energies scale linearly with voltage)" },
            "freewheel": freewheel_schema()
        },
        "required": ["r_ds_on_25", "e_on_ref", "e_off_ref", "i_ref", "v_ref"]
    })
}

/// Schema of the library id of one buck switch.
fn buck_switch_id_schema(side: &str) -> Value {
    json!({ "type": "string", "description": format!("Component id of the {side} library MOSFET; alternative to the inline {side} device, device_id, device") })
}

/// Schema of the thermal path of one buck switch on the shared heat sink.
fn buck_thermal_path_schema(side: &str) -> Value {
    json!({
        "type": "object",
        "description": format!("Thermal path of the {side} switch"),
        "properties": {
            "r_th_jc": { "type": "number", "description": "Junction to case thermal resistance in K/W, > 0; default for a library switch: its R_th,jc; required for an inline switch" },
            "r_th_case_sink": { "type": "number", "description": "Case to heat sink thermal resistance (interface material) in K/W, > 0" }
        },
        "required": ["r_th_case_sink"]
    })
}

/// Largest accepted number of time points per call (keeps results small enough for an LLM).
const MAX_TIMES: usize = 10_000;

/// Largest number of returned sample values of `transient_simulate` (count): sample points
/// times probes; also the cap of the `sample_times` list length and of `sample_grid.n`.
const MAX_SAMPLE_VALUES: usize = 1_000_000;

/// Session context of the tool calls (task V1-AI-01): the project open in the app.
///
/// The MCP server and [`call`] use the empty context. The assistant holds one per session
/// ([`crate::assistant::Assistant::set_project`]):
///
/// - `validate_project` / `evaluate_project` use [`ToolContext::project`] when their `project`
///   argument is omitted;
/// - `list_components` / `get_component` also see [`ToolContext::components`], the component
///   records embedded in the project (format version 7, `components` section), marked with
///   `origin: "project"`;
/// - `controller_design` for the own circuit that is open takes the sampling period and the
///   computation delay of its controller when they are omitted.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToolContext {
    /// The open project: the JSON object of a `.jouleon` file, as the app would save it.
    pub project: Option<Value>,
    /// Component records embedded in the open project (empty without project or section).
    pub components: jouleon_library::Library,
}

impl ToolContext {
    /// The context of an open project: the JSON object and its embedded components
    /// ([`embedded_components`]). Fails if `project` is not an object or its `components`
    /// section is malformed (the message says why).
    pub fn with_project(project: Value) -> Result<Self, String> {
        if !project.is_object() {
            return Err("project must be an object (the JSON content of a .jouleon file)".into());
        }
        let components = embedded_components(&project)?;
        Ok(Self {
            project: Some(project),
            components,
        })
    }
}

/// The component records embedded in a project JSON (`components` section of project format
/// version 7, see `jouleon_io::ProjectDocument`); empty if the project has none.
///
/// Only the section is read (as `jouleon-io` reads it: the record shape of the user library
/// file at `jouleon_io::COMPONENTS_LIBRARY_VERSION`) and checked with
/// `jouleon_io::validate_components`, so the components are known even while the rest of the
/// project is incomplete; `validate_project` / `evaluate_project` check the whole file.
pub fn embedded_components(project: &Value) -> Result<jouleon_library::Library, String> {
    match project.get("components") {
        None | Some(Value::Null) => Ok(jouleon_library::Library::default()),
        Some(Value::Object(section)) => {
            let mut file = section.clone();
            file.insert(
                "format_version".into(),
                json!(jouleon_io::COMPONENTS_LIBRARY_VERSION),
            );
            if !file.contains_key("parts") {
                file.insert("parts".into(), json!([]));
            }
            let lib = jouleon_library::read_library(&Value::Object(file).to_string())
                .map_err(|e| format!("project components: {e}"))?;
            jouleon_io::validate_components(&lib).map_err(|e| format!("project {e}"))?;
            Ok(lib)
        }
        Some(_) => Err("project components must be an object {parts, igbts}".into()),
    }
}

/// Executes a tool. Returns a JSON result or an error message for the caller.
pub fn call(name: &str, args: &Value) -> Result<Value, String> {
    call_with(name, args, &ToolContext::default())
}

/// Executes a tool in a session context (see [`ToolContext`]). With the empty context this is
/// [`call`].
///
/// # Errors
///
/// Besides the errors of the tool: an argument that the input schema does not name, or a value
/// of another type than it states.
pub fn call_with(name: &str, args: &Value, ctx: &ToolContext) -> Result<Value, String> {
    cancel::check()?;
    arguments::check(name, args)?;
    let args = &*arguments::given(args);
    match name {
        "list_components" => Ok(list_components(&ctx.components)),
        "get_component" => get_component(args, &ctx.components),
        "validate_project" => validate_project(&*project_args(args, ctx)?),
        "evaluate_project" => evaluate_project(&*project_args(args, ctx)?),
        "load_profile_simulate"
        | "optimize_design"
        | "circuit_losses"
        | "circuit_frequency_response" => call_tool(name, &*project_args(args, ctx)?),
        "signal_analysis"
        | "conducted_emission"
        | "emc_filter_response"
        | "emc_filter_design"
        | "emc_trade_off"
            if args.get("schematic").is_none_or(Value::is_null) =>
        {
            call_tool(name, &*project_args(args, ctx)?)
        }
        "radiated_emission" if radiated::needs_project(args) => {
            call_tool(name, &*project_args(args, ctx)?)
        }
        "controller_design" => match &ctx.project {
            Some(p) => call_tool(name, &controller::with_times_of(args, p)),
            None => call_tool(name, args),
        },
        // The standalone form (a library core) needs no project.
        "magnetics_design" if args.get("core").is_none() => {
            call_tool(name, &*project_args(args, ctx)?)
        }
        _ => call_tool(name, args),
    }
}

/// `args` with the context project inserted when `project` is omitted.
fn project_args<'a>(
    args: &'a Value,
    ctx: &ToolContext,
) -> Result<std::borrow::Cow<'a, Value>, String> {
    match (args.get("project"), &ctx.project) {
        (None | Some(Value::Null), Some(p)) => {
            let mut a = match args {
                Value::Object(m) => m.clone(),
                _ => serde_json::Map::new(),
            };
            a.insert("project".into(), p.clone());
            Ok(std::borrow::Cow::Owned(Value::Object(a)))
        }
        // Without an open project the tool reports the missing argument as before.
        _ => Ok(std::borrow::Cow::Borrowed(args)),
    }
}

/// The context-free tools.
fn call_tool(name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "list_components" => Ok(list_components(&jouleon_library::Library::default())),
        "buck_losses" => buck_losses(args),
        "half_bridge_losses" => half_bridge_losses(args),
        "b6_losses" => b6_losses(args),
        "boost_losses" => topology::boost_losses(args),
        "dab_losses" => topology::dab_losses(args),
        "full_bridge_losses" => topology::full_bridge_losses(args),
        "flyback_losses" => topology::flyback_losses(args),
        "push_pull_losses" => topology::push_pull_losses(args),
        "cllc_losses" => topology::cllc_losses(args),
        "bidirectional_cll_losses" => topology::bidirectional_cll_losses(args),
        "b6_thermal" => b6_thermal(args),
        "buck_thermal" => buck_thermal(args),
        "thermal_impedance" => thermal_impedance(args),
        "thermal_step_response" => thermal_step_response(args),
        "foster_to_cauer" => foster_to_cauer(args),
        "shared_heatsink_temperatures" => shared_heatsink_temperatures(args),
        "field2d_convergence" => field2d_convergence(args),
        "field2d_capacitance" => field2d_capacitance(args),
        "field2d_current_flow" => field2d_current_flow(args),
        "field2d_extract_rl" => field2d_extract_rl(args),
        "get_component" => get_component(args, &jouleon_library::Library::default()),
        "validate_project" => validate_project(args),
        "evaluate_project" => evaluate_project(args),
        "transient_simulate" => circuit::transient_simulate(args),
        "periodic_steady_state" => circuit::periodic_steady_state(args),
        "magnetics_losses" => magnetics::magnetics_losses(args),
        "field2d_rac_sweep" => field2d::field2d_rac_sweep(args),
        "field2d_field_map" => field2d::field2d_field_map(args),
        "field2d_thermal" => thermal2d::field2d_thermal(args),
        "field2d_transient" => transient2d::field2d_transient(args),
        "propose_component" => datasheet::propose_component(args),
        sketch::NAME => sketch::propose_schematic(args),
        "import_plecs_model" => plecs::import_plecs_model(args),
        "double_pulse_test" => edge::double_pulse_test(args),
        "switching_edge" => edge::switching_edge(args),
        "signal_analysis" => signals::signal_analysis(args),
        "field2d_stray_field" => stray2d::field2d_stray_field(args),
        "conducted_emission" => emission::conducted_emission(args),
        "radiated_emission" => radiated::radiated_emission(args),
        "emc_filter_response" => emc_filter::emc_filter_response(args),
        "emc_filter_design" => emc_filter::emc_filter_design(args),
        "emc_trade_off" => emc_filter::emc_trade_off(args),
        "load_profile_simulate" => mission::load_profile_simulate(args),
        "circuit_losses" => own_circuit::circuit_losses(args),
        "circuit_frequency_response" => frequency::circuit_frequency_response(args),
        "nonlinear_characteristic" => own_circuit::nonlinear_characteristic(args),
        "magnetics_design" => design::magnetics_design(args),
        "optimize_design" => optimizer::optimize_design(args),
        "schematic_create" => schematic::schematic_create(args),
        "schematic_to_netlist" => schematic::schematic_to_netlist(args),
        "schematic_simulate" => schematic::schematic_simulate(args),
        "simulate_mission" => mission::simulate_mission_tool(args),
        "rainflow" => mission::rainflow_tool(args),
        "lifetime_estimate" => mission::lifetime_estimate(args),
        "transformer_design" => transformer::transformer_design(args),
        "measurement_chain" => measurement::measurement_chain(args),
        "lc_from_parameters" => passives::lc_from_parameters(args),
        "converter_filter_design" => passives::converter_filter_design(args),
        "controller_design" => controller::controller_design(args),
        "workspace_changes_since_tag" => workspace::changes_since_tag(args),
        other => Err(format!("unknown tool: {other}")),
    }
}

/// `list_components`: the library MOSFETs, then the library IGBTs and thyristors (fields as in the spec);
/// after them the records embedded in the open project (`embedded`, same fields plus
/// `origin: "project"`).
fn list_components(embedded: &jouleon_library::Library) -> Value {
    let mosfets = jouleon_library::builtin().into_iter().map(mosfet_entry);
    let igbts = jouleon_library::builtin_igbts().into_iter().map(igbt_entry);
    let thyristors = (jouleon_library::builtin_thyristors().into_iter()).map(thyristor_entry);
    let project = embedded
        .parts
        .iter()
        .cloned()
        .map(mosfet_entry)
        .chain(embedded.igbts.iter().cloned().map(igbt_entry))
        .map(|mut e| {
            e["origin"] = json!("project");
            e
        });
    Value::Array(
        mosfets
            .chain(igbts)
            .chain(thyristors)
            .chain(project)
            .collect(),
    )
}

/// One MOSFET line of `list_components`.
fn mosfet_entry(s: jouleon_library::Switch) -> Value {
    {
        json!({
            "id": s.id,
            "kind": "mosfet",
            "description": s.description,
            "technology": s.technology,
            "v_ds_max": s.v_ds_max,
            "r_ds_on_25": s.electrical.r_ds_on_25,
            "r_th_jc": s.z_th_jc.r_th(),
            "source": component_source(&s.source),
        })
    }
}

/// One IGBT line of `list_components`.
fn igbt_entry(r: jouleon_library::IgbtRecord) -> Value {
    {
        json!({
            "id": r.id,
            "kind": "igbt",
            "description": r.description,
            "technology": r.technology,
            "v_ces_max": r.v_ces_max,
            "i_c_nom": r.i_c_nom,
            "r_th_jc": r.igbt.z_th_jc.r_th(),
            "r_th_jc_diode": r.diode.z_th_jc.r_th(),
            "source": component_source(&r.source),
        })
    }
}

/// One thyristor line of `list_components`.
fn thyristor_entry(r: jouleon_library::ThyristorRecord) -> Value {
    json!({
        "id": r.id,
        "kind": "thyristor",
        "description": r.description,
        "technology": r.technology,
        "v_drm": r.v_drm,
        "i_t_av": r.i_t_av,
        "t_q": r.t_q,
        "r_th_jc": r.z_th_jc.r_th(),
        "source": component_source(&r.source),
    })
}

/// Provenance of a library record for citing it: `{kind: "example"}` or `{kind: "datasheet",
/// title, manufacturer, document_number, revision, page, url}` (#100).
fn component_source(s: &jouleon_library::Source) -> Value {
    match s.datasheet() {
        None => json!({ "kind": "example" }),
        Some(d) => json!({
            "kind": "datasheet",
            "title": d.title,
            "manufacturer": d.manufacturer,
            "document_number": d.document_number,
            "revision": d.revision,
            "page": d.page,
            "url": d.url,
        }),
    }
}

/// SI unit of every numeric key that occurs in a serialised library record
/// ([`jouleon_library::Switch`] or [`jouleon_library::IgbtRecord`]), taken from the field doc
/// comments in `jouleon-library` and `jouleon-core`. `1` = dimensionless.
const COMPONENT_UNITS: &[(&str, &str)] = &[
    // Switch / MosfetParams
    ("v_ds_max", "V"),
    ("t_j_max", "°C"),
    ("r_ds_on_25", "Ω"),
    ("r_ds_on_tc", "1/K"),
    ("e_on_ref", "J"),
    ("e_off_ref", "J"),
    ("e_on_tc", "1/K"),
    ("e_off_tc", "1/K"),
    ("i_ref", "A"),
    ("v_ref", "V"),
    // TurnOnEnergy
    ("e_ref", "J"),
    ("tc", "1/K"),
    // Foster elements of z_th_jc
    ("r", "K/W"),
    ("tau", "s"),
    // IgbtRecord
    ("v_ces_max", "V"),
    ("i_c_nom", "A"),
    ("r_g_on", "Ω"),
    ("r_g_off", "Ω"),
    ("e_rec_ref", "J"),
    // ThyristorRecord
    ("v_drm", "V"),
    ("i_t_av", "A"),
    ("t_q", "s"),
    // LinearOnState
    ("t_j_ref", "°C"),
    ("v_0_ref", "V"),
    ("v_0_tc", "V/K"),
    ("r_ref", "Ω"),
    ("r_tc", "1/K"),
    // EnergyScaling
    ("k_i", "1"),
    ("k_v", "1"),
    ("tc_e", "1/K"),
    // SwitchingEnergyTable
    ("currents", "A"),
    ("voltages", "V"),
    ("temperatures", "°C"),
    ("energies", "J"),
];

/// Collects the keys of `v` (recursively) whose values are numbers or arrays of numbers.
fn numeric_keys(v: &Value, out: &mut std::collections::BTreeSet<String>) {
    match v {
        Value::Object(map) => {
            for (k, x) in map {
                let numeric = x.is_number()
                    || x.as_array()
                        .is_some_and(|a| !a.is_empty() && a.iter().all(Value::is_number));
                if numeric {
                    out.insert(k.clone());
                } else {
                    numeric_keys(x, out);
                }
            }
        }
        Value::Array(items) => items.iter().for_each(|x| numeric_keys(x, out)),
        _ => {}
    }
}

/// `get_component`: a record of the open project's components (`embedded`, result with
/// `origin: "project"`) or of the built-in library. Embedded ids never reuse built-in ones
/// (project format v7 rule), so the lookup order decides nothing.
fn get_component(args: &Value, embedded: &jouleon_library::Library) -> Result<Value, String> {
    let id = args
        .get("id")
        .and_then(Value::as_str)
        .ok_or("missing string: id")?;
    let mut from_project = true;
    let (kind, record) = if let Some(s) = embedded.parts.iter().find(|s| s.id == id) {
        ("mosfet", serde_json::to_value(s))
    } else if let Some(r) = embedded.igbts.iter().find(|r| r.id == id) {
        ("igbt", serde_json::to_value(r))
    } else if let Some(s) = jouleon_library::find(id) {
        from_project = false;
        ("mosfet", serde_json::to_value(s))
    } else if let Some(r) = jouleon_library::find_igbt(id) {
        from_project = false;
        ("igbt", serde_json::to_value(r))
    } else if let Some(r) = jouleon_library::find_thyristor(id) {
        from_project = false;
        ("thyristor", serde_json::to_value(r))
    } else {
        return Err(format!("unknown component: {id}"));
    };
    let record = record.map_err(|e| format!("cannot serialise component {id}: {e}"))?;
    let mut keys = std::collections::BTreeSet::new();
    numeric_keys(&record, &mut keys);
    let mut units = serde_json::Map::new();
    for k in keys {
        let unit = COMPONENT_UNITS
            .iter()
            .find(|(name, _)| *name == k)
            .map(|(_, u)| *u)
            .ok_or_else(|| format!("component {id}: no unit known for field {k}"))?;
        units.insert(k, json!(unit));
    }
    let mut out = json!({ "kind": kind, "component": record, "units": units });
    if from_project {
        out["origin"] = json!("project");
    }
    Ok(out)
}

/// Reads the `project` argument through `jouleon_io::ProjectDocument::from_json` (schema,
/// migration of older format versions, structural validation, the `simulation` section and
/// the embedded `components` of format version 7).
fn project_arg(args: &Value) -> Result<jouleon_io::ProjectDocument, String> {
    let project = args.get("project").ok_or("missing object: project")?;
    if !project.is_object() {
        return Err("project must be an object (the JSON content of a .jouleon file)".into());
    }
    jouleon_io::ProjectDocument::from_json(&project.to_string()).map_err(|e| e.to_string())
}

fn validate_project(args: &Value) -> Result<Value, String> {
    let p = project_arg(args)?;
    Ok(json!({
        "ok": true,
        "format_version": jouleon_io::FORMAT_VERSION,
        "name": p.project.name,
        "mode": p.project.simulation.mode,
    }))
}

fn evaluate_project(args: &Value) -> Result<Value, String> {
    let p = project_arg(args)?;
    let e = jouleon_io::evaluate_document_with_waveforms_observed(&p, &mut cancel::observer())
        .map_err(|e| e.to_string())?;
    Ok(project_result_json(&e.result))
}

/// The JSON of an `evaluate_project` result (shared with `optimize_design`'s prediction).
fn project_result_json(r: &jouleon_io::ProjectResult) -> Value {
    let mut out = json!({
        "devices": r.devices.iter().map(|d| json!({
            "part": d.part,
            "conduction_w": d.conduction,
            "switching_w": d.switching,
            "reverse_recovery_w": d.reverse_recovery,
            "turn_on": d.turn_on,
            "recovery_free": d.recovery_free,
            "t_j_c": d.t_j,
            "t_j_max_c": d.t_j_max,
        })).collect::<Vec<_>>(),
        "total_loss_w": r.total_loss,
        "efficiency": r.efficiency,
        "t_sink_c": r.t_sink,
        "mode": r.mode,
        "periodic": r.periodic,
        "inductor": r.inductor.as_ref().map(|l| {
            let mut ind = json!({
                "p_core_w": l.p_core,
                "p_winding_w": l.p_winding,
                "p_winding_extrapolated_w": l.p_winding_extrapolated,
                "winding_extrapolated": l.winding_extrapolated,
                "t_winding_c": l.t_winding,
                "t_ref_c": l.t_ref,
                "iterations": l.iterations,
            });
            ResultWarnings::from_losses(&l.warnings).insert_into(&mut ind);
            ind
        }),
        "capacitor": r.capacitor.map(|c| json!({
            "i_rms_a": c.i_rms,
            "p_esr_w": c.p_esr,
            "v_ripple_v": c.v_ripple,
        })),
    });
    ResultWarnings::from_losses(&r.warnings).insert_into(&mut out);
    out
}

/// T_j,max of library parts at their junction temperatures (#215): for every
/// `(library id or None, t_j in °C)` the part's `t_j_max` in °C (`null` when unknown or not
/// stated) and the `JunctionTemperatureAboveMaximum` warnings (`jouleon_io::junction_limits`,
/// comparison in `jouleon-core`).
pub(super) fn junction_limit_json(
    devices: &[(Option<&str>, f64)],
) -> Result<(Vec<Value>, Vec<LossWarning>), String> {
    let lib = jouleon_library::Library::default();
    let mut limits = Vec::with_capacity(devices.len());
    let mut warnings = Vec::new();
    for (id, t_j) in devices {
        match id {
            Some(id) => {
                let (l, w) =
                    jouleon_io::junction_limits(&lib, [(*id, *t_j)]).map_err(|e| e.to_string())?;
                limits.push(json!(l[0]));
                warnings.extend(w);
            }
            None => limits.push(Value::Null),
        }
    }
    Ok((limits, warnings))
}

/// Warnings of a tool result (#170): the display texts (`warnings`, every warning) and, for
/// every core loss-model warning among them, its structured object (`warning_details`,
/// `jouleon_io::loss_warning_json`, in the same order). Text-only warnings (no
/// [`LossWarning`]) have no entry in `warning_details`.
#[derive(Debug, Default)]
pub(super) struct ResultWarnings {
    texts: Vec<String>,
    details: Vec<Value>,
}

impl ResultWarnings {
    /// The warnings of `w`, in order.
    pub(super) fn from_losses(w: &[LossWarning]) -> Self {
        let mut r = Self::default();
        r.losses(w);
        r
    }

    /// Appends core loss-model warnings: text (`jouleon_io::loss_warning_message`) and detail.
    pub(super) fn losses(&mut self, w: &[LossWarning]) {
        for w in w {
            self.texts.push(jouleon_io::loss_warning_message(w));
            self.details.push(jouleon_io::loss_warning_json(w));
        }
    }

    /// Appends a text-only warning (no `warning_details` entry).
    pub(super) fn text(&mut self, t: impl Into<String>) {
        self.texts.push(t.into());
    }

    /// Sets `out["warnings"]` (texts) and `out["warning_details"]` (objects; `[]` when none).
    pub(super) fn insert_into(self, out: &mut Value) {
        out["warnings"] = json!(self.texts);
        out["warning_details"] = Value::Array(self.details);
    }

    /// Appends a warning with its own display text `t` and, if it is a core loss-model warning,
    /// the detail of `loss` (e.g. a designer warning that wraps a [`LossWarning`]).
    pub(super) fn text_with_detail(&mut self, t: impl Into<String>, loss: Option<&LossWarning>) {
        self.texts.push(t.into());
        self.details.extend(loss.map(jouleon_io::loss_warning_json));
    }
}

fn num(args: &Value, key: &str, default: Option<f64>) -> Result<f64, String> {
    match args.get(key) {
        None | Some(Value::Null) => default.ok_or_else(|| format!("missing number: {key}")),
        Some(v) => v.as_f64().ok_or_else(|| format!("{key} must be a number")),
    }
}

fn part(args: &Value, key: &str) -> Result<jouleon_library::Switch, String> {
    let id = args
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing string: {key}"))?;
    jouleon_library::find(id).ok_or_else(|| format!("unknown component: {id}"))
}

fn buck_losses(args: &Value) -> Result<Value, String> {
    let op = buck_operating_point(args)?;
    let hs = part(args, "high_side")?;
    let ls = part(args, "low_side")?;
    let r_ca = num(args, "r_th_case_ambient", None)?;
    let t_a = num(args, "t_ambient", Some(25.0))?;
    let r = op
        .losses_coupled(
            &hs.electrical,
            &ls.electrical,
            (hs.z_th_jc.r_th() + r_ca, ls.z_th_jc.r_th() + r_ca),
            t_a,
        )
        .map_err(|e| core_error(e, &["high_side", "low_side"]))?;
    let (limits, t_j_warnings) = junction_limit_json(&[
        (Some(hs.id.as_str()), r.t_j_high_side),
        (Some(ls.id.as_str()), r.t_j_low_side),
    ])?;
    let (on_hs, on_ls) = op
        .turn_on_basis(&hs.electrical, &ls.electrical)
        .map_err(|e| core_error(e, &[]))?;
    let mut warnings = buck_warnings(args, &op)?;
    warnings.losses(&t_j_warnings);
    warnings.losses(&jouleon_io::turn_on_warnings([on_hs, on_ls]));
    let mut out = json!({
        "duty": op.duty(),
        "i_ripple_a": op.i_ripple,
        "high_side": { "conduction_w": r.losses.high_side.conduction, "switching_w": r.losses.high_side.switching, "turn_on": on_hs, "t_j_c": r.t_j_high_side, "t_j_max_c": limits[0] },
        "low_side": { "conduction_w": r.losses.low_side.conduction, "switching_w": r.losses.low_side.switching, "turn_on": on_ls, "t_j_c": r.t_j_low_side, "t_j_max_c": limits[1] },
        "total_w": r.losses.total(),
        "efficiency_switches_only": buck_efficiency(&op, r.losses.total())?,
    });
    warnings.insert_into(&mut out);
    Ok(out)
}

/// Efficiency counting only the switch losses, from core `p_out()` and `efficiency()`.
/// `null` when no power flows at all (P_out = 0 and no loss: η undefined, as the earlier NaN).
fn buck_efficiency(op: &BuckOperatingPoint, p_loss: f64) -> Result<Option<f64>, String> {
    let p_out = op.p_out().map_err(|e| core_error(e, &[]))?;
    Ok(efficiency(p_out, p_loss).ok())
}

/// The buck operating point: `BuckOperatingPoint::from_ripple_or_inductance` with
/// `i_ripple` (A) and / or `l` (H); neither given means i_ripple = 0 A (the tools' default).
fn buck_operating_point(args: &Value) -> Result<BuckOperatingPoint, String> {
    let opt = |key: &str| match args.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("{key} must be a number, got {v}")),
    };
    let (i_ripple, l) = (opt("i_ripple")?, opt("l")?);
    let i_ripple = if i_ripple.is_none() && l.is_none() {
        Some(0.0)
    } else {
        i_ripple
    };
    BuckOperatingPoint::from_ripple_or_inductance(
        num(args, "v_in", None)?,
        num(args, "v_out", None)?,
        num(args, "i_out", None)?,
        num(args, "f_sw", None)?,
        i_ripple,
        l,
    )
    .map_err(|e| core_error(e, &[]))
}

/// Warning text when a buck tool got neither `l` nor `i_ripple` and assumed i_ripple = 0 A (#157).
pub(crate) const BUCK_RIPPLE_ASSUMED_WARNING: &str =
    "neither l nor i_ripple given: i_ripple = 0 A assumed (ideal DC inductor current); \
     give the inductance l in H or the peak-to-peak ripple i_ripple in A for ripple-dependent losses";

/// Model warnings of the analytic buck point (`BuckOperatingPoint::model_warnings`),
/// preceded by the text-only [`BUCK_RIPPLE_ASSUMED_WARNING`] when `args` has neither `l` nor
/// `i_ripple`.
fn buck_warnings(args: &Value, op: &BuckOperatingPoint) -> Result<ResultWarnings, String> {
    let mut w = ResultWarnings::default();
    if args.get("i_ripple").is_none() && args.get("l").is_none() {
        w.text(BUCK_RIPPLE_ASSUMED_WARNING);
    }
    w.losses(&op.model_warnings().map_err(|e| core_error(e, &[]))?);
    Ok(w)
}

/// At most one of `args[id_key]` (library id, string) and `args[dev_key]` (inline MOSFET,
/// object), checked for its type; `Ok(None)` if neither is given.
fn buck_switch_arg<'a>(
    args: &'a Value,
    id_key: &'a str,
    dev_key: &'a str,
) -> Result<Option<(&'a str, &'a Value)>, String> {
    match (args.get(id_key), args.get(dev_key)) {
        (Some(_), Some(_)) => Err(format!("give either {id_key} or {dev_key}, not both")),
        (Some(id), None) if !id.is_string() => Err(format!("{id_key} must be a string")),
        (None, Some(d)) if !d.is_object() => Err(format!("{dev_key} must be an object")),
        (Some(v), None) => Ok(Some((id_key, v))),
        (None, Some(v)) => Ok(Some((dev_key, v))),
        (None, None) => Ok(None),
    }
}

/// MOSFET parameters and the library R_th,jc in K/W (`None` for inline values) from a library
/// id (string) or an inline object; `key` names the argument in error messages.
fn buck_switch(key: &str, v: &Value) -> Result<(MosfetParams, Option<f64>), String> {
    if let Some(id) = v.as_str() {
        let s = jouleon_library::find(id).ok_or_else(|| format!("unknown component: {id}"))?;
        return Ok((s.electrical, Some(s.z_th_jc.r_th())));
    }
    let field = |k: &str, d: Option<f64>| num(v, k, d).map_err(|e| format!("{key}: {e}"));
    Ok((
        MosfetParams {
            r_ds_on_25: field("r_ds_on_25", None)?,
            r_ds_on_tc: field("r_ds_on_tc", Some(0.0))?,
            e_on_ref: field("e_on_ref", None)?,
            e_off_ref: field("e_off_ref", None)?,
            i_ref: field("i_ref", None)?,
            v_ref: field("v_ref", None)?,
            e_on_tc: field("e_on_tc", Some(0.0))?,
            e_off_tc: field("e_off_tc", Some(0.0))?,
            freewheel: match v.get("freewheel") {
                None | Some(Value::Null) => FreewheelData::default(),
                Some(f) => freewheel_arg(f).map_err(|e| format!("{key}: freewheel: {e}"))?,
            },
        },
        None,
    ))
}

fn buck_thermal(args: &Value) -> Result<Value, String> {
    let op = buck_operating_point(args)?;
    let shared = buck_switch_arg(args, "device_id", "device")?;
    let switch = |side: &str| {
        let (id_key, dev_key) = (format!("{side}_id"), format!("{side}_device"));
        match (buck_switch_arg(args, &id_key, &dev_key)?, shared) {
            (Some(_), Some(_)) => Err(format!(
                "give either {id_key} / {dev_key} or device_id / device for both switches, not both"
            )),
            (Some((key, v)), None) | (None, Some((key, v))) => buck_switch(key, v),
            (None, None) => Err(format!(
                "missing switch: {id_key} or {dev_key} (or device_id / device for both switches)"
            )),
        }
    };
    let ((hs, hs_r_jc), (ls, ls_r_jc)) = (switch("high_side")?, switch("low_side")?);
    // Library ids of the two switches (for T_j,max); None for inline devices.
    let lib_id = |side: &str| -> Option<String> {
        args.get(format!("{side}_id"))
            .or_else(|| args.get("device_id"))
            .and_then(Value::as_str)
            .map(str::to_string)
    };
    let (hs_id, ls_id) = (lib_id("high_side"), lib_id("low_side"));
    let path = |key: &str, lib_r_jc: Option<f64>| -> Result<HeatsinkDevice, String> {
        let p = args
            .get(key)
            .filter(|p| p.is_object())
            .ok_or_else(|| format!("missing object: {key}"))?;
        let r_jc = num(p, "r_th_jc", lib_r_jc).map_err(|e| format!("{key}: {e}"))?;
        Ok(HeatsinkDevice {
            // Steady state uses only R_th,jc = Σ R_i; the time constant is not used (any τ > 0).
            junction_case: Foster {
                elements: vec![FosterElement { r: r_jc, tau: 1.0 }],
            },
            r_case_sink: num(p, "r_th_case_sink", None).map_err(|e| format!("{key}: {e}"))?,
        })
    };
    let sink = SharedHeatsink {
        devices: vec![
            path("high_side_thermal", hs_r_jc)?,
            path("low_side_thermal", ls_r_jc)?,
        ],
        r_sink_ambient: num(args, "r_th_sink_ambient", None)?,
    };
    let t_a = num(args, "t_ambient", Some(25.0))?;
    let r = op
        .losses_coupled_shared_heatsink(&hs, &ls, &sink, t_a, &FixedPointOptions::default())
        .map_err(|e| core_error(e, &["high_side", "low_side"]))?;
    let t = &r.temperatures;
    let (limits, t_j_warnings) =
        junction_limit_json(&[(hs_id.as_deref(), t.t_j[0]), (ls_id.as_deref(), t.t_j[1])])?;
    let (on_hs, on_ls) = op.turn_on_basis(&hs, &ls).map_err(|e| core_error(e, &[]))?;
    let turn_on = [on_hs, on_ls];
    let side = |l: &Losses, k: usize| {
        json!({
            "conduction_w": l.conduction,
            "switching_w": l.switching,
            "turn_on": turn_on[k],
            "t_j_c": t.t_j[k],
            "t_j_max_c": limits[k],
            "t_case_c": t.t_case[k],
        })
    };
    let mut warnings = buck_warnings(args, &op)?;
    warnings.losses(&t_j_warnings);
    warnings.losses(&jouleon_io::turn_on_warnings([on_hs, on_ls]));
    let total = r.losses.total();
    let mut out = json!({
        "duty": op.duty(),
        "t_ambient_c": t_a,
        "t_sink_c": t.t_sink,
        "high_side": side(&r.losses.high_side, 0),
        "low_side": side(&r.losses.low_side, 1),
        "total_w": total,
        "p_out_w": op.p_out().map_err(|e| core_error(e, &[]))?,
        "efficiency": buck_efficiency(&op, total)?,
        "iterations": r.iterations,
        "i_ripple_a": op.i_ripple,
    });
    warnings.insert_into(&mut out);
    Ok(out)
}

fn half_bridge_losses(args: &Value) -> Result<Value, String> {
    let op = HalfBridgeOperatingPoint {
        v_dc: num(args, "v_dc", None)?,
        v_out: num(args, "v_out", None)?,
        i_l_avg: num(args, "i_l_avg", None)?,
        i_ripple: num(args, "i_ripple", Some(0.0))?,
        f_sw: num(args, "f_sw", None)?,
    };
    let hs = part(args, "high_side")?;
    let ls = part(args, "low_side")?;
    let r_ca = num(args, "r_th_case_ambient", None)?;
    let t_a = num(args, "t_ambient", Some(25.0))?;
    let r = op
        .losses_coupled(
            &hs.electrical,
            &ls.electrical,
            (hs.z_th_jc.r_th() + r_ca, ls.z_th_jc.r_th() + r_ca),
            t_a,
        )
        .map_err(|e| core_error(e, &["high_side", "low_side"]))?;
    let side = |s: &jouleon_core::topology::HalfBridgeSwitch, t_j: f64| {
        json!({
            "i_rms_a": s.i_rms,
            "i_avg_a": s.i_avg,
            "conduction_w": s.losses.conduction,
            "switching_w": s.losses.switching,
            "t_j_c": t_j,
        })
    };
    let (limits, mut warnings) = junction_limit_json(&[
        (Some(hs.id.as_str()), r.t_j_high_side),
        (Some(ls.id.as_str()), r.t_j_low_side),
    ])?;
    let (on_hs, on_ls) = op
        .turn_on_basis(&hs.electrical, &ls.electrical)
        .map_err(|e| core_error(e, &[]))?;
    warnings.extend(jouleon_io::turn_on_warnings([on_hs, on_ls]));
    let mut high_side = side(&r.losses.high_side, r.t_j_high_side);
    high_side["t_j_max_c"] = limits[0].clone();
    high_side["turn_on"] = json!(on_hs);
    let mut low_side = side(&r.losses.low_side, r.t_j_low_side);
    low_side["t_j_max_c"] = limits[1].clone();
    low_side["turn_on"] = json!(on_ls);
    let mut out = json!({
        "duty": r.losses.duty,
        "high_side": high_side,
        "low_side": low_side,
        "total_w": r.losses.total(),
    });
    ResultWarnings::from_losses(&warnings).insert_into(&mut out);
    Ok(out)
}

fn b6_operating_point(args: &Value) -> Result<B6OperatingPoint, String> {
    Ok(B6OperatingPoint {
        v_dc: num(args, "v_dc", None)?,
        i_peak: num(args, "i_peak", None)?,
        m: num(args, "m", None)?,
        cos_phi: num(args, "cos_phi", None)?,
        f_sw: num(args, "f_sw", None)?,
    })
}

/// IGBT and diode parameters from exactly one of `device_id` (library record, mapped by
/// `jouleon-library`) or `device` (inline values without temperature coefficients, taken to
/// hold at `t_j_ref` in °C).
fn b6_device(args: &Value, t_j_ref: f64) -> Result<(IgbtParams, DiodeParams), String> {
    match (args.get("device_id"), args.get("device")) {
        (Some(_), Some(_)) => Err("give either device_id or device, not both".into()),
        (Some(id), None) => {
            let id = id.as_str().ok_or("device_id must be a string")?;
            let rec = jouleon_library::find_igbt(id)
                .ok_or_else(|| format!("unknown IGBT in the library: {id}"))?;
            let igbt = rec.igbt_params().map_err(|e| format!("{id}: {e}"))?;
            let diode = rec.diode_params().map_err(|e| format!("{id}: {e}"))?;
            Ok((igbt, diode))
        }
        (None, d) => {
            let d = d
                .filter(|d| d.is_object())
                .ok_or("missing object: device (or a library IGBT id in device_id)")?;
            let field = |key: &str| num(d, key, None).map_err(|e| format!("device: {e}"));
            let scaling = EnergyScaling::linear(field("i_ref")?, field("v_ref")?, t_j_ref);
            let igbt = IgbtParams {
                t_j_ref,
                v_ce0_ref: field("u_ce0")?,
                v_ce0_tc: 0.0,
                r_ce_ref: field("r_ce")?,
                r_ce_tc: 0.0,
                e_on_ref: field("e_on_ref")?,
                e_off_ref: field("e_off_ref")?,
                e_scaling: scaling.clone(),
            };
            let diode = DiodeParams {
                t_j_ref,
                v_f0_ref: field("u_f0")?,
                v_f0_tc: 0.0,
                r_f_ref: field("r_f")?,
                r_f_tc: 0.0,
                e_rec_ref: field("e_rec_ref")?,
                e_scaling: scaling,
                recovery: None,
            };
            Ok((igbt, diode))
        }
    }
}

fn b6_losses(args: &Value) -> Result<Value, String> {
    let op = b6_operating_point(args)?;
    let t_j = num(args, "t_j", None)?;
    let (igbt, diode) = b6_device(args, t_j)?;
    let r = op
        .losses(&igbt, &diode, t_j, t_j)
        .map_err(|e| core_error(e, &[]))?;
    Ok(json!({
        "igbt": { "conduction_w": r.igbt.conduction, "switching_w": r.igbt.switching },
        "diode": diode_losses_json(&r.diode),
        "total_w": r.total(),
    }))
}

/// Loss fields of a diode: the core reports its reverse-recovery loss as
/// [`Losses::switching`]. Output name `reverse_recovery_w` (as `evaluate_project`); the old
/// name `switching_w` carries the same value for one release (deprecated, P4-AI-01).
fn diode_losses_json(l: &Losses) -> Value {
    json!({
        "conduction_w": l.conduction,
        "reverse_recovery_w": l.switching,
        "switching_w": l.switching,
    })
}

/// Device names of the B6 heat sink in the core's order (see
/// `B6OperatingPoint::losses_coupled`): IGBTs of legs a, b, c (upper, lower), then the diodes.
const B6_DEVICE_NAMES: [&str; 12] = [
    "igbt_a_upper",
    "igbt_a_lower",
    "igbt_b_upper",
    "igbt_b_lower",
    "igbt_c_upper",
    "igbt_c_lower",
    "diode_a_upper",
    "diode_a_lower",
    "diode_b_upper",
    "diode_b_lower",
    "diode_c_upper",
    "diode_c_lower",
];

fn b6_thermal(args: &Value) -> Result<Value, String> {
    let op = b6_operating_point(args)?;
    // Inline values carry no temperature coefficient, so their reference temperature is
    // irrelevant; 25 °C is only a valid placeholder for the core's range check.
    let (igbt, diode) = b6_device(args, 25.0)?;
    let t_a = num(args, "t_ambient", Some(25.0))?;
    let path = |key: &str| -> Result<HeatsinkDevice, String> {
        let p = args
            .get(key)
            .filter(|p| p.is_object())
            .ok_or_else(|| format!("missing object: {key}"))?;
        let r_jc = num(p, "r_th_jc", None).map_err(|e| format!("{key}: {e}"))?;
        Ok(HeatsinkDevice {
            // Steady state uses only R_th,jc = Σ R_i; the time constant is not used (any τ > 0).
            junction_case: Foster {
                elements: vec![FosterElement { r: r_jc, tau: 1.0 }],
            },
            r_case_sink: num(p, "r_th_case_sink", None).map_err(|e| format!("{key}: {e}"))?,
        })
    };
    let (p_igbt, p_diode) = (path("igbt_thermal")?, path("diode_thermal")?);
    let mut devices = vec![p_igbt; 6];
    devices.extend(std::iter::repeat_n(p_diode, 6));
    let sink = SharedHeatsink {
        devices,
        r_sink_ambient: num(args, "r_th_sink_ambient", None)?,
    };
    let r = op
        .losses_coupled(&igbt, &diode, &sink, t_a, &FixedPointOptions::default())
        .map_err(|e| core_error(e, &B6_DEVICE_NAMES))?;
    let t = &r.temperatures;
    // T_j,max of a library IGBT (device_id) for IGBTs and diodes; inline devices have none.
    let lib = args.get("device_id").and_then(Value::as_str);
    let (limits, t_j_warnings) =
        junction_limit_json(&t.t_j.iter().map(|&x| (lib, x)).collect::<Vec<_>>())?;
    let out: Vec<Value> = B6_DEVICE_NAMES
        .iter()
        .enumerate()
        .map(|(k, name)| {
            let l = &r.devices[k];
            let mut d = if k < 6 {
                json!({ "conduction_w": l.conduction, "switching_w": l.switching, "reverse_recovery_w": 0.0 })
            } else {
                diode_losses_json(l)
            };
            d["id"] = json!(name);
            d["t_j_c"] = json!(t.t_j[k]);
            d["t_j_max_c"] = limits[k].clone();
            d["t_case_c"] = json!(t.t_case[k]);
            d
        })
        .collect();
    let max_of = |range: std::ops::Range<usize>| {
        t.t_j[range]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let mut result = json!({
        "t_ambient_c": t_a,
        "t_sink_c": t.t_sink,
        "t_j_max_igbt_c": max_of(0..6),
        "t_j_max_diode_c": max_of(6..12),
        "devices": out,
        "total_w": r.total(),
        "iterations": r.iterations,
    });
    ResultWarnings::from_losses(&t_j_warnings).insert_into(&mut result);
    Ok(result)
}

/// Field tools accepted by the mesh-convergence form of `field2d_convergence`: every tool here
/// takes `refinement` (uniform refinements of its mesh with circles re-sampled on the true
/// curve, `jouleon_fem2d::templates::refine_uniform_on_circles`).
const FIELD_CONVERGENCE_TOOLS: [&str; 3] = [
    "field2d_capacitance",
    "field2d_extract_rl",
    "field2d_current_flow",
];

fn field2d_convergence(args: &Value) -> Result<Value, String> {
    if args.get("tool").is_some() {
        return field2d_mesh_convergence(args);
    }
    let problem = args
        .get("problem")
        .and_then(Value::as_str)
        .ok_or("missing string: problem")?;
    if problem != "laplace_manufactured" {
        return Err(format!(
            "unknown problem: {problem} (supported: laplace_manufactured)"
        ));
    }
    let element = args.get("element").map_or(Some("p1"), Value::as_str);
    if element != Some("p1") {
        return Err("element must be \"p1\"".into());
    }
    let h = array(args, "h")?
        .iter()
        .map(|v| v.as_f64().ok_or("h: every entry must be a number in m"))
        .collect::<Result<Vec<f64>, _>>()?;
    if h.len() > 8 {
        return Err(format!("h: at most 8 mesh sizes, got {}", h.len()));
    }
    let s = jouleon_fem2d::laplace_manufactured_study(&h).map_err(|e| e.to_string())?;
    Ok(json!({
        "l2_order": s.l2_order,
        "h1_order": s.h1_order,
        "levels": s.levels.iter().map(|l| json!({
            "h": l.h,
            "h_max": l.h_max,
            "vertices": l.vertices,
            "triangles": l.triangles,
            "l2_error": l.l2_error,
            "h1_error": l.h1_error,
        })).collect::<Vec<_>>(),
    }))
}

/// Mesh-convergence form of `field2d_convergence`: runs the field tool with `refinement`
/// k = 0 … levels − 1 (uniform refinements of the tool's mesh, h/2^k, circles re-sampled on
/// the true curve) and evaluates the order and the Richardson value with
/// [`jouleon_fem2d::richardson_halving`].
fn field2d_mesh_convergence(args: &Value) -> Result<Value, String> {
    for key in ["problem", "h", "element"] {
        if args.get(key).is_some() {
            return Err(format!(
                "{key} belongs to the problem form; the mesh-convergence form takes only tool, \
                 input, quantity and levels"
            ));
        }
    }
    let tool = args
        .get("tool")
        .and_then(Value::as_str)
        .ok_or("tool must be a string")?;
    if !FIELD_CONVERGENCE_TOOLS.contains(&tool) {
        return Err(format!(
            "tool {tool} cannot be refined (supported: {})",
            FIELD_CONVERGENCE_TOOLS.join(", ")
        ));
    }
    let input = args
        .get("input")
        .filter(|v| v.is_object())
        .ok_or("missing object: input")?;
    let quantity = args
        .get("quantity")
        .and_then(Value::as_str)
        .ok_or("missing string: quantity")?;
    if !quantity.starts_with('/') {
        return Err(format!(
            "quantity must be a JSON pointer starting with '/', got {quantity:?}"
        ));
    }
    let levels = args
        .get("levels")
        .and_then(Value::as_u64)
        .ok_or("missing integer: levels")?;
    if !(3..=4).contains(&levels) {
        return Err(format!("levels must be 3 to 4, got {levels}"));
    }
    if input.get("refinement").is_some() {
        return Err("input: refinement is set by the convergence study, leave it out".into());
    }
    let mut values = Vec::with_capacity(levels as usize);
    let mut out = Vec::with_capacity(levels as usize);
    for k in 0..levels {
        let mut inner = input.clone();
        inner["refinement"] = json!(k);
        let r = call(tool, &inner).map_err(|e| format!("level {k} (refinement {k}): {e}"))?;
        let q = r
            .pointer(quantity)
            .and_then(Value::as_f64)
            .ok_or_else(|| format!("quantity {quantity} is not a number in the {tool} result"))?;
        values.push(q);
        out.push(json!({
            "refinement": k,
            "h_relative": 0.5f64.powi(k as i32),
            "value": q,
            "vertices": r.get("vertices"),
            "triangles": r.get("triangles"),
        }));
    }
    let e = jouleon_fem2d::richardson_halving(&values).map_err(|e| e.to_string())?;
    Ok(json!({
        "tool": tool,
        "quantity": quantity,
        "observed_order": e.observed_order,
        "extrapolated": e.extrapolated,
        "levels": out,
    }))
}

fn field2d_capacitance(args: &Value) -> Result<Value, String> {
    use jouleon_fem2d::templates;
    let template = args
        .get("template")
        .and_then(Value::as_str)
        .ok_or("missing string: template")?;
    if template == "custom" {
        return custom2d::capacitance(args);
    }
    let empty = json!({});
    let g = args.get("geometry").ok_or("missing object: geometry")?;
    let m = args.get("materials").unwrap_or(&empty);
    let gnum =
        |key: &str| num(g, key, None).map_err(|_| format!("geometry: missing number: {key}"));
    let mnum =
        |key: &str| num(m, key, None).map_err(|_| format!("materials: missing number: {key}"));
    let fineness = num(args, "fineness", Some(1.0))?;
    let refinement = refinement(args)?;
    let fem = |e: jouleon_core::Error| e.to_string();
    let pts = fem_input::points(args)?;
    if template == "microstrip" && !pts.is_empty() {
        return Err(
            "points: not available for microstrip here; use field2d_field_map (physics \
             electrostatic) with points"
                .into(),
        );
    }
    let model = match template {
        "coax" => templates::coax_capacitance(
            gnum("r_inner")?,
            gnum("r_outer")?,
            mnum("eps_r")?,
            fineness,
        )
        .map_err(fem)?,
        "concentric_shells" => templates::concentric_shells(
            gnum("r_inner")?,
            gnum("r_shell_inner")?,
            gnum("r_shell_outer")?,
            gnum("r_ground")?,
            mnum("eps_r_gap1")?,
            mnum("eps_r_gap2")?,
            fineness,
        )
        .map_err(fem)?,
        "parallel_plate" => {
            match args
                .get("side_boundary")
                .map_or(Some("neumann"), Value::as_str)
            {
                Some("neumann") => {}
                _ => return Err("side_boundary must be \"neumann\"".into()),
            }
            let layers = array(g, "layers")
                .map_err(|_| "geometry: missing array: layers".to_string())?
                .iter()
                .enumerate()
                .map(|(k, l)| {
                    Ok((
                        item_num(l, "layers", k, "thickness", None)?,
                        item_num(l, "layers", k, "eps_r", None)?,
                    ))
                })
                .collect::<Result<Vec<_>, String>>()?;
            if layers.len() > 32 {
                return Err(format!("layers: at most 32, got {}", layers.len()));
            }
            templates::parallel_plate(gnum("width")?, &layers, fineness).map_err(fem)?
        }
        "microstrip" => {
            let r = templates::microstrip(
                gnum("width")?,
                gnum("height")?,
                num(g, "strip_thickness", Some(0.0))?,
                mnum("eps_r")?,
                fineness,
            )
            .map_err(fem)?
            .solve_refined_observed(refinement, &mut cancel::observer())
            .map_err(fem)?;
            return Ok(json!({
                "c_matrix_f_per_m": [[r.c_f_per_m]],
                "c_air_f_per_m": r.c_air_f_per_m,
                "eps_eff": r.eps_eff,
                "z0_ohm": r.z0_ohm,
                "vertices": r.vertices,
                "triangles": r.triangles,
            }));
        }
        other => {
            return Err(format!(
                "unknown template: {other} (supported: coax, concentric_shells, parallel_plate, \
                 microstrip, custom)"
            ))
        }
    };
    let r = model.solve_refined(refinement).map_err(fem)?;
    let mut out = json!({
        "c_matrix_f_per_m": r.c,
        "energy_j_per_m": r.energy_j_per_m,
        "vertices": r.vertices,
        "triangles": r.triangles,
    });
    if !pts.is_empty() {
        let n = model.conductors.len();
        let mut default = vec![0.0; n];
        default[0] = 1.0;
        let v = probe::voltages(args, n, default)?;
        let probes = model.probe(refinement, &v, &pts).map_err(fem)?;
        out["voltages_v"] = json!(v);
        out["points"] = probe::electric_json(&probes, &probe::no_names);
    }
    Ok(out)
}

fn field2d_current_flow(args: &Value) -> Result<Value, String> {
    let template = args
        .get("template")
        .and_then(Value::as_str)
        .ok_or("missing string: template")?;
    let g = args.get("geometry").ok_or("missing object: geometry")?;
    let m = args.get("materials").ok_or("missing object: materials")?;
    let gnum =
        |key: &str| num(g, key, None).map_err(|_| format!("geometry: missing number: {key}"));
    let current = num(args, "current", None)?;
    if !current.is_finite() {
        return Err(format!("current must be finite in A, got {current}"));
    }
    let fineness = num(args, "fineness", Some(1.0))?;
    let refinement = refinement(args)?;
    let fem = |e: jouleon_core::Error| e.to_string();
    let model = match template {
        "bar" => jouleon_fem2d::templates::bar(
            gnum("length")?,
            gnum("width")?,
            gnum("thickness")?,
            num(m, "sigma", None).map_err(|_| "materials: missing number: sigma".to_string())?,
            fineness,
        )
        .map_err(fem)?,
        other => return Err(format!("unknown template: {other} (supported: bar)")),
    };
    let r = model.solve_refined(refinement).map_err(fem)?;
    Ok(json!({
        "r_ohm": r.r_ohm,
        "power_w": jouleon_fem2d::current_flow::dc_power(r.r_ohm, current),
        "vertices": r.vertices,
        "triangles": r.triangles,
    }))
}

/// Schema of `coils` of the template `coaxial_coils`.
fn coils_schema() -> Value {
    json!({
        "type": "array",
        "description": "coaxial_coils: the coils in matrix order; disjoint rectangular r-z cross-sections, current along +phi",
        "minItems": 1,
        "maxItems": 16,
        "items": {
            "type": "object",
            "properties": {
                "r_min": { "type": "number", "description": "Inner radius of the winding in m (> 0)" },
                "r_max": { "type": "number", "description": "Outer radius of the winding in m (> r_min)" },
                "z_min": { "type": "number", "description": "Lower axial end of the winding in m" },
                "z_max": { "type": "number", "description": "Upper axial end of the winding in m (> z_min)" },
                "turns": { "type": "number", "description": "Number of turns (count), > 0" }
            },
            "required": ["r_min", "r_max", "z_min", "z_max", "turns"]
        }
    })
}

/// The argument `coils` of the template `coaxial_coils`.
fn coils_arg(args: &Value) -> Result<Vec<jouleon_fem2d::templates::CoaxialCoil>, String> {
    let coils = array(args, "coils")?;
    if coils.is_empty() || coils.len() > 16 {
        return Err(format!("coils: 1 to 16 entries, got {}", coils.len()));
    }
    coils
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let n =
                |k: &str| num(c, k, None).map_err(|_| format!("coils[{i}]: missing number: {k}"));
            Ok(jouleon_fem2d::templates::CoaxialCoil {
                r_min: n("r_min")?,
                r_max: n("r_max")?,
                z_min: n("z_min")?,
                z_max: n("z_max")?,
                turns: n("turns")?,
            })
        })
        .collect()
}

/// `field2d_extract_rl` with `formulation: "axisymmetric"` (template `coaxial_coils`).
fn field2d_extract_rl_axisymmetric(args: &Value) -> Result<Value, String> {
    use jouleon_fem2d::templates::coaxial_coils;
    if !fem_input::points(args)?.is_empty() {
        return Err("points: only planar models (B = curl of A_z in x, y)".into());
    }
    match args.get("template").and_then(Value::as_str) {
        Some("coaxial_coils") => {}
        other => {
            return Err(format!(
                "formulation axisymmetric supports template coaxial_coils, got {other:?}"
            ))
        }
    }
    let coils = coils_arg(args)?;
    let frequencies = match args.get("frequencies") {
        None => vec![0.0],
        Some(_) => array(args, "frequencies")?
            .iter()
            .map(|v| {
                v.as_f64()
                    .ok_or("frequencies: every entry must be a number in Hz")
            })
            .collect::<Result<Vec<f64>, _>>()?,
    };
    if frequencies.is_empty() || frequencies.len() > 64 {
        return Err(format!(
            "frequencies: 1 to 64 entries, got {}",
            frequencies.len()
        ));
    }
    if let Some(f) = frequencies.iter().find(|&&f| f != 0.0) {
        return Err(format!(
            "frequency {f} Hz: formulation axisymmetric supports only f = 0 (static)"
        ));
    }
    let fineness = num(args, "fineness", Some(1.0))?;
    let refinement = refinement(args)?;
    let fem = |e: jouleon_core::Error| e.to_string();
    let r = coaxial_coils(&coils, fineness)
        .map_err(fem)?
        .solve_refined(refinement)
        .map_err(fem)?;
    let entry = json!({ "f_hz": 0.0, "l_matrix_h": r.l_h });
    Ok(json!({
        "results": vec![entry; frequencies.len()],
        "length_z_m": Value::Null,
        "vertices": r.vertices,
        "triangles": r.triangles,
        "refinement": refinement,
    }))
}

fn field2d_extract_rl(args: &Value) -> Result<Value, String> {
    use jouleon_fem2d::templates;
    if args.get("template").and_then(Value::as_str) == Some("custom") {
        return custom2d::extract_rl(args);
    }
    match args
        .get("formulation")
        .map_or(Some("planar"), Value::as_str)
    {
        Some("planar") => {}
        Some("axisymmetric") => return field2d_extract_rl_axisymmetric(args),
        _ => return Err("formulation must be \"planar\" or \"axisymmetric\"".into()),
    }
    let template = args
        .get("template")
        .and_then(Value::as_str)
        .ok_or("missing string: template")?;
    let empty = json!({});
    let g = args.get("geometry").ok_or("missing object: geometry")?;
    let m = args.get("materials").unwrap_or(&empty);
    let gnum =
        |key: &str| num(g, key, None).map_err(|_| format!("geometry: missing number: {key}"));
    let mnum = |key: &str, d: Option<f64>| {
        num(m, key, d).map_err(|_| format!("materials: missing number: {key}"))
    };
    let frequencies = match args.get("frequencies") {
        None => vec![0.0],
        Some(_) => array(args, "frequencies")?
            .iter()
            .map(|v| {
                v.as_f64()
                    .ok_or("frequencies: every entry must be a number in Hz")
            })
            .collect::<Result<Vec<f64>, _>>()?,
    };
    if frequencies.is_empty() || frequencies.len() > 64 {
        return Err(format!(
            "frequencies: 1 to 64 entries, got {}",
            frequencies.len()
        ));
    }
    if let Some(f) = frequencies.iter().find(|&&f| !(f >= 0.0 && f.is_finite())) {
        return Err(format!("frequency {f} Hz: must be finite and >= 0"));
    }
    let fineness = num(args, "fineness", Some(1.0))?;
    let refinement = refinement(args)?;
    let fem = |e: jouleon_core::Error| e.to_string();
    let pts = fem_input::points(args)?;
    let eddy = field2d::eddy_model(template, args)?;
    if let Some(model) = eddy {
        let results = frequencies
            .iter()
            .map(|&f| {
                cancel::check()?;
                // With points: the same solve also gives the field of 1 A (peak) there.
                let (r, probes) = if pts.is_empty() {
                    let r = model.solve_observed(f, refinement, &mut cancel::observer());
                    (r.map_err(fem)?, Vec::new())
                } else {
                    model
                        .solve_with_probe(f, refinement, 1.0, &pts)
                        .map_err(fem)?
                };
                let mut entry = json!({
                    "f_hz": f,
                    "r_ohm_per_m": r.r_ohm_per_m,
                    "l_h_per_m": r.l_h_per_m,
                    "z_re_ohm_per_m": r.z_ohm_per_m.re,
                    "z_im_ohm_per_m": r.z_ohm_per_m.im,
                    "delta_skin_m": if r.delta_skin_m.is_finite() { json!(r.delta_skin_m) } else { Value::Null },
                    "vertices": r.vertices,
                    "triangles": r.triangles,
                });
                if !pts.is_empty() {
                    entry["points"] = probe::harmonic_json(&probes, &probe::no_names);
                }
                Ok(entry)
            })
            .collect::<Result<Vec<Value>, String>>()?;
        return Ok(json!({
            "vertices": results[0]["vertices"],
            "triangles": results[0]["triangles"],
            "results": results,
            "length_z_m": Value::Null,
            "refinement": refinement,
        }));
    }
    if let Some(f) = frequencies.iter().find(|&&f| f != 0.0) {
        return Err(format!(
            "frequency {f} Hz: template {template} supports only f = 0 (static); use \
             round_wire, tube, slot_conductor, two_wire, foil_winding or busbar for f > 0"
        ));
    }
    if !pts.is_empty() {
        return Err(format!(
            "points: not available for template {template}; use round_wire, tube, \
             slot_conductor, two_wire, foil_winding, busbar or custom"
        ));
    }
    let model = match template {
        "coax" => templates::coax_inductance(
            gnum("r_inner")?,
            gnum("r_outer_inner")?,
            gnum("r_outer_outer")?,
            mnum("sigma", None)?,
            mnum("mu_r", Some(1.0))?,
            fineness,
        )
        .map_err(fem)?,
        "toroid_top_view" => templates::toroid_top_view(
            gnum("r_core_inner")?,
            gnum("r_core_outer")?,
            gnum("height")?,
            gnum("winding_thickness")?,
            gnum("turns")?,
            mnum("mu_r_core", None)?,
            fineness,
        )
        .map_err(fem)?,
        other => {
            return Err(format!(
                "unknown template: {other} (supported: coax, toroid_top_view, round_wire, \
                 tube, slot_conductor, two_wire, foil_winding, busbar, custom)"
            ))
        }
    };
    let r = model.solve_refined(refinement).map_err(fem)?;
    let l = r.matrix.l[0][0];
    let mut entry = json!({ "f_hz": 0.0, "l_h_per_m": l });
    if let Some(rdc) = &r.r_dc_ohm_per_m {
        entry["r_ohm_per_m"] = json!(rdc[0]);
    }
    if let Some(len) = r.length_z {
        entry["l_h"] = json!(l * len);
        if let Some(rdc) = &r.r_dc_ohm_per_m {
            entry["r_ohm"] = json!(rdc[0] * len);
        }
    }
    Ok(json!({
        "results": vec![entry; frequencies.len()],
        "length_z_m": r.length_z,
        "vertices": r.matrix.vertices,
        "triangles": r.matrix.triangles,
    }))
}

/// Turns a core error into a tool error. The core's message is kept and, for the electro-thermal
/// errors, followed by what it means for the user. `devices` names the devices in the order the
/// core indexes them (used for [`jouleon_core::Error::ThermalRunaway`]).
fn core_error(e: jouleon_core::Error, devices: &[&str]) -> String {
    use jouleon_core::Error;
    match &e {
        Error::ThermalRunaway { device, .. } => {
            let name = devices
                .get(*device)
                .map(|n| format!(" (`{n}`)"))
                .unwrap_or_default();
            format!(
                "{e}{name}. No stable operating point exists: the electro-thermal loop gain \
                 (thermal resistance × dP/dT_j) is >= 1. Reduce the losses or the thermal \
                 resistances."
            )
        }
        Error::NoConvergence { .. } => format!(
            "{e}. The electro-thermal iteration found no stable operating point; most likely \
             thermal runaway (loop gain thermal resistance × dP/dT_j >= 1). Reduce the losses or \
             the thermal resistances."
        ),
        _ => e.to_string(),
    }
}

/// Optional `refinement` argument of the field tools (count, 0 to 3, default 0).
fn refinement(args: &Value) -> Result<u32, String> {
    match args.get("refinement") {
        None => Ok(0),
        Some(v) => v
            .as_u64()
            .filter(|&k| k <= 3)
            .map(|k| k as u32)
            .ok_or_else(|| format!("refinement must be an integer 0 to 3 (count), got {v}")),
    }
}

/// Array argument `key`, or an error.
fn array<'a>(args: &'a Value, key: &str) -> Result<&'a Vec<Value>, String> {
    args.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing array: {key}"))
}

/// Number `key` of the array entry `what[k]`.
fn item_num(
    item: &Value,
    what: &str,
    k: usize,
    key: &str,
    default: Option<f64>,
) -> Result<f64, String> {
    num(item, key, default).map_err(|_| format!("{what}[{k}]: missing number: {key}"))
}

/// Parses `[{ "r_th": K/W, "tau": s }, ...]` into a validated core [`Foster`] network.
fn foster_arg(args: &Value, key: &str) -> Result<Foster, String> {
    let elements = array(args, key)?
        .iter()
        .enumerate()
        .map(|(k, e)| {
            Ok(FosterElement {
                r: item_num(e, key, k, "r_th", None)?,
                tau: item_num(e, key, k, "tau", None)?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    if elements.is_empty() {
        return Err(format!("{key}: needs at least one element"));
    }
    Foster::new(elements).map_err(|e| core_error(e, &[]))
}

/// Parses `[{ "r_th": K/W, "c_th": J/K }, ...]` into a validated core [`Cauer`] ladder.
fn cauer_arg(args: &Value, key: &str) -> Result<Cauer, String> {
    let elements = array(args, key)?
        .iter()
        .enumerate()
        .map(|(k, e)| {
            Ok(CauerElement {
                r: item_num(e, key, k, "r_th", None)?,
                c: item_num(e, key, k, "c_th", None)?,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    if elements.is_empty() {
        return Err(format!("{key}: needs at least one stage"));
    }
    Cauer::new(elements).map_err(|e| core_error(e, &[]))
}

/// Parses the `times` argument: finite, `>= 0` s, at most [`MAX_TIMES`] entries.
fn times_arg(args: &Value) -> Result<Vec<f64>, String> {
    let raw = array(args, "times")?;
    if raw.len() > MAX_TIMES {
        return Err(format!(
            "times: at most {MAX_TIMES} entries, got {}",
            raw.len()
        ));
    }
    raw.iter()
        .enumerate()
        .map(|(k, t)| match t.as_f64() {
            Some(t) if t.is_finite() && t >= 0.0 => Ok(t),
            _ => Err(format!(
                "times[{k}]: must be a finite number >= 0 s, got {t}"
            )),
        })
        .collect()
}

/// `thermal_impedance`: core [`Foster::z_th`] and [`Foster::r_th`].
fn thermal_impedance(args: &Value) -> Result<Value, String> {
    let foster = foster_arg(args, "foster")?;
    let times = times_arg(args)?;
    let z_th: Vec<f64> = times.iter().map(|&t| foster.z_th(t)).collect();
    Ok(json!({ "r_th": foster.r_th(), "z_th": z_th, "units": { "r_th": "K/W", "z_th": "K/W" } }))
}

/// `thermal_step_response`: Z_th(t) from the core (a Cauer ladder through its exact modal
/// equivalent [`Cauer::to_foster`]), scaled by the step power: T_j = T_a + P·Z_th(t).
fn thermal_step_response(args: &Value) -> Result<Value, String> {
    let p = num(args, "power_w", None)?;
    let t_a = num(args, "t_ambient", Some(25.0))?;
    let times = times_arg(args)?;
    let foster = match (args.get("cauer"), args.get("foster")) {
        (Some(_), None) => cauer_arg(args, "cauer")?
            .to_foster()
            .map_err(|e| core_error(e, &[]))?,
        (None, Some(_)) => foster_arg(args, "foster")?,
        _ => return Err("give exactly one of `cauer` or `foster`".into()),
    };
    let z_th: Vec<f64> = times.iter().map(|&t| foster.z_th(t)).collect();
    let t_j: Vec<f64> = z_th.iter().map(|z| t_a + p * z).collect();
    Ok(json!({
        "t_j_c": t_j,
        "z_th": z_th,
        "r_th": foster.r_th(),
        "units": { "t_j_c": "°C", "z_th": "K/W", "r_th": "K/W" },
    }))
}

/// `foster_to_cauer`: core [`Foster::to_cauer`], Z_th(t) of the resulting ladder via
/// [`Cauer::to_foster`] (computed from the Cauer network, not copied from the input).
fn foster_to_cauer(args: &Value) -> Result<Value, String> {
    let foster = foster_arg(args, "foster")?;
    let times = match args.get("times") {
        Some(_) => times_arg(args)?,
        None => Vec::new(),
    };
    let cauer = foster.to_cauer().map_err(|e| core_error(e, &[]))?;
    let back = cauer.to_foster().map_err(|e| core_error(e, &[]))?;
    let z_th: Vec<f64> = times.iter().map(|&t| back.z_th(t)).collect();
    let stages: Vec<Value> = cauer
        .elements
        .iter()
        .map(|e| json!({ "r_th": e.r, "c_th": e.c }))
        .collect();
    Ok(json!({
        "r_th": cauer.r_th(),
        "cauer": stages,
        "z_th": z_th,
        "units": { "r_th": "K/W", "cauer.r_th": "K/W", "cauer.c_th": "J/K", "z_th": "K/W" },
    }))
}

/// One parsed device of `shared_heatsink_temperatures`.
struct DeviceArg {
    id: String,
    /// Loss model: conduction part as the core's linear R_DS(on) law, see [`device_loss`].
    fet: MosfetParams,
    /// Temperature-independent loss in W.
    p_fixed: f64,
}

/// Loss of a device in W at junction temperature `t_j` in °C, evaluated with the core's MOSFET
/// model: conduction loss `I_rms²·R_DS(on)(T_j)` with `R_DS(on)(T_j) = R_25·(1 + α·(T_j − 25 °C))`
/// ([`MosfetParams::conduction_loss`]), normalised to `I_rms = 1 A` so that `R_25` in Ω equals
/// `p_cond_25_w` in W, plus the fixed loss ([`Losses::total`]).
fn device_loss(d: &DeviceArg, t_j: f64) -> f64 {
    Losses {
        conduction: d.fet.conduction_loss(1.0, t_j),
        switching: d.p_fixed,
    }
    .total()
}

/// `shared_heatsink_temperatures`: core [`SharedHeatsink::temperatures`] for fixed losses,
/// [`SharedHeatsink::solve_coupled`] (electro-thermal fixed point with runaway detection) for
/// temperature-dependent losses.
fn shared_heatsink_temperatures(args: &Value) -> Result<Value, String> {
    let t_a = num(args, "t_ambient", Some(25.0))?;
    let r_sa = num(args, "r_th_sink_ambient", None)?;
    let raw = array(args, "devices")?;
    let mut devices = Vec::with_capacity(raw.len());
    let mut mounted = Vec::with_capacity(raw.len());
    for (k, d) in raw.iter().enumerate() {
        let p_fixed = item_num(d, "devices", k, "p_fixed_w", Some(0.0))?;
        let p_c25 = item_num(d, "devices", k, "p_cond_25_w", Some(0.0))?;
        let alpha = item_num(d, "devices", k, "alpha_per_k", Some(0.0))?;
        if p_fixed < 0.0 || p_c25 < 0.0 {
            return Err(format!(
                "devices[{k}]: p_fixed_w = {p_fixed} W and p_cond_25_w = {p_c25} W must be >= 0"
            ));
        }
        let r_jc = item_num(d, "devices", k, "r_th_jc", None)?;
        mounted.push(HeatsinkDevice {
            // Steady state uses only R_th,jc = Σ R_i; the time constant is not used (any τ > 0).
            junction_case: Foster {
                elements: vec![FosterElement { r: r_jc, tau: 1.0 }],
            },
            r_case_sink: item_num(d, "devices", k, "r_th_case_sink", None)?,
        });
        devices.push(DeviceArg {
            id: d
                .get("id")
                .and_then(Value::as_str)
                .map_or_else(|| format!("device {k}"), str::to_owned),
            fet: MosfetParams {
                r_ds_on_25: p_c25,
                r_ds_on_tc: alpha,
                e_on_ref: 0.0,
                e_off_ref: 0.0,
                i_ref: 1.0,
                v_ref: 1.0,
                e_on_tc: 0.0,
                e_off_tc: 0.0,
                freewheel: FreewheelData::default(),
            },
            p_fixed,
        });
    }
    let names: Vec<&str> = devices.iter().map(|d| d.id.as_str()).collect();
    let sink = SharedHeatsink {
        devices: mounted,
        r_sink_ambient: r_sa,
    };
    let temperature_dependent = devices
        .iter()
        .any(|d| d.fet.r_ds_on_25 != 0.0 && d.fet.r_ds_on_tc != 0.0);
    let (temps, powers) = if temperature_dependent {
        let (temps, res) = sink
            .solve_coupled(
                |t_j| {
                    Ok(devices
                        .iter()
                        .zip(t_j)
                        .map(|(d, &t)| device_loss(d, t))
                        .collect())
                },
                t_a,
                &FixedPointOptions::default(),
            )
            .map_err(|e| core_error(e, &names))?;
        (temps, res.losses)
    } else {
        // Losses do not depend on T_j: evaluate them once, then one linear network solve.
        let p: Vec<f64> = devices.iter().map(|d| device_loss(d, 25.0)).collect();
        let temps = sink
            .temperatures(&p, t_a)
            .map_err(|e| core_error(e, &names))?;
        (temps, p)
    };
    let out: Vec<Value> = devices
        .iter()
        .enumerate()
        .map(|(k, d)| {
            json!({
                "id": d.id,
                "t_j_c": temps.t_j[k],
                "t_case_c": temps.t_case[k],
                "power_w": powers[k],
            })
        })
        .collect();
    Ok(json!({
        "t_ambient_c": t_a,
        "t_sink_c": temps.t_sink,
        "devices": out,
        "total_w": powers.iter().sum::<f64>(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_spec_is_callable() {
        for s in specs() {
            assert_ne!(
                call(s.name, &json!({})),
                Err(format!("unknown tool: {}", s.name))
            );
        }
    }

    /// v2.12.0 review finding 3: `k_v`, `v_0_tc`, `r_tc`, … of every built-in component keep
    /// the unit of the record's `units` table in the engineering display.
    #[test]
    fn component_units_agree_with_the_engineering_display() {
        let list = call("list_components", &json!({})).unwrap();
        let ids: Vec<&str> = list
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c["id"].as_str())
            .collect();
        assert!(ids.contains(&"example-igbt-1200v"), "{ids:?}");
        for id in ids {
            let r = call("get_component", &json!({ "id": id })).unwrap();
            let bad = crate::assistant::units::units_table_disagreements(&r);
            assert!(bad.is_empty(), "{id}: {bad:#?}");
        }
    }

    #[test]
    fn list_components_carry_the_source() {
        let v = call("list_components", &json!({})).unwrap();
        for (c, s) in v.as_array().unwrap().iter().zip(jouleon_library::builtin()) {
            let kind = if s.source.is_example() {
                "example"
            } else {
                "datasheet"
            };
            assert_eq!(c["source"]["kind"], json!(kind), "{c}");
            if let Some(d) = s.source.datasheet() {
                assert_eq!(c["source"]["revision"], json!(d.revision));
                assert_eq!(c["source"]["page"], json!(d.page));
            }
        }
    }

    #[test]
    fn list_components_lists_mosfets_then_igbts_then_thyristors() {
        let r = call("list_components", &json!({})).unwrap();
        let items = r.as_array().unwrap();
        let mosfets = jouleon_library::builtin();
        let igbts = jouleon_library::builtin_igbts();
        let thyristors = jouleon_library::builtin_thyristors();
        assert_eq!(items.len(), mosfets.len() + igbts.len() + thyristors.len());
        for (item, s) in items.iter().zip(&mosfets) {
            assert_eq!(item["id"], json!(s.id));
            assert_eq!(item["kind"], "mosfet");
            assert_eq!(item["r_ds_on_25"], json!(s.electrical.r_ds_on_25));
            assert_eq!(item["r_th_jc"], json!(s.z_th_jc.r_th()));
        }
        for (item, rec) in items[mosfets.len()..].iter().zip(&igbts) {
            assert_eq!(item["id"], json!(rec.id));
            assert_eq!(item["kind"], "igbt");
            assert_eq!(item["v_ces_max"], json!(rec.v_ces_max));
            assert_eq!(item["i_c_nom"], json!(rec.i_c_nom));
            assert_eq!(item["r_th_jc"], json!(rec.igbt.z_th_jc.r_th()));
            assert_eq!(item["r_th_jc_diode"], json!(rec.diode.z_th_jc.r_th()));
        }
        let last = &items[mosfets.len() + igbts.len()..];
        for (item, rec) in last.iter().zip(&thyristors) {
            assert_eq!(item["id"], json!(rec.id));
            assert_eq!(item["kind"], "thyristor");
            assert_eq!(item["t_q"], json!(rec.t_q));
        }
        assert!(items.iter().any(|i| i["id"] == "example-igbt-1200v"));
    }

    /// Diode recovery loss: `reverse_recovery_w` (as `evaluate_project`), `switching_w` kept as
    /// a deprecated duplicate for one release; IGBTs report `reverse_recovery_w` = 0.
    #[test]
    fn b6_diode_recovery_is_reverse_recovery_w_with_deprecated_alias() {
        let r = call("b6_thermal", &b6_thermal_args()).unwrap();
        for k in 0..12 {
            let d = &r["devices"][k];
            if k < 6 {
                assert_eq!(d["reverse_recovery_w"], json!(0.0), "{d}");
                assert!(d["switching_w"].as_f64().unwrap() > 0.0, "{d}");
            } else {
                assert!(d["reverse_recovery_w"].as_f64().unwrap() > 0.0, "{d}");
                assert_eq!(d["switching_w"], d["reverse_recovery_w"], "{d}");
            }
        }
        let r = call("b6_losses", &b6_args()).unwrap();
        assert!(r["diode"]["reverse_recovery_w"].as_f64().unwrap() > 0.0);
        assert_eq!(r["diode"]["switching_w"], r["diode"]["reverse_recovery_w"]);
    }

    #[test]
    fn junction_temperature_limit_is_reported_and_warned() {
        // example-si-100v is rated T_j,max = 175 °C (library). With a very poor
        // thermal path (R_th = 20 K/W) both switches end far above it.
        let args = |r_th: f64| {
            json!({ "v_in": 48, "v_out": 12, "i_out": 20, "i_ripple": 4, "f_sw": 200e3,
                    "high_side": "example-si-100v", "low_side": "example-si-100v",
                    "r_th_case_ambient": r_th })
        };
        let cool = call("buck_losses", &args(2.0)).unwrap();
        assert_eq!(cool["high_side"]["t_j_max_c"], json!(175.0));
        assert!(cool["high_side"]["t_j_c"].as_f64().unwrap() < 175.0);
        let ok = cool["warnings"].as_array().unwrap();
        assert!(
            !ok.iter().any(|w| w.as_str().unwrap().contains("T_j,max")),
            "{ok:?}"
        );
        match call("buck_losses", &args(20.0)) {
            Ok(hot) => {
                assert!(hot["high_side"]["t_j_c"].as_f64().unwrap() > 175.0, "{hot}");
                let w = hot["warnings"].as_array().unwrap();
                assert!(
                    w.iter()
                        .any(|w| w.as_str().unwrap().contains("T_j,max = 175")),
                    "{w:?}"
                );
            }
            // Thermal runaway is reported as an error, which is also acceptable.
            Err(e) => assert!(e.contains("runaway") || e.contains("converge"), "{e}"),
        }
        let (limits, warnings) =
            junction_limit_json(&[(Some("example-si-100v"), 176.0), (None, 500.0)]).unwrap();
        assert_eq!(limits, vec![json!(175.0), Value::Null]);
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn buck_tool() {
        let r = call(
            "buck_losses",
            &json!({ "v_in": 48, "v_out": 12, "i_out": 20, "i_ripple": 4, "f_sw": 200e3,
                     "high_side": "example-si-100v", "low_side": "example-si-100v", "r_th_case_ambient": 2.0 }),
        )
        .unwrap();
        assert!(r["total_w"].as_f64().unwrap() > 0.0);
        assert!(r["high_side"]["t_j_c"].as_f64().unwrap() > 25.0);
        // Core p_out() and efficiency() give the same value as the former in-tool formula
        // P_out / (P_out + ΣP) for forward power flow.
        let (p_out, p_loss) = (12.0 * 20.0, r["total_w"].as_f64().unwrap());
        let eta = r["efficiency_switches_only"].as_f64().unwrap();
        assert!((eta - p_out / (p_out + p_loss)).abs() <= 1e-15);
    }

    #[test]
    fn buck_losses_takes_the_inductance_and_returns_core_warnings() {
        let base = json!({ "v_in": 48, "v_out": 12, "i_out": 20, "f_sw": 200e3,
            "high_side": "example-si-100v", "low_side": "example-si-100v",
            "t_ambient": 40, "r_th_case_ambient": 2 });
        let mut a = base.clone();
        a["l"] = json!(15e-6);
        let r = call("buck_losses", &a).unwrap();
        let op = BuckOperatingPoint::from_inductance(48.0, 12.0, 20.0, 15e-6, 200e3).unwrap();
        assert_eq!(r["i_ripple_a"], json!(op.i_ripple));
        assert_eq!(r["warnings"], json!([]));
        let mut b = base.clone();
        b["i_ripple"] = json!(op.i_ripple);
        assert_eq!(call("buck_losses", &b).unwrap()["total_w"], r["total_w"]);
        // Inconsistent ripple and inductance: core error.
        a["i_ripple"] = json!(4.0);
        assert!(call("buck_losses", &a).unwrap_err().contains("disagrees"));
        // Beyond the CCM boundary: the core's model warning, values still returned.
        let mut c = base.clone();
        c["i_ripple"] = json!(50.0);
        let r = call("buck_losses", &c).unwrap();
        assert!(r["warnings"][0].as_str().unwrap().contains("CCM"), "{r}");
        assert!(r["total_w"].as_f64().unwrap() > 0.0);
        c["l"] = json!("x");
        assert!(call("buck_losses", &c)
            .unwrap_err()
            .contains("l must be a number"));
    }

    #[test]
    fn buck_losses_efficiency_is_null_without_power_flow() {
        let r = call(
            "buck_losses",
            &json!({ "v_in": 48, "v_out": 12, "i_out": 0, "f_sw": 200e3,
                     "high_side": "example-si-100v", "low_side": "example-si-100v", "r_th_case_ambient": 2.0 }),
        )
        .unwrap();
        assert!(r["efficiency_switches_only"].is_null());
    }

    #[test]
    fn buck_tools_warn_when_the_ripple_is_assumed_zero() {
        let base = json!({ "v_in": 48, "v_out": 12, "i_out": 20, "f_sw": 200e3,
            "high_side": "example-si-100v", "low_side": "example-si-100v", "r_th_case_ambient": 2.0 });
        let r = call("buck_losses", &base).unwrap();
        assert_eq!(r["i_ripple_a"], json!(0.0));
        assert_eq!(r["warnings"], json!([BUCK_RIPPLE_ASSUMED_WARNING]));
        // An explicit i_ripple = 0 is the user's choice: no warning.
        let mut a = base.clone();
        a["i_ripple"] = json!(0.0);
        assert_eq!(call("buck_losses", &a).unwrap()["warnings"], json!([]));
        let mut t = buck_thermal_args();
        t.as_object_mut().unwrap().remove("i_ripple");
        let r = call("buck_thermal", &t).unwrap();
        assert_eq!(r["warnings"], json!([BUCK_RIPPLE_ASSUMED_WARNING]));
        assert_eq!(
            call("buck_thermal", &buck_thermal_args()).unwrap()["warnings"],
            json!([])
        );
    }

    /// `warning_details` (#170): one object per loss-model warning, same order as `warnings`,
    /// text-only warnings without an entry, `[]` when there is none.
    #[test]
    fn warning_details_follow_the_loss_warnings() {
        let base = json!({ "v_in": 48, "v_out": 12, "i_out": 20, "f_sw": 200e3,
            "high_side": "example-si-100v", "low_side": "example-si-100v", "r_th_case_ambient": 2.0 });
        // Text-only warning (ripple assumed): no detail.
        let r = call("buck_losses", &base).unwrap();
        assert_eq!(r["warnings"].as_array().unwrap().len(), 1);
        assert_eq!(r["warning_details"], json!([]));
        // Beyond the CCM boundary: ΔI/2 = 25 A > 20 A, raw input values.
        let mut c = base.clone();
        c["i_ripple"] = json!(50.0);
        let r = call("buck_losses", &c).unwrap();
        assert_eq!(
            r["warning_details"],
            json!([{ "code": "buck_discontinuous_conduction", "i_out_a": 20.0,
                     "half_ripple_a": 25.0 }]),
            "{r}"
        );
        assert!(r["warnings"][0].as_str().unwrap().contains("CCM"));
        let mut t = buck_thermal_args();
        t["i_ripple"] = json!(50.0);
        let r = call("buck_thermal", &t).unwrap();
        assert_eq!(
            r["warning_details"][0]["code"],
            "buck_discontinuous_conduction"
        );
        // Mixed: text-only first, then a loss warning: details hold only the latter.
        let mut w = ResultWarnings::default();
        w.text("text only");
        let (_, t_j) =
            junction_limit_json(&[(Some("example-si-100v"), 176.0), (None, 500.0)]).unwrap();
        w.losses(&t_j);
        let mut out = json!({});
        w.insert_into(&mut out);
        assert_eq!(out["warnings"].as_array().unwrap().len(), 2);
        assert_eq!(
            out["warning_details"],
            json!([{ "code": "junction_temperature_above_maximum", "t_j_c": 176.0,
                     "t_j_max_c": 175.0 }])
        );
        // No warnings: empty array, also for the other tools that return warnings.
        let ok = json!({ "v_dc": 48, "v_out": 12, "i_l_avg": 10, "i_ripple": 2, "f_sw": 100e3,
            "high_side": "example-si-100v", "low_side": "example-si-100v", "r_th_case_ambient": 2.0 });
        let r = call("half_bridge_losses", &ok).unwrap();
        assert_eq!(
            (&r["warnings"], &r["warning_details"]),
            (&json!([]), &json!([]))
        );
        let r = call("buck_thermal", &buck_thermal_args()).unwrap();
        assert_eq!(r["warning_details"], json!([]));
    }

    /// v2.12.0 review finding 13: the `warning_details` clause of each tool names the codes
    /// (and their keys) that tool can return, not the saturation example.
    #[test]
    fn warning_details_descriptions_name_the_codes_of_the_tool() {
        let keys = |w: LossWarning| -> Vec<String> {
            let v = jouleon_io::loss_warning_json(&w);
            let o = v.as_object().unwrap();
            let mut k: Vec<String> = o.keys().filter(|k| *k != "code").cloned().collect();
            k.insert(0, v["code"].as_str().unwrap().to_string());
            k
        };
        let dcm = keys(LossWarning::BuckDiscontinuousConduction {
            i_out: 1.0,
            half_ripple: 2.0,
        });
        let t_j = keys(LossWarning::JunctionTemperatureAboveMaximum {
            t_j: 180.0,
            t_j_max: 175.0,
        });
        let e_on = keys(LossWarning::TurnOnEnergyMismatch {
            basis: jouleon_core::losses::TurnOnBasis::TooHigh,
        });
        let specs = specs();
        let desc = |name: &str| specs.iter().find(|s| s.name == name).unwrap().description;
        for (name, codes) in [
            ("buck_losses", vec![&dcm, &t_j, &e_on]),
            ("buck_thermal", vec![&dcm, &t_j, &e_on]),
            ("half_bridge_losses", vec![&t_j, &e_on]),
            ("b6_thermal", vec![&t_j]),
        ] {
            let d = desc(name);
            for k in codes.into_iter().flatten() {
                assert!(d.contains(k.as_str()), "{name}: {k}");
            }
            assert!(!d.contains("flux_density_above_saturation"), "{name}");
            if !name.starts_with("buck") {
                assert!(!d.contains("buck_discontinuous_conduction"), "{name}");
            }
        }
    }

    fn buck_thermal_args() -> Value {
        json!({ "v_in": 48, "v_out": 12, "i_out": 20, "i_ripple": 4, "f_sw": 200e3,
                "device_id": "example-si-100v", "t_ambient": 40, "r_th_sink_ambient": 0.5,
                "high_side_thermal": { "r_th_jc": 0.4, "r_th_case_sink": 0.2 },
                "low_side_thermal": { "r_th_case_sink": 0.3 } })
    }

    #[test]
    fn buck_thermal_passes_core_values_through() {
        let op = BuckOperatingPoint {
            v_in: 48.0,
            v_out: 12.0,
            i_out: 20.0,
            i_ripple: 4.0,
            f_sw: 200e3,
        };
        let lib = jouleon_library::find("example-si-100v").unwrap();
        let inline = MosfetParams {
            r_ds_on_25: 0.005,
            r_ds_on_tc: 0.004,
            e_on_ref: 5e-5,
            e_off_ref: 3e-5,
            i_ref: 40.0,
            v_ref: 60.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: FreewheelData::default(),
        };
        // High side from the library (device_id), low side inline: per-switch override.
        let mut a = buck_thermal_args();
        let o = a.as_object_mut().unwrap();
        o.remove("device_id");
        o.insert("high_side_id".into(), json!("example-si-100v"));
        o.insert(
            "low_side_device".into(),
            json!({ "r_ds_on_25": 0.005, "r_ds_on_tc": 0.004, "e_on_ref": 5e-5,
                    "e_off_ref": 3e-5, "i_ref": 40.0, "v_ref": 60.0 }),
        );
        a["low_side_thermal"]["r_th_jc"] = json!(0.5);
        let dev = |r, rcs| HeatsinkDevice {
            junction_case: Foster {
                elements: vec![FosterElement { r, tau: 1.0 }],
            },
            r_case_sink: rcs,
        };
        let sink = SharedHeatsink {
            devices: vec![dev(0.4, 0.2), dev(0.5, 0.3)],
            r_sink_ambient: 0.5,
        };
        let c = op
            .losses_coupled_shared_heatsink(
                &lib.electrical,
                &inline,
                &sink,
                40.0,
                &FixedPointOptions::default(),
            )
            .unwrap();
        let r = call("buck_thermal", &a).unwrap();
        assert_eq!(
            r["high_side"]["conduction_w"],
            json!(c.losses.high_side.conduction)
        );
        assert_eq!(
            r["high_side"]["switching_w"],
            json!(c.losses.high_side.switching)
        );
        assert_eq!(
            r["low_side"]["conduction_w"],
            json!(c.losses.low_side.conduction)
        );
        assert_eq!(r["high_side"]["t_j_c"], json!(c.temperatures.t_j[0]));
        assert_eq!(r["low_side"]["t_j_c"], json!(c.temperatures.t_j[1]));
        assert_eq!(r["low_side"]["t_case_c"], json!(c.temperatures.t_case[1]));
        assert_eq!(r["t_sink_c"], json!(c.temperatures.t_sink));
        assert_eq!(r["iterations"], json!(c.iterations));
        assert_eq!(r["p_out_w"], json!(op.p_out().unwrap()));
        let eta = efficiency(op.p_out().unwrap(), c.losses.total()).unwrap();
        assert_eq!(r["efficiency"], json!(eta));
    }

    #[test]
    fn buck_thermal_library_r_th_jc_is_the_default() {
        let lib = jouleon_library::find("example-si-100v").unwrap();
        let mut a = buck_thermal_args();
        let r = call("buck_thermal", &a).unwrap();
        a["low_side_thermal"]["r_th_jc"] = json!(lib.z_th_jc.r_th());
        assert_eq!(r, call("buck_thermal", &a).unwrap());
    }

    #[test]
    fn buck_thermal_rejects_bad_input() {
        let mut a = buck_thermal_args();
        a["device"] = json!({});
        assert!(call("buck_thermal", &a).unwrap_err().contains("not both"));
        let mut a = buck_thermal_args();
        a["high_side_id"] = json!("example-si-100v");
        assert!(call("buck_thermal", &a).unwrap_err().contains("not both"));
        let mut a = buck_thermal_args();
        a.as_object_mut().unwrap().remove("device_id");
        assert!(call("buck_thermal", &a)
            .unwrap_err()
            .contains("missing switch"));
        let mut a = buck_thermal_args();
        a["device_id"] = json!("no-such-part");
        assert!(call("buck_thermal", &a).unwrap_err().contains("unknown"));
        // Inline switch without R_th,jc in its thermal path.
        let mut a = buck_thermal_args();
        a.as_object_mut().unwrap().remove("device_id");
        a["device"] = json!({ "r_ds_on_25": 0.004, "e_on_ref": 6e-5, "e_off_ref": 4e-5,
                              "i_ref": 50.0, "v_ref": 50.0 });
        assert!(call("buck_thermal", &a)
            .unwrap_err()
            .contains("low_side_thermal"));
        let mut a = buck_thermal_args();
        a["r_th_sink_ambient"] = json!(-1.0);
        assert!(call("buck_thermal", &a).is_err());
        let mut a = buck_thermal_args();
        a.as_object_mut().unwrap().remove("high_side_thermal");
        assert!(call("buck_thermal", &a).is_err());
    }

    #[test]
    fn half_bridge_tool_passes_core_values_through() {
        let args = json!({ "v_dc": 48, "v_out": 12, "i_l_avg": -20, "i_ripple": 4, "f_sw": 200e3,
                           "high_side": "example-si-100v", "low_side": "example-si-100v",
                           "t_ambient": 40, "r_th_case_ambient": 2.0 });
        let r = call("half_bridge_losses", &args).unwrap();
        let sw = jouleon_library::find("example-si-100v").unwrap();
        let op = HalfBridgeOperatingPoint {
            v_dc: 48.0,
            v_out: 12.0,
            i_l_avg: -20.0,
            i_ripple: 4.0,
            f_sw: 200e3,
        };
        let r_ja = sw.z_th_jc.r_th() + 2.0;
        let c = op
            .losses_coupled(&sw.electrical, &sw.electrical, (r_ja, r_ja), 40.0)
            .unwrap();
        assert_eq!(r["duty"], json!(c.losses.duty));
        assert_eq!(r["low_side"]["i_rms_a"], json!(c.losses.low_side.i_rms));
        assert_eq!(
            r["low_side"]["switching_w"],
            json!(c.losses.low_side.losses.switching)
        );
        assert_eq!(r["high_side"]["t_j_c"], json!(c.t_j_high_side));
        assert_eq!(r["total_w"], json!(c.losses.total()));
    }

    fn b6_args() -> Value {
        json!({ "v_dc": 600, "i_peak": 100, "m": 0.9, "cos_phi": 0.85, "f_sw": 10e3, "t_j": 125,
                "device": { "u_ce0": 0.8, "r_ce": 0.008, "u_f0": 0.9, "r_f": 0.006,
                            "e_on_ref": 0.006, "e_off_ref": 0.008, "e_rec_ref": 0.004,
                            "i_ref": 150.0, "v_ref": 600.0 } })
    }

    #[test]
    fn b6_tool_maps_device_fields() {
        let r = call("b6_losses", &b6_args()).unwrap();
        let s = EnergyScaling::linear(150.0, 600.0, 125.0);
        let igbt = IgbtParams {
            t_j_ref: 125.0,
            v_ce0_ref: 0.8,
            v_ce0_tc: 0.0,
            r_ce_ref: 0.008,
            r_ce_tc: 0.0,
            e_on_ref: 0.006,
            e_off_ref: 0.008,
            e_scaling: s.clone(),
        };
        let diode = DiodeParams {
            t_j_ref: 125.0,
            v_f0_ref: 0.9,
            v_f0_tc: 0.0,
            r_f_ref: 0.006,
            r_f_tc: 0.0,
            e_rec_ref: 0.004,
            e_scaling: s,
            recovery: None,
        };
        let op = B6OperatingPoint {
            v_dc: 600.0,
            i_peak: 100.0,
            m: 0.9,
            cos_phi: 0.85,
            f_sw: 10e3,
        };
        let c = op.losses(&igbt, &diode, 125.0, 125.0).unwrap();
        assert_eq!(r["igbt"]["conduction_w"], json!(c.igbt.conduction));
        assert_eq!(r["igbt"]["switching_w"], json!(c.igbt.switching));
        assert_eq!(r["diode"]["conduction_w"], json!(c.diode.conduction));
        assert_eq!(r["diode"]["switching_w"], json!(c.diode.switching));
        assert_eq!(r["total_w"], json!(c.total()));
    }

    #[test]
    fn b6_tool_rejects_bad_input() {
        let mut a = b6_args();
        a.as_object_mut().unwrap().remove("device");
        assert_eq!(
            call("b6_losses", &a),
            Err("missing object: device (or a library IGBT id in device_id)".into())
        );
        let mut a = b6_args();
        a["device"].as_object_mut().unwrap().remove("r_ce");
        assert_eq!(
            call("b6_losses", &a),
            Err("device: missing number: r_ce".into())
        );
        let mut a = b6_args();
        a["m"] = json!(1.2);
        assert!(call("b6_losses", &a).unwrap_err().contains('m'));
    }

    fn b6_op() -> B6OperatingPoint {
        B6OperatingPoint {
            v_dc: 600.0,
            i_peak: 100.0,
            m: 0.9,
            cos_phi: 0.85,
            f_sw: 10e3,
        }
    }

    #[test]
    fn b6_tool_takes_a_library_igbt() {
        let mut a = b6_args();
        a.as_object_mut().unwrap().remove("device");
        a["device_id"] = json!("example-igbt-1200v");
        let r = call("b6_losses", &a).unwrap();
        let rec = jouleon_library::find_igbt("example-igbt-1200v").unwrap();
        let c = b6_op()
            .losses(
                &rec.igbt_params().unwrap(),
                &rec.diode_params().unwrap(),
                125.0,
                125.0,
            )
            .unwrap();
        assert_eq!(r["igbt"]["conduction_w"], json!(c.igbt.conduction));
        assert_eq!(r["diode"]["switching_w"], json!(c.diode.switching));
        assert_eq!(r["total_w"], json!(c.total()));
    }

    #[test]
    fn b6_device_choice_errors() {
        let mut a = b6_args();
        a["device_id"] = json!("example-igbt-1200v");
        assert!(call("b6_losses", &a).unwrap_err().contains("not both"));
        a.as_object_mut().unwrap().remove("device");
        a["device_id"] = json!("no-such-igbt");
        assert_eq!(
            call("b6_losses", &a),
            Err("unknown IGBT in the library: no-such-igbt".into())
        );
        a["device_id"] = json!(3);
        assert!(call("b6_losses", &a).is_err());
    }

    fn b6_thermal_args() -> Value {
        let mut a = b6_args();
        let o = a.as_object_mut().unwrap();
        o.remove("t_j");
        o.insert("t_ambient".into(), json!(40));
        o.insert("r_th_sink_ambient".into(), json!(0.05));
        o.insert(
            "igbt_thermal".into(),
            json!({ "r_th_jc": 0.2, "r_th_case_sink": 0.05 }),
        );
        o.insert(
            "diode_thermal".into(),
            json!({ "r_th_jc": 0.35, "r_th_case_sink": 0.05 }),
        );
        a
    }

    fn b6_sink() -> SharedHeatsink {
        let dev = |r: f64, rcs: f64| HeatsinkDevice {
            junction_case: Foster {
                elements: vec![FosterElement { r, tau: 1.0 }],
            },
            r_case_sink: rcs,
        };
        let mut devices = vec![dev(0.2, 0.05); 6];
        devices.extend(vec![dev(0.35, 0.05); 6]);
        SharedHeatsink {
            devices,
            r_sink_ambient: 0.05,
        }
    }

    #[test]
    fn b6_thermal_passes_core_values_through() {
        for library in [false, true] {
            let mut a = b6_thermal_args();
            let (igbt, diode) = if library {
                a.as_object_mut().unwrap().remove("device");
                a["device_id"] = json!("example-igbt-1200v");
                let rec = jouleon_library::find_igbt("example-igbt-1200v").unwrap();
                (rec.igbt_params().unwrap(), rec.diode_params().unwrap())
            } else {
                let s = EnergyScaling::linear(150.0, 600.0, 25.0);
                (
                    IgbtParams {
                        t_j_ref: 25.0,
                        v_ce0_ref: 0.8,
                        v_ce0_tc: 0.0,
                        r_ce_ref: 0.008,
                        r_ce_tc: 0.0,
                        e_on_ref: 0.006,
                        e_off_ref: 0.008,
                        e_scaling: s.clone(),
                    },
                    DiodeParams {
                        t_j_ref: 25.0,
                        v_f0_ref: 0.9,
                        v_f0_tc: 0.0,
                        r_f_ref: 0.006,
                        r_f_tc: 0.0,
                        e_rec_ref: 0.004,
                        e_scaling: s,
                        recovery: None,
                    },
                )
            };
            let r = call("b6_thermal", &a).unwrap();
            let c = b6_op()
                .losses_coupled(
                    &igbt,
                    &diode,
                    &b6_sink(),
                    40.0,
                    &FixedPointOptions::default(),
                )
                .unwrap();
            assert_eq!(r["t_sink_c"], json!(c.temperatures.t_sink));
            assert_eq!(r["total_w"], json!(c.total()));
            assert_eq!(r["iterations"], json!(c.iterations));
            for k in [0, 5, 6, 11] {
                assert_eq!(r["devices"][k]["id"], json!(B6_DEVICE_NAMES[k]));
                assert_eq!(r["devices"][k]["t_j_c"], json!(c.temperatures.t_j[k]));
                assert_eq!(
                    r["devices"][k]["conduction_w"],
                    json!(c.devices[k].conduction)
                );
            }
            assert_eq!(
                r["t_j_max_diode_c"],
                json!(c.temperatures.t_j[6..]
                    .iter()
                    .copied()
                    .fold(f64::MIN, f64::max))
            );
        }
    }

    #[test]
    fn b6_thermal_rejects_bad_input() {
        let mut a = b6_thermal_args();
        a.as_object_mut().unwrap().remove("igbt_thermal");
        assert_eq!(
            call("b6_thermal", &a),
            Err("missing object: igbt_thermal".into())
        );
        let mut a = b6_thermal_args();
        a["diode_thermal"]["r_th_jc"] = json!(0.0);
        assert!(call("b6_thermal", &a).is_err());
        let mut a = b6_thermal_args();
        a["r_th_sink_ambient"] = json!(-1.0);
        assert!(call("b6_thermal", &a).is_err());
    }

    #[test]
    fn b6_thermal_runaway_names_the_device() {
        // A library device has a positive R_CE temperature coefficient; with an absurd heat-sink
        // resistance the fixed point diverges and the core reports thermal runaway.
        let mut a = b6_thermal_args();
        a.as_object_mut().unwrap().remove("device");
        a["device_id"] = json!("example-igbt-1200v");
        a["r_th_sink_ambient"] = json!(50.0);
        let e = call("b6_thermal", &a).unwrap_err();
        assert!(e.contains("thermal runaway"), "{e}");
        assert!(e.contains("(`igbt_") || e.contains("(`diode_"), "{e}");
    }

    #[test]
    fn field2d_convergence_passes_fem2d_values_through() {
        let h = [0.25, 0.125, 0.0625];
        let r = call(
            "field2d_convergence",
            &json!({ "problem": "laplace_manufactured", "element": "p1", "h": h }),
        )
        .unwrap();
        let s = jouleon_fem2d::laplace_manufactured_study(&h).unwrap();
        assert_eq!(r["l2_order"], json!(s.l2_order));
        assert_eq!(r["h1_order"], json!(s.h1_order));
        assert_eq!(r["levels"][2]["l2_error"], json!(s.levels[2].l2_error));
        assert_eq!(r["levels"][1]["triangles"], json!(s.levels[1].triangles));
    }

    #[test]
    fn field2d_convergence_rejects_bad_input() {
        let ok = json!({ "problem": "laplace_manufactured", "h": [0.25, 0.125] });
        assert!(call("field2d_convergence", &ok).is_ok());
        let mut a = ok.clone();
        a["problem"] = json!("poisson");
        assert!(call("field2d_convergence", &a)
            .unwrap_err()
            .contains("unknown problem"));
        let mut a = ok.clone();
        a["element"] = json!("p2");
        assert!(call("field2d_convergence", &a).is_err());
        let mut a = ok.clone();
        a["h"] = json!([0.25, 0.1]);
        assert!(call("field2d_convergence", &a)
            .unwrap_err()
            .contains("halve"));
        let mut a = ok.clone();
        a["h"] = json!([
            0.5,
            0.25,
            0.125,
            0.0625,
            0.03125,
            0.015625,
            0.0078125,
            0.00390625,
            0.001953125
        ]);
        assert!(call("field2d_convergence", &a)
            .unwrap_err()
            .contains("at most 8"));
        let mut a = ok;
        a["h"] = json!(["fine", 0.1]);
        assert!(call("field2d_convergence", &a).is_err());
    }

    fn coax_c_study() -> Value {
        json!({
            "tool": "field2d_capacitance",
            "input": { "template": "coax", "geometry": { "r_inner": 0.001, "r_outer": 0.0033 },
                       "materials": { "eps_r": 2.1 }, "fineness": 0.25 },
            "quantity": "/c_matrix_f_per_m/0/0",
            "levels": 3
        })
    }

    #[test]
    fn field2d_mesh_convergence_passes_fem2d_values_through() {
        let r = call("field2d_convergence", &coax_c_study()).unwrap();
        let model = jouleon_fem2d::templates::coax_capacitance(1e-3, 3.3e-3, 2.1, 0.25).unwrap();
        let mut q = Vec::new();
        for k in 0..3u32 {
            let d = model.solve_refined(k).unwrap();
            let lvl = &r["levels"][k as usize];
            assert_eq!(lvl["refinement"], json!(k));
            assert_eq!(lvl["h_relative"], json!(0.5f64.powi(k as i32)));
            assert_eq!(lvl["value"], json!(d.c[0][0]));
            assert_eq!(lvl["vertices"], json!(d.vertices));
            assert_eq!(lvl["triangles"], json!(d.triangles));
            q.push(d.c[0][0]);
        }
        let e = jouleon_fem2d::richardson_halving(&q).unwrap();
        assert_eq!(r["observed_order"], json!(e.observed_order));
        assert_eq!(r["extrapolated"], json!(e.extrapolated));
        assert_eq!(r["levels"].as_array().unwrap().len(), 3);
        assert_eq!(r["tool"], json!("field2d_capacitance"));
        assert_eq!(r["quantity"], json!("/c_matrix_f_per_m/0/0"));
    }

    #[test]
    fn field2d_mesh_convergence_rejects_bad_input() {
        let err = |a: &Value| call("field2d_convergence", a).unwrap_err();
        let mut a = coax_c_study();
        a["tool"] = json!("field2d_convergence");
        assert!(err(&a).contains("cannot be refined"));
        a["tool"] = json!("buck_losses");
        assert!(err(&a).contains("cannot be refined"));
        a["tool"] = json!(7);
        assert!(err(&a).contains("tool must be a string"));
        for key in ["problem", "h", "element"] {
            let mut a = coax_c_study();
            a[key] = match key {
                "h" => json!([0.1]),
                _ => json!("x"),
            };
            assert!(err(&a).contains("problem form"), "{key}");
        }
        let mut a = coax_c_study();
        a.as_object_mut().unwrap().remove("input");
        assert!(err(&a).contains("missing object: input"));
        let mut a = coax_c_study();
        a["input"]["refinement"] = json!(1);
        assert!(err(&a).contains("leave it out"));
        let mut a = coax_c_study();
        a.as_object_mut().unwrap().remove("quantity");
        assert!(err(&a).contains("missing string: quantity"));
        let mut a = coax_c_study();
        a["quantity"] = json!("c_matrix_f_per_m/0/0");
        assert!(err(&a).contains("JSON pointer"));
        let mut a = coax_c_study();
        a["quantity"] = json!("/c_matrix_f_per_m/0/7");
        assert!(err(&a).contains("not a number"));
        let mut a = coax_c_study();
        a["quantity"] = json!("/c_matrix_f_per_m");
        assert!(err(&a).contains("not a number"));
        for bad in [json!(2), json!(5), json!(3.5), json!("3"), json!(-3)] {
            let mut a = coax_c_study();
            a["levels"] = bad;
            assert!(err(&a).contains("levels"));
        }
        // Errors of the inner tool name the level.
        let mut a = coax_c_study();
        a["input"]["geometry"]["r_outer"] = json!(0.0005);
        assert!(err(&a).starts_with("level 0"));
    }

    #[test]
    fn field2d_tools_reject_bad_refinement() {
        let c = json!({ "template": "coax", "geometry": { "r_inner": 0.001, "r_outer": 0.0033 },
                        "materials": { "eps_r": 2.1 }, "fineness": 0.25 });
        let rl = json!({ "template": "coax",
                         "geometry": { "r_inner": 0.001, "r_outer_inner": 0.0033, "r_outer_outer": 0.004 },
                         "materials": { "sigma": 5.8e7 }, "fineness": 0.25 });
        for (tool, args) in [("field2d_capacitance", c), ("field2d_extract_rl", rl)] {
            for bad in [json!(4), json!(-1), json!(1.5), json!("1")] {
                let mut a = args.clone();
                a["refinement"] = bad;
                assert!(call(tool, &a).unwrap_err().contains("refinement"), "{tool}");
            }
            let mut a = args.clone();
            a["refinement"] = json!(1);
            let fine = call(tool, &a).unwrap();
            let coarse = call(tool, &args).unwrap();
            assert_eq!(
                fine["triangles"].as_u64().unwrap(),
                4 * coarse["triangles"].as_u64().unwrap(),
                "{tool}"
            );
            a["refinement"] = json!(0);
            assert_eq!(call(tool, &a).unwrap(), coarse, "{tool}");
        }
    }

    #[test]
    fn field2d_capacitance_passes_fem2d_values_through() {
        let r = call(
            "field2d_capacitance",
            &json!({ "template": "coax", "geometry": { "r_inner": 0.001, "r_outer": 0.002 },
                     "materials": { "eps_r": 1.0 }, "fineness": 0.5 }),
        )
        .unwrap();
        let c = jouleon_fem2d::templates::coax_capacitance(0.001, 0.002, 1.0, 0.5)
            .unwrap()
            .solve()
            .unwrap();
        assert_eq!(r["c_matrix_f_per_m"][0][0], json!(c.c[0][0]));
        assert_eq!(r["vertices"], json!(c.vertices));
    }

    #[test]
    fn field2d_capacitance_microstrip_passes_fem2d_values_through() {
        let args = json!({ "template": "microstrip",
                           "geometry": { "width": 0.0019, "height": 0.001, "strip_thickness": 0.0 },
                           "materials": { "eps_r": 4.4 }, "fineness": 0.25 });
        let r = call("field2d_capacitance", &args).unwrap();
        let m = jouleon_fem2d::templates::microstrip(0.0019, 0.001, 0.0, 4.4, 0.25)
            .unwrap()
            .solve()
            .unwrap();
        assert_eq!(r["c_matrix_f_per_m"], json!([[m.c_f_per_m]]));
        assert_eq!(r["c_air_f_per_m"], json!(m.c_air_f_per_m));
        assert_eq!(r["eps_eff"], json!(m.eps_eff));
        assert_eq!(r["z0_ohm"], json!(m.z0_ohm));
        let mut a = args.clone();
        a["geometry"]["strip_thickness"] = json!(35e-6);
        assert!(call("field2d_capacitance", &a).is_err());
        let mut a = args;
        a["geometry"] = json!({ "width": 0.0019 });
        assert!(call("field2d_capacitance", &a)
            .unwrap_err()
            .contains("geometry: missing number: height"));
    }

    #[test]
    fn field2d_current_flow_passes_fem2d_values_through() {
        let args = json!({ "template": "bar",
                           "geometry": { "length": 0.1, "width": 0.01, "thickness": 0.002 },
                           "materials": { "sigma": 5.8e7 }, "current": 100.0 });
        let r = call("field2d_current_flow", &args).unwrap();
        let m = jouleon_fem2d::templates::bar(0.1, 0.01, 0.002, 5.8e7, 1.0)
            .unwrap()
            .solve()
            .unwrap();
        assert_eq!(r["r_ohm"], json!(m.r_ohm));
        assert_eq!(
            r["power_w"],
            json!(jouleon_fem2d::current_flow::dc_power(m.r_ohm, 100.0))
        );
        for (key, val) in [
            ("template", json!("bend")),
            ("current", json!("x")),
            ("refinement", json!(9)),
            ("fineness", json!(0.0)),
        ] {
            let mut a = args.clone();
            a[key] = val;
            assert!(call("field2d_current_flow", &a).is_err(), "{key}");
        }
        let mut a = args.clone();
        a["materials"] = json!({});
        assert!(call("field2d_current_flow", &a)
            .unwrap_err()
            .contains("sigma"));
        let mut a = args;
        a["geometry"]["width"] = json!(-1.0);
        assert!(call("field2d_current_flow", &a).is_err());
    }

    #[test]
    fn field2d_capacitance_rejects_bad_input() {
        let ok = json!({ "template": "parallel_plate",
                         "geometry": { "width": 0.01, "layers": [{ "thickness": 0.001, "eps_r": 4.4 }] } });
        assert!(call("field2d_capacitance", &ok).is_ok());
        let mut a = ok.clone();
        a["template"] = json!("stripline");
        assert!(call("field2d_capacitance", &a)
            .unwrap_err()
            .contains("unknown template"));
        let mut a = ok.clone();
        a["side_boundary"] = json!("periodic");
        assert!(call("field2d_capacitance", &a).is_err());
        let mut a = ok.clone();
        a["geometry"]["layers"] = json!([{ "thickness": 0.001 }]);
        assert!(call("field2d_capacitance", &a)
            .unwrap_err()
            .contains("eps_r"));
        let mut a = ok.clone();
        a["fineness"] = json!(100.0);
        assert!(call("field2d_capacitance", &a).is_err());
        let coax = json!({ "template": "coax", "geometry": { "r_inner": 0.003, "r_outer": 0.001 },
                           "materials": { "eps_r": 1.0 } });
        assert!(call("field2d_capacitance", &coax).is_err());
        let mut a = coax;
        a["materials"] = json!({});
        assert!(call("field2d_capacitance", &a)
            .unwrap_err()
            .contains("materials: missing number: eps_r"));
    }

    #[test]
    fn field2d_extract_rl_axisymmetric_passes_fem2d_values_through() {
        let coil = |r: f64, z: f64, n: f64| {
            json!({ "r_min": r, "r_max": r + 0.002,
            "z_min": z, "z_max": z + 0.002, "turns": n })
        };
        let args = json!({ "template": "coaxial_coils", "formulation": "axisymmetric",
            "coils": [coil(0.01, -0.001, 10.0), coil(0.014, 0.004, 5.0)], "fineness": 0.5 });
        let r = call("field2d_extract_rl", &args).unwrap();
        let c = |r: f64, z: f64, n: f64| jouleon_fem2d::templates::CoaxialCoil {
            r_min: r,
            r_max: r + 0.002,
            z_min: z,
            z_max: z + 0.002,
            turns: n,
        };
        let m = jouleon_fem2d::templates::coaxial_coils(
            &[c(0.01, -0.001, 10.0), c(0.014, 0.004, 5.0)],
            0.5,
        )
        .unwrap()
        .solve()
        .unwrap();
        assert_eq!(r["results"][0]["l_matrix_h"], json!(m.l_h));
        let mut bad = args.clone();
        bad["frequencies"] = json!([1e3]);
        assert!(call("field2d_extract_rl", &bad)
            .unwrap_err()
            .contains("f = 0"));
        let mut bad = args.clone();
        bad["template"] = json!("coax");
        assert!(call("field2d_extract_rl", &bad).is_err());
        let mut bad = args.clone();
        bad["coils"][1]["r_min"] = json!(0.011);
        bad["coils"][1]["z_min"] = json!(0.0);
        assert!(call("field2d_extract_rl", &bad)
            .unwrap_err()
            .contains("overlap"));
        let mut bad = args;
        bad["formulation"] = json!("cylindrical");
        assert!(call("field2d_extract_rl", &bad).is_err());
    }

    #[test]
    fn field2d_extract_rl_passes_fem2d_values_through() {
        let r = call(
            "field2d_extract_rl",
            &json!({ "template": "toroid_top_view",
                     "geometry": { "r_core_inner": 0.01, "r_core_outer": 0.016, "height": 0.008,
                                   "winding_thickness": 0.0005, "turns": 20 },
                     "materials": { "mu_r_core": 2000.0 }, "fineness": 0.5 }),
        )
        .unwrap();
        let m = jouleon_fem2d::templates::toroid_top_view(
            0.01, 0.016, 0.008, 0.0005, 20.0, 2000.0, 0.5,
        )
        .unwrap()
        .solve()
        .unwrap();
        assert_eq!(r["results"][0]["l_h_per_m"], json!(m.matrix.l[0][0]));
        assert_eq!(r["results"][0]["l_h"], json!(m.matrix.l[0][0] * 0.008));
        assert!(r["results"][0].get("r_ohm_per_m").is_none());
    }

    #[test]
    fn field2d_extract_rl_time_harmonic_passes_fem2d_values_through() {
        let r = call(
            "field2d_extract_rl",
            &json!({ "template": "slot_conductor",
                     "geometry": { "height": 0.01, "width": 0.005 },
                     "materials": { "sigma": 5.8e7, "iron": "ideal" },
                     "frequencies": [0.0, 1000.0], "fineness": 0.5, "refinement": 1 }),
        )
        .unwrap();
        let m = jouleon_fem2d::templates::slot_conductor(0.01, 0.005, 5.8e7, 1.0, 0.5).unwrap();
        for (k, f) in [0.0, 1000.0].into_iter().enumerate() {
            let e = m.solve(f, 1).unwrap();
            let res = &r["results"][k];
            assert_eq!(res["f_hz"], json!(f));
            assert_eq!(res["r_ohm_per_m"], json!(e.r_ohm_per_m));
            assert_eq!(res["l_h_per_m"], json!(e.l_h_per_m));
            assert_eq!(res["vertices"], json!(e.vertices));
        }
        assert!(r["results"][0]["delta_skin_m"].is_null());
        assert!(r["results"][1]["delta_skin_m"].as_f64().unwrap() > 0.0);
        let bad = json!({ "template": "slot_conductor",
                          "geometry": { "height": 0.01, "width": 0.005 },
                          "materials": { "sigma": 5.8e7, "iron": "finite" } });
        assert!(call("field2d_extract_rl", &bad)
            .unwrap_err()
            .contains("ideal"));
        let bad = json!({ "template": "round_wire", "geometry": { "radius": 0.001 },
                          "materials": { "sigma": 5.8e7 } });
        assert!(call("field2d_extract_rl", &bad)
            .unwrap_err()
            .contains("r_return"));
        let bad = json!({ "template": "round_wire",
                          "geometry": { "radius": 0.001, "r_return": 0.01 },
                          "materials": { "sigma": 5.8e7 }, "refinement": 4 });
        assert!(call("field2d_extract_rl", &bad)
            .unwrap_err()
            .contains("refinement"));
    }

    #[test]
    fn field2d_extract_rl_rejects_bad_input() {
        let ok = json!({ "template": "coax",
                         "geometry": { "r_inner": 0.001, "r_outer_inner": 0.002, "r_outer_outer": 0.0025 },
                         "materials": { "sigma": 5.8e7 }, "fineness": 0.5 });
        let r = call("field2d_extract_rl", &ok).unwrap();
        assert!(r["results"][0]["r_ohm_per_m"].as_f64().unwrap() > 0.0);
        let mut a = ok.clone();
        a["frequencies"] = json!([0.0, 1e3]);
        assert!(call("field2d_extract_rl", &a)
            .unwrap_err()
            .contains("only f = 0"));
        let mut a = ok.clone();
        a["frequencies"] = json!([-1.0]);
        assert!(call("field2d_extract_rl", &a).is_err());
        // The static templates take refinement too (P5-AI-05); only the range is checked.
        let mut a = ok.clone();
        a["refinement"] = json!(4);
        assert!(call("field2d_extract_rl", &a)
            .unwrap_err()
            .contains("refinement"));
        let mut a = ok.clone();
        a["frequencies"] = json!([]);
        assert!(call("field2d_extract_rl", &a).is_err());
        let mut a = ok.clone();
        // busbar became a template in P5-AI-06; any other name stays unknown.
        a["template"] = json!("planar_transformer");
        assert!(call("field2d_extract_rl", &a)
            .unwrap_err()
            .contains("unknown template"));
        let mut a = ok.clone();
        a["materials"] = json!({});
        assert!(call("field2d_extract_rl", &a)
            .unwrap_err()
            .contains("sigma"));
        let mut a = ok;
        a["geometry"]["r_outer_outer"] = json!(0.0015);
        assert!(call("field2d_extract_rl", &a).is_err());
    }

    #[test]
    fn missing_argument_is_an_error() {
        assert!(call("buck_losses", &json!({ "v_in": 48 })).is_err());
    }

    fn foster3() -> Value {
        json!([{ "r_th": 0.05, "tau": 1e-4 }, { "r_th": 0.15, "tau": 2e-3 }, { "r_th": 0.3, "tau": 0.05 }])
    }

    fn core_foster3() -> Foster {
        Foster::new(vec![
            FosterElement { r: 0.05, tau: 1e-4 },
            FosterElement { r: 0.15, tau: 2e-3 },
            FosterElement { r: 0.3, tau: 0.05 },
        ])
        .unwrap()
    }

    #[test]
    fn thermal_impedance_passes_core_values_through() {
        let r = call(
            "thermal_impedance",
            &json!({ "foster": foster3(), "times": [0.0, 1e-3, 1.0] }),
        )
        .unwrap();
        let f = core_foster3();
        assert_eq!(r["r_th"].as_f64().unwrap(), f.r_th());
        for (k, t) in [0.0, 1e-3, 1.0].into_iter().enumerate() {
            assert_eq!(r["z_th"][k].as_f64().unwrap(), f.z_th(t));
        }
    }

    #[test]
    fn thermal_impedance_rejects_bad_input() {
        for args in [
            json!({ "times": [0.0] }),
            json!({ "foster": [], "times": [0.0] }),
            json!({ "foster": foster3() }),
            json!({ "foster": [{ "r_th": 0.1 }], "times": [0.0] }),
            json!({ "foster": [{ "r_th": 0.1, "tau": 0.0 }], "times": [0.0] }),
            json!({ "foster": [{ "r_th": -0.1, "tau": 1.0 }], "times": [0.0] }),
            json!({ "foster": foster3(), "times": [-1.0] }),
            json!({ "foster": foster3(), "times": ["1 ms"] }),
        ] {
            assert!(
                call("thermal_impedance", &args).is_err(),
                "accepted: {args}"
            );
        }
    }

    #[test]
    fn step_response_passes_core_values_through() {
        let cauer = Cauer::new(vec![
            CauerElement { r: 0.3, c: 0.01 },
            CauerElement { r: 0.5, c: 0.2 },
        ])
        .unwrap();
        let times = [0.0, 1e-3, 0.1, 10.0];
        let r = call(
            "thermal_step_response",
            &json!({ "power_w": 20.0, "t_ambient": 40.0, "times": times,
                     "cauer": [{ "r_th": 0.3, "c_th": 0.01 }, { "r_th": 0.5, "c_th": 0.2 }] }),
        )
        .unwrap();
        for (k, &t) in times.iter().enumerate() {
            let z = cauer.z_th(t).unwrap();
            assert_eq!(r["z_th"][k].as_f64().unwrap(), z);
            assert_eq!(r["t_j_c"][k].as_f64().unwrap(), 40.0 + 20.0 * z);
        }
        // Foster input uses Foster::z_th directly; t_ambient defaults to 25 °C.
        let r = call(
            "thermal_step_response",
            &json!({ "power_w": 10.0, "times": [1e-3], "foster": foster3() }),
        )
        .unwrap();
        assert_eq!(
            r["t_j_c"][0].as_f64().unwrap(),
            25.0 + 10.0 * core_foster3().z_th(1e-3)
        );
    }

    #[test]
    fn step_response_rejects_bad_input() {
        let cauer = json!([{ "r_th": 0.8, "c_th": 0.025 }]);
        for args in [
            json!({ "power_w": 1.0, "times": [0.0] }),
            json!({ "power_w": 1.0, "times": [0.0], "cauer": cauer, "foster": foster3() }),
            json!({ "times": [0.0], "cauer": cauer }),
            json!({ "power_w": 1.0, "cauer": cauer }),
            json!({ "power_w": 1.0, "times": [0.0], "cauer": [{ "r_th": 0.8, "c_th": 0.0 }] }),
            json!({ "power_w": 1.0, "times": [0.0], "cauer": [{ "r_th": 0.8 }] }),
        ] {
            assert!(
                call("thermal_step_response", &args).is_err(),
                "accepted: {args}"
            );
        }
    }

    #[test]
    fn foster_to_cauer_passes_core_values_through() {
        let r = call(
            "foster_to_cauer",
            &json!({ "foster": foster3(), "times": [1e-3] }),
        )
        .unwrap();
        let cauer = core_foster3().to_cauer().unwrap();
        assert_eq!(r["cauer"].as_array().unwrap().len(), cauer.elements.len());
        for (k, e) in cauer.elements.iter().enumerate() {
            assert_eq!(r["cauer"][k]["r_th"].as_f64().unwrap(), e.r);
            assert_eq!(r["cauer"][k]["c_th"].as_f64().unwrap(), e.c);
        }
        assert_eq!(r["r_th"].as_f64().unwrap(), cauer.r_th());
        assert_eq!(r["z_th"][0].as_f64().unwrap(), cauer.z_th(1e-3).unwrap());
        // `times` is optional.
        let r = call("foster_to_cauer", &json!({ "foster": foster3() })).unwrap();
        assert_eq!(r["z_th"], json!([]));
    }

    #[test]
    fn foster_to_cauer_rejects_bad_input() {
        for args in [
            json!({}),
            json!({ "foster": [] }),
            json!({ "foster": [{ "tau": 1.0 }] }),
            json!({ "foster": foster3(), "times": [f64::MAX, -0.5] }),
        ] {
            assert!(call("foster_to_cauer", &args).is_err(), "accepted: {args}");
        }
    }

    fn heatsink_device(r_jc: f64, r_cs: f64) -> HeatsinkDevice {
        HeatsinkDevice {
            junction_case: Foster::new(vec![FosterElement { r: r_jc, tau: 1.0 }]).unwrap(),
            r_case_sink: r_cs,
        }
    }

    #[test]
    fn shared_heatsink_fixed_losses_pass_core_values_through() {
        let r = call(
            "shared_heatsink_temperatures",
            &json!({ "t_ambient": 40.0, "r_th_sink_ambient": 0.5, "devices": [
                { "id": "A", "p_fixed_w": 10.0, "r_th_jc": 0.5, "r_th_case_sink": 0.2 },
                { "p_fixed_w": 15.0, "p_cond_25_w": 5.0, "r_th_jc": 0.4, "r_th_case_sink": 0.1 }
            ] }),
        )
        .unwrap();
        let sink = SharedHeatsink {
            devices: vec![heatsink_device(0.5, 0.2), heatsink_device(0.4, 0.1)],
            r_sink_ambient: 0.5,
        };
        let t = sink.temperatures(&[10.0, 20.0], 40.0).unwrap();
        assert_eq!(r["t_sink_c"].as_f64().unwrap(), t.t_sink);
        for k in 0..2 {
            assert_eq!(r["devices"][k]["t_j_c"].as_f64().unwrap(), t.t_j[k]);
            assert_eq!(r["devices"][k]["t_case_c"].as_f64().unwrap(), t.t_case[k]);
        }
        assert_eq!(r["devices"][0]["id"], "A");
        assert_eq!(r["devices"][1]["id"], "device 1");
        assert_eq!(r["devices"][1]["power_w"].as_f64().unwrap(), 20.0);
        assert_eq!(r["total_w"].as_f64().unwrap(), 30.0);
    }

    #[test]
    fn shared_heatsink_coupled_passes_core_values_through() {
        let args = json!({ "t_ambient": 40.0, "r_th_sink_ambient": 0.4, "devices": [
            { "p_fixed_w": 20.0, "p_cond_25_w": 8.0, "alpha_per_k": 0.007, "r_th_jc": 0.5, "r_th_case_sink": 0.2 }
        ] });
        let r = call("shared_heatsink_temperatures", &args).unwrap();
        let sink = SharedHeatsink {
            devices: vec![heatsink_device(0.5, 0.2)],
            r_sink_ambient: 0.4,
        };
        let fet = MosfetParams {
            r_ds_on_25: 8.0,
            r_ds_on_tc: 0.007,
            e_on_ref: 0.0,
            e_off_ref: 0.0,
            i_ref: 1.0,
            v_ref: 1.0,
            e_on_tc: 0.0,
            e_off_tc: 0.0,
            freewheel: FreewheelData::default(),
        };
        let (t, res) = sink
            .solve_coupled(
                |t_j| Ok(vec![20.0 + fet.conduction_loss(1.0, t_j[0])]),
                40.0,
                &FixedPointOptions::default(),
            )
            .unwrap();
        assert_eq!(r["devices"][0]["t_j_c"].as_f64().unwrap(), t.t_j[0]);
        assert_eq!(r["devices"][0]["power_w"].as_f64().unwrap(), res.losses[0]);
        assert_eq!(r["t_sink_c"].as_f64().unwrap(), t.t_sink);
    }

    #[test]
    fn shared_heatsink_runaway_is_a_clear_error() {
        // Loop gain R_th·P_c25·alpha = 2.5 K/W · 40 W · 0.02 1/K = 2 >= 1 (single device).
        let err = call(
            "shared_heatsink_temperatures",
            &json!({ "r_th_sink_ambient": 2.0, "devices": [
                { "id": "Q7", "p_cond_25_w": 40.0, "alpha_per_k": 0.02, "r_th_jc": 0.3, "r_th_case_sink": 0.2 }
            ] }),
        )
        .unwrap_err();
        assert!(err.starts_with("thermal runaway"), "{err}");
        assert!(err.contains("`Q7`"), "{err}");
        assert!(err.contains("No stable operating point"), "{err}");
    }

    #[test]
    fn shared_heatsink_rejects_bad_input() {
        let dev = json!({ "p_fixed_w": 1.0, "r_th_jc": 0.5, "r_th_case_sink": 0.2 });
        for args in [
            json!({ "devices": [dev] }),
            json!({ "r_th_sink_ambient": 0.4 }),
            json!({ "r_th_sink_ambient": 0.4, "devices": [] }),
            json!({ "r_th_sink_ambient": 0.0, "devices": [dev] }),
            json!({ "r_th_sink_ambient": 0.4, "devices": [{ "r_th_jc": 0.5 }] }),
            json!({ "r_th_sink_ambient": 0.4, "devices": [{ "r_th_jc": 0.0, "r_th_case_sink": 0.2 }] }),
            json!({ "r_th_sink_ambient": 0.4, "devices": [{ "p_fixed_w": -1.0, "r_th_jc": 0.5, "r_th_case_sink": 0.2 }] }),
            json!({ "r_th_sink_ambient": 0.4, "t_ambient": -300.0, "devices": [dev] }),
        ] {
            assert!(
                call("shared_heatsink_temperatures", &args).is_err(),
                "accepted: {args}"
            );
        }
    }

    #[test]
    fn no_convergence_error_explains_runaway() {
        let msg = core_error(jouleon_core::Error::NoConvergence { iterations: 500 }, &[]);
        assert!(
            msg.starts_with("no convergence after 500 iterations"),
            "{msg}"
        );
        assert!(msg.contains("thermal runaway"), "{msg}");
        let msg = core_error(jouleon_core::Error::SingularMatrix, &[]);
        assert_eq!(msg, jouleon_core::Error::SingularMatrix.to_string());
    }
}
