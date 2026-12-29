//! Which tools the assistant offers the model: all of them, or a compact subset for small local
//! models with a short context window.

use serde_json::Value;

use crate::tools::{self, ToolSpec};

/// The tools offered to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolSet {
    /// Every tool of [`tools::specs`] with its full description and schema (cloud models,
    /// large local models). About 70 000 characters of tool text.
    #[default]
    Full,
    /// [`COMPACT_TOOLS`] with short descriptions and schemas without rarely used optional
    /// fields (small local models, 12k token context of the local backend). Covers the
    /// example prompts (`crates/jouleon-ai/tests/assistant/prompts.json` and
    /// `crates/jouleon-ai/tests/assistant/prompts_v2.json`).
    Compact,
}

/// One tool of the compact set: short description and the schema paths it leaves out.
struct CompactTool {
    name: &'static str,
    description: &'static str,
    /// Properties removed from the input schema, as `/`-separated property paths
    /// (`"core/fit_range"` = `properties.core.properties.fit_range`). Only optional
    /// properties may be removed; the tool still accepts them.
    drop: &'static [&'static str],
    /// Enum values removed, as `(property path, value)`; only values whose use needs a dropped
    /// property (e.g. template `coaxial_coils` needs `coils`). The parent's `allOf` condition
    /// `if {leaf: const value}` goes with the value.
    drop_enum: &'static [(&'static str, &'static str)],
    /// Optional properties made required in the compact schema only, as property paths (as
    /// in `drop`): the leaf is added to its parent's `required`, so the grammar of a small
    /// model cannot leave it out. The tool itself and the MCP schema are unchanged.
    require: &'static [&'static str],
    /// Shorter descriptions of properties, as `(property path, description)`: for
    /// descriptions that name dropped properties or enum values, and for the long `project`
    /// description. The tool and the MCP schema are unchanged.
    describe: &'static [(&'static str, &'static str)],
}

/// The compact set, chosen to answer the example prompts of both prompt files with the
/// smallest schemas (#287; description and schema text together below 27 800 bytes, 26 500
/// before the controller design of 3.7.0):
///
/// - `list_components`, `get_component`: the component library (never invent datasheet
///   values).
/// - `buck_losses`, `half_bridge_losses`, `b6_losses`: losses of the three standard topologies
///   at one operating point; their schemas are small.
/// - `thermal_impedance`, `thermal_step_response`: Z_th(t) and T_j(t) of a Foster network;
///   `thermal_step_response` requires `t_ambient` here so a given ambient is not replaced by
///   the 25 °C default.
/// - `evaluate_project`: everything a saved project describes (shared heat sinks, inductor);
///   replaces `buck_thermal` / `b6_thermal` whose inline thermal schemas are large, and the
///   seven other topology tools (`boost_losses` ... `bidirectional_cll_losses`).
/// - `field2d_extract_rl`, `magnetics_losses`: one field and one magnetics tool, without the
///   axisymmetric, convergence-study, fit-range, F_R-model and harmonic-tail options;
///   `field2d_extract_rl` requires `frequencies` here so the model cannot fall back to the
///   DC default when the question names a frequency.
/// - `optimize_design`, `load_profile_simulate`, `magnetics_design`: the 2.0 project tools
///   (system prompt rule 8), pruned to the open project with its own sections (optimizer
///   parameters and objective; the project's load profile) and to the standalone designer
///   with round wire and a buck or triangle current.
/// - `propose_component`: the app's datasheet import.
/// - `lc_from_parameters`, `converter_filter_design` (3.2.0): L from a core (A_e, l_e, μ_r, gap)
///   or A_L and C of a plate capacitor; L and C_out of a buck, boost or flyback from ripple
///   targets. The wire, coax, microstrip and DC-bias models and the push-pull and full-bridge
///   filters are in the full set only.
/// - `controller_design` (3.7.0): gains of a PI or PID controller for the own circuit that is open
///   in the app; without the check of given gains, the crossover limit, the derivative filter and the
///   sampling times: Qwen2.5 7B filled in a wrong sampling period instead of leaving it out.
///
/// Left out ([`ToolSet::Full`] only): the schematic tools (a small model cannot author a
/// schematic object), `simulate_mission`, `rainflow`, `lifetime_estimate`,
/// `transformer_design`, `measurement_chain`, the topology tools other than buck, half bridge and B6, circuit
/// simulation (`transient_simulate`, `periodic_steady_state`: netlist schemas of 6 000+
/// characters), the other field tools (capacitance, current flow, R_ac sweep, field map,
/// convergence, `field2d_thermal`, `field2d_transient`), `import_plecs_model` (the app imports
/// such files itself), `propose_schematic` (needs a model that sees pictures; the app reads a photo
/// with [`crate::sketch::read_sketch`]), `double_pulse_test`, `switching_edge`,
/// `conducted_emission`, `radiated_emission`, `emc_filter_response`, `emc_filter_design`, `emc_trade_off` (long
/// device records), `signal_analysis` and `field2d_stray_field` (a schematic and a drawn geometry), `foster_to_cauer`,
/// `shared_heatsink_temperatures`, `validate_project`, `buck_thermal`, `b6_thermal`, `circuit_losses` (the
/// app runs the open circuit with `app_calculate`), `circuit_frequency_response` and
/// `nonlinear_characteristic`.
pub const COMPACT_TOOLS: &[&str] = &[
    "list_components",
    "get_component",
    "buck_losses",
    "half_bridge_losses",
    "b6_losses",
    "thermal_impedance",
    "thermal_step_response",
    "evaluate_project",
    "field2d_extract_rl",
    "magnetics_losses",
    "propose_component",
    "optimize_design",
    "load_profile_simulate",
    "magnetics_design",
    "lc_from_parameters",
    "converter_filter_design",
    "controller_design",
];

/// Tools offered to a model with a small context window ([`super::Assistant::fit_context`]): the
/// component library, one operating point of the standard topologies and the open project. Next
/// to the app actions their text stays below 6 000 characters.
pub const SMALL_CONTEXT_TOOLS: &[&str] = &[
    "list_components",
    "get_component",
    "buck_losses",
    "half_bridge_losses",
    "b6_losses",
    "evaluate_project",
];

/// Tools of the compact set that `app_new_project` replaces when the assistant operates the app:
/// it starts the converter as a project and returns the same losses and temperatures.
pub const REPLACED_BY_APP: [&str; 3] = ["buck_losses", "half_bridge_losses", "b6_losses"];

/// Compact description of the `project` argument (the full one lists every format version).
const PROJECT_DESCRIPTION: &str = "Jouleon project as JSON object (format_version, parts, \
                                   thermal, study), passed unchanged; numbers in SI units";

/// Compact description of the switch ids of `buck_losses` and `half_bridge_losses`: a 7B model
/// copied the part ids of a pasted project (`high_side`) into them (v2.12.0 eval, project-eval).
const SWITCH_ID_DESCRIPTION: &str = "Library component id (list_components), never a part id \
                                     of a project";

const COMPACT: &[CompactTool] = &[
    CompactTool {
        name: "list_components",
        description: "List the library switches with their source. Units: v_ds_max and \
                      v_ces_max in V, r_ds_on_25 in Ω, i_c_nom in A, r_th_jc in K/W.",
        drop: &[],
        drop_enum: &[],
        require: &[],
        describe: &[],
    },
    CompactTool {
        name: "get_component",
        description: "Full library record of one component by id, with a units map. \
                      Units: SI (V, A, Ω, J, K/W, s, °C).",
        drop: &[],
        drop_enum: &[],
        require: &[],
        describe: &[],
    },
    CompactTool {
        name: "buck_losses",
        description: "Synchronous buck converter: conduction and switching losses (W) and \
                      junction temperatures (°C) per switch, duty, efficiency, warnings. \
                      Give l (H) or i_ripple (A). For a Jouleon project JSON use \
                      evaluate_project. Units: V, A, H, Hz, °C, K/W, W.",
        drop: &[],
        drop_enum: &[],
        require: &[],
        describe: &[
            ("high_side", SWITCH_ID_DESCRIPTION),
            ("low_side", SWITCH_ID_DESCRIPTION),
        ],
    },
    CompactTool {
        name: "half_bridge_losses",
        description: "Synchronous DC-DC half bridge (buck or boost mode) from single \
                      values: losses (W) and junction temperatures (°C) per switch. For a \
                      Jouleon project JSON use evaluate_project. Units: V, A, Hz, °C, K/W.",
        drop: &[],
        drop_enum: &[],
        require: &[],
        describe: &[
            ("high_side", SWITCH_ID_DESCRIPTION),
            ("low_side", SWITCH_ID_DESCRIPTION),
        ],
    },
    CompactTool {
        name: "b6_losses",
        description: "Three-phase B6 inverter, sinusoidal PWM, library IGBT by device_id, at \
                      junction temperature t_j (°C). Losses (W) of one IGBT {conduction_w, \
                      switching_w} and one diode {conduction_w, reverse_recovery_w; its \
                      switching_w repeats it}; total_w = whole bridge. Units: V, A, Hz, °C, W.",
        drop: &["device"],
        drop_enum: &[],
        require: &[],
        describe: &[],
    },
    CompactTool {
        name: "thermal_impedance",
        description: "Thermal impedance Z_th(t) in K/W of a Foster network for a power step, \
                      and R_th in K/W. Units: K/W, s.",
        drop: &[],
        drop_enum: &[],
        require: &[],
        describe: &[],
    },
    CompactTool {
        name: "thermal_step_response",
        description: "Junction temperature T_j(t) in °C after a power step (W) into a Foster \
                      network starting at ambient: T_j = T_ambient + P·Z_th(t). Units: W, °C, \
                      K/W, s.",
        drop: &["cauer"],
        drop_enum: &[],
        // The full schema defaults to 25 °C: a 7B model left out the ambient the question
        // gave (v2.12.0 eval, tj-step).
        require: &["t_ambient"],
        describe: &[(
            "t_ambient",
            "Ambient (initial) temperature in °C as the question gives it; 25 if it names none",
        )],
    },
    CompactTool {
        name: "evaluate_project",
        description: "Evaluate a Jouleon project: losses (W) per device, junction \
                      temperatures (°C), total loss, efficiency, inductor losses and warnings. \
                      The tool for every message that contains a Jouleon project (JSON with \
                      format_version, parts, thermal, study): pass that JSON object unchanged \
                      as project, do not retype its values into another tool. \
                      Units: V, A, H, Hz, °C, K/W, W.",
        drop: &[],
        drop_enum: &[],
        require: &[],
        describe: &[("project", PROJECT_DESCRIPTION)],
    },
    CompactTool {
        name: "field2d_extract_rl",
        description: "2D FEM: resistance (Ω/m) and inductance (H/m) per unit length of a \
                      conductor cross-section at the given frequencies (Hz, 0 = DC). Pick the \
                      template by the conductor's shape: busbar = rectangular bar or rail \
                      (Schiene; geometry width, thickness, r_return = radius of the coaxial \
                      return), round_wire = solid round wire (radius, r_return), tube = hollow \
                      round conductor (r_inner, r_outer, r_return), two_wire (radius, distance), \
                      coax, toroid_top_view, slot_conductor, foil_winding. Units: m, S/m, Hz, \
                      Ω/m, H/m.",
        drop: &[
            "formulation",
            "coils",
            "fineness",
            "refinement",
            "model",
            "bh_currents",
            "points",
        ],
        drop_enum: &[
            ("template", "coaxial_coils"),
            ("template", "custom"),
            ("template", "busbar_pair"),
        ],
        require: &["frequencies"],
        // The full description ("f > 0 for ... busbar") read as "no DC for a busbar" to a 7B
        // model, which then left out the DC point the question asked for (v2.12.0 eval,
        // busbar-rl).
        describe: &[
            ("template", "Geometry template, by the conductor's shape"),
            (
                "frequencies",
                "Frequencies in Hz, one result each, every template; 0 = DC. Every frequency \
                 the question names: [0, 100000] for DC and 100 kHz; include 0 whenever DC \
                 (Gleichstrom) is asked",
            ),
        ],
    },
    CompactTool {
        name: "magnetics_losses",
        description: "Inductor/transformer losses: core loss (iGSE; given Steinmetz k in \
                      W/m³, alpha, beta go to core.steinmetz, core.material only for a library \
                      material the user names; V_e in m³; flux sine {f, b_peak} or triangle \
                      {f, delta_b, duty}, Hz and T) and winding loss (R_dc,20 in Ω, temperature \
                      in °C). Units: W, W/m³, m³, T, Hz, Ω, °C.",
        drop: &[
            "core/fit_range",
            "core/t_core",
            "core/flux/t",
            "core/flux/b",
            "winding/report_frequencies",
            "winding/f_r",
            "winding/current/tail",
            "winding/current/harmonics",
            "winding/current/tail_rms_sq",
            "core/flux/b_dc",
        ],
        drop_enum: &[("core/flux/kind", "piecewise_linear")],
        require: &[],
        // A 7B model passed the library material from the example in the full description
        // although the question gave k, alpha and beta (v2.12.0 eval, inductor-losses, #173).
        describe: &[
            (
                "core/steinmetz",
                "Steinmetz k in W/m³ (f in Hz, B in T), alpha, beta: whenever the question \
                 gives them",
            ),
            (
                "core/material",
                "Library material id, only if the user names one and gives no k, alpha, beta",
            ),
            (
                "core/flux",
                "Flux density B(t) of one period: sine {f, b_peak}; triangle {f, delta_b, duty} \
                 (rise by delta_b during duty·T, e.g. a buck inductor)",
            ),
            (
                "winding/current",
                "Winding current; absent: only R_dc is returned",
            ),
            (
                "winding/current/kind",
                "dc {i}; sine {f, i_rms}; harmonics {f_0, i_dc, i_rms} (harmonic k at k·f_0); \
                 triangle {i_dc, delta_i, duty, f} (buck inductor current: rises by delta_i \
                 during duty·T)",
            ),
        ],
    },
    CompactTool {
        name: "optimize_design",
        description: "Optimise the open Jouleon project: minimise objective (total_loss W, \
                      efficiency, max_junction_temperature °C) over parameters within lower and \
                      upper bounds (SI). Proposal only, the project is not changed. Units: W, °C, \
                      Hz, A, V, H.",
        drop: &[
            "max_history",
            "mode",
            "points",
            "spacing",
            "outputs",
            "optimizer/constraints",
            "optimizer/method",
            "optimizer/max_evaluations",
            "optimizer/penalty_weight",
            "optimizer/x_tol",
            // v2.13.0: the surrogate-assisted search stays in the full set (the compact text
            // is at its budget, and a 1- or 2-parameter search of a small model needs none).
            "surrogate",
            "surrogate_model",
            "max_rounds",
        ],
        drop_enum: &[],
        require: &[],
        describe: &[("project", PROJECT_DESCRIPTION)],
    },
    CompactTool {
        name: "load_profile_simulate",
        description: "Junction temperatures of the open Jouleon project over its load profile \
                      (drive cycle) per device: t_j_max_c, t_j_min_c, energy_j, rainflow \
                      delta_t_j_max_k. Units: s, °C, K, W, J.",
        drop: &[
            "lifetime",
            "load_profile",
            "load_profile_csv",
            "max_cycles",
            "rainflow_hysteresis",
        ],
        drop_enum: &[],
        require: &[],
        describe: &[("project", PROJECT_DESCRIPTION)],
    },
    CompactTool {
        name: "magnetics_design",
        description: "Inductor designer. propose: turns and air gap for target.l_target (H), \
                      a proposal only; evaluate: given turns. core, material: library ids; \
                      conductor round {d, d_outer} in m. Units: H, \
                      A, V, Hz, T, W, m, °C.",
        drop: &[
            "project",
            "alpha_t",
            "b_sat",
            "fringing",
            "layers",
            "limits",
            "max_candidates",
            "mu_bias",
            "mu_r",
            "porosity",
            "rho_20",
            "steinmetz_t",
            "conductor/d_strand",
            "conductor/strands",
            "conductor/thickness",
            "conductor/width",
            "conductor/insulation",
            "excitation/d_fall",
            "excitation/d_rise",
            "excitation/i_peak",
            "excitation/i_peak_ac",
            "gap",
            "target/fill_limit",
            "target/gapped",
            "target/k_sat",
            "target/n_max",
            "target/t_ambient",
        ],
        drop_enum: &[
            ("conductor/type", "foil"),
            ("conductor/type", "litz"),
            ("excitation/type", "sine"),
            ("excitation/type", "triangle_dcm"),
        ],
        // The full schema defaults to evaluate, which fails without turns: a small model that
        // leaves action out of a propose call gets an error (v2.12.0 review finding 4).
        require: &["action"],
        describe: &[
            ("conductor/type", "round {d, d_outer}"),
            (
                "excitation/type",
                "buck, boost {v_in, v_out, i_out, f_sw, i_ripple or l}; triangle {f, i_dc, delta_i, duty}",
            ),
        ],
    },
    CompactTool {
        name: "propose_component",
        description: "Turn values read from a datasheet excerpt into an unconfirmed import \
                      candidate. Give every value with unit, page and verbatim quote; never \
                      guess. Nothing is saved: the user confirms in the import dialog. Units: \
                      as printed (mΩ, nC, µJ, K/W); the tool converts to SI.",
        drop: &[],
        drop_enum: &[],
        require: &[],
        describe: &[],
    },
    CompactTool {
        name: "lc_from_parameters",
        description: "Inductance l_h (H) or capacitance c_f (F) from physical parameters. \
                      core: a_e, l_e, mu_r, l_g with turns -> l_h; target_l alone -> turns; \
                      both -> gap l_g_m. inductance_factor: a_l with turns or target_l. \
                      plate: area, gap, eps_r, layers. Units: m, m², H, F.",
        drop: &[
            "fringing_window",
            "length",
            "radius",
            "spacing",
            "r_inner",
            "r_outer",
            "current",
            "width",
            "height",
            "c_nominal",
            "v_dc",
            "derating_v",
            "derating_ratio",
            "tan_delta",
            "f",
        ],
        drop_enum: &[
            ("model", "round_wire"),
            ("model", "wire_pair"),
            ("model", "coax"),
            ("model", "microstrip"),
            ("model", "dc_bias"),
        ],
        require: &[],
        describe: &[
            ("model", "core, inductance_factor or plate"),
            ("turns", "Turns, count"),
            ("target_l", "Target inductance in H"),
            ("a_e", "Core cross-section in m²"),
            ("l_e", "Magnetic path length in m"),
            ("mu_r", "Relative permeability, dimensionless"),
            ("l_g", "Air gap in m, default 0"),
            ("a_l", "A_L in H"),
            ("area", "Electrode area in m²"),
            ("gap", "Dielectric thickness in m"),
            ("eps_r", "Relative permittivity, dimensionless"),
            ("layers", "Layers, count"),
        ],
    },
    CompactTool {
        name: "converter_filter_design",
        description: "Converter filter: inductance l_h (H) for a ripple i_ripple (A) or \
                      ripple_ratio (e.g. 0.3), output capacitance c_out_f (F) for delta_v (V); \
                      or the ripples of given l and c_out. Also duty, l_crit_h (CCM/DCM \
                      boundary). flyback: n = N_p/N_s, l = magnetizing L. Units: V, A, H, F, Hz.",
        drop: &["l_lk", "v_clamp", "synchronous"],
        drop_enum: &[("topology", "push_pull"), ("topology", "full_bridge")],
        require: &[],
        describe: &[
            ("f_sw", "Switching frequency in Hz"),
            ("i_ripple", "Peak-to-peak ripple in A"),
            ("ripple_ratio", "Ripple over the DC current, dimensionless"),
            ("l", "Given inductance in H"),
            ("delta_v", "Output voltage ripple in V"),
            ("c_out", "Given output capacitance in F"),
            ("n", "Turns ratio, dimensionless (flyback)"),
        ],
    },
    CompactTool {
        name: "controller_design",
        description: "Gains and margins of a PI or PID voltage controller for a buck or boost \
                      (CCM). Pass its changes unchanged to app_change_project. Samples like the \
                      controller of the open circuit, else once per period. Units: V, A, H, F, \
                      Ω, Hz.",
        drop: &["f_c_max", "kp", "ki", "kd", "t_f", "t_sample", "t_delay"],
        drop_enum: &[],
        // Left out for "10 to 20 A": the margins at the smallest load are the critical ones.
        require: &["i_out_min"],
        describe: &[
            ("topology", "Converter"),
            ("law", "pid is faster"),
            ("v_out", "Set point in V"),
            ("i_out", "Largest load in A"),
            (
                "i_out_min",
                "Smallest load in A; i_out if the load is fixed",
            ),
            ("r_l", "Winding plus switch in Ω, not the load"),
            ("r_esr", "Capacitor ESR in Ω"),
            ("phase_margin_deg", "Phase margin in °"),
            ("gain_margin", "Gain margin, factor, not dB"),
        ],
    },
];

impl ToolSet {
    /// The tool specs offered to the model, in [`tools::specs`] order.
    pub fn specs(self) -> Vec<ToolSpec> {
        match self {
            ToolSet::Full => tools::specs(),
            ToolSet::Compact => tools::specs()
                .into_iter()
                .filter_map(|mut spec| {
                    let c = COMPACT.iter().find(|c| c.name == spec.name)?;
                    spec.description = c.description;
                    for path in c.drop {
                        drop_property(&mut spec.input_schema, path);
                    }
                    for (path, value) in c.drop_enum {
                        drop_enum_value(&mut spec.input_schema, path, value);
                    }
                    for path in c.require {
                        require_property(&mut spec.input_schema, path);
                    }
                    for (path, text) in c.describe {
                        if let Some(Value::Object(p)) = property_mut(&mut spec.input_schema, path) {
                            p.insert("description".into(), Value::from(*text));
                        }
                    }
                    Some(spec)
                })
                .collect(),
        }
    }

    /// The app actions ([`crate::app_actions::app_specs`]) and the tools of
    /// [`ToolSet::specs`], for an assistant that operates the app.
    ///
    /// The compact set leaves out [`REPLACED_BY_APP`]: a small model then has one way to answer
    /// a question about a converter, and the text stays within the size limit of the set.
    pub fn specs_with_app(self) -> Vec<ToolSpec> {
        let mut specs = crate::app_actions::app_specs();
        specs.extend(
            self.specs()
                .into_iter()
                .filter(|s| self == ToolSet::Full || !REPLACED_BY_APP.contains(&s.name)),
        );
        specs
    }

    /// True if the model may call `name` in this set.
    pub fn contains(self, name: &str) -> bool {
        match self {
            ToolSet::Full => tools::specs().iter().any(|s| s.name == name),
            ToolSet::Compact => COMPACT_TOOLS.contains(&name),
        }
    }
}

/// Removes the property at `path` (`a/b` = `properties.a.properties.b`) from a JSON schema.
fn drop_property(schema: &mut Value, path: &str) {
    let mut node = schema;
    let mut parts = path.split('/').peekable();
    while let Some(part) = parts.next() {
        let Some(props) = node.get_mut("properties").and_then(Value::as_object_mut) else {
            return;
        };
        if parts.peek().is_none() {
            props.remove(part);
            return;
        }
        let Some(next) = props.get_mut(part) else {
            return;
        };
        node = next;
    }
}

/// The property at `path` (as in [`drop_property`]); `""` is the schema itself.
fn property_mut<'a>(schema: &'a mut Value, path: &str) -> Option<&'a mut Value> {
    let mut node = schema;
    for part in path.split('/').filter(|p| !p.is_empty()) {
        node = node.get_mut("properties")?.get_mut(part)?;
    }
    Some(node)
}

/// Adds the leaf of `path` (as in [`drop_property`]) to its parent's `required` list.
fn require_property(schema: &mut Value, path: &str) {
    let (parent, leaf) = path.rsplit_once('/').unwrap_or(("", path));
    let Some(Value::Object(obj)) = property_mut(schema, parent) else {
        return;
    };
    let required = obj
        .entry("required")
        .or_insert_with(|| Value::Array(Vec::new()));
    if let Value::Array(names) = required {
        if !names.iter().any(|n| n == leaf) {
            names.push(Value::from(leaf));
        }
    }
}

/// Removes `value` from the `enum` of the property at `path` (as in [`drop_property`]), and
/// from the parent's `allOf` the conditions `if {leaf: const value} then ...` that only apply
/// to it.
fn drop_enum_value(schema: &mut Value, path: &str, value: &str) {
    if let Some(Value::Array(values)) =
        property_mut(schema, path).and_then(|node| node.get_mut("enum"))
    {
        values.retain(|v| v != value);
    }
    let (parent, leaf) = path.rsplit_once('/').unwrap_or(("", path));
    if let Some(Value::Array(conditions)) =
        property_mut(schema, parent).and_then(|node| node.get_mut("allOf"))
    {
        conditions.retain(|c| c["if"]["properties"][leaf]["const"] != value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn size(specs: &[ToolSpec]) -> usize {
        specs
            .iter()
            .map(|s| s.description.len() + s.input_schema.to_string().len())
            .sum()
    }

    /// All property paths of a schema (`a`, `a/b`, ...).
    fn paths(schema: &Value, prefix: &str, out: &mut Vec<String>) {
        if let Some(props) = schema.get("properties").and_then(Value::as_object) {
            for (k, v) in props {
                let p = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}/{k}")
                };
                out.push(p.clone());
                paths(v, &p, out);
            }
        }
    }

    fn property<'a>(schema: &'a Value, path: &str) -> &'a Value {
        let mut node = schema;
        for part in path.split('/').filter(|p| !p.is_empty()) {
            node = &node["properties"][part];
        }
        node
    }

    fn required_at<'a>(schema: &'a Value, path: &str) -> Vec<&'a str> {
        property(schema, path)["required"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect()
    }

    /// With the app actions the compact set stays within the same limit as without them.
    #[test]
    fn compact_set_with_app_actions_keeps_the_size_limit() {
        let specs = ToolSet::Compact.specs_with_app();
        assert!(size(&specs) < 27_800, "{}", size(&specs));
        for name in REPLACED_BY_APP {
            assert!(ToolSet::Compact.contains(name), "{name}");
            assert!(!specs.iter().any(|s| s.name == name), "{name}");
        }
        assert!(specs.iter().any(|s| s.name == "app_new_project"));
        let full = ToolSet::Full.specs_with_app();
        assert!(full.iter().any(|s| s.name == "buck_losses"));
    }

    #[test]
    fn compact_set_is_a_pruned_subset_of_the_full_set() {
        let full = ToolSet::Full.specs();
        let compact = ToolSet::Compact.specs();
        assert_eq!(compact.len(), COMPACT_TOOLS.len());
        assert_eq!(COMPACT.len(), COMPACT_TOOLS.len());
        for c in COMPACT {
            assert!(COMPACT_TOOLS.contains(&c.name), "{}", c.name);
        }
        for spec in &compact {
            assert!(ToolSet::Compact.contains(spec.name));
            let f = full.iter().find(|f| f.name == spec.name).unwrap();
            assert!(spec.description.contains("Units:"), "{}", spec.name);
            let (mut fp, mut cp) = (Vec::new(), Vec::new());
            paths(&f.input_schema, "", &mut fp);
            paths(&spec.input_schema, "", &mut cp);
            // Pruning only removes properties, never a required one.
            for p in &cp {
                assert!(fp.contains(p), "{}: {p}", spec.name);
            }
            for c in COMPACT.iter().filter(|c| c.name == spec.name) {
                for d in c.drop {
                    assert!(fp.iter().any(|p| p == d), "{}: {d} not in full", spec.name);
                    assert!(!cp.iter().any(|p| p == d), "{}: {d} not dropped", spec.name);
                    let (parent, leaf) = d.rsplit_once('/').unwrap_or(("", d));
                    assert!(
                        !required_at(&f.input_schema, parent).contains(&leaf),
                        "{}: {d} is required",
                        spec.name
                    );
                }
                // `require` only tightens the compact schema: an optional property of the
                // full schema becomes required.
                for r in c.require {
                    assert!(cp.iter().any(|p| p == r), "{}: {r} missing", spec.name);
                    let (parent, leaf) = r.rsplit_once('/').unwrap_or(("", r));
                    assert!(
                        !required_at(&f.input_schema, parent).contains(&leaf),
                        "{}: {r} is required in the full schema already",
                        spec.name
                    );
                    assert!(
                        required_at(&spec.input_schema, parent).contains(&leaf),
                        "{}: {r} not required",
                        spec.name
                    );
                }
                for (path, text) in c.describe {
                    assert!(cp.iter().any(|p| p == path), "{}: {path}", spec.name);
                    assert_eq!(
                        property(&spec.input_schema, path)["description"],
                        *text,
                        "{}: {path}",
                        spec.name
                    );
                }
                // A dropped enum value is gone, and so is the condition that applies only
                // to it.
                for (path, value) in c.drop_enum {
                    let node = property(&spec.input_schema, path);
                    assert!(
                        !node["enum"]
                            .as_array()
                            .unwrap()
                            .contains(&Value::from(*value)),
                        "{}: {path} = {value}",
                        spec.name
                    );
                    let (parent, leaf) = path.rsplit_once('/').unwrap_or(("", path));
                    let conditions = property(&spec.input_schema, parent)["allOf"]
                        .as_array()
                        .cloned()
                        .unwrap_or_default();
                    assert!(
                        conditions
                            .iter()
                            .all(|c| c["if"]["properties"][leaf]["const"] != *value),
                        "{}: condition for {path} = {value} left",
                        spec.name
                    );
                }
            }
        }
        // Small enough for a 4k to 8k token context next to the conversation.
        assert!(size(&compact) * 3 < size(&full), "{}", size(&compact));
        // 26 500 since 3.2.0 (was 24 000, #287): lc_from_parameters and
        // converter_filter_design (L and C from parameters, asked for on Android with Gemini
        // Nano) add about 2 300 bytes, pruned to the core / A_L / plate models and the buck,
        // boost and flyback filters. About 7 500 tokens, leaving more than 4 500 of the local
        // backend's 12 288-token context for the conversation.
        // 27 800 since 3.7.0: controller_design adds about 850 bytes and the assistant cannot
        // design a controller without it (it must not calculate itself); about 7 800 tokens,
        // leaving more than 4 000.
        assert!(size(&compact) < 27_800, "{}", size(&compact));
        // Templates that need a dropped property are not offered.
        let rl = compact
            .iter()
            .find(|s| s.name == "field2d_extract_rl")
            .unwrap();
        let templates = rl.input_schema["properties"]["template"]["enum"]
            .as_array()
            .unwrap();
        assert!(templates.contains(&Value::from("busbar")));
        assert!(!templates.contains(&Value::from("coaxial_coils")));
        // #287: the 2.0 project tools are in, the schematic tools are not.
        for name in [
            "optimize_design",
            "load_profile_simulate",
            "magnetics_design",
        ] {
            assert!(ToolSet::Compact.contains(name), "{name}");
        }
        assert!(!ToolSet::Compact.contains("schematic_simulate"));
        assert!(rl.input_schema["required"]
            .as_array()
            .unwrap()
            .contains(&Value::from("frequencies")));
        // magnetics_design must name its action in the compact set (review finding 4).
        let design = compact
            .iter()
            .find(|s| s.name == "magnetics_design")
            .unwrap();
        assert_eq!(required_at(&design.input_schema, ""), ["action"]);
        let full_design = full.iter().find(|s| s.name == "magnetics_design").unwrap();
        assert!(required_at(&full_design.input_schema, "").is_empty());
        // v2.12.0 eval fix round: the ambient of a step response is required, the full
        // schema keeps its 25 °C default (tj-step).
        let step = compact
            .iter()
            .find(|s| s.name == "thermal_step_response")
            .unwrap();
        assert_eq!(
            required_at(&step.input_schema, ""),
            ["power_w", "times", "t_ambient"]
        );
        let full_step = full
            .iter()
            .find(|s| s.name == "thermal_step_response")
            .unwrap();
        assert_eq!(
            full_step.input_schema["properties"]["t_ambient"]["default"],
            25
        );
        assert!(!required_at(&full_step.input_schema, "").contains(&"t_ambient"));
        // busbar-rl: the frequencies text asks for the DC point and no longer limits a
        // busbar to f > 0.
        let freq = rl.input_schema["properties"]["frequencies"]["description"]
            .as_str()
            .unwrap();
        assert!(freq.contains("[0, 100000] for DC and 100 kHz"), "{freq}");
        assert!(!freq.contains("f > 0"), "{freq}");
        // inductor-losses (#173): given Steinmetz parameters go to core.steinmetz; the
        // material text has no example id to copy.
        let mag = compact
            .iter()
            .find(|s| s.name == "magnetics_losses")
            .unwrap();
        assert!(mag.description.contains("go to core.steinmetz"));
        let material = property(&mag.input_schema, "core/material")["description"]
            .as_str()
            .unwrap();
        assert!(!material.contains("example-"), "{material}");
        assert!(material.contains("gives no k, alpha, beta"), "{material}");
        // project-eval: switch ids are library ids, not project part ids.
        for name in ["buck_losses", "half_bridge_losses"] {
            let spec = compact.iter().find(|s| s.name == name).unwrap();
            for side in ["high_side", "low_side"] {
                assert_eq!(
                    spec.input_schema["properties"][side]["description"], SWITCH_ID_DESCRIPTION,
                    "{name}: {side}"
                );
            }
        }
        assert!(!ToolSet::Compact.contains("transient_simulate"));
        assert!(ToolSet::Full.contains("transient_simulate"));
        assert!(!ToolSet::Full.contains("no_such_tool"));
    }
}
