# Changelog

All notable changes to `jouleon-ai` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.25.0] - 2027-01-02

### Added

- `circuit_losses` returns the resistors that heat the drawn thermal network (jouleon/jouleon#474) as `resistors`: loss,
  resistance and temperature; the series have `T(R1)` and `P(R1)`. `app_calculate` has the same list. The descriptions
  name `tc` and `t_ref` of a resistor and a resistor as `device` of `device_heat`.

### Changed

- Pin jouleon-core 6.0.0, jouleon-library 6.0.0, jouleon-fem2d 3.2.7, jouleon-io 15.0.0 (project format 24) and
  jouleon-vcs 3.1.18.

## [3.24.0] - 2026-12-31

### Added

- `circuit_losses` gives the temperatures over time of a drawn thermal network without semiconductor, alone or next
  to a circuit. The descriptions name the second pin `ref` of heat capacity and heat source.

### Changed

- `schematic_simulate` refers a schematic that has only a thermal network to `circuit_losses`.
- Pin jouleon-core 5.1.0, jouleon-library 5.0.2, jouleon-fem2d 3.2.6, jouleon-io 14.1.0 and jouleon-vcs 3.1.17.

## [3.23.1] - 2026-12-30

### Changed

- Pin jouleon-core 5.0.1, jouleon-library 5.0.1, jouleon-fem2d 3.2.5, jouleon-io 14.0.1 and
  jouleon-vcs 3.1.16: faster circuit simulation, same results.

## [3.23.0] - 2026-12-29

### Added

- Inline MOSFETs of the loss tools: `freewheel` with the freewheeling device of the E_on test, a second turn-on energy
  for the other kind of device and `recovery_free` (jouleon/jouleon#466). Inline diodes: `recovery`.
- `import_plecs_model`: `e_on_diode`, the freewheeling device of the E_on measurement.
- Loss tools, `periodic_steady_state`, `circuit_losses` and `evaluate_project` return `turn_on` for every switch: how the
  turn-on energy fits the freewheeling device. A mismatch gives a warning with the direction
  (`turn_on_energy_mismatch`). `evaluate_project` and `circuit_losses` also return `recovery_free`.
- `warning_details` in the results of the topology tools and of `periodic_steady_state`.

### Changed

- The turn-on energy measured with the kind of freewheeling device that the converter has counts, if the part has it.
  Parts without the new data give the same losses as before.
- Pins jouleon-core 5.0.0, jouleon-library 5.0.0, jouleon-fem2d 3.2.4, jouleon-io 14.0.0 and jouleon-vcs 3.1.15.

## [3.22.0] - 2026-12-29

### Added

- Inline MOSFETs of the loss tools: `e_on_tc` and `e_off_tc`, the change of the switching energies with the junction
  temperature. `import_plecs_model` fills them in, and its reference energies are now those at 25 °C.
- `flyback_losses` and the flyback of `periodic_steady_state`: `c_oss`, the output capacitance of the switch.
- `push_pull_losses`: leakage `l_lk` and the loss of the drain clamps `clamp_w`.
- `cllc_losses` and `bidirectional_cll_losses`: `method`, the exact steady state (new default) or the first-harmonic
  approximation (`fha`).

### Changed

- The flyback in continuous conduction with a leakage has the turn-on energy and the recovery that the leakage leaves
  (they were 0), and the full bridge of `periodic_steady_state` the recovery of its rectifier diodes.
- The descriptions say that a turn-on energy measured with a body diode contains the recovery of that diode.
- `optimize_design` with `surrogate` needs about a third of the simulations for a simulated full bridge or push-pull: the
  surrogate learns the deviation from the analytic mode.

## [3.21.0] - 2026-12-29

### Added

- Tool `circuit_frequency_response` (jouleon/jouleon#427): response of the own circuit of a project to a small
  signal on a source, a duty cycle, a phase shift or the switching frequency; input and output impedance; loop gain
  of the controller with its margins.
- `schematic_simulate`, `switching_edge`: the outputs of the controller may set the switching frequency, a phase
  shift, a switch state or a threshold (`kind`), and `comparators` call the script between the samples
  (jouleon/jouleon#425). The result has `comparator_calls`.
- `transient_simulate`, `schematic_create`: element kind `thyristor` with a firing angle (jouleon/jouleon#426).
  Runs with thyristors return their hold-off times against t_q in `thyristors`.
- `list_components` and `get_component` list the thyristors of the library, after the IGBTs.
- App view `frequency` (Bode plot).

### Changed

- Pin jouleon-core 3.15.0, library 3.9.0, fem2d 3.2.2, io 12.0.0 (project format 21) and vcs 3.1.13.

## [3.20.2] - 2026-12-29

### Changed

- `transient_simulate` keeps only the waveforms of its probes: less time and memory for a large circuit. The limit
  of stored values counts these only.
- Steady states: the solver counters of the result cover the whole search, not only the last period.
- Pin jouleon-core 3.14.0 (steady states about 10 times faster, transients 1.5 to 2.1 times), library 3.8.4,
  fem2d 3.2.1, io 11.1.1 and vcs 3.1.12.

## [3.20.1] - 2026-12-29

### Changed

- `field2d_rac_sweep` and `field2d_extract_rl` with template custom solve their frequencies, coils and
  L(I) curves side by side. The results do not change.
- Pin jouleon-core 3.13.1, jouleon-library 3.8.3, jouleon-fem2d 3.2.0, jouleon-io 11.1.0 and jouleon-vcs 3.1.11.

## [3.20.0] - 2026-12-28

### Added

- Tool `circuit_losses`: losses and junction temperatures of the own circuit of a project, in the steady state
  or over time (jouleon/jouleon#421), with the heat sink of the project or a drawn thermal network
  (jouleon/jouleon#422).
- Tool `nonlinear_characteristic`: inductor that saturates, from core, turns and gap, data sheet values or a
  curve (jouleon/jouleon#423), and capacitor whose capacitance depends on the voltage (jouleon/jouleon#424).
- `transient_simulate`, `schematic_create`: `saturation` of an inductor and `bias` of a capacitor.
- `load_profile_simulate`: load profile of an own circuit with `circuit_channels`.
- The result of `app_calculate` has the peak junction temperature, the heat sink and the drawn thermal network;
  `app_plot` knows the temperature `T(M1)` and the loss `P(M1)`.

### Changed

- The type `ProjectDocument` in the API is that of jouleon-io 11 (project format 20).
- Pin jouleon-core 3.13.0, jouleon-library 3.8.2, jouleon-fem2d 3.1.4, jouleon-io 11.0.0 and jouleon-vcs 3.1.10.

## [3.19.0] - 2026-12-28

### Added

- `tools::cancellable`: another thread can stop a running tool call (jouleon/jouleon-mcp#23).

### Fixed

- A misspelled argument, an unknown one and one of a wrong type are errors; the tools calculated with their
  defaults before. The message names the closest argument. `null` counts as not given (#24).

### Changed

- Pin jouleon-fem2d 3.1.3, jouleon-io 10.0.2 and jouleon-vcs 3.1.9.

## [3.18.0] - 2026-12-28

### Added

- Tool `radiated_emission`: `circuit` takes the current of a source from the circuit of the project, up to
  300 MHz (jouleon/jouleon#453). The result then has `calculated_current` and `average_field`.

### Changed

- The type `ProjectDocument` in the API is that of jouleon-io 10 (project format 19).
- Pin jouleon-core 3.12.0, jouleon-library 3.8.1, jouleon-fem2d 3.1.2, jouleon-io 10.0.0 and
  jouleon-vcs 3.1.8.

## [3.17.0] - 2026-12-28

### Added

- Tool `radiated_emission` (jouleon/jouleon#453): estimate of the field strength of cables and small loops
  at 1 m, 3 m and 10 m from 30 MHz to 300 MHz, the allowed current up to a limit and, with a given
  current, the margins.

### Changed

- The type `ProjectDocument` in the API is that of jouleon-io 9 (project format 18).
- Pin jouleon-core 3.11.0, jouleon-library 3.8.0, jouleon-fem2d 3.1.1, jouleon-io 9.0.0 and
  jouleon-vcs 3.1.7.

## [3.16.0] - 2026-12-28

### Added

- Tool `signal_analysis` (jouleon/jouleon#419, #420, #449): harmonics, THD, active, reactive and
  apparent power and power factor of a run, and the harmonics of a mains current next to the limits of
  IEC 61000-3-2 and IEC 61000-3-12.
- Tool `field2d_stray_field` (jouleon/jouleon#450): flux density over the distance from conductors and
  coils, and the voltage that they induce in a loop.
- `conducted_emission` calculates sine PWM, PFC and mains rectifiers and gives the readings of a
  receiver for each detector (jouleon/jouleon#448).
- `field2d_field_map` gives the flux density of eddy-current models, and the template `busbar_pair`.

### Changed

- The type `ProjectDocument` in the API is that of jouleon-io 8 (project format 17).
- Pin jouleon-core 3.10.0, jouleon-library 3.7.0, jouleon-fem2d 3.1.0, jouleon-io 8.0.0 and
  jouleon-vcs 3.1.6.

## [3.15.0] - 2026-12-28

### Added

- Tool `emc_filter_response` (jouleon/jouleon#442): insertion loss, output impedance, resonances and
  stability margin of the EMC filter drawn in a schematic.
- Tool `emc_filter_design` (jouleon/jouleon#444): designs an EMC filter for the limits, draws it into the
  schematic and calculates the disturbance voltage again with the same edges.
- Tool `emc_trade_off` (jouleon/jouleon#446): disturbance against losses over gate resistance and
  switching frequency, with the Pareto front.
- `conducted_emission`: IGBTs with real edges (`igbt`, `igbts`), `r_th` and `t_ambient` for the junction
  temperatures, losses of passive parts (`passives`), the parasitics `r_par` and `c_winding`; the
  result has the losses of the devices and the passive parts, the input power and their share of it
  (jouleon/jouleon#443, #445, #447).

### Changed

- The type `ProjectDocument` in the API is that of jouleon-io 7 (project format 17).
- Pin jouleon-core 3.9.0, jouleon-library 3.6.0, jouleon-fem2d 3.0.10, jouleon-io 7.0.0 and
  jouleon-vcs 3.1.5.

## [3.14.0] - 2026-12-27

### Added

- Tool `conducted_emission` (jouleon/jouleon#438): disturbance voltage of a drawn converter at an
  artificial network from 150 kHz to 30 MHz, with common and differential mode, margins to limits
  and notes on what the result lacks. It can insert the network and add parasitics, and it uses the
  open project if there is one. It never says that a limit is met.
- View `emc` in `APP_VIEWS`: the assistant can open the EMC page of the app. The array has 16 entries
  instead of 15.

### Changed

- Pin jouleon-core 3.8.0, jouleon-library 3.5.0, jouleon-io 6.0.0 (project format 16) and
  jouleon-vcs 3.1.4. The type `ProjectDocument` in the API is that of jouleon-io 6.

## [3.13.1] - 2026-12-27

### Security

- Tools that open a file or folder (`import_plecs_model`, `workspace_changes_since_tag`) refuse paths of
  other computers in every spelling that Windows accepts.
- The cloud backend of `jouleon-llm` does not follow redirects: the API key goes only to the
  configured address.
- `transient_simulate` and `schematic_simulate` refuse a run that would need more than 1 GiB for its
  waveforms (jouleon-core 3.7.0), more than 1000 probes, or `max_points` times probes above
  4 million. Probes are evaluated one after the other and need less memory.

### Changed

- Pin jouleon-core 3.7.0, jouleon-library 3.4.2, jouleon-fem2d 3.0.8, jouleon-io 5.1.1 and
  jouleon-vcs 3.1.3.

## [3.13.0] - 2026-12-27

### Added

- Tool `schematic_create`: a new circuit, given as the `circuit` object of `transient_simulate` or as
  SPICE text, becomes a placed and wired schematic with voltage probes. Before, a new schematic
  could only come from SPICE text through `schematic_to_netlist`, without probes and without a
  MOSFET with body diode. It saves nothing.

## [3.12.0] - 2026-12-26

### Added

- Tool `propose_schematic`: a circuit read from a picture (parts with boxes, writing, nets) becomes
  an unconfirmed schematic with values in SI units, open questions and the converters it matches
  (jouleon/jouleon#408, jouleon/jouleon#410). It saves nothing and fills in nothing.
- `sketch::read_sketch`: reads the photo of a hand-drawn circuit with a backend that sees pictures.
- `LlmBackend::reads_pictures`, `LlmBackend::next_turn_with_picture` (default: not supported) and
  `Picture`; implemented by the cloud backend and, with `PromptedBackend::with_pictures`, by a
  prompted one.

### Changed

- Requires `jouleon-io` 5.1.0 and `jouleon-vcs` 3.1.2. `jouleon-llm` with the feature `cloud` uses
  `base64` (MIT OR Apache-2.0) to send a picture.

## [3.11.1] - 2026-12-25

### Changed

- Pin jouleon-core 3.6.1 and the building blocks above it: `full_bridge_losses` calculates with a large
  leakage inductance that it refused before. No code change.

## [3.11.0] - 2026-12-25

### Added

- `evaluate_project` returns `capacitor` (RMS current, ESR loss, output voltage ripple) of the
  output capacitor and the inductor of the half bridge, boost, full bridge and push-pull
  (jouleon/jouleon#398, jouleon/jouleon#399). The app actions return `capacitor_i_rms_a` and
  `capacitor_loss_w`.
- `magnetics_design`: excitation `boost` (the input inductor of a boost converter), and the project
  form for every topology with a filter inductor.
- The real magnetic materials and cores of jouleon-library 3.4.0 in `magnetics_design` and
  `magnetics_losses`. In these tools (not in the project form) an unknown id returns the ids of
  the library. `magnetics_design` returns the library's descriptions of core and material.

### Changed

- Requires `jouleon-core` 3.6.0, `jouleon-library` 3.4.0 and `jouleon-io` 5.0.0 (project format 15).

## [3.10.1] - 2026-12-25

### Changed

- Pin jouleon-io 4.3.2 and jouleon-vcs 3.0.11: the template schematics show the output capacitor
  of the project. No code change.

## [3.10.0] - 2026-12-24

### Added

- The MOSFETs G3R40MT12K and G3F25MT06K of jouleon-library 3.3.0 in all tools with library parts.
  `double_pulse_test` and `switching_edge` name the limits of such a record in their notes.

### Changed

- Requires `jouleon-library` 3.3.0 and `jouleon-io` 4.3.1.

## [3.9.0] - 2026-12-24

### Added

- Tool `double_pulse_test`: E_on, E_off, E_rec, slopes, peaks and loss of a MOSFET in a half bridge
  with a real device model, from datasheet values or a built-in example.
- Tool `switching_edge`: lists the edges of a schematic run and calculates one of them again with
  real MOSFETs. Both tools are not in the compact set.
- The assistant can open the app view of the switching edge.

### Changed

- Requires `jouleon-core` 3.5.0, `jouleon-library` 3.2.0 and `jouleon-io` 4.3.0.

## [3.8.0] - 2026-12-24

### Added

- Tool `import_plecs_model`: reads a PLECS thermal model of a MOSFET (local file or its XML text)
  and gives E_on, E_off, R_DS(on), the body diode and R_th,jc at an operating point, the loss
  tables and a library record. The record says that no person has checked it; nothing is saved.
  Not in the compact set.

### Changed

- Requires `jouleon-core` 3.4.0 and `jouleon-io` 4.2.0.

## [3.7.0] - 2026-12-24

### Added

- Tool `controller_design`: gains of a digital PI or PID voltage controller for a buck or boost
  converter from V_in, V_out, load, L, C, resistances, f_sw, sampling period and computation delay,
  with phase margin, gain margin and the predicted answer to a load step; or these figures for
  given gains. Its `changes` go unchanged into `app_change_project`. Also in the
  compact set, there without the check of given gains and the times. For the own circuit that is
  open it takes the sampling period and the delay of its controller when they are omitted. A load
  resistance given as the winding resistance `r_l` is an error.
- Results of a run with a controller (`schematic_simulate`, `app_calculate`,
  `app_change_project`) have `steps`: overshoot, undershoot, settling time and remaining error
  after the start and after each load or source step.
- The summary of the open project in the system prompt has the element values of an own circuit and
  the settings of its controller (not the script), so that the assistant can design for them.
- When a model is about to answer with a controller design that it did not put into the open
  circuit, the assistant loop asks it once to call `app_change_project` (which still needs the
  user's consent).

### Changed

- Pin jouleon-io 4.1.0, jouleon-core 3.3.0, jouleon-fem2d 3.0.3, jouleon-library 3.1.3 and
  jouleon-vcs 3.0.7.

## [3.6.0] - 2026-12-23

### Added

- `schematic_simulate` takes a `controller`: a Rhai script that reads voltages and currents once per
  sampling period and sets duty cycles (closed loop). The result has its samples.
- The assistant can put a digital controller into an own circuit and write its script
  (`app_change_project` with `controller`, `controller.script`, …). `app_calculate` returns first,
  last, smallest and largest value of the controller's signals.

### Changed

- Pin jouleon-io 4.0.0 (project format version 14), jouleon-core 3.2.0, jouleon-fem2d 3.0.2,
  jouleon-library 3.1.2 and jouleon-vcs 3.0.6.

## [3.5.1] - 2026-12-23

### Fixed

- Typed commands refuse a number whose digits may be grouped by thousands (`f_sw 200.000`,
  `1,000,000`) and say how to write it. `200.000` was read as 200 Hz.
- In a small context window (`Assistant::fit_context`) older turns and tool results are shortened
  before every model turn, so that the prompt, the reply and their frames stay inside the window.
  A second question or several tool calls could exceed the limit of Gemini Nano.
- A new project from a template with other values than the defaults is named after its kind
  (`Buck`), not after the default values (`Buck 48→12 V, 20 A`).

### Changed

- Pin jouleon-io 3.2.2 (junction resistance of an exchanged B6 part, checks of typed values) and
  jouleon-vcs 3.0.5.

## [3.5.0] - 2026-12-23

### Added

- `Assistant::fit_context` for models with a small context window (jouleon/jouleon#384). Gemini
  Nano accepts about 4 000 tokens on many phones, and the compact tool set alone needs about
  7 000. Below `SMALL_CONTEXT_TOKENS` the model gets the app actions and `SMALL_CONTEXT_TOOLS`,
  with shorter tool results, replies and history.

## [3.4.0] - 2026-12-23

### Added

- `app_actions::change_document`: `jouleon_io::apply_edits` with an error text that names every
  change that cannot be made, not only the first one.

### Changed

- `app_new_project` lists the parameter keys of every template. In the evaluation Qwen2.5 7B used
  the keys of the buck (`v_in`, `high_side`) for a B6 inverter and could not correct itself. The
  tool and its error text also say to leave out what the user did not name.
- With an app, `project` of the project tools is optional also while no project is open. The tool
  list stays the same when the first project opens, so a local model does not evaluate it again.
- `app_new_project` takes a netlist also with a template (without values) next to it, and a netlist
  without a title line keeps its first element instead of losing it as the title.
- Pin jouleon-io 3.2.1 and jouleon-vcs 3.0.4. A new B6 calculates in the analytic mode.

## [3.3.0] - 2026-12-22

### Added

- App actions (`app_actions`, jouleon/jouleon#380): seven tools with which the assistant operates
  the app (`app_open_view`, `app_calculate`, `app_plot`, `app_new_project`, `app_open_project`,
  `app_change_project`, `app_undo`). The app runs them through the trait `AppHost` and answers with
  what happened; `HeadlessApp` is a host without a user interface for tests and the evaluation.
  They are offered only to an assistant that has a host: MCP, Python and `tools::specs` are
  unchanged. No action writes, deletes or publishes a file or changes a setting.
- Typed commands (`commands`, jouleon/jouleon#382): `parse` reads lines such as `f_sw 400k` or
  `/new buck v_in=48` in English and German into the same actions without a model, `complete`
  offers how a line can go on.
- Conversations can be continued: the assistant takes earlier questions, answers and tool results
  back, and shortens a history that no longer fits the context of a local model.
- Evaluation prompts for the actions (`eval_app`, `tests/assistant/prompts_app.json`,
  jouleon/jouleon#383).

### Changed

- The prompt of local models puts the summary of the open project after the tool list
  (`context::split_project_summary`), so that a changed project no longer makes llama.cpp evaluate
  the whole tool list again.
- Pin jouleon-io 3.2.0 and jouleon-vcs 3.0.3.

## [3.2.1] - 2026-12-22

### Changed

- Pin jouleon-vcs 3.0.2 (safer pull), so that every repository above links one jouleon-vcs. No
  code change.

## [3.2.0] - 2026-12-21

### Added

- Tool `lc_from_parameters`: inductance or capacitance from physical parameters through
  `jouleon_core::passives` (core 3.1.0, jouleon/jouleon-core#4): winding on a gapped core
  (A_e, l_e, μ_r, air gap, optional fringing; turns or gap for a target L), A_L·N², round wire,
  wire pair, coaxial line, microstrip, plate/MLCC capacitor, DC-bias derating and the ESR from
  tan δ.
- Tool `converter_filter_design`: inductance for a current ripple (or the ripple of a given L)
  and output capacitance for a voltage ripple (or the ripple of a given C) of the buck, boost,
  flyback (magnetizing inductance, CCM/DCM boundary), push-pull and full bridge, through the
  operating-point methods of `jouleon_core::topology::filter`.
- Both tools are in the compact set of small local models (Gemini Nano, GGUF), pruned to the
  core, A_L and plate models and the buck, boost and flyback filters; system prompt rule 8 names
  them. Capacitances under the keys `c_f` and `c_out_f` are shown with an SI prefix (µF) to
  small models and traced by the number guard.

### Changed

- Compact-set budget 26 500 bytes of description and schema text (was 24 000), for the two
  new tools.

## [3.1.1] - 2026-12-20

### Changed

- Pin jouleon-core 3.1.0, jouleon-fem2d 3.0.1, jouleon-library 3.1.1, jouleon-io and
  jouleon-surrogate 3.1.1 and jouleon-vcs 3.0.1, so that every repository above links one
  jouleon-core for release v3.0.0 of Jouleon. No code change.

## [3.1.0] - 2026-12-20

### Added

- Tool `workspace_changes_since_tag` (Git support G6, jouleon/jouleon#357): what changed in a
  Jouleon Git workspace since a released version (readable value changes with units, commits
  since the tag), read only, through `jouleon-vcs`. Not available on wasm32 (web demo).

### Changed

- Pins `jouleon-library` and `jouleon-io` 3.1.0 (record files, workspace module).

## [3.0.0] - 2026-12-20

### Changed

- Moved out of the Jouleon monorepo into its own repository `jouleon/jouleon-ai`, together with
  `jouleon-llm` and with the full history (multi-repo split, step R4, jouleon/jouleon#323).
  The code equals `jouleon-ai` 2.17.1 of the monorepo (main 3db38d9); the major version marks the
  new way the crate is obtained (Git tag of this repo instead of a path in the monorepo).
