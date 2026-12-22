# Changelog

All notable changes to `jouleon-ai` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
