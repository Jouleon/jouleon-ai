# Changelog

All notable changes to `jouleon-llm` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.11.1](https://github.com/Jouleon/jouleon-ai/compare/jouleon-llm-v3.11.0...jouleon-llm-v3.11.1) - 2026-12-25

### Other

- updated the following local packages: jouleon-ai

## [3.2.1] - 2026-12-22

### Changed

- Same version as jouleon-ai 3.2.1. No code change.

## [3.1.1] - 2026-12-20

### Changed

- Pin jouleon-core 3.1.0, jouleon-fem2d 3.0.1, jouleon-library 3.1.1, jouleon-io and
  jouleon-surrogate 3.1.1 and jouleon-vcs 3.0.1, so that every repository above links one
  jouleon-core for release v3.0.0 of Jouleon. No code change.

## [3.0.0] - 2026-12-20

### Changed

- Moved out of the Jouleon monorepo into the repository `jouleon/jouleon-ai` (folder
  `jouleon-llm/`), with the full history (multi-repo split, step R4, jouleon/jouleon#323).
  The code equals `jouleon-llm` 2.17.1 of the monorepo (main 3db38d9); the major version marks the
  new way the crate is obtained (Git tag of this repo instead of a path in the monorepo).
