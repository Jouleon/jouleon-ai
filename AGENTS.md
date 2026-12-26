# jouleon-ai – agent notes

Owner role: `interfaces` · Full instructions: [docs/agents/implementation/interfaces.md](https://github.com/jouleon/jouleon/blob/main/docs/agents/implementation/interfaces.md)

- `tools.rs` is the single tool definition for the AI assistant and the MCP server. Names and schemas are a contract.
- Units in every numeric field description. Core errors pass through as tool errors.
- The AI never calculates; cloud backends are opt-in only; no secrets in code or tests.
- Pictures (`src/sketch.rs`, tool `propose_schematic`, jouleon/jouleon#408): the model reports what is
  drawn; it corrects, completes and decides nothing. Parts and nets are checked and the questions
  come from `jouleon_io::sketch`.
- `crates/jouleon-cli/tests/reference_cases.rs` runs all reference cases in `tests/reference/` through `tools::call` (in the umbrella crate since #319); it belongs to the verification setup, change it only with the integrator.
- This crate reads no files outside its folder. Shared test data (examples, reference cases, `jouleon-io` test files) is copied below `tests/shared/`; `scripts/test-data.sh` checks the copies (see `docs/development.md`).

Repository-wide rules: [AGENTS.md](https://github.com/jouleon/jouleon/blob/main/AGENTS.md).
