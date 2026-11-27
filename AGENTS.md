# jouleon-ai – agent notes

Owner role: `interfaces` · Full instructions: [docs/agents/implementation/interfaces.md](../../docs/agents/implementation/interfaces.md)

- `tools.rs` is the single tool definition for the AI assistant and the MCP server. Names and schemas are a contract.
- Units in every numeric field description. Core errors pass through as tool errors.
- The AI never calculates; cloud backends are opt-in only; no secrets in code or tests.
- `tests/reference_cases.rs` runs all reference cases in `tests/reference/` through `tools::call`; it belongs to the verification setup, change it only with the integrator.

Repository-wide rules: [AGENTS.md](../../AGENTS.md).
