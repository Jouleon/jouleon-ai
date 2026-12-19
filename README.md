# jouleon-ai

Tool definitions of Jouleon shared by the AI assistant, the MCP server and the Python bindings (one definition per tool, with JSON input schemas), the assistant loop and the LLM backend abstraction.

The AI never calculates: every number comes from a tool that calls `jouleon-core` or `jouleon-fem2d`. `tests/assistant` holds the example prompts of the assistant evaluation.

## Licence

AGPL-3.0-or-later, with a commercial licence available; see
[LICENSING.md](https://github.com/lki1354/Jouleon/blob/main/LICENSING.md).

Part of [Jouleon](https://github.com/lki1354/Jouleon), electro-thermal loss simulation for power
electronics. Units are SI throughout (V, A, W, Ω, H, F, J, s, Hz, K/W); temperatures are in °C at
the API, temperature differences in K.
