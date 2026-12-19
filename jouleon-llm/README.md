# jouleon-llm

Language model backends for the Jouleon assistant: a local llama.cpp backend for GGUF models (feature `local`) and an opt-in cloud backend (feature `cloud`).

Without features the crate only provides the shared types.

## Licence

AGPL-3.0-or-later, with a commercial licence available; see
[LICENSING.md](https://github.com/jouleon/jouleon/blob/main/LICENSING.md).

Part of [Jouleon](https://github.com/jouleon/jouleon), electro-thermal loss simulation for power
electronics. Units are SI throughout (V, A, W, Ω, H, F, J, s, Hz, K/W); temperatures are in °C at
the API, temperature differences in K.
