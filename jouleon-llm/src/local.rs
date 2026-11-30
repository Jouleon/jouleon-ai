//! Local GGUF models through llama.cpp (feature `local`).
//!
//! The conversation is flattened with [`protocol::render_conversation`] and formatted with the
//! chat template from the GGUF metadata (llama.cpp's built-in template engine, which recognises
//! the common templates such as ChatML, Llama 3, Mistral, Gemma, Phi). If the model has no
//! template or llama.cpp does not recognise it, ChatML is used.
//!
//! Sampling is constrained by [`protocol::grammar`], so every reply is exactly one
//! `{"tool": ...}` or `{"answer": ...}` object. Answer text is streamed through `on_token` while
//! it is generated ([`protocol::AnswerStream`] decodes it incrementally from the JSON); tool
//! calls are not streamed.
//!
//! Each [`LocalBackend::next_turn`] creates a fresh llama.cpp context (KV cache) and evaluates
//! the whole prompt; prompt caching across turns is a possible later optimisation.

use crate::protocol;
use jouleon_ai::tools::ToolSpec;
use jouleon_ai::{ChatMessage, GenerateOptions, LlmBackend, LlmError, ModelTurn};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::OnceLock;

/// Options for loading a local model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalOptions {
    /// Context window in tokens (prompt + generated reply). Default 8192. Must not exceed what
    /// the model was trained for to give useful output.
    pub n_ctx: u32,
    /// CPU threads for generation and prompt evaluation; 0 = number of available cores.
    pub n_threads: u32,
    /// Layers offloaded to the GPU (only with the `vulkan` / `metal` features); 0 = CPU only.
    /// Use a large value such as 999 to offload all layers.
    pub n_gpu_layers: u32,
    /// Tokens evaluated per batch during prompt processing. Default 512.
    pub n_batch: u32,
    /// Seed of the random sampler (used when `temperature > 0`).
    pub seed: u32,
    /// Chat template to use instead of the one in the GGUF metadata: a llama.cpp template name
    /// such as `"chatml"` or `"llama3"`, or a template string.
    pub chat_template: Option<String>,
}

impl Default for LocalOptions {
    fn default() -> Self {
        Self {
            n_ctx: 8192,
            n_threads: 0,
            n_gpu_layers: 0,
            n_batch: 512,
            seed: 0x4A4F_554C,
            chat_template: None,
        }
    }
}

/// The llama.cpp backend may be initialised only once per process.
fn llama_backend() -> Result<&'static LlamaBackend, LlmError> {
    static BACKEND: OnceLock<Result<LlamaBackend, String>> = OnceLock::new();
    BACKEND
        .get_or_init(|| {
            let mut b = LlamaBackend::init().map_err(|e| e.to_string())?;
            // llama.cpp logs every load step to stderr; the app shows errors itself.
            b.void_logs();
            Ok(b)
        })
        .as_ref()
        .map_err(|e| LlmError::ModelLoad(format!("llama.cpp backend: {e}")))
}

/// A GGUF model run locally through llama.cpp. No data leaves the device.
pub struct LocalBackend {
    model: LlamaModel,
    template: Option<LlamaChatTemplate>,
    options: LocalOptions,
    name: String,
}

impl std::fmt::Debug for LocalBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalBackend")
            .field("name", &self.name)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl LocalBackend {
    /// Loads a GGUF model file.
    ///
    /// Errors: [`LlmError::ModelLoad`] if the file is missing, not a GGUF model llama.cpp can
    /// read, or does not fit into memory.
    pub fn load(path: impl AsRef<Path>, options: LocalOptions) -> Result<Self, LlmError> {
        let path = path.as_ref();
        if !path.is_file() {
            return Err(LlmError::ModelLoad(format!(
                "file not found: {}",
                path.display()
            )));
        }
        if options.n_ctx == 0 {
            return Err(LlmError::ModelLoad("n_ctx must be > 0".into()));
        }
        let backend = llama_backend()?;
        let params = LlamaModelParams::default().with_n_gpu_layers(options.n_gpu_layers);
        let model = LlamaModel::load_from_file(backend, path, &params)
            .map_err(|e| LlmError::ModelLoad(format!("{}: {e}", path.display())))?;
        let template = match &options.chat_template {
            Some(t) => Some(
                LlamaChatTemplate::new(t)
                    .map_err(|e| LlmError::ModelLoad(format!("invalid chat template: {e}")))?,
            ),
            None => model.chat_template(None).ok(),
        };
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model".into());
        Ok(Self {
            model,
            template,
            options,
            name: format!("local: {stem}"),
        })
    }

    /// Context window in tokens.
    pub fn n_ctx(&self) -> u32 {
        self.options.n_ctx
    }

    /// The prompt for `messages` as the model sees it (chat template applied, assistant turn
    /// opened).
    pub fn prompt(&self, messages: &[ChatMessage], tools: &[ToolSpec]) -> String {
        let flat = protocol::render_conversation(messages, tools);
        if let Some(t) = &self.template {
            let chat: Result<Vec<LlamaChatMessage>, _> = flat
                .iter()
                .map(|m| LlamaChatMessage::new(m.role.into(), m.content.replace('\0', "")))
                .collect();
            if let Ok(chat) = chat {
                if let Ok(p) = self.model.apply_chat_template(t, &chat, true) {
                    return p;
                }
            }
        }
        protocol::render_chatml(&flat)
    }

    /// Number of tokens of `text` with this model's tokenizer.
    pub fn count_tokens(&self, text: &str) -> usize {
        self.model
            .vocab()
            .tokenize(text.as_bytes(), true, true)
            .len()
    }

    fn threads(&self) -> i32 {
        let n = match self.options.n_threads {
            0 => std::thread::available_parallelism().map_or(4, |n| n.get()),
            n => n as usize,
        };
        i32::try_from(n).unwrap_or(4)
    }
}

impl LlmBackend for LocalBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn is_local(&self) -> bool {
        true
    }

    fn next_turn(
        &mut self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        options: &GenerateOptions,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<ModelTurn, LlmError> {
        let backend = llama_backend()?;
        let prompt = self.prompt(messages, tools);
        let vocab = self.model.vocab();
        let tokens = vocab.tokenize(prompt.as_bytes(), true, true);
        let n_ctx = self.options.n_ctx as usize;
        let max_tokens = options.max_tokens as usize;
        let needed = tokens.len() + max_tokens;
        if tokens.is_empty() {
            return Err(LlmError::Backend("empty prompt".into()));
        }
        if needed > n_ctx {
            return Err(LlmError::ContextOverflow {
                needed_tokens: needed,
                n_ctx,
            });
        }

        let n_batch = self.options.n_batch.max(1);
        let threads = self.threads();
        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(self.options.n_ctx))
            .with_n_batch(n_batch)
            .with_n_ubatch(n_batch)
            .with_n_threads(threads)
            .with_n_threads_batch(threads);
        let mut ctx = self
            .model
            .new_context(backend, ctx_params)
            .map_err(|e| LlmError::Backend(format!("cannot create context: {e}")))?;

        let grammar = protocol::grammar(tools);
        let grammar = LlamaSampler::grammar(&self.model, &grammar, "root")
            .map_err(|e| LlmError::Backend(format!("tool grammar rejected by llama.cpp: {e}")))?;
        let mut sampler = if options.temperature <= 0.0 {
            LlamaSampler::chain_simple([grammar, LlamaSampler::greedy()])
        } else {
            LlamaSampler::chain_simple([
                grammar,
                LlamaSampler::top_k(40),
                LlamaSampler::top_p(0.95, 1),
                LlamaSampler::temp(options.temperature),
                LlamaSampler::dist(self.options.seed),
            ])
        };

        // Prompt evaluation in batches; logits only for the last prompt token.
        let mut batch = LlamaBatch::new(n_batch as usize, 1);
        let last = tokens.len() - 1;
        for (chunk_no, chunk) in tokens.chunks(n_batch as usize).enumerate() {
            batch.clear();
            for (j, &t) in chunk.iter().enumerate() {
                let i = chunk_no * n_batch as usize + j;
                batch
                    .add(t, i as i32, &[0], i == last)
                    .map_err(|e| LlmError::Backend(e.to_string()))?;
            }
            ctx.decode(&mut batch)
                .map_err(|e| LlmError::Backend(format!("prompt evaluation failed: {e}")))?;
        }

        let mut stream = protocol::AnswerStream::new();
        let mut pending: Vec<u8> = Vec::new();
        let mut finished = false;
        for pos in (tokens.len() as i32..).take(max_tokens) {
            let token = sampler.sample(&ctx, -1);
            if vocab.is_eog(token) {
                finished = true;
                break;
            }
            pending.extend(vocab.token_to_piece(token, false, None));
            let piece = take_utf8(&mut pending);
            if !piece.is_empty() {
                let visible = stream.push(&piece);
                if !visible.is_empty() && !on_token(&visible) {
                    return Err(LlmError::Cancelled);
                }
            }
            batch.clear();
            batch
                .add(token, pos, &[0], true)
                .map_err(|e| LlmError::Backend(e.to_string()))?;
            ctx.decode(&mut batch)
                .map_err(|e| LlmError::Backend(format!("generation failed: {e}")))?;
        }
        if !finished {
            return Err(LlmError::Backend(format!(
                "model reply truncated after {max_tokens} tokens (raise max_tokens): {}",
                stream.text()
            )));
        }
        protocol::parse_turn(stream.text(), protocol::tool_calls_so_far(messages) + 1)
            .map_err(LlmError::Backend)
    }
}

/// Removes the decodable prefix of `bytes` and returns it as text. Invalid sequences become
/// U+FFFD; an incomplete multi-byte character at the end stays in `bytes` for the next token.
fn take_utf8(bytes: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(bytes) {
            Ok(s) => {
                out.push_str(s);
                bytes.clear();
                return out;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                out.push_str(&String::from_utf8_lossy(&bytes[..valid]));
                match e.error_len() {
                    Some(n) => {
                        out.push('\u{FFFD}');
                        bytes.drain(..valid + n);
                    }
                    None => {
                        bytes.drain(..valid);
                        return out;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::take_utf8;

    #[test]
    fn utf8_assembly_across_tokens() {
        let mut b = "a°".as_bytes()[..2].to_vec(); // 'a' + first byte of '°'
        assert_eq!(take_utf8(&mut b), "a");
        assert_eq!(b.len(), 1);
        b.push("°".as_bytes()[1]);
        assert_eq!(take_utf8(&mut b), "°");
        assert!(b.is_empty());
        let mut b = vec![b'x', 0x80, b'y'];
        assert_eq!(take_utf8(&mut b), "x\u{FFFD}y");
    }
}
