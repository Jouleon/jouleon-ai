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
//! The llama.cpp context (KV cache) is kept between turns: a new prompt that starts with the
//! tokens already in the cache (same system prompt, conversation grown by new messages) only
//! evaluates the new suffix. The cache is dropped after any error.
//!
//! Sampling adds a mild repetition penalty, and generation stops with an error when the output
//! ends in a block of tokens repeated over and over ([`repeats_at_end`]), instead of running
//! into `max_tokens`. With [`GenerateOptions::require_tool_call`] the grammar admits only tool
//! calls and `{"no_tool": ...}` ([`protocol::grammar_for`]).

use crate::protocol;
use jouleon_ai::tools::ToolSpec;
use jouleon_ai::{ChatMessage, GenerateOptions, LlmBackend, LlmError, ModelTurn};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::OnceLock;

/// Options for loading a local model.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalOptions {
    /// Context window in tokens (prompt + generated reply). Default 12 288 (v2.12.0, #287):
    /// with 8192 the 7B eval had about no margin (the inductor prompt needed 8 387 tokens
    /// before tool results were cut to 2 000 characters, `docs/assistant/model-eval.md`);
    /// since then the compact tool set gained `optimize_design`, `load_profile_simulate` and
    /// `magnetics_design` (its description and schema text grew from 21 872 to 23 763 bytes)
    /// and tool results with warnings carry `warning_details` next to `warnings`, so they are
    /// longer before the 2 000-character cut. Measured in the v2.12.0 eval (Qwen2.5-7B,
    /// compact set, 11 prompts × 3 seeds, `docs/assistant/model-eval.md`, fourth run): the
    /// largest prompt (`prompt_tokens_max`, `LlmBackend::last_prompt_tokens`) was 7 746
    /// tokens; with the 1 024-token reply budget (`GenerateOptions::max_tokens`) 13 of 42
    /// runs needed more than 8192, and 12 288 leaves 3 518 tokens of margin. Must not exceed
    /// what the model was trained for to give useful output.
    pub n_ctx: u32,
    /// CPU threads for generation and prompt evaluation; 0 = number of available cores.
    pub n_threads: u32,
    /// Layers offloaded to the GPU (only with the `vulkan` / `metal` features); 0 = CPU only.
    /// Use a large value such as 999 to offload all layers.
    pub n_gpu_layers: u32,
    /// Tokens evaluated per batch during prompt processing. Default 512.
    pub n_batch: u32,
    /// Seed of the random sampler (used when `temperature > 0`) for turns whose
    /// [`GenerateOptions::seed`] is `None`. Default [`jouleon_ai::DEFAULT_SEED`].
    pub seed: u32,
    /// Chat template to use instead of the one in the GGUF metadata: a llama.cpp template name
    /// such as `"chatml"` or `"llama3"`, or a template string.
    pub chat_template: Option<String>,
    /// Repetition penalty of the sampler over the last 64 generated tokens (dimensionless,
    /// > 0; 1 = off). Default 1.1.
    pub repeat_penalty: f32,
    /// Stop generation with an error when the output loops (a block of up to 16 tokens
    /// repeated at least 4 times over at least 32 tokens). Default true.
    pub stop_on_loop: bool,
}

impl Default for LocalOptions {
    fn default() -> Self {
        Self {
            n_ctx: 12_288,
            n_threads: 0,
            n_gpu_layers: 0,
            n_batch: 512,
            seed: jouleon_ai::DEFAULT_SEED,
            chat_template: None,
            repeat_penalty: 1.1,
            stop_on_loop: true,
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

/// Window of the repetition penalty in tokens.
const PENALTY_LAST_N: i32 = 64;
/// [`repeats_at_end`] looks for blocks of up to this many tokens ...
const LOOP_MAX_PERIOD: usize = 16;
/// ... repeated at least this often ...
const LOOP_MIN_REPEATS: usize = 4;
/// ... covering at least this many tokens.
const LOOP_MIN_SPAN: usize = 32;

/// The persistent llama.cpp context and the tokens whose keys and values it holds (positions
/// 0..tokens.len(), sequence 0).
struct KvCache {
    ctx: LlamaContext<'static>,
    tokens: Vec<LlamaToken>,
}

/// A GGUF model run locally through llama.cpp. No data leaves the device.
pub struct LocalBackend {
    // Field order matters: `cache` borrows `*model` (see `KvCache`) and must be dropped first.
    cache: Option<KvCache>,
    model: Box<LlamaModel>,
    template: Option<LlamaChatTemplate>,
    options: LocalOptions,
    name: String,
    /// Token count of the last prompt ([`LlmBackend::last_prompt_tokens`]).
    last_prompt_tokens: Option<usize>,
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
        // Catalogue models must still have their published SHA-256 (#221).
        crate::models::verify_model_file(path).map_err(LlmError::ModelLoad)?;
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
            cache: None,
            model: Box::new(model),
            template,
            options,
            name: format!("local: {stem}"),
            last_prompt_tokens: None,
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
        let result = self.generate(messages, tools, options, on_token);
        if result.is_err() {
            // The cache may hold tokens that `cache.tokens` does not list; start fresh next time.
            self.cache = None;
        }
        result
    }

    fn last_prompt_tokens(&self) -> Option<usize> {
        self.last_prompt_tokens
    }
}

impl LocalBackend {
    /// Creates the persistent context on first use.
    fn ensure_cache(&mut self) -> Result<(), LlmError> {
        if self.cache.is_none() {
            let backend = llama_backend()?;
            let n_batch = self.options.n_batch.max(1);
            let threads = self.threads();
            let ctx_params = LlamaContextParams::default()
                .with_n_ctx(NonZeroU32::new(self.options.n_ctx))
                .with_n_batch(n_batch)
                .with_n_ubatch(n_batch)
                .with_n_threads(threads)
                .with_n_threads_batch(threads);
            let ctx = self
                .model
                .new_context(backend, ctx_params)
                .map_err(|e| LlmError::Backend(format!("cannot create context: {e}")))?;
            // SAFETY: the context refers to the model only through a raw pointer (its lifetime
            // parameter is a PhantomData). The model is boxed, so its address is stable, it is
            // never replaced, and the `cache` field is declared before `model`, so the context
            // is dropped before the model.
            let ctx: LlamaContext<'static> = unsafe { std::mem::transmute(ctx) };
            self.cache = Some(KvCache {
                ctx,
                tokens: Vec::new(),
            });
        }
        Ok(())
    }

    fn generate(
        &mut self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        options: &GenerateOptions,
        on_token: &mut dyn FnMut(&str) -> bool,
    ) -> Result<ModelTurn, LlmError> {
        let prompt = self.prompt(messages, tools);
        let tokens = self.model.vocab().tokenize(prompt.as_bytes(), true, true);
        self.last_prompt_tokens = Some(tokens.len());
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

        let grammar = protocol::grammar_for(tools, options.require_tool_call);
        let grammar = LlamaSampler::grammar(&self.model, &grammar, "root")
            .map_err(|e| LlmError::Backend(format!("tool grammar rejected by llama.cpp: {e}")))?;
        let penalties = LlamaSampler::penalties(
            self.model.n_vocab(),
            PENALTY_LAST_N,
            if self.options.repeat_penalty > 0.0 {
                self.options.repeat_penalty
            } else {
                1.0
            },
            0.0,
            0.0,
        );
        let mut sampler = if options.temperature <= 0.0 {
            LlamaSampler::chain_simple([penalties, grammar, LlamaSampler::greedy()])
        } else {
            LlamaSampler::chain_simple([
                penalties,
                grammar,
                LlamaSampler::top_k(40),
                LlamaSampler::top_p(0.95, 1),
                LlamaSampler::temp(options.temperature),
                LlamaSampler::dist(options.seed.unwrap_or(self.options.seed)),
            ])
        };
        let n_batch = self.options.n_batch.max(1) as usize;

        // Reuse the cached prefix; at least the last prompt token is evaluated again so that
        // its logits are available.
        self.ensure_cache()?;
        let model = &*self.model;
        let Some(cache) = self.cache.as_mut() else {
            return Err(LlmError::Backend("no llama.cpp context".into()));
        };
        let mut keep = common_prefix(&cache.tokens, &tokens).min(tokens.len() - 1);
        if keep < cache.tokens.len() {
            let removed = u32::try_from(keep)
                .ok()
                .and_then(|p0| cache.ctx.clear_kv_cache_seq(Some(0), Some(p0), None).ok())
                .unwrap_or(false);
            if !removed {
                cache.ctx.clear_kv_cache();
                keep = 0;
            }
            cache.tokens.truncate(keep);
        }

        // Prompt evaluation in batches; logits only for the last prompt token.
        let mut batch = LlamaBatch::new(n_batch, 1);
        let last = tokens.len() - 1;
        for chunk_start in (keep..tokens.len()).step_by(n_batch) {
            let chunk_end = (chunk_start + n_batch).min(tokens.len());
            batch.clear();
            for (i, &t) in tokens.iter().enumerate().take(chunk_end).skip(chunk_start) {
                batch
                    .add(t, i as i32, &[0], i == last)
                    .map_err(|e| LlmError::Backend(e.to_string()))?;
            }
            cache
                .ctx
                .decode(&mut batch)
                .map_err(|e| LlmError::Backend(format!("prompt evaluation failed: {e}")))?;
            cache
                .tokens
                .extend_from_slice(&tokens[chunk_start..chunk_end]);
        }

        let vocab = model.vocab();
        let mut stream = protocol::AnswerStream::new();
        let mut pending: Vec<u8> = Vec::new();
        let mut generated: Vec<LlamaToken> = Vec::new();
        let mut finished = false;
        for pos in (tokens.len() as i32..).take(max_tokens) {
            let token = sampler.sample(&cache.ctx, -1);
            if vocab.is_eog(token) {
                finished = true;
                break;
            }
            generated.push(token);
            pending.extend(vocab.token_to_piece(token, false, None));
            let piece = take_utf8(&mut pending);
            if !piece.is_empty() {
                let visible = stream.push(&piece);
                if !visible.is_empty() && !on_token(&visible) {
                    return Err(LlmError::Cancelled);
                }
            }
            if self.options.stop_on_loop
                && repeats_at_end(&generated, LOOP_MAX_PERIOD, LOOP_MIN_REPEATS, LOOP_MIN_SPAN)
            {
                return Err(LlmError::Backend(format!(
                    "model output stopped: it repeats itself: {}",
                    stream.text()
                )));
            }
            batch.clear();
            batch
                .add(token, pos, &[0], true)
                .map_err(|e| LlmError::Backend(e.to_string()))?;
            cache
                .ctx
                .decode(&mut batch)
                .map_err(|e| LlmError::Backend(format!("generation failed: {e}")))?;
            cache.tokens.push(token);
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

/// Length of the common prefix of `a` and `b`.
fn common_prefix<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// True if `tokens` ends with one block of `p` tokens (1 <= p <= `max_period`) repeated at least
/// `min_repeats` times back to back, and the repetition covers at least `min_span` tokens. Used
/// to stop a model that is stuck in a loop.
fn repeats_at_end<T: PartialEq>(
    tokens: &[T],
    max_period: usize,
    min_repeats: usize,
    min_span: usize,
) -> bool {
    let n = tokens.len();
    (1..=max_period).any(|p| {
        let repeats = min_repeats.max(min_span.div_ceil(p));
        let span = p * repeats;
        span <= n && (n - span..n - p).all(|i| tokens[i] == tokens[i + p])
    })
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
    use super::{common_prefix, repeats_at_end, take_utf8};

    #[test]
    fn loop_detection() {
        // "100 ms, " as 4 tokens, repeated 8 times = 32 tokens: a loop.
        let mut t: Vec<u32> = vec![9, 8, 7];
        for _ in 0..8 {
            t.extend([1, 2, 3, 4]);
        }
        assert!(repeats_at_end(&t, 16, 4, 32));
        // 7 repeats = 28 tokens: below the span.
        assert!(!repeats_at_end(&t[4..], 16, 4, 32));
        // A long run of one token (period 1) needs 32 of them.
        let zeros = vec![0u32; 31];
        assert!(!repeats_at_end(&zeros, 16, 4, 32));
        assert!(repeats_at_end(&[zeros, vec![0]].concat(), 16, 4, 32));
        // Varied text is not a loop.
        let varied: Vec<u32> = (0..200).map(|i| (i * 7919) % 101).collect();
        assert!(!repeats_at_end(&varied, 16, 4, 32));
        // Period longer than max_period is not detected.
        let mut long = Vec::new();
        for _ in 0..4 {
            long.extend(0u32..20);
        }
        assert!(!repeats_at_end(&long, 16, 4, 32));
        assert!(repeats_at_end(&long, 20, 4, 32));
        assert!(!repeats_at_end::<u32>(&[], 16, 4, 32));
    }

    #[test]
    fn prefix_length() {
        assert_eq!(common_prefix(&[1, 2, 3], &[1, 2, 4, 5]), 2);
        assert_eq!(common_prefix(&[1, 2], &[1, 2, 3]), 2);
        assert_eq!(common_prefix::<u8>(&[], &[1]), 0);
    }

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
