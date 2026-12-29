//! A Hugging Face checkpoint read from a directory, on the optimized CPU
//! Provider.
//!
//! Naming the directory on the command line is what authorizes it: its digest
//! is then trusted. The Runtime still checks the artifact, its shapes and its
//! digests, and never sees a path or a transcript, only the messages of a turn.

use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;

use magnetar_loader_huggingface::{
    HuggingFaceChatTemplateFormatter, HuggingFaceIngestor, HuggingFaceTokenizer,
    parse_tokenizer_config,
};
use magnetar_provider_cpu::native::NativeCpuProvider;
use magnetar_runtime::model::ModelTrustStore;
use magnetar_runtime::tokenizer::{SpecialTokenKind, Tokenizer};
use magnetar_runtime::{
    ChatMessage, ChatTemplateFormatter, CliBoundaryError, ComponentDigest, ComponentTrustStore,
    EosPolicy, FinishReason, GenerationParameters, GenerationStreamEvent, InferenceApiError,
    ModelArtifactSource, ProductionGenerationRequest, ProductionLoadOptions, ProductionLoadedModel,
    ProductionModelArtifactIngestor, ProductionModelSource, PromptInput, StopConditions, TokenId,
    production_model_fixture, register_inference_component_artifact,
};

use crate::pipeline::{QWEN_COMPONENT_BYTES, QWEN_COMPONENT_MANIFEST_BYTES};

/// New tokens of an answer when `--max-tokens` gives no other limit.
pub const DEFAULT_MAX_TOKENS: usize = 512;

/// A checkpoint loaded in memory.
pub struct Checkpoint {
    model: ProductionLoadedModel,
    chat_template: Option<HuggingFaceChatTemplateFormatter>,
    /// The Runtime stops at the end tokens of the request, not of the model.
    end_tokens: Vec<TokenId>,
}

/// A finished answer.
pub struct Answer {
    pub text: String,
    /// The limit on new tokens ended it, not the model.
    pub cut: bool,
}

fn unreadable(name: &str, error: &dyn std::fmt::Display) -> CliBoundaryError {
    CliBoundaryError::CliFileReadFailed {
        reason: format!("{name}: {error}"),
    }
}

fn load_failed(reason: String) -> CliBoundaryError {
    InferenceApiError::ModelLoadingFailed { reason }.into()
}

impl Checkpoint {
    /// Loads the checkpoint in `directory`, or in the directory of the file
    /// `directory` names, such as its `config.json`.
    pub fn load(directory: &Path) -> Result<Self, CliBoundaryError> {
        let shown = directory.display().to_string();
        let found = std::fs::canonicalize(directory).map_err(|error| unreadable(&shown, &error))?;
        let directory = if found.is_dir() {
            found.as_path()
        } else {
            found.parent().unwrap_or(&found)
        };
        let source = ProductionModelSource::authorized_local_bundle(
            ModelArtifactSource::LocalPath(directory.to_path_buf()),
            directory.to_path_buf(),
        );
        let ingested = HuggingFaceIngestor::new()
            .ingest(&source)
            .map_err(|error| unreadable(&shown, &error))?;
        let manifest = ingested.manifest;

        let digest = ComponentDigest::sha256(QWEN_COMPONENT_BYTES).value;
        let component = register_inference_component_artifact(
            QWEN_COMPONENT_BYTES.to_vec(),
            QWEN_COMPONENT_MANIFEST_BYTES.to_vec(),
            &ComponentTrustStore::default().trust_digest(digest),
        )
        .map_err(|error| load_failed(error.to_string()))?;
        let family = &manifest.architecture.family;
        if !component
            .manifest
            .supported_architecture_families
            .contains(family.as_str())
        {
            return Err(load_failed(format!(
                "no bundled Model Component runs the '{family}' architecture"
            )));
        }

        let read = |name: &str| -> Result<Option<Vec<u8>>, CliBoundaryError> {
            if !directory.join(name).is_file() {
                return Ok(None);
            }
            // `resolve` refuses a file that leads out of the directory.
            let path = source
                .resolve(name)
                .map_err(|error| unreadable(name, &error))?;
            std::fs::read(path)
                .map(Some)
                .map_err(|error| unreadable(name, &error))
        };
        let tokenizer_config = read("tokenizer_config.json")?
            .map(|bytes| parse_tokenizer_config(&bytes))
            .transpose()
            .map_err(|error| unreadable("tokenizer_config.json", &error))?;
        let tokenizer = HuggingFaceTokenizer::from_bytes(
            &read("tokenizer.json")?
                .ok_or_else(|| unreadable("tokenizer.json", &"not in the checkpoint"))?,
            tokenizer_config.as_ref(),
            "tokenizer",
            manifest
                .architecture_config
                .as_ref()
                .map(|config| config.vocab_size),
        )
        .map_err(|error| unreadable("tokenizer.json", &error))?;
        // Recent checkpoints keep the template in its own file.
        let chat_template = match read("chat_template.jinja")? {
            Some(bytes) => Some(
                String::from_utf8(bytes)
                    .map_err(|error| unreadable("chat_template.jinja", &error))?,
            ),
            None => tokenizer_config.and_then(|config| config.chat_template_reference),
        };
        let chat_template = chat_template
            .map(HuggingFaceChatTemplateFormatter::new)
            .transpose()
            .map_err(|error| unreadable("chat template", &error))?;

        // A chat model often has several: the end of a turn, the end of a text.
        let mut end_tokens = Vec::new();
        if let Some(bytes) = read("generation_config.json")? {
            let config: serde_json::Value = serde_json::from_slice(&bytes)
                .map_err(|error| unreadable("generation_config.json", &error))?;
            let ids = &config["eos_token_id"];
            end_tokens.extend(
                ids.as_array()
                    .map_or(std::slice::from_ref(ids), Vec::as_slice)
                    .iter()
                    .filter_map(|id| TokenId::try_from(id.as_u64()?).ok()),
            );
        }
        end_tokens.extend(
            manifest
                .architecture_config
                .as_ref()
                .and_then(|config| config.eos_token_id),
        );
        let metadata = tokenizer.metadata();
        end_tokens.extend(
            metadata
                .special_token(SpecialTokenKind::Eos)
                .map(|token| token.id),
        );
        // The Runtime refuses a request that names a token without text.
        end_tokens.retain(|id| metadata.token_id_range.contains(*id));

        let trust = ModelTrustStore::default().trust_digest(manifest.id.digest.value.clone());
        let fixture =
            production_model_fixture(manifest, tokenizer.metadata().clone(), Arc::new(tokenizer))
                .map_err(|error| load_failed(error.to_string()))?;
        let model = ProductionLoadedModel::load_with_options(
            fixture,
            ingested.payload_source.as_ref(),
            trust,
            Arc::new(NativeCpuProvider::new()),
            Some(component.digest),
            ProductionLoadOptions::default(),
        )?;
        Ok(Self {
            model,
            chat_template,
            end_tokens,
        })
    }

    /// Whether the checkpoint can answer messages. Without a chat template it
    /// only continues a text.
    pub fn has_chat_template(&self) -> bool {
        self.chat_template.is_some()
    }

    /// Answers one message, or continues it as a text when the checkpoint has
    /// no chat template. See [`Self::answer_chat`].
    pub fn answer(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        write: &mut dyn FnMut(&str) -> std::io::Result<()>,
    ) -> Result<Answer, CliBoundaryError> {
        let prompt = if self.has_chat_template() {
            PromptInput::ChatMessages(vec![ChatMessage::new("user", prompt)])
        } else {
            PromptInput::PlainText(prompt.into())
        };
        self.generate(prompt, max_tokens, write)
    }

    /// Answers a conversation, handing each piece of text to `write` as it is
    /// produced. The generation stops when `write` fails.
    pub fn answer_chat(
        &mut self,
        messages: Vec<ChatMessage>,
        max_tokens: usize,
        write: &mut dyn FnMut(&str) -> std::io::Result<()>,
    ) -> Result<Answer, CliBoundaryError> {
        self.generate(PromptInput::ChatMessages(messages), max_tokens, write)
    }

    fn generate(
        &mut self,
        prompt: PromptInput,
        max_tokens: usize,
        write: &mut dyn FnMut(&str) -> std::io::Result<()>,
    ) -> Result<Answer, CliBoundaryError> {
        let mut written = String::new();
        let mut failed = None;
        let outcome = self.model.generate_streaming(
            ProductionGenerationRequest {
                prompt,
                parameters: GenerationParameters::greedy(),
                stop_conditions: StopConditions {
                    eos: EosPolicy {
                        eos_token_ids: self.end_tokens.clone(),
                        ..EosPolicy::default()
                    },
                    ..StopConditions::default()
                },
                max_new_tokens: Some(max_tokens),
                max_generation_millis: None,
            },
            self.chat_template
                .as_ref()
                .map(|template| template as &dyn ChatTemplateFormatter),
            &mut |event| {
                if let GenerationStreamEvent::Token {
                    text_delta: Some(text),
                    ..
                } = event
                {
                    written.push_str(&text);
                    if let Err(error) = write(&text) {
                        failed = Some(error);
                        return ControlFlow::Break(());
                    }
                }
                ControlFlow::Continue(())
            },
        )?;
        if failed.is_none() {
            // What the decoder was still holding, such as half a character.
            let rest = outcome.text.strip_prefix(&written).unwrap_or_default();
            failed = write(rest).err();
        }
        if let Some(error) = failed {
            return Err(CliBoundaryError::CliStreamInterrupted {
                reason: error.to_string(),
            });
        }
        Ok(Answer {
            text: outcome.text,
            cut: outcome.result.output.finish_reason == FinishReason::MaxNewTokens,
        })
    }

    pub fn unload(self) -> Result<(), CliBoundaryError> {
        Ok(self.model.unload()?)
    }
}
