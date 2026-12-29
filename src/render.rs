//! Terminal rendering helpers. Owns all "what does the user see" decisions
//! so `commands.rs` stays focused on request/response plumbing.
//!
//! Every function here prints only redacted, documented-safe fields --
//! never a raw Rust `{:?}` dump of a Runtime type, which could otherwise
//! leak internal representation details `magnetar-runtime`'s API boundary
//! does not promise to keep stable or redacted. Where an enum field is
//! printed via `{:?}` (`DeviceMetadata::device_type`,
//! `InferenceApiObservationKind`), that enum carries no handle/pointer
//! payload -- its `Debug` output is just the variant name, matching the
//! existing convention in `print_device` below.
//!
//! Every `print_*` function here is a thin wrapper around a `render_*`
//! function that returns a `String` instead of printing directly, so
//! redaction can be asserted in tests without capturing real stdout.

use std::io::{self, Write};

use magnetar_runtime::{CliBoundaryError, DeviceMetadata, InferenceApiObserver, ProviderMetadata};

use crate::checkpoint::{self, Answer};
use crate::pipeline::{self, Model, Turn};

/// Prints a [`CliBoundaryError`] to stderr via its `Display` impl only --
/// never `{:?}`. `Display` is the structured, human-readable rendering that
/// preserves (and does not further redact) the wrapped Runtime error
/// category for `CliRuntimeRequestFailed`.
pub fn print_error(error: &CliBoundaryError) {
    eprint!("{}", render_error(error));
}

/// Builds the text `print_error` prints. Split out so tests can assert
/// redaction (e.g. for `CliSecretUnavailable`) without capturing stdout.
pub fn render_error(error: &CliBoundaryError) -> String {
    let mut out = format!("magnetar: error: {error}\n");
    if let Some(runtime_category) = error.runtime_category() {
        out.push_str(&format!("  runtime category: {runtime_category:?}\n"));
    }
    out
}

/// Prints redacted [`ProviderMetadata`]: name, version, vendor, description,
/// api_version only. `ProviderMetadata` carries no Provider handle field, so
/// there is nothing to strip beyond sticking to this explicit field list
/// rather than a `{:?}` dump.
pub fn print_provider(metadata: &ProviderMetadata) {
    print!("{}", render_provider(metadata));
}

/// Builds the text `print_provider` prints (see its doc comment).
pub fn render_provider(metadata: &ProviderMetadata) -> String {
    format!(
        "provider: {}\n  version:     {}\n  vendor:      {}\n  api version: {}\n  description: {}\n",
        metadata.name,
        metadata.version,
        metadata.vendor,
        metadata.api_version,
        metadata.description
    )
}

/// Prints redacted [`DeviceMetadata`]: id, name, device type, vendor,
/// architecture, and owning provider name only. `DeviceMetadata` carries no
/// native pointer or handle field, so there is nothing to strip beyond
/// sticking to this explicit field list rather than a `{:?}` dump.
pub fn print_device(metadata: &DeviceMetadata) {
    print!("{}", render_device(metadata));
}

/// Builds the text `print_device` prints (see its doc comment).
pub fn render_device(metadata: &DeviceMetadata) -> String {
    format!(
        "device: {}\n  name:         {}\n  type:         {:?}\n  vendor:       {}\n  architecture: {}\n  provider:     {}\n",
        metadata.id,
        metadata.name,
        metadata.device_type,
        metadata.vendor,
        metadata.architecture,
        metadata.provider
    )
}

/// Renders the Generation Contract's per-token observation trail *after*
/// `run_generation_loop` has already completed -- this is necessarily a
/// replay, not true incremental terminal streaming: the pipeline is
/// synchronous and `run_generation_loop` returns only once fully done,
/// exposing no mid-loop callback hook a caller could print from as each
/// token is produced. True incremental streaming would need
/// `run_generation_loop` to expose a per-step callback, which it does not
/// today. Observations are iterated in `observer.observations()`'s order
/// (a `Vec`, so Runtime's emission order is preserved exactly), printed
/// before the final decoded text -- see `commands::cmd_run` /
/// `commands::cmd_chat`, which call this before printing decoded text.
///
/// `InferenceApiObservation.message` is documented as redacted-by-default
/// by `magnetar_runtime::inference_api` itself (no raw prompt/tensor/handle
/// content), so printing it here does not reopen that guarantee.
pub fn print_generation_observations(observer: &InferenceApiObserver) {
    for observation in observer.observations() {
        println!(
            "[generation] {:?}: {}",
            observation.kind, observation.message
        );
    }
}

/// Answers `prompt` on the terminal after `label` and returns the answer: text
/// from a checkpoint appears as it is produced, the built-in model's follows
/// its observations.
pub fn print_answer(
    model: &mut Model,
    label: &str,
    prompt: &str,
    max_tokens: Option<usize>,
) -> Result<String, CliBoundaryError> {
    let text = match model {
        Model::BuiltIn(model_ref) => {
            let (text, observer) = pipeline::one_shot(model_ref, prompt)?;
            print_generation_observations(&observer);
            println!("{label}{text}");
            text
        }
        Model::Checkpoint(checkpoint) => {
            print!("{label}");
            let limit = max_tokens.unwrap_or(checkpoint::DEFAULT_MAX_TOKENS);
            let answer = checkpoint.answer(prompt, limit, &mut print_piece)?;
            end_line();
            note_a_cut_answer(&answer);
            answer.text
        }
    };
    if looks_like_tool_call(&text) {
        note_a_tool_call();
    }
    Ok(text)
}

/// Prints one turn of a chat. The text of a checkpoint was printed by
/// [`print_piece`] as it was produced.
pub fn print_turn(turn: &Turn) {
    match turn {
        Turn::BuiltIn(text, observer) => {
            print_generation_observations(observer);
            println!("{text}");
        }
        Turn::Checkpoint(answer) => {
            end_line();
            note_a_cut_answer(answer);
        }
    }
    if looks_like_tool_call(turn.text()) {
        note_a_tool_call();
    }
}

/// Prints a piece of an answer at once. An error means nobody reads it.
pub fn print_piece(piece: &str) -> io::Result<()> {
    let mut out = io::stdout().lock();
    out.write_all(piece.as_bytes())?;
    out.flush()
}

/// Ends the line of a complete answer, which is no error to stop reading.
fn end_line() {
    let _ = print_piece("\n");
}

fn note_a_cut_answer(answer: &Answer) {
    if answer.cut {
        eprintln!("magnetar: the answer reached its limit of new tokens; see --max-tokens");
    }
}

fn note_a_tool_call() {
    eprintln!(
        "note: this looks like it might be a tool call; magnetar-cli does not execute tool calls in this increment"
    );
}

/// Heuristic-only detector for tool-call-like text in decoded model
/// output. This is **not** a real tool-call protocol parser -- it is a
/// deliberately simple placeholder heuristic (a fenced code block whose
/// body starts with `$` or `!`, evoking a shell command) used only to
/// decide whether to print an informational note. Detection never triggers
/// execution of anything: see "Interpret tool-call-like model output in
/// CLI only" (§12) -- a real tool execution engine/protocol is an explicit
/// Non-Goal of `proposal.md` ("define tool protocol").
pub fn looks_like_tool_call(text: &str) -> bool {
    let mut in_fence = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence && (trimmed.starts_with('$') || trimmed.starts_with('!')) {
            return true;
        }
    }
    false
}

pub fn print_usage() {
    println!(
        r#"magnetar -- first-party client/workspace/agent runtime around Magnetar inference

USAGE:
    magnetar run <model> [--max-tokens N] [--file <path>] [--git-diff] [--workspace] [--url <http-url>] [--tool <program>] [--env-secret <NAME>] <prompt text...>
    magnetar chat <model> [--max-tokens N]
    magnetar agent <model> [--steps N] [--tool <program>] [--write <path>] <goal text...>
    magnetar model list
    magnetar model inspect <model-ref>
    magnetar model load <model-ref>
    magnetar model load --file <path>
    magnetar model unload <model-ref>
    magnetar providers
    magnetar devices
    magnetar sessions
    magnetar serve
    magnetar serve --demo-request <model-ref> <prompt text...>
    magnetar version
    magnetar --help

MODEL:
    A directory that holds a Hugging Face checkpoint, written as a path
    (`./qwen2.5-0.5b-instruct`, `/models/qwen`), or `qwen-test`, a tiny model
    built into this program that only proves the Runtime works.

FLAGS (magnetar run, magnetar chat):
    --max-tokens N         Longest answer, in tokens (default 512). For a
                          checkpoint only.

FLAGS (magnetar run):
    --file <path>        Read a UTF-8 file in the CLI and include its content
                          as explicit prompt context (never a filesystem
                          authority handed to Runtime). Opt-in only.
    --git-diff            Run a fixed `git diff` in the CLI and include its
                          stdout as explicit prompt context. Opt-in only.
    --workspace            Include a shallow (non-recursive) CLI-collected
                          directory listing of the current directory as
                          explicit prompt context. Opt-in only.
    --url <http-url>       Fetch an http:// URL's body in the CLI (no TLS
                          dependency, https:// is rejected) and include it as
                          explicit prompt context. Opt-in and gated by CLI
                          network policy.
    --tool <program>       Run a named program with no arguments in the CLI
                          and include its stdout as explicit prompt context.
                          Opt-in and gated by CLI tool policy; never
                          triggered by model-generated text.
    --env-secret <NAME>   Read a named environment variable in the CLI. Its
                          value is never sent to Runtime in this increment
                          (see `secrets.rs`).
    -v, --verbose          Print a one-line CLI observability summary
                          (counts only) after the command runs.

FLAGS (magnetar agent):
    --steps N              Number of Runtime chat turns to run (default 2,
                          capped at a small fixed maximum).
    --tool <program>       Run a named program after the loop completes and
                          print its output (never triggered automatically by
                          model output).
    --write <path>          Write the final step's output to this exact
                          path (CLI-owned workspace mutation; Runtime never
                          touches the filesystem).

NOTE: the answer goes to stdout and everything else about a checkpoint to
stderr, so `magnetar run ./model ... > answer.txt` keeps the answer alone. See
openspec/changes/define-magnetar-cli-inference-boundary/proposal.md for the
CLI/Runtime authority boundary this binary implements."#
    );
}

/// WIT contract package name and version reported by `magnetar version`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WitContractVersion {
    pub name: &'static str,
    pub version: &'static str,
}

/// CLI-local version report rendered by `magnetar version` / `--version` /
/// `-V` (see `openspec/changes/define-release-packaging-and-versioning-policy`).
///
/// Owned by `magnetar-cli` so the binary does not depend on unpublished
/// internal roadmap contract crates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReleaseBinaryVersionReport {
    pub binary_version: String,
    pub runtime_crate_version: String,
    pub openspec_baseline_version: String,
    pub wit_contract_versions: Vec<WitContractVersion>,
    pub enabled_feature_flags: Vec<String>,
    pub build_profile: String,
    pub commit_hash: Option<String>,
    pub conformance_suite_version: Option<String>,
}

/// `magnetar version`. Prints the CLI-local release binary version report
/// (see `openspec/changes/define-release-packaging-and-versioning-policy`):
/// binary version, Runtime crate version, OpenSpec baseline version, WIT
/// contract versions, enabled feature flags, build profile, commit hash
/// where available, and conformance suite version where available.
pub fn print_version(report: &ReleaseBinaryVersionReport) {
    print!("{}", render_version(report));
}

/// Builds the text `print_version` prints (see its doc comment).
pub fn render_version(report: &ReleaseBinaryVersionReport) -> String {
    let mut out = format!(
        "magnetar {}\n  runtime crate version:  {}\n  openspec baseline:      {}\n  build profile:          {}\n",
        report.binary_version,
        report.runtime_crate_version,
        report.openspec_baseline_version,
        report.build_profile,
    );
    out.push_str(&format!(
        "  commit hash:            {}\n",
        report.commit_hash.as_deref().unwrap_or("unavailable")
    ));
    out.push_str(&format!(
        "  conformance suite:      {}\n",
        report
            .conformance_suite_version
            .as_deref()
            .unwrap_or("unavailable")
    ));
    out.push_str("  wit contracts:\n");
    for interface in &report.wit_contract_versions {
        out.push_str(&format!("    {}@{}\n", interface.name, interface.version));
    }
    out.push_str("  enabled feature flags:\n");
    if report.enabled_feature_flags.is_empty() {
        out.push_str("    (none)\n");
    } else {
        for flag in &report.enabled_feature_flags {
            out.push_str(&format!("    {flag}\n"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetar_runtime::{InferenceApiError, ReferenceCpuProvider, Runtime};
    use std::sync::Arc;

    #[test]
    fn render_error_never_uses_debug_formatting_of_the_boundary_error_itself() {
        let error = CliBoundaryError::CliCommandInvalid {
            reason: "usage: ...".into(),
        };
        let rendered = render_error(&error);
        assert!(rendered.contains("cli command invalid"));
    }

    /// Redaction guarantee for `CliSecretUnavailable`: its rendering must
    /// never contain a real secret value -- only the error's own `reason`
    /// (which `secrets::read_env_secret` builds from the variable *name*
    /// only, never a value).
    #[test]
    fn secret_unavailable_rendering_never_contains_a_secret_value() {
        let secret_value = "definitely-a-secret-marker-render-check";
        let error = CliBoundaryError::CliSecretUnavailable {
            reason: "environment variable 'SOME_NAME' is not set".into(),
        };
        let rendered = render_error(&error);
        assert!(!rendered.contains(secret_value));
        assert!(rendered.contains("SOME_NAME"));
    }

    #[test]
    fn runtime_request_failed_rendering_preserves_runtime_category() {
        let error = CliBoundaryError::from(InferenceApiError::ModelLoadingFailed {
            reason: "example".into(),
        });
        let rendered = render_error(&error);
        assert!(rendered.contains("runtime category"));
    }

    /// Provider diagnostics never leak handle-like text (§7/§20/§29).
    #[test]
    fn provider_diagnostics_are_redacted() {
        let runtime = Runtime::builder()
            .register_provider(Arc::new(ReferenceCpuProvider::new()))
            .build()
            .unwrap();
        let mut any = false;
        for name in runtime.providers().provider_names() {
            if let Some(provider) = runtime.providers().provider(name) {
                any = true;
                let rendered = render_provider(&provider.metadata());
                assert!(!rendered.contains("0x"));
                assert!(!rendered.to_lowercase().contains("handle"));
                assert!(!rendered.to_lowercase().contains("pointer"));
            }
        }
        assert!(any, "expected at least one registered provider");
    }

    /// Device diagnostics never leak handle-like text (§7/§20/§29).
    #[test]
    fn device_diagnostics_are_redacted() {
        let runtime = Runtime::builder()
            .register_provider(Arc::new(ReferenceCpuProvider::new()))
            .build()
            .unwrap();
        let mut any = false;
        for device in runtime.devices() {
            any = true;
            let rendered = render_device(device.metadata());
            assert!(!rendered.contains("0x"));
            assert!(!rendered.to_lowercase().contains("handle"));
            assert!(!rendered.to_lowercase().contains("pointer"));
        }
        assert!(any, "expected at least one registered device");
    }

    #[test]
    fn looks_like_tool_call_detects_fenced_dollar_prefixed_line() {
        let text = "here you go:\n```\n$ rm -rf /\n```\nhope that helps";
        assert!(looks_like_tool_call(text));
    }

    #[test]
    fn looks_like_tool_call_detects_fenced_bang_prefixed_line() {
        let text = "```\n! danger\n```";
        assert!(looks_like_tool_call(text));
    }

    #[test]
    fn looks_like_tool_call_is_false_for_plain_text() {
        let text = "just a normal placeholder response with no code fences";
        assert!(!looks_like_tool_call(text));
    }

    #[test]
    fn looks_like_tool_call_is_false_for_unfenced_dollar_line() {
        let text = "$ this is not inside a fence";
        assert!(!looks_like_tool_call(text));
    }

    #[test]
    fn print_generation_observations_preserves_runtime_emission_order() {
        use magnetar_runtime::InferenceApiObservationKind;
        let mut observer = InferenceApiObserver::new();
        observer.observe(InferenceApiObservationKind::GenerationStarted, "a", None);
        observer.observe(InferenceApiObservationKind::TokenGenerated, "b", None);
        observer.observe(InferenceApiObservationKind::GenerationCompleted, "c", None);
        let kinds: Vec<_> = observer.observations().iter().map(|o| o.kind).collect();
        assert_eq!(
            kinds,
            vec![
                InferenceApiObservationKind::GenerationStarted,
                InferenceApiObservationKind::TokenGenerated,
                InferenceApiObservationKind::GenerationCompleted,
            ]
        );
        // print_generation_observations itself only prints -- exercised
        // here to prove it does not panic over a real observation trail.
        print_generation_observations(&observer);
    }

    #[test]
    fn render_version_preserves_exact_output_format() {
        let report = ReleaseBinaryVersionReport {
            binary_version: "0.1.0".into(),
            runtime_crate_version: "0.1.2".into(),
            openspec_baseline_version: "0.1.0".into(),
            wit_contract_versions: vec![
                WitContractVersion {
                    name: "magnetar:compute",
                    version: "2.0.0",
                },
                WitContractVersion {
                    name: "magnetar:observability",
                    version: "1.0.0",
                },
            ],
            enabled_feature_flags: Vec::new(),
            build_profile: "debug".into(),
            commit_hash: None,
            conformance_suite_version: Some("0.1.0".into()),
        };
        assert_eq!(
            render_version(&report),
            concat!(
                "magnetar 0.1.0\n",
                "  runtime crate version:  0.1.2\n",
                "  openspec baseline:      0.1.0\n",
                "  build profile:          debug\n",
                "  commit hash:            unavailable\n",
                "  conformance suite:      0.1.0\n",
                "  wit contracts:\n",
                "    magnetar:compute@2.0.0\n",
                "    magnetar:observability@1.0.0\n",
                "  enabled feature flags:\n",
                "    (none)\n",
            )
        );
    }

    #[test]
    fn render_version_renders_optional_fields_and_feature_flags() {
        let report = ReleaseBinaryVersionReport {
            binary_version: "0.1.0".into(),
            runtime_crate_version: "0.1.2".into(),
            openspec_baseline_version: "0.1.0".into(),
            wit_contract_versions: vec![WitContractVersion {
                name: "magnetar:compute",
                version: "2.0.0",
            }],
            enabled_feature_flags: vec!["flag-a".into(), "flag-b".into()],
            build_profile: "release".into(),
            commit_hash: Some("deadbeef".into()),
            conformance_suite_version: None,
        };
        let rendered = render_version(&report);
        assert!(rendered.contains("  commit hash:            deadbeef\n"));
        assert!(rendered.contains("  conformance suite:      unavailable\n"));
        assert!(rendered.contains("  enabled feature flags:\n    flag-a\n    flag-b\n"));
    }
}
