# Magnetar CLI (`magnetar-cli`)

First-party client, workspace, tool, and agent CLI built on top of [Magnetar](https://github.com/astorise/Magnetar) (`magnetar-runtime`).

## Build & Test

```bash
cargo build
cargo test --all-targets --all-features
```

## Generating with a model

Name the directory of a Hugging Face checkpoint, written as a path (with a `/`, a `\`, or a leading `.`):

```bash
magnetar-cli run ./qwen2.5-0.5b-instruct "What is the capital of France?"
magnetar-cli chat ./qwen2.5-0.5b-instruct
```

- The answer goes to stdout as it is produced, and everything else to stderr. `--max-tokens N` changes its longest length, 512 tokens.
- The answer is the model's most likely one: the same question gets the same answer.
- `chat` sends the whole conversation at every turn, through the checkpoint's own chat template. Without a template, only `run` works: it continues the text.
- `model load --file <directory>` checks that a checkpoint loads and generates.
- Checkpoints whose architecture the bundled Qwen Component supports run on the CPU, on every core, through Magnetar's optimized CPU Provider. Its packed weights are multiplied with activations rounded to 8 bits; `MAGNETAR_CPU_INT8_ACTIVATIONS=0` keeps full precision, more slowly.
- Each command loads the model again, in several seconds. [Magnetar-server](https://github.com/astorise/Magnetar-server) keeps it in memory.
- `qwen-test` is a tiny model built into the program. It only proves that the Runtime works.

Known defect: a character that takes several tokens, such as an emoji, can print as `�`. The fix is [Magnetar#793](https://github.com/astorise/Magnetar/pull/793).

## Updating Magnetar

Move these together, in one change: every `rev` of `Cargo.toml` (those of Magnetar are all the same commit, and its modules are at the commits of its `repositories.lock`), and `fixtures/qwen-real.component.wasm*`, copied from `magnetar-runtime/fixtures/components` of that commit. The Runtime accepts one Qwen Component, by digest.
