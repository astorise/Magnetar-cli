# Magnetar CLI (`magnetar-cli`)

First-party client, workspace, tool, and agent CLI built on top of [Magnetar](https://github.com/astorise/Magnetar) (`magnetar-runtime`).

## Build & Test

```bash
cargo build
cargo test --all-targets --all-features
```

## Updating Magnetar

Move these together, in one change: every `rev` of `Cargo.toml` (those of Magnetar are all the same commit, and its modules are at the commits of its `repositories.lock`), and `fixtures/qwen-real.component.wasm*`, copied from `magnetar-runtime/fixtures/components` of that commit. The Runtime accepts one Qwen Component, by digest.
