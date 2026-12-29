//! The commands on a checkpoint named by its directory
//! (`generate-with-a-checkpoint`): a complete Hugging Face checkpoint, tiny
//! and with made-up weights. They prove the path, not the quality or the speed
//! of a real model.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use serde_json::{Value, json};

const HIDDEN: usize = 8;
const VOCABULARY: [&str; 16] = [
    "<bos>", "<eos>", "hi", "h", "i", " ", "t", "e", "r", "wo", "ld", "!", "a", "b", "c", "d",
];

/// A checkpoint directory, removed with the value.
struct Model(PathBuf);

impl Model {
    fn new(test: &str) -> Self {
        let name = format!("magnetar-cli-{test}-{}", std::process::id());
        let model = Self(std::env::temp_dir().join(name));
        write_checkpoint(&model.0);
        model
    }

    fn path(&self) -> &str {
        self.0.to_str().unwrap()
    }

    /// Changes one field of one of the checkpoint's JSON files.
    fn set(&self, file: &str, field: &str, value: Value) {
        let path = self.0.join(file);
        let mut content: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        content[field] = value;
        fs::write(path, content.to_string()).unwrap();
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Writes a one-layer Qwen2 checkpoint whose tokenizer knows [`VOCABULARY`]
/// and whose chat template is the message, or "wo" for the second turn of a
/// chat: the whole text is one token, so the answer tells which one it got.
fn write_checkpoint(directory: &Path) {
    fs::create_dir_all(directory).unwrap();
    let write = |name: &str, value: Value| {
        fs::write(directory.join(name), value.to_string()).unwrap();
    };
    write(
        "config.json",
        json!({
            "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
            "hidden_size": HIDDEN, "intermediate_size": HIDDEN, "num_hidden_layers": 1,
            "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": HIDDEN / 2,
            "vocab_size": VOCABULARY.len(), "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
            "tie_word_embeddings": false, "torch_dtype": "float32",
            "bos_token_id": 0, "eos_token_id": 1
        }),
    );
    let special = |id: usize| {
        json!({"id": id, "content": VOCABULARY[id], "special": true, "single_word": false,
               "lstrip": false, "rstrip": false, "normalized": false})
    };
    let vocabulary: serde_json::Map<_, _> = VOCABULARY
        .iter()
        .enumerate()
        .map(|(id, token)| (token.to_string(), id.into()))
        .collect();
    write(
        "tokenizer.json",
        json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [special(0), special(1)],
            "normalizer": null, "pre_tokenizer": null, "post_processor": null,
            "decoder": {"type": "Fuse"},
            "model": {"type": "WordLevel", "vocab": vocabulary, "unk_token": "h"}
        }),
    );
    write(
        "tokenizer_config.json",
        json!({
            "bos_token": "<bos>", "eos_token": "<eos>",
            "chat_template":
                "{% if messages|length == 3 %}wo{% else %}{{ messages[0].content }}{% endif %}"
        }),
    );

    let square = vec![HIDDEN, HIDDEN];
    let mut tensors = vec![
        (
            "model.embed_tokens.weight".to_string(),
            vec![VOCABULARY.len(), HIDDEN],
        ),
        ("model.norm.weight".into(), vec![HIDDEN]),
        ("lm_head.weight".into(), vec![VOCABULARY.len(), HIDDEN]),
    ];
    for norm in ["input_layernorm", "post_attention_layernorm"] {
        tensors.push((format!("model.layers.0.{norm}.weight"), vec![HIDDEN]));
    }
    for projection in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ] {
        tensors.push((
            format!("model.layers.0.{projection}.weight"),
            square.clone(),
        ));
    }
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    for (name, shape) in tensors {
        let start = data.len();
        for index in 0..shape.iter().product::<usize>() {
            // Xorshift: fixed values in [-0.5, 0.5].
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // The special tokens score zero, so greedy text goes on.
            let special = name == "lm_head.weight" && index < 2 * HIDDEN;
            let value = if special {
                0.0
            } else {
                (state % 1000) as f32 / 1000.0 - 0.5
            };
            data.extend(value.to_le_bytes());
        }
        header.insert(
            name,
            json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let header = Value::Object(header).to_string().into_bytes();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.extend(data);
    fs::write(directory.join("model.safetensors"), file).unwrap();
}

fn cli(args: &[&str], input: &str) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_magnetar-cli"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // A command that fails early leaves without reading.
    let _ = child.stdin.take().unwrap().write_all(input.as_bytes());
    child.wait_with_output().unwrap()
}

/// The stdout of a command that succeeds.
fn output(args: &[&str], input: &str) -> String {
    let output = cli(args, input);
    assert!(output.status.success(), "{args:?}: {output:?}");
    String::from_utf8(output.stdout).unwrap()
}

/// The stderr of a command that fails, without a panic.
fn failure(args: &[&str]) -> String {
    let output = cli(args, "");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_eq!(output.status.code(), Some(1), "{args:?}: {stderr}");
    stderr
}

/// Only the answer is on stdout, and `--max-tokens` cuts it with a note.
#[test]
fn run_answers_from_a_checkpoint() {
    let model = Model::new("run");
    let long = output(&["run", model.path(), "--max-tokens", "6", "hi"], "");
    let short = cli(&["run", model.path(), "--max-tokens", "3", "hi"], "");
    let text = String::from_utf8(short.stdout).unwrap();
    let text = text.strip_suffix('\n').unwrap();
    assert!(!text.is_empty());
    assert!(
        long.starts_with(text) && long.len() > text.len() + 1,
        "{long:?} {text:?}"
    );
    let notes = String::from_utf8(short.stderr).unwrap();
    assert!(notes.contains("--max-tokens"), "{notes}");
}

/// The end token of `generation_config.json` ends the answer, which is then
/// not cut.
#[test]
fn the_checkpoint_s_end_token_ends_the_answer() {
    let model = Model::new("end");
    let run = ["run", model.path(), "--max-tokens", "6", "hi"];
    let whole = output(&run, "");
    let first = output(&["run", model.path(), "--max-tokens", "1", "hi"], "");
    let first = first.trim_end_matches('\n');
    let id = VOCABULARY.iter().position(|token| *token == first).unwrap();
    for ids in [json!(id), json!([1, id])] {
        let config = json!({ "eos_token_id": ids });
        fs::write(model.0.join("generation_config.json"), config.to_string()).unwrap();
        let ended = cli(&run, "");
        assert!(ended.status.success(), "{ended:?}");
        assert!(ended.stdout.len() < whole.len(), "{ended:?}");
        let notes = String::from_utf8(ended.stderr).unwrap();
        assert!(!notes.contains("--max-tokens"), "{notes}");
    }
}

/// The model's first two tokens are made the two bytes of `é`: they print as
/// one character, and the first one alone as a replacement character.
#[test]
fn a_character_of_several_tokens_prints_whole() {
    let model = Model::new("character");
    let answer = |tokens| {
        let run = ["run", model.path(), "--max-tokens", tokens, "hi"];
        output(&run, "").trim_end_matches('\n').to_string()
    };
    let (one, two) = (answer("1"), answer("2"));
    let second = two.strip_prefix(&one).unwrap();
    assert!(one != second && ![&one, second].contains(&"hi"));

    let path = model.0.join("tokenizer.json");
    let mut tokenizer: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let vocabulary = tokenizer["model"]["vocab"].as_object_mut().unwrap();
    for (token, byte) in [(one.as_str(), "<0xC3>"), (second, "<0xA9>")] {
        let id = vocabulary.remove(token).unwrap();
        vocabulary.insert(byte.into(), id);
    }
    tokenizer["decoder"] = json!({"type": "ByteFallback"});
    fs::write(path, tokenizer.to_string()).unwrap();

    assert_eq!((answer("2"), answer("1")), ("é".into(), "\u{FFFD}".into()));
}

/// The second turn of a chat gets the whole conversation.
#[test]
fn a_chat_sends_the_conversation() {
    let model = Model::new("chat");
    let answer = |prompt| output(&["run", model.path(), "--max-tokens", "4", prompt], "");
    let (alone, second) = (answer("hi"), answer("wo"));
    assert_ne!(alone, second);
    let chat = output(
        &["chat", model.path(), "--max-tokens", "4"],
        "hi\nhi\nexit\n",
    );
    let answers: Vec<_> = chat.split("> ").skip(1).collect();
    assert_eq!(answers[..2], [alone, second], "{chat}");
}

#[test]
fn the_steps_of_an_agent_use_the_checkpoint() {
    let model = Model::new("agent");
    let steps = output(&["agent", model.path(), "--steps", "2", "hi"], "");
    assert!(steps.contains("[agent step 1] ") && steps.contains("[agent step 2] "));
}

/// Without a chat template the model continues a text, and cannot chat.
#[test]
fn a_checkpoint_without_a_chat_template_continues_a_text() {
    let model = Model::new("plain");
    let run = ["run", model.path(), "--max-tokens", "4", "hi"];
    let with_template = output(&run, "");
    model.set("tokenizer_config.json", "chat_template", Value::Null);
    assert_eq!(output(&run, ""), with_template);
    assert!(failure(&["chat", model.path()]).contains("no chat template"));
}

/// `model load --file` takes the directory or a file in it, and finds a
/// checkpoint that cannot generate.
#[test]
fn model_load_tells_whether_the_checkpoint_generates() {
    let model = Model::new("load");
    let config = model.0.join("config.json");
    for path in [model.path(), config.to_str().unwrap()] {
        assert!(output(&["model", "load", "--file", path], "").contains("generates"));
    }
    model.set("config.json", "num_hidden_layers", json!(2));
    failure(&["model", "load", "--file", model.path()]);
}

#[test]
fn what_cannot_run_is_refused_with_a_reason() {
    let model = Model::new("refused");
    let refused = |path: &str| failure(&["run", path, "hi"]);
    assert!(refused("./no-such-model").contains("no-such-model"));
    fs::rename(model.0.join("tokenizer.json"), model.0.join("kept")).unwrap();
    assert!(refused(model.path()).contains("tokenizer.json"));
    fs::rename(model.0.join("kept"), model.0.join("tokenizer.json")).unwrap();
    model.set("config.json", "model_type", json!("llama"));
    model.set("config.json", "architectures", json!(["LlamaForCausalLM"]));
    assert!(refused(model.path()).contains("'llama'"));

    for limit in ["0", "many"] {
        let stderr = failure(&["run", model.path(), "--max-tokens", limit, "hi"]);
        assert!(stderr.contains("--max-tokens"), "{stderr}");
    }
    let stderr = failure(&["run", "qwen-test", "--max-tokens", "4", "hi"]);
    assert!(stderr.contains("./qwen-test"), "{stderr}");
}

/// `magnetar run ... | head -1`: the generation stops when nobody reads it.
#[test]
fn an_answer_nobody_reads_ends_without_a_panic() {
    let model = Model::new("pipe");
    let mut child = Command::new(env!("CARGO_BIN_EXE_magnetar-cli"))
        .args(["run", model.path(), "hi"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    let output = child.wait_with_output().unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("stream interrupted"), "{stderr}");
}
