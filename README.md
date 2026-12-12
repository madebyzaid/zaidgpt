# ZaidGPT

A language model fine-tuned on my own Instagram and Telegram chats to talk like me.
It is a LoRA adapter on Qwen3, trained on a 6 GB laptop GPU (RTX 4050) in WSL.

The chats, datasets and model weights are private and not in this repo.

## Pipeline

| Script | What it does |
|---|---|
| `clean.py` | Reads Instagram and Telegram exports, fixes text encoding, drops group chats, media, links and system messages, merges consecutive messages into turns |
| `make_train.py` | Splits chats into training examples (new conversation after 6 hours of silence, up to 20 turns) and holds out whole chats for validation |
| `train.py` | LoRA fine-tune with a 4-bit base model; only my messages are learned |

## Versions

| Version | Base | Data | Result |
|---|---|---|---|
| v1 | Qwen3-1.7B | Instagram chats | Repeats itself |
| v2 | Qwen3-1.7B | Instagram + Telegram | Still repeats itself |
| v3 | Qwen3-4B | Same as v2 | Longer, more coherent, no repetition |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch transformers peft bitsandbytes accelerate
```

Put the exports in `data/raw/`:

- Instagram (JSON format): one `instagram-<username>-...` folder per account
- Telegram (JSON format): `ChatExport_*/result.json`

The scripts expect the repo at `~/zaidgpt`. Before using them on your own chats, edit the
settings at the top of `clean.py` (your Telegram name and the threads to skip).

## Train

```bash
python3 clean.py
python3 make_train.py
python3 train.py v3    # any new name uses Qwen3-4B
```

The adapter is saved to `out/zaidgpt-lora-v3`.

## Run

Merge the adapter into the base model, then convert it to GGUF with
[llama.cpp](https://github.com/ggml-org/llama.cpp) (cloned to `~/llama.cpp`):

```bash
python3 - <<'PY'
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
m = "Qwen/Qwen3-4B"
base = AutoModelForCausalLM.from_pretrained(m, dtype="float16")
PeftModel.from_pretrained(base, "out/zaidgpt-lora-v3").merge_and_unload().save_pretrained("out/zaidgpt-merged-v3")
AutoTokenizer.from_pretrained(m).save_pretrained("out/zaidgpt-merged-v3")
PY
python3 ~/llama.cpp/convert_hf_to_gguf.py out/zaidgpt-merged-v3 --outtype q8_0 --outfile out/zaidgpt-v3.gguf
```

Load the `.gguf` in LM Studio or Ollama with:

- System prompt: `You are ZaidGPT.`
- Temperature: 0.6
- Repeat penalty: 1.2
- Thinking: off
