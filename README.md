# ZaidGPT

A language model fine-tuned on my own Instagram and Telegram chats to talk like me.
Each version is a LoRA adapter (Qwen3 for v1 to v3, Gemma 3 for v4), trained on a 6 GB laptop GPU (RTX 4050) in WSL.

The chats, datasets and model weights are private and not in this repo.

**Status (December 2026):** paused. v3 is the version I use.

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
| v4 | Gemma 3 4B | Same as v2 | Hinglish no better than v3, sometimes worse |

I also tried two untuned bases for Hinglish: Gemma 3 4B drifts into English, and
Nemotron-4-Mini-Hindi 4B stays in Hindi but sounds very formal and makes things up.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch transformers peft bitsandbytes accelerate
```

Put the exports in `data/raw/`:

- Instagram (JSON format): one `instagram-<username>-...` folder per account
- Telegram (JSON format): `ChatExport_*/result.json`

The scripts expect the repo at `~/zaidgpt`. Before using them on your own chats, copy
`config_local.example.py` to `config_local.py` (git-ignored) and set your Telegram name and the
Instagram threads to skip.

## Train

```bash
python3 clean.py
python3 make_train.py
python3 train.py v4    # v1-v3 use Qwen3; any other name uses Gemma 3 4B
```

Gemma is gated: accept the license on the
[model page](https://huggingface.co/google/gemma-3-4b-it) and run `hf auth login` once.

Base models are downloaded as plain files into `~/models/<name>`.

The adapter is saved to `out/zaidgpt-lora-v4`.

## Run

For v4 (Gemma), merge and convert like this (no custom chat template is needed):

```bash
python3 - <<'PY'
import os, shutil
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
m, out = os.path.expanduser("~/models/gemma-3-4b-it"), "out/zaidgpt-merged-v4"
base = AutoModelForCausalLM.from_pretrained(m, dtype="bfloat16")
PeftModel.from_pretrained(base, "out/zaidgpt-lora-v4").merge_and_unload().save_pretrained(out)
AutoTokenizer.from_pretrained(m).save_pretrained(out)
shutil.copy(f"{m}/tokenizer.model", out)
PY
python3 ~/llama.cpp/convert_hf_to_gguf.py out/zaidgpt-merged-v4 --outtype q8_0 --outfile out/zaidgpt-v4.gguf
```

For v3 (Qwen3):

Merge the adapter into the base model, then convert it to GGUF with
[llama.cpp](https://github.com/ggml-org/llama.cpp) (cloned to `~/llama.cpp`):

```bash
python3 - <<'PY'
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import os
m = os.path.expanduser("~/models/Qwen3-4B")   # hf download Qwen/Qwen3-4B --local-dir ~/models/Qwen3-4B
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
