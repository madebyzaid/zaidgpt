# train.py - ZaidGPT: LoRA fine-tune of Qwen3-4B (v1, v2 used 1.7B) on data/processed/train.jsonl (run on ZaidLOQ, in WSL)
# Only my messages (the assistant turns) are learned; system/user text is context only.
# Run from ~/zaidgpt with the venv active, giving the run a name:  python3 train.py v4
# The adapter is saved to ~/zaidgpt/out/zaidgpt-lora-<name>; an existing folder is never overwritten.
import json, os, sys, torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

model_name = None   # set in main() from the run name
train_file = os.path.expanduser("~/zaidgpt/data/processed/train.jsonl")
val_file = os.path.expanduser("~/zaidgpt/data/processed/val.jsonl")
out_dir = None   # set in main() from the run name
max_len = 512           # tokens per example; longer examples are cut at the end
epochs = 2
learning_rate = 2e-4

# Qwen3 non-thinking mode puts an empty think block at the start of every assistant turn.
assistant_start = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


# Turn one example into input_ids and labels (-100 = not learned).
def build_example(messages, tokenizer):
    ids, labels = [], []

    def add(text, learn):
        part = tokenizer(text, add_special_tokens=False)["input_ids"]
        ids.extend(part)
        labels.extend(part if learn else [-100] * len(part))

    for m in messages:
        if m["role"] == "assistant":
            add(assistant_start, False)
            add(m["content"] + "<|im_end|>", m.get("learn", True))   # my words + the end token
            add("\n", False)
        else:
            add(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n", False)
    return {"input_ids": ids[:max_len], "labels": labels[:max_len]}


def load(path, tokenizer):
    with open(path, encoding="utf-8") as fh:
        examples = [build_example(json.loads(line)["messages"], tokenizer) for line in fh]
    # an example cut before any of my words has nothing to learn
    return [e for e in examples if any(l != -100 for l in e["labels"])]


# Pad a batch to its longest example.
def collate(batch, pad_id):
    longest = max(len(e["input_ids"]) for e in batch)
    return {
        "input_ids": torch.tensor([e["input_ids"] + [pad_id] * (longest - len(e["input_ids"])) for e in batch]),
        "attention_mask": torch.tensor([[1] * len(e["input_ids"]) + [0] * (longest - len(e["input_ids"])) for e in batch]),
        "labels": torch.tensor([e["labels"] + [-100] * (longest - len(e["labels"])) for e in batch]),
    }


def main():
    global out_dir, model_name
    if len(sys.argv) != 2:
        sys.exit("Give the run a name, e.g.: python3 train.py v3")
    model_name = "Qwen/Qwen3-1.7B" if sys.argv[1] in ("v1", "v2") else "Qwen/Qwen3-4B"
    out_dir = os.path.expanduser(f"~/zaidgpt/out/zaidgpt-lora-{sys.argv[1]}")
    if os.path.exists(out_dir):
        sys.exit(f"{out_dir} already exists; pick another name so nothing is overwritten")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_data, val_data = load(train_file, tokenizer), load(val_file, tokenizer)
    print(f"{len(train_data)} train examples, {len(val_data)} validation examples")

    # 4-bit base model + small LoRA adapters: fits in the 6GB GPU
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
        device_map={"": 0})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=out_dir, num_train_epochs=epochs, learning_rate=learning_rate,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=16,
        lr_scheduler_type="cosine", warmup_steps=0.03, optim="paged_adamw_8bit", bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10, eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        report_to="none", remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=train_data, eval_dataset=val_data,
                      data_collator=lambda b: collate(b, tokenizer.pad_token_id))
    trainer.train()
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Saved adapter to {out_dir}")


if __name__ == "__main__":
    main()
