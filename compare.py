# compare.py - ZaidGPT: ask several trained adapters the same messages and print the answers side by side.
# Run from ~/zaidgpt with the venv active:  python3 compare.py v1 v2
# Messages: one per line in compare_prompts.txt (blank lines and lines starting with # are ignored);
# if that file is missing, the starter list below is used. The answers are also saved to out/compare.txt.
import os, sys, warnings
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

model_name = "Qwen/Qwen3-1.7B"
system_prompt = "You are ZaidGPT."          # same as in training
assistant_start = "<|im_start|>assistant\n<think>\n\n</think>\n\n"   # same as train.py
prompts_file = os.path.expanduser("~/zaidgpt/compare_prompts.txt")
result_file = os.path.expanduser("~/zaidgpt/out/compare.txt")

starter_prompts = [
    "hey", "kya kar raha hai", "bro what's up", "aaj ka plan kya hai", "bhai ek help chahiye",
    "kal milte hain?", "khana khaya?", "who are you", "what is the capital of france",
    "tell me a joke", "i am sad", "?",
]


# v1 is the first adapter (folder zaidgpt-lora); later runs are zaidgpt-lora-<name> (see train.py)
def adapter_path(name):
    return os.path.expanduser("~/zaidgpt/out/zaidgpt-lora" + ("" if name == "v1" else "-" + name))


def build_prompt(message):
    return (f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{message}<|im_end|>\n" + assistant_start)


def main():
    names = sys.argv[1:]
    if len(names) < 2:
        sys.exit("Give at least two adapter names, e.g.: python3 compare.py v1 v2")
    for n in names:
        if not os.path.isdir(adapter_path(n)):
            sys.exit(f"No adapter folder for {n}: {adapter_path(n)}")

    if os.path.exists(prompts_file):
        with open(prompts_file, encoding="utf-8") as fh:
            prompts = [l.strip() for l in fh if l.strip() and not l.startswith("#")]
    else:
        prompts = starter_prompts

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
        device_map={"": 0})
    # one copy of the base model, one adapter loaded per name
    model = PeftModel.from_pretrained(base, adapter_path(names[0]), adapter_name=names[0])
    for n in names[1:]:
        model.load_adapter(adapter_path(n), adapter_name=n)
    model.eval()

    lines = []
    for p in prompts:
        lines.append(f"\nthem: {p}")
        inputs = tokenizer(build_prompt(p), return_tensors="pt", add_special_tokens=False).to(model.device)
        for n in names:
            model.set_adapter(n)
            torch.manual_seed(0)    # same random seed for every adapter, so the comparison is fair
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=80, do_sample=True, temperature=0.6,
                                     top_p=0.9, repetition_penalty=1.1,
                                     eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"))
            reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            lines.append(f"  {n}: {reply}")
        print("\n".join(lines[-(len(names) + 1):]))

    os.makedirs(os.path.dirname(result_file), exist_ok=True)
    with open(result_file, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"\nSaved to {result_file}")


if __name__ == "__main__":
    main()
