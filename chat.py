import os, warnings
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
warnings.filterwarnings("ignore")
# chat.py - talk to ZaidGPT (Qwen3 + the LoRA adapter from train.py), in the terminal.
# Run from ~/zaidgpt with the venv active:  python3 chat.py [name]   (name = v1, v2, ...; default v1)
# You are the "user" (the other person); the model answers as Zaid. Commands: /reset, /quit
import os, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# v1 is the first adapter (folder zaidgpt-lora); later runs are zaidgpt-lora-<name> (see train.py)
run_name = sys.argv[1] if len(sys.argv) > 1 else "v1"
model_name = "Qwen/Qwen3-1.7B" if run_name in ("v1", "v2") else "Qwen/Qwen3-4B"
adapter_dir = os.path.expanduser("~/zaidgpt/out/zaidgpt-lora" + ("" if run_name == "v1" else "-" + run_name))
system_prompt = "You are ZaidGPT."          # same as in training
assistant_start = "<|im_start|>assistant\n<think>\n\n</think>\n\n"   # same as train.py

tokenizer = AutoTokenizer.from_pretrained(model_name)
base = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True),
    device_map={"": 0})
model = PeftModel.from_pretrained(base, adapter_dir).eval()


def build_prompt(history):
    text = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
    for role, content in history:
        if role == "assistant":
            text += assistant_start + content + "<|im_end|>\n"
        else:
            text += f"<|im_start|>user\n{content}<|im_end|>\n"
    return text + assistant_start


history = []
os.system("clear")
print("ZaidGPT ready. You talk as the other person. /reset clears, /quit exits.")
while True:
    try:
        msg = input("\nyou: ").strip().encode("utf-8", "ignore").decode("utf-8")
    except (EOFError, KeyboardInterrupt):
        break
    if msg == "/quit":
        break
    if msg == "/reset":
        history = []
        print("(cleared)")
        continue
    if not msg:
        continue
    history.append(("user", msg))
    inputs = tokenizer(build_prompt(history[-8:]), return_tensors="pt", add_special_tokens=False).to(model.device)
    prev = history[-2][1] if len(history) > 1 else ""
    for _ in range(4):
      with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=80, do_sample=True, temperature=0.6,
                             top_p=0.9, repetition_penalty=1.1,
                             eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"))
      reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
      if reply != prev:
        break
    history.append(("assistant", reply))
    print(f"zaid: {reply}")
