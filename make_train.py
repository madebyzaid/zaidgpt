# make_train.py - ZaidGPT: turns data/processed/turns.jsonl into train.jsonl and val.jsonl
# Whole threads are held out for validation (the model never sees those chats in training).
# Each line is one training example: {"messages": [system, user/assistant, ...]}
# "me" turns become role "assistant", everyone else "user".
# Examples are split by token count so train.py never cuts them, and always start with the other person.
# Messages with "learn": false are context only.
# Run from ~/zaidgpt (venv active) after clean.py:  python3 make_train.py
import json, os, random, re
from transformers import AutoTokenizer

turns_file = os.path.expanduser("~/zaidgpt/data/processed/turns.jsonl")
train_file = os.path.expanduser("~/zaidgpt/data/processed/train.jsonl")
val_file = os.path.expanduser("~/zaidgpt/data/processed/val.jsonl")
val_share = 0.07                            # hold out threads until about this share of examples
system_prompt = "You are ZaidGPT."
new_conversation_gap = 6 * 60 * 60 * 1000   # 6 hours of silence starts a new conversation (ms)
max_len = 512                               # tokens per example, same as train.py
overlap = 4                                 # turns repeated as context when a long chat is split
one_word_share = 0.2                        # share of my one-word replies that are still learned
tag_re = re.compile(r"^\[(reel|forwarded|photo|video|voice|sticker|gif|link)\]$")


# Split a thread's turns into conversations wherever the silence is longer than the gap.
def split_conversations(turns):
    conversations = [[turns[0]]]
    for t in turns[1:]:
        if t["ts"] - conversations[-1][-1]["end"] > new_conversation_gap:
            conversations.append([])
        conversations[-1].append(t)
    return conversations


# Turn one turn into a message; decide whether the model should learn it.
def to_message(turn, rng):
    if not turn["me"]:
        return {"role": "user", "content": turn["text"]}
    words = [l for l in turn["text"].split("\n") if not tag_re.match(l)]
    if not words:       # I only sent a reel/photo: context, never something to generate
        return {"role": "assistant", "content": turn["text"], "learn": False}
    message = {"role": "assistant", "content": "\n".join(words)}
    if len(set(message["content"].lower().split())) <= 1 and rng.random() > one_word_share:
        message["learn"] = False
    return message


def learned(message):
    return message["role"] == "assistant" and message.get("learn", True)


# Split one conversation into examples of at most max_len tokens.
def make_examples(messages, count):
    system = {"role": "system", "content": system_prompt}
    budget = max_len - count(system)
    examples, chunk, sizes = [], [], []

    def emit():
        part = list(chunk)
        while part and part[0]["role"] == "assistant":
            part.pop(0)
        while part and not learned(part[-1]):
            part.pop()
        if len(part) >= 2:
            examples.append({"messages": [system] + part})

    for message in messages:
        size = count(message)
        if sum(sizes) + size > budget:
            emit()
            # carry the last few turns over as context only, so nothing is learned twice
            chunk = [{**x, "learn": False} if x["role"] == "assistant" else x for x in chunk[-overlap:]]
            sizes = sizes[-overlap:]
            while chunk and sum(sizes) + size > budget:
                chunk.pop(0)
                sizes.pop(0)
        if size <= budget:      # a single huge message is skipped
            chunk.append(message)
            sizes.append(size)
    emit()
    return examples


def main():
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")

    # tokens one message takes in the prompt that train.py builds
    def count(m):
        think = "<think>\n\n</think>\n\n" if m["role"] == "assistant" else ""
        text = f"<|im_start|>{m['role']}\n{think}{m['content']}<|im_end|>\n"
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    rng = random.Random(1)
    by_thread, assistant_turns = {}, {}
    with open(turns_file, encoding="utf-8") as fh:
        for line in fh:
            thread = json.loads(line)
            if not thread["turns"]:
                continue
            examples = []
            for conversation in split_conversations(thread["turns"]):
                examples += make_examples([to_message(t, rng) for t in conversation], count)
            by_thread[thread["thread"]] = examples
            assistant_turns[thread["thread"]] = sum(learned(m) for e in examples for m in e["messages"])

    # pick validation threads at random (fixed seed, so every run gives the same split)
    total = sum(len(v) for v in by_thread.values())
    names = sorted(by_thread)
    random.Random(0).shuffle(names)
    val_threads, val_count = [], 0
    for name in names:
        if val_count + len(by_thread[name]) <= val_share * total:
            val_threads.append(name)
            val_count += len(by_thread[name])

    for path, wanted in [(train_file, [n for n in names if n not in val_threads]), (val_file, val_threads)]:
        with open(path, "w", encoding="utf-8") as fh:
            for name in wanted:
                for e in by_thread[name]:
                    fh.write(json.dumps(e, ensure_ascii=False) + "\n")

    train_n = total - val_count
    print(f"{train_n} training examples, {val_count} validation examples ({len(val_threads)} threads held out)")
    print(f"my turns: {sum(assistant_turns[n] for n in names if n not in val_threads)} train, "
          f"{sum(assistant_turns[n] for n in val_threads)} validation")
    print(f"Written to {train_file} and {val_file}")


if __name__ == "__main__":
    main()
