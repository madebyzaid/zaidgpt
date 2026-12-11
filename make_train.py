# make_train.py - ZaidGPT: turns data/processed/turns.jsonl into train.jsonl and val.jsonl
# Whole threads are held out for validation (the model never sees those chats in training).
# Each line is one training example: {"messages": [system, user/assistant, ...]}
# "me" turns become role "assistant", everyone else "user".
# Run from ~/zaidgpt after clean.py:  python3 make_train.py
import json, os, random

turns_file = os.path.expanduser("~/zaidgpt/data/processed/turns.jsonl")
train_file = os.path.expanduser("~/zaidgpt/data/processed/train.jsonl")
val_file = os.path.expanduser("~/zaidgpt/data/processed/val.jsonl")
val_share = 0.07                            # hold out threads until about this share of examples
system_prompt = "You are ZaidGPT."
new_conversation_gap = 6 * 60 * 60 * 1000   # 6 hours of silence starts a new conversation (ms)
max_turns = 20                              # max turns per training example


# Split a thread's turns into conversations wherever the silence is longer than the gap.
def split_conversations(turns):
    conversations = [[turns[0]]]
    for t in turns[1:]:
        if t["ts"] - conversations[-1][-1]["end"] > new_conversation_gap:
            conversations.append([])
        conversations[-1].append(t)
    return conversations


def main():
    by_thread, assistant_turns = {}, {}
    with open(turns_file, encoding="utf-8") as fh:
        for line in fh:
            thread = json.loads(line)
            if not thread["turns"]:
                continue
            by_thread[thread["thread"]], assistant_turns[thread["thread"]] = [], 0
            for conversation in split_conversations(thread["turns"]):
                for i in range(0, len(conversation), max_turns):
                    chunk = conversation[i:i + max_turns]
                    # nothing to learn from turns after my last one
                    while chunk and not chunk[-1]["me"]:
                        chunk.pop()
                    if len(chunk) < 2:
                        continue
                    messages = [{"role": "system", "content": system_prompt}]
                    for t in chunk:
                        messages.append({"role": "assistant" if t["me"] else "user", "content": t["text"]})
                    by_thread[thread["thread"]].append({"messages": messages})
                    assistant_turns[thread["thread"]] += sum(t["me"] for t in chunk)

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
