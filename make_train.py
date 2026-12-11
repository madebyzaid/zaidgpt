# make_train.py - ZaidGPT: turns data/processed/turns.jsonl into data/processed/train.jsonl
# Each line is one training example: {"messages": [system, user/assistant, ...]}
# "me" turns become role "assistant", everyone else "user".
# Run from ~/zaidgpt after clean.py:  python3 make_train.py
import json, os

turns_file = os.path.expanduser("~/zaidgpt/data/processed/turns.jsonl")
train_file = os.path.expanduser("~/zaidgpt/data/processed/train.jsonl")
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
    examples, assistant_turns = [], 0
    with open(turns_file, encoding="utf-8") as fh:
        for line in fh:
            thread = json.loads(line)
            if not thread["turns"]:
                continue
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
                    examples.append({"messages": messages})
                    assistant_turns += sum(t["me"] for t in chunk)

    with open(train_file, "w", encoding="utf-8") as fh:
        for e in examples:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")

    print(f"{len(examples)} training examples, {assistant_turns} of my turns")
    print(f"average {assistant_turns / max(len(examples), 1):.1f} of my turns per example")
    print(f"Written to {train_file}")


if __name__ == "__main__":
    main()
