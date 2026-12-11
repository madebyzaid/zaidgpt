"""clean.py - ZaidGPT data cleaning. Reads threads, fixes encoding, drops junk,
merges turns, prints stats.
Run from ~/zaidgpt:  python3 clean.py
Raw data is never modified. Output goes to data/processed/.
"""
import csv, json, glob, os, re
from collections import Counter

# ---------------- SETTINGS ----------------
RAW = os.path.expanduser("~/zaidgpt/data/raw")
OUT = os.path.expanduser("~/zaidgpt/data/processed")
INCLUDE_REQUESTS = True      # include message_requests/ threads
MERGE_GAP_MIN = 5            # same sender within this gap = one turn
MIN_MY_MSGS = 20             # v1: skip threads with fewer than 20 of my messages
# v1: alt-to-alt threads (both sides are my accounts) are dropped. Folder names:
DROP_THREADS = {
    "redacted_thread", "redacted_thread", "redacted_thread",
    "redacted_thread", "redacted_thread",
    "redacted_thread", "redacted_thread",
    "redacted_thread", "redacted_thread",
    "redacted_thread", "redacted_thread", "redacted_thread",
}
# Override if auto-detect picks the wrong name: {"instagram-myaccount": "Zaid"}
ME_OVERRIDE = {}
# ------------------------------------------

# Text Instagram writes by itself (not typed by anyone)
SYSTEM_RE = re.compile(
    r"(sent an attachment\.$|^Reacted .+ to your message\s*$|^Liked a message$|"
    r" sent (a|an) (photo|video|voice message|GIF|sticker)\.$|unsent a message$|"
    r"(started|ended) an? (video|audio) (chat|call)|^(Video chat|Audio call) ended|"
    r"missed (a|an|your) (video |audio )?(chat|call)|changed the (theme|group)|"
    r"(set|cleared) .{0,20}nickname|mentioned you in (their|a) story|"
    r"shared (a|an) .{0,30}story)", re.IGNORECASE)
URL_RE = re.compile(r"(https?://|www\.)\S+")


def clean_text(m):
    """Return (text, None), or (None, reason) if the message is junk."""
    text = m["text"]
    if m["is_share"]:
        return None, "share"
    if not text:
        return None, "media/empty"
    if SYSTEM_RE.search(text.strip()):
        return None, "system/reaction"
    text = URL_RE.sub("", text).strip()
    if not text:
        return None, "link only"
    return text, None


def merge_turns(msgs):
    """Join consecutive messages by one sender into a single turn."""
    turns = []
    for m in msgs:
        last = turns[-1] if turns else None
        if last and last["sender"] == m["sender"] and m["ts"] - last["end"] <= MERGE_GAP_MIN * 60000:
            last["text"] += "\n" + m["text"]
            last["end"] = m["ts"]
        else:
            turns.append({"sender": m["sender"], "text": m["text"], "ts": m["ts"], "end": m["ts"]})
    return turns


def fix(s):
    """Instagram stores UTF-8 as Latin-1 mojibake; undo it once."""
    if not isinstance(s, str):
        return s
    try:
        return s.encode("latin1").decode("utf8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s  # already fine


def load_thread(thread_dir):
    """Return all messages of a thread, oldest first, with fixed text."""
    msgs = []
    for f in glob.glob(os.path.join(thread_dir, "message_*.json")):
        with open(f, encoding="utf-8") as fh:
            data = json.load(fh)
        for m in data.get("messages", []):
            msgs.append({
                "sender": fix(m.get("sender_name", "")),
                "ts": m.get("timestamp_ms", 0),
                "text": fix(m.get("content")),
                "is_share": "share" in m,
            })
    msgs.sort(key=lambda m: m["ts"])
    return msgs


def threads(account_dir):
    """Yield (kind, thread_name, path) for each thread in an account export."""
    base = os.path.join(account_dir, "your_instagram_activity", "messages")
    kinds = ["inbox"] + (["message_requests"] if INCLUDE_REQUESTS else [])
    for kind in kinds:
        for d in sorted(glob.glob(os.path.join(base, kind, "*/"))):
            name = os.path.basename(d.rstrip("/"))
            if name in DROP_THREADS:
                continue
            yield kind, name, d


# Instagram labels deleted/unavailable users with this name; never treat it as me
IGNORE_NAMES = {"Instagram User"}


def detect_me(account_dir):
    """The account owner appears in the most threads."""
    c = Counter()
    for _, _, d in threads(account_dir):
        c.update({m["sender"] for m in load_thread(d)} - IGNORE_NAMES)
    return c.most_common(1)[0][0] if c else None


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, convs, dropped = [], [], Counter()
    for acc in sorted(glob.glob(os.path.join(RAW, "instagram-*/"))):
        acc_name = os.path.basename(acc.rstrip("/")).rsplit("-", 4)[0]  # e.g. instagram-myaccount
        me = ME_OVERRIDE.get(acc_name) or detect_me(acc)
        print(f"{acc_name}: me = {me!r}")
        for kind, name, d in threads(acc):
            msgs = load_thread(d)
            kept, why = [], Counter()
            for m in msgs:
                text, reason = clean_text(m)
                if reason:
                    why[reason] += 1
                else:
                    kept.append({**m, "text": text})
            mine = sum(m["sender"] == me for m in kept)
            if mine < MIN_MY_MSGS:
                continue
            dropped += why
            turns = merge_turns(kept)
            my_turns = sum(t["sender"] == me for t in turns)
            rows.append([acc_name, kind, name, len(msgs), mine, my_turns])
            convs.append({"thread": f"{acc_name}/{kind}/{name}", "turns": [
                {"me": t["sender"] == me, "sender": t["sender"], "ts": t["ts"],
                 "end": t["end"], "text": t["text"]} for t in turns]})

    with open(os.path.join(OUT, "turns.jsonl"), "w", encoding="utf-8") as fh:
        for c in convs:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    rows.sort(key=lambda r: -r[4])
    with open(os.path.join(OUT, "thread_stats.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["account", "kind", "thread", "total_msgs", "my_text_msgs", "my_turns"])
        w.writerows(rows)

    tot = sum(r[4] for r in rows)
    print(f"\n{len(rows)} threads, {tot} of my text messages in {sum(r[5] for r in rows)} turns (Instagram only)")
    print(f"dropped from kept threads: {dict(dropped)}")
    print("top 10 threads by my messages:")
    for r in rows[:10]:
        print(f"  {r[4]:6d}  {r[0]}/{r[1]}/{r[2]}")
    print(f"\nFull list: {OUT}/thread_stats.csv")


if __name__ == "__main__":
    main()
