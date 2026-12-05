"""clean.py - ZaidGPT data cleaning. Step 1: read threads + fix encoding + stats.
Run from ~/zaidgpt:  python3 clean.py
Raw data is never modified. Output goes to data/processed/.
"""
import csv, json, glob, os
from collections import Counter

# ---------------- SETTINGS ----------------
RAW = os.path.expanduser("~/zaidgpt/data/raw")
OUT = os.path.expanduser("~/zaidgpt/data/processed")
INCLUDE_REQUESTS = True      # include message_requests/ threads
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
                "has_media": any(k in m for k in ("photos", "videos", "audio_files", "share", "sticker")),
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
    rows = []
    for acc in sorted(glob.glob(os.path.join(RAW, "instagram-*/"))):
        acc_name = os.path.basename(acc.rstrip("/")).rsplit("-", 4)[0]  # e.g. instagram-myaccount
        me = ME_OVERRIDE.get(acc_name) or detect_me(acc)
        print(f"{acc_name}: me = {me!r}")
        for kind, name, d in threads(acc):
            msgs = load_thread(d)
            mine = [m for m in msgs if m["sender"] == me and m["text"]]
            if len(mine) < MIN_MY_MSGS:
                continue
            rows.append([acc_name, kind, name, len(msgs), len(mine)])

    rows.sort(key=lambda r: -r[4])
    with open(os.path.join(OUT, "thread_stats.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["account", "kind", "thread", "total_msgs", "my_text_msgs"])
        w.writerows(rows)

    tot = sum(r[4] for r in rows)
    print(f"\n{len(rows)} threads, {tot} of my text messages (Instagram only)")
    print("top 10 threads by my messages:")
    for r in rows[:10]:
        print(f"  {r[4]:6d}  {r[0]}/{r[1]}/{r[2]}")
    print(f"\nFull list: {OUT}/thread_stats.csv")


if __name__ == "__main__":
    main()
