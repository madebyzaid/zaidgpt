# clean.py - ZaidGPT data cleaning. Reads Instagram and Telegram threads, fixes encoding,
# drops junk, merges turns, prints stats.
# Run from ~/zaidgpt:  python3 clean.py
# Raw data is never modified. Output goes to data/processed/.
import csv, json, glob, os, re, time
from collections import Counter

# ---------------- SETTINGS ----------------
raw_dir = os.path.expanduser("~/zaidgpt/data/raw")
out_dir = os.path.expanduser("~/zaidgpt/data/processed")
# Alt-to-alt threads (both sides are my accounts) are dropped. Folder names:
useless_threads = {
    "redacted_thread", "redacted_thread", "redacted_thread",
    "redacted_thread", "redacted_thread",
    "redacted_thread", "redacted_thread",
    "redacted_thread", "redacted_thread",
    "redacted_thread", "redacted_thread", "redacted_thread",
}
# My name in the Telegram export (the "from" field of my messages).
telegram_me = "telegram_name"
# Group chats (more than 2 people) are dropped; their names are collected here.
skipped_groups = set()

# Text Instagram writes by itself (not typed by anyone)
system_re = re.compile(
    r"(sent an attachment\.$|^Reacted .+ to your message\s*$|^Liked a message$|"
    r" sent (a|an) (photo|video|voice message|GIF|sticker)\.$|unsent a message$|"
    r"(started|ended) an? (video|audio) (chat|call)|^(Video chat|Audio call) ended|"
    r"missed (a|an|your) (video |audio )?(chat|call)|changed the (theme|group)|"
    r"(set|cleared) .{0,20}nickname|mentioned you in (their|a) story|"
    r"shared (a|an) .{0,30}story|"
    r"wasn.t notified about this message because they.re in quiet mode)", re.IGNORECASE)
url_re = re.compile(r"(https?://|www\.)\S+")


# Write one readable .txt per thread (for reading by hand, not for training).
# The folder is wiped and rebuilt on every run.
def write_readable(convs):
    readable_dir = os.path.join(out_dir, "readable")
    os.makedirs(readable_dir, exist_ok=True)
    for old in glob.glob(os.path.join(readable_dir, "*.txt")):
        os.remove(old)
    for c in convs:
        acc, kind, name = c["thread"].split("/")
        short_name = name.rsplit("_", 1)[0] if "_" in name else name
        file_name = f"{acc.replace('instagram-', '')}_{short_name}.txt"
        if os.path.exists(os.path.join(readable_dir, file_name)):  # same name twice in one account
            file_name = f"{acc.replace('instagram-', '')}_{name}.txt"
        with open(os.path.join(readable_dir, file_name), "w", encoding="utf-8") as fh:
            for t in c["turns"]:
                when = time.strftime("%Y-%m-%d %H:%M", time.localtime(t["ts"] / 1000))
                who = "Me" if t["me"] else "Them"
                fh.write(f"[{when}] {who}: {t['text']}\n")


# Return (text, None), or (None, reason) if the message is junk.
# Reels, photos etc. become a tag like [reel], so the reply after one still has its context.
def clean_text(m):
    if m["is_share"]:
        return m["share_tag"], None
    text, media = (m["text"] or "").strip(), m["media"]
    if system_re.search(text):
        return (media, None) if media else (None, "system/reaction")
    had_url = bool(url_re.search(text))
    text = url_re.sub("", text).strip()
    if media:
        return (media + "\n" + text).strip(), None
    if text:
        return text, None
    return ("[link]", None) if had_url else (None, "empty")


# The tag for an Instagram message's media, or None.
def instagram_media(m):
    for key, tag in [("photos", "[photo]"), ("videos", "[video]"), ("audio_files", "[voice]"),
                     ("sticker", "[sticker]"), ("gifs", "[gif]")]:
        if key in m:
            return tag
    return None


# The tag for a Telegram message's media, or None.
def telegram_media(m):
    if "photo" in m:
        return "[photo]"
    return {"sticker": "[sticker]", "voice_message": "[voice]", "video_message": "[video]",
            "video_file": "[video]", "animation": "[gif]"}.get(m.get("media_type"))


tag_re = re.compile(r"^\[(reel|forwarded|photo|video|voice|sticker|gif|link)\]$")


# True if a message is only tags, with no typed words.
def tags_only(text):
    return all(tag_re.match(line) for line in text.split("\n"))


# Join consecutive messages by one sender into a single turn.
def merge_turns(msgs):
    turns = []
    for m in msgs:
        last = turns[-1] if turns else None
        # 300000 ms = 5 minutes; same sender within this gap = one turn
        if last and last["sender"] == m["sender"] and m["ts"] - last["end"] <= 300000:
            last["text"] += "\n" + m["text"]
            last["end"] = m["ts"]
        else:
            turns.append({"sender": m["sender"], "text": m["text"], "ts": m["ts"], "end": m["ts"]})
    return turns


# Instagram stores UTF-8 as Latin-1 mojibake; undo it once.
def fix(s):
    if not isinstance(s, str):
        return s
    try:
        return s.encode("latin1").decode("utf8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s  # already fine


# Return all messages of a thread, oldest first, with fixed text.
def load_thread(thread_dir):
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
                "share_tag": "[reel]",
                "media": instagram_media(m),
            })
    msgs.sort(key=lambda m: m["ts"])
    return msgs


# A thread is a group chat if it has more than 2 participants OR more than 2 different
# senders (members who left are missing from participants but still have messages).
def is_group_chat(thread_dir):
    people = set()
    for f in glob.glob(os.path.join(thread_dir, "message_*.json")):
        with open(f, encoding="utf-8") as fh:
            data = json.load(fh)
        people |= {p.get("name") for p in data.get("participants", [])}
        people |= {m.get("sender_name") for m in data.get("messages", [])}
    return len(people) > 2


# Yield (kind, thread_name, path) for each thread in an account export.
def threads(account_dir):
    base = os.path.join(account_dir, "your_instagram_activity", "messages")
    for kind in ["inbox", "message_requests"]:
        for d in sorted(glob.glob(os.path.join(base, kind, "*/"))):
            name = os.path.basename(d.rstrip("/"))
            if name in useless_threads:
                continue
            if is_group_chat(d):
                skipped_groups.add(name)
                continue
            yield kind, name, d


# Instagram labels deleted/unavailable users with this name; never treat it as me
ignored_names = {"Instagram User"}


# The account owner appears in the most threads.
def detect_me(account_dir):
    counts = Counter()
    for _, _, d in threads(account_dir):
        counts.update({m["sender"] for m in load_thread(d)} - ignored_names)
    return counts.most_common(1)[0][0] if counts else None


# Telegram "text" is a string, or a list mixing strings and {"text": ...} pieces (links, bold).
def telegram_text(m):
    t = m.get("text", "")
    if isinstance(t, list):
        t = "".join(p if isinstance(p, str) else p.get("text", "") for p in t)
    return t


# Yield (thread_name, messages) for each personal chat in a Telegram export.
# Group chats and anything that is not a personal chat are skipped.
def telegram_chats():
    for f in sorted(glob.glob(os.path.join(raw_dir, "ChatExport_*", "result.json"))):
        with open(f, encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("type") != "personal_chat":
            skipped_groups.add(str(data.get("name")))
            continue
        # hyphens, not underscores: write_readable cuts a name at its last underscore
        name = re.sub(r"[^a-z0-9]+", "-", str(data.get("name", "")).lower()).strip("-") or str(data.get("id"))
        msgs = [{
            "sender": m.get("from", ""),
            "ts": int(m.get("date_unixtime", 0)) * 1000,
            "text": telegram_text(m),
            "is_share": "forwarded_from" in m,     # forwarded = not my words
            "share_tag": "[forwarded]",
            "media": telegram_media(m),
        } for m in data.get("messages", []) if m.get("type") == "message"]
        msgs.sort(key=lambda m: m["ts"])
        yield name, msgs


def main():
    os.makedirs(out_dir, exist_ok=True)
    stat_rows, convs, dropped = [], [], Counter()
    # Clean one thread, merge its turns and add it to the output lists.
    def process(acc_name, kind, name, msgs, me):
        kept, drop_reasons = [], Counter()
        for m in msgs:
            text, reason = clean_text(m)
            if reason:
                drop_reasons[reason] += 1
            else:
                kept.append({**m, "text": text})
        my_msgs = sum(m["sender"] == me and not tags_only(m["text"]) for m in kept)
        if my_msgs < 20:  # skip threads with fewer than 20 of my messages
            return
        dropped.update(drop_reasons)
        turns = merge_turns(kept)
        my_turns = sum(t["sender"] == me for t in turns)
        stat_rows.append([acc_name, kind, name, len(msgs), my_msgs, my_turns])
        convs.append({"thread": f"{acc_name}/{kind}/{name}", "turns": [
            {"me": t["sender"] == me, "sender": t["sender"], "ts": t["ts"],
             "end": t["end"], "text": t["text"]} for t in turns]})

    for acc in sorted(glob.glob(os.path.join(raw_dir, "instagram-*/"))):
        acc_name = os.path.basename(acc.rstrip("/")).rsplit("-", 4)[0]  # e.g. instagram-myaccount
        me = detect_me(acc)
        print(f"{acc_name}: me = {me!r}")
        for kind, name, d in threads(acc):
            process(acc_name, kind, name, load_thread(d), me)

    for name, msgs in telegram_chats():
        print(f"telegram: me = {telegram_me!r}")
        process("telegram", "personal", name, msgs, telegram_me)

    with open(os.path.join(out_dir, "turns.jsonl"), "w", encoding="utf-8") as fh:
        for c in convs:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    write_readable(convs)

    stat_rows.sort(key=lambda r: -r[4])
    with open(os.path.join(out_dir, "thread_stats.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["account", "kind", "thread", "total_msgs", "my_text_msgs", "my_turns"])
        w.writerows(stat_rows)

    total = sum(r[4] for r in stat_rows)
    print(f"\n{len(stat_rows)} threads, {total} of my text messages in {sum(r[5] for r in stat_rows)} turns (Instagram + Telegram)")
    print(f"group chats dropped: {len(skipped_groups)}: {sorted(skipped_groups)}")
    print(f"dropped from kept threads: {dict(dropped)}")
    print("top 10 threads by my messages:")
    for r in stat_rows[:10]:
        print(f"  {r[4]:6d}  {r[0]}/{r[1]}/{r[2]}")
    print(f"\nFull list: {out_dir}/thread_stats.csv")


if __name__ == "__main__":
    main()
