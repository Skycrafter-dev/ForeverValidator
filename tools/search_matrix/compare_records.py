#!/usr/bin/env python3
"""compare_records.py OLD.jsonl OLD_DIR NEW.jsonl NEW_DIR [--stops]: two builds with the records patch (every attempt's result, 56 bytes each,
written by "-S DIR"), the same searches. Without --stops every record has to be the same. With --stops the new build may have ended an attempt
early (no result, or a poorer one) if the old result was no better than the best before its batch and is not the search's best, or may have kept
one that the old build left out for the same reason ("kept"). A finish time is measured only until it is certainly later than an earlier
attempt's, stops or not: which attempts that leaves out goes by which were measured first, so those kinds are always compared as with --stops.
The summaries (hashes of best, ties, improvements, counts, totals) have to be the same in both ways. Nothing compared is a failure."""
import json, os, struct, sys

SIZE = 56
stops = "--stops" in sys.argv
old_rows, old_dir, new_rows, new_dir = [a for a in sys.argv[1:] if a != "--stops"]


def rows(path):
    found = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("status") != "started":
            found[r.get("map"), r.get("kind"), r.get("batch", 0)] = r
    return found


def records(folder, key):
    path = os.path.join(folder, "%s-%s-%s.bin" % key)
    return open(path, "rb").read() if os.path.exists(path) else b""


old, new = rows(old_rows), rows(new_rows)
total = dict(rows=0, attempts=0, stopped=0, poorer=0, kept=0, differ=0, summaries=0, refused=0, missing=0)
bad = []
for key, a in sorted(old.items(), key=str):
    b = new.get(key)
    if b is None:
        total["missing"] += 1; bad.append((key, "no such row in the new results")); continue
    if a["status"] != "ok" or b["status"] != "ok":
        if (a["status"], a.get("message")) == (b["status"], b.get("message")): total["refused"] += 1
        else: total["differ"] += 1; bad.append((key, "%s %s | %s %s" % (a["status"], a.get("message"), b["status"], b.get("message"))))
        continue
    total["rows"] += 1
    n = min(len(a["hashes"]), len(b["hashes"]))
    if a["hashes"][:n] != b["hashes"][:n] or (len(a["hashes"]) != len(b["hashes"])):
        total["summaries"] += 1; bad.append((key, "summaries differ from batch %d (%d and %d batches)" % (next((i for i in range(n) if a["hashes"][i] != b["hashes"][i]), n), len(a["hashes"]), len(b["hashes"]))))
    x, y = records(old_dir, key), records(new_dir, key)
    if not x or len(x) != len(y):
        total["differ"] += 1; bad.append((key, "records: %d and %d" % (len(x) // SIZE, len(y) // SIZE))); continue
    total["attempts"] += len(x) // SIZE
    if x == y: continue
    sign = 1 if a.get("higher_is_better") else -1
    best, wrong = None, 0          # (best: over the records before, of both builds)
    early = stops or key[1] in ("finish-time", "promote-finish")
    for i in range(0, len(x), SIZE):
        u, v = struct.unpack_from("<4dQ4I", x, i), struct.unpack_from("<4dQ4I", y, i)
        valid = u[7] & 1
        if x[i:i + SIZE] != y[i:i + SIZE]:
            beaten = valid and best is not None and sign * u[0] <= sign * best
            if early and beaten and not v[7] & 1: total["stopped"] += 1
            elif early and beaten and sign * v[0] <= sign * u[0]: total["poorer"] += 1
            elif early and best is not None and v[7] & 1 and sign * v[0] <= sign * best and (not valid or sign * u[0] <= sign * best): total["kept"] += 1
            else:
                wrong += 1
                if wrong <= 2: bad.append((key, "attempt %d: %s | %s" % (i // SIZE, u, v)))
        for w in (u, v):
            if w[7] & 1 and (best is None or sign * w[0] > sign * best): best = w[0]
    total["differ"] += wrong
    if wrong: bad.append((key, "%d attempts differ" % wrong))
for key, what in bad[:60]:
    print("  ", "%s %s batch %s:" % key, what)
good = total["attempts"] and not (total["differ"] or total["summaries"] or total["missing"])
print("SAME" if good else "DIFFERS", " ".join("%s %d" % t for t in total.items()))
sys.exit(0 if good else 1)
