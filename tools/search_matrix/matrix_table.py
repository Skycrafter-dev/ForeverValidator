#!/usr/bin/env python3
"""Tables from forevervalidator-search-matrix's JSON lines.

  matrix_table.py FILE.jsonl...                  one table per engine and batch size, slowest first
  matrix_table.py --against OLD.jsonl NEW.jsonl  the speed ratio of each row and whether the results are the same
  matrix_table.py --across OLD.jsonl NEW.jsonl   the same between two engines that have to agree (delegate and cuda,
                                                 twin-cpu and twin-gpu)

ratio: simulated ticks per second against the plain search on the first map with a "plain" row, same engine and
asked batch. window: the same against the plain velocity search in the row's own window (what the kind itself costs,
without what the place on the map costs). atts: attempts per second against that same window's plain search. A row
On a CPU engine every rate is per second of CPU time of one thread, so other work on the computer counts less. A row
under 0.70 is a cliff (marked *). M ticks/s/TFLOPS uses 19.18 (RTX 5060); --tflops N changes it.
"""
import json, sys
from collections import defaultdict

CPUS = ("cpu", "twin-cpu", "delegate")
TWINS = {"finish": "finish-plain", "checkpoint": "checkpoint-plain", "mid": "plain", "short": "window-short", "long": "window-long", "race": "window-race"}

def read(paths):
    rows = []
    for path in paths:
        with open(path) as lines:
            rows += [json.loads(line) for line in lines if line.strip()]
    for r in rows:
        if r["engine"] in CPUS and r.get("cpu_seconds"):
            r["ticks_per_s"], r["attempts_per_s"] = r["ticks"] / r["cpu_seconds"], r["attempts"] / r["cpu_seconds"]
    return rows

def key(row):
    return row["engine"], "max" if row.get("asked") == "max" else row.get("batch"), row["map"], row["kind"]

def number(value, digits=2):
    return "-" if value is None else "%.*f" % (digits, value)

def tables(rows, tflops):
    done = {key(r): r for r in rows if r["status"] == "ok" and "ticks_per_s" in r}
    groups = defaultdict(list)
    for k, r in done.items():
        groups[k[:2]].append((k, r))
    for (engine, batch), members in sorted(groups.items(), key=str):
        base = next((r for k, r in members if k[3] == "plain"), None)
        gpu = engine in ("cuda", "hip", "twin-gpu")
        print("\n## %s, batch %s%s\n" % (engine, batch, " (plain: %.2f M ticks/s, %.0f attempts/s on %s)" % (
            base["ticks_per_s"] / 1e6, base["attempts_per_s"], base["map"]) if base else ""))
        print("| ratio | window | atts | map | kind | batch | attempts/s | M ticks/s | %s | ticks/attempt | launches/batch | longest ms | MiB | path |" %
              ("M ticks/s/TFLOPS" if gpu else "M ticks/s/core"))
        print("|" + "---|" * 14)
        out = []
        for k, r in members:
            ratio = r["ticks_per_s"] / base["ticks_per_s"] if base else None
            own = done.get((engine, batch, k[2], TWINS.get(r["window"])))
            window = r["ticks_per_s"] / own["ticks_per_s"] if own else None
            attempts = r["attempts_per_s"] / own["attempts_per_s"] if own else None
            out.append((ratio if ratio is not None else 0.0, k, r, window, attempts))
        for ratio, k, r, window, attempts in sorted(out, key=lambda x: x[0]):
            per = r["ticks_per_s"] / 1e6 / (tflops if gpu else 1)
            print("| %s%s | %s%s | %s | %s | %s | %d | %.0f | %.2f | %.3f | %.0f | %s | %s | %s | %s |" % (
                number(ratio), "*" if ratio < 0.7 else "", number(window), "*" if window is not None and window < 0.7 else "", number(attempts),
                k[2], k[3], r["batch"], r["attempts_per_s"], r["ticks_per_s"] / 1e6, per, r["ticks"] / r["attempts"],
                number(r["launches"] / r["batches"], 1) if r.get("launches") else "-", number(r.get("longest_launch_ms"), 1),
                "%.0f" % (r["resident_bytes"] / 2**20) if r.get("resident_bytes") else "-", way(r) or r.get("path", "")))
    other = [r for r in rows if r["status"] not in ("ok", "does not apply")]
    if other:
        print("\n## Refused, failed or not run\n\n| engine | map | kind | batch | status | message |\n|---|---|---|---|---|---|")
        for r in other:
            print("| %s | %s | %s | %s | %s | %s |" % (r["engine"], r["map"], r["kind"], r.get("batch", "-"), r["status"], r.get("message", "").replace("|", "/").strip()))

def way(row):
    """The exact engine's own words on the kernel it took, short."""
    text = row.get("way", "")
    for line in text.splitlines():
        if line.startswith("no search core: "):
            return "old kernel: " + line[16:]
    core = next((line for line in text.splitlines() if line.startswith("core: ")), "")
    table = "map table" if "map table: there" in text else "lists"
    return (core.split(",")[0] + ", " + table) if core else ""

def against(old, new, across):
    key_of = (lambda r: key(r)[1:]) if across else key
    olds = {key_of(r): r for r in read([old]) if r["status"] == "ok"}
    different = 0
    print("| engine | batch | map | kind | attempts/s new/old | first batch | results | way |\n|---|---|---|---|---|---|---|---|")
    for r in read([new]):
        if r["status"] != "ok" or key_of(r) not in olds:
            continue
        o = olds[key_of(r)]
        a, b = o.get("hashes") or o.get("each"), r.get("hashes") or r.get("each")
        n = min(len(a), len(b))
        same = a[:n] == b[:n] and o.get("batch") == r.get("batch")
        different += not same
        speed = r["attempts_per_s"] / o["attempts_per_s"] if "attempts_per_s" in r and "attempts_per_s" in o else None
        first = o["first_batch_ms"] / r["first_batch_ms"] if o.get("first_batch_ms") and r.get("first_batch_ms") else None
        print("| %s | %s | %s | %s | %s | %s | %s | %s |" % (*key(r), number(speed), number(first), "same (%d)" % n if same else "DIFFERENT", way(r)))
    print("\n%d rows differ" % different)
    return different != 0

arguments = sys.argv[1:]
flops = 19.18
if "--tflops" in arguments:
    i = arguments.index("--tflops")
    flops = float(arguments[i + 1])
    del arguments[i:i + 2]
if arguments[:1] in (["--against"], ["--across"]):
    sys.exit(against(*arguments[1:3], arguments[0] == "--across"))
tables(read(arguments), flops)
