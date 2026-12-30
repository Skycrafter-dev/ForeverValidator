#!/usr/bin/env python3
"""Runs forevervalidator-search-matrix a map at a time and goes on after a crash or a stall.

  run_matrix.py OUT.jsonl TOOL PACKS ENGINE [tool options] -- LABEL=REPLAY[@BRANCH_MS]...

The first map runs every kind, the others the ones for every map (the tool's -k and -K choose otherwise). A row
that ends the process or shows nothing for STALL seconds (default 120, environment) is recorded as "crashed" or
"stalled", and the next kind runs in a new process.
"""
import json, os, queue, subprocess, sys, threading, time

def kinds(tool):
    text = subprocess.run([tool, "-L"], capture_output=True, text=True, check=True).stdout
    return [line.split("\t") for line in text.splitlines() if line]

def chosen(all_kinds, options, first):
    def value(flag):
        return options[options.index(flag) + 1].split(",") if flag in options else []
    def matches(names, name):
        return any(n == name or n.endswith("*") and name.startswith(n[:-1]) for n in names)
    only, without = value("-k"), value("-K")
    names = [k[0] for k in all_kinds if (matches(only, k[0]) if only else first or k[2])]
    return [n for n in names if not matches(without, n)]

def main():
    out, tool, packs, engine = sys.argv[1:5]
    rest = sys.argv[5:]
    at = rest.index("--")
    options, maps = rest[:at], rest[at + 1:]
    plain = [o for i, o in enumerate(options) if o not in ("-k", "-K") and (i == 0 or options[i - 1] not in ("-k", "-K"))]
    stall = float(os.environ.get("STALL", "120"))
    deadline = time.time() + float(os.environ.get("BUDGET", "1e9"))
    every = kinds(tool)
    with open(out, "a") as sink:
        for index, spec in enumerate(maps):
            todo = chosen(every, options, index == 0)
            while todo:
                if time.time() > deadline:
                    sink.write(json.dumps({"engine": engine, "map": spec.split("=")[0], "kind": ",".join(todo), "status": "not run", "message": "out of time"}) + "\n")
                    break
                process = subprocess.Popen([tool, packs, engine, *plain, "-k", ",".join(todo), spec],
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                lines = queue.Queue()
                def pump():
                    for line in process.stdout:
                        lines.put(line)
                    lines.put(None)
                errors = []
                threading.Thread(target=pump, daemon=True).start()
                threading.Thread(target=lambda: errors.extend(process.stderr), daemon=True).start()
                current, ended = None, None
                while True:
                    try:
                        line = lines.get(timeout=stall)
                    except queue.Empty:
                        ended = "stalled"
                        process.kill()
                        break
                    if line is None:
                        break
                    row = json.loads(line)
                    if row["status"] == "started":
                        current = row["kind"]
                        continue
                    if row["kind"] == "*":
                        todo = []
                    sink.write(line)
                    sink.flush()
                    if time.time() > deadline and current in todo and current != todo[-1]:
                        ended = "out of time"
                        process.kill()
                        break
                code = process.wait()
                if ended is None and code == 0:
                    break
                if ended == "out of time":
                    todo = todo[todo.index(current) + 1:]
                    continue
                sink.write(json.dumps({"engine": engine, "map": spec.split("=")[0], "kind": current or "*", "status": ended or "crashed",
                                       "message": ("exit %d " % code) + "".join(errors)[-600:]}) + "\n")
                sink.flush()
                todo = todo[todo.index(current) + 1:] if current in todo else []

main()
