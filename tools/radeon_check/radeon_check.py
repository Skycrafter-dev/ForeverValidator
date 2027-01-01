#!/usr/bin/env python3
"""Checks the exact GPU search on this computer's Radeon card (Linux with ROCm, RX 6000 or later).

    python3 tools/radeon_check/radeon_check.py --packs PACKS

PACKS is the folder with Stadium.pak, Island.pak and the others.

1. Builds a small search program with ROCm, for the card it finds. Nothing runs on the card meanwhile.
2. Prints the scratch memory that each search kernel is about to use. Some sizes are slow on Radeon cards, or once made the driver reset
   the display. If a kernel has no safe size, it stops here.
3. Runs nine searches, each with 256 attempts first, then with 4,100 and 61,440; with the new kernels and, up to 4,100, with the old ones.
   All of it ends after a minute at the latest; what had no time is listed as "no time".
4. Compares the results with the known ones and prints a table, also into radeon-check-result.txt: please send that file back.

It sends nothing anywhere and writes only to its build folder and that file. --build-only stops after step 2.
"""
import argparse, os, re, shutil, struct, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SECONDS = 60.0   # from the first search to the last, loading included
NAMES = ["short-speed", "wide-speed", "mid-checkpoint", "wide-distance", "long-finish", "short-distance", "clips-speed", "island-speed", "script-point"]
# The check sums of two batches: the same on NVIDIA cards, old and new, whichever kernels ran.
KNOWN = {
    256: {"short-speed": "4767efffb842701e", "wide-speed": "1c66b3f5c096e1cc", "mid-checkpoint": "31e258106e355fcc", "wide-distance": "bd67796d4b3e3aa6",
           "long-finish": "84db70713f5ce634", "short-distance": "27ea32dc7037b642", "clips-speed": "a311f7fa7452faf6", "island-speed": "f86ada869ca81b67",
           "script-point": "bc7f571795f3a951"},
    4100: {"short-speed": "639ce124fc899cde", "wide-speed": "3bef058bfb540acb", "mid-checkpoint": "de1f68246fe472d4", "wide-distance": "793cb9b33d977452",
            "long-finish": "362d801af2d849e8", "short-distance": "380e8e0a26348657", "clips-speed": "a295acfbc4f16004", "island-speed": "4633bc7698b59d37",
            "script-point": "d738c8e55f0eb5e2"},
    61440: {"short-speed": "67a15ff9d4aa946c", "wide-speed": "d620ef26926d22ac", "mid-checkpoint": "ef1e2a2bbeeb1bdc", "wide-distance": "ef204f548484ee6d",
            "long-finish": "c86a83e23029538c", "short-distance": "498ea76d3be84876", "clips-speed": "3a0f447c3bbfdf20", "island-speed": "2a5b2d9d428b3086"},
    15360: {"script-point": "e46ad623ce8b509f"},
}


# ---- the kernels' scratch memory, read from the program before anything runs on the card ----
def unpack(data, at):
    """The MessagePack value at 'at' (what the kernels' metadata uses), and where the next one starts."""
    kind = data[at]
    at += 1

    def number(width):
        nonlocal at
        value = int.from_bytes(data[at:at + width], "big")
        at += width
        return value

    if kind < 0x80: return kind, at
    if kind < 0x90 or kind in (0xDE, 0xDF):
        table = {}
        for _ in range(kind & 0x0F if kind < 0x90 else number(2 if kind == 0xDE else 4)):
            key, at = unpack(data, at)
            table[key], at = unpack(data, at)
        return table, at
    if kind < 0xA0 or kind in (0xDC, 0xDD):
        items = []
        for _ in range(kind & 0x0F if kind < 0xA0 else number(2 if kind == 0xDC else 4)):
            item, at = unpack(data, at)
            items.append(item)
        return items, at
    if kind < 0xC0 or kind in (0xD9, 0xDA, 0xDB):
        size = kind & 0x1F if kind < 0xC0 else number({0xD9: 1, 0xDA: 2, 0xDB: 4}[kind])
        return data[at:at + size].decode("utf-8", "replace"), at + size
    if kind == 0xC0: return None, at
    if kind in (0xC2, 0xC3): return kind == 0xC3, at
    if 0xCC <= kind <= 0xCF: return number({0xCC: 1, 0xCD: 2, 0xCE: 4, 0xCF: 8}[kind]), at
    raise ValueError("unexpected MessagePack type")


def kernels(path):
    """(name, scratch bytes a thread) of every Radeon kernel in the program."""
    data = open(path, "rb").read()
    out, at = [], 0
    while True:
        at = data.find(b"AMDGPU\0", at)
        if at < 0: return out
        if at >= 12:
            name, size, kind = struct.unpack_from("<III", data, at - 12)
            if name == 7 and kind == 32:   # NT_AMDGPU_METADATA
                try:
                    out += [(k[".name"], k[".private_segment_fixed_size"]) for k in unpack(data[at + 8:at + 8 + size], 0)[0].get("amdhsa.kernels", [])]
                except (ValueError, IndexError, AttributeError, KeyError):
                    pass
        at += 7


def safe(scratch):
    """As hip_scratch::Safe (src/simulation/backends/hip/hip_scratch_guard.h)."""
    return scratch != 0 and (scratch * 32 + 1023) // 1024 % 4 != 0


TABLE = "by the map table (not used without a safe size)"
KINDS = (("SearchCoreScriptKernel", "new, maps with scripts"), ("SearchCorePlainScriptKernel", "new, maps with scripts, plain"), ("SearchCoreClipsKernel", "new, race clips"), ("SearchCoreCarsKernel", "new, other cars"),
         ("SearchCoreWideKernel", "new, clips and other cars with conditions, programs or stunts"), ("SearchCoreJudgedKernel", "new, Stadium with conditions, programs or stunts"), ("SearchCoreJudgedCarsKernel", "new, other cars with conditions, programs or stunts"),
         ("SearchCoreFinishKernel", "new, Stadium at a finish"), ("SearchCoreKernel", "new, Stadium"),
         ("SearchCoreTableKernel", TABLE), ("SearchCoreClipsTableKernel", TABLE), ("SearchCorePlainScriptTableKernel", TABLE), ("SearchCoreCarsTableKernel", TABLE),
         ("SearchCoreWideTableKernel", TABLE), ("SearchCoreJudgedTableKernel", TABLE), ("SearchCoreJudgedCarsTableKernel", TABLE), ("SearchCoreFinishTableKernel", TABLE),
         ("GenerateSearchCandidatesKernel", "making attempts"), ("SimulateSearchCandidatesKernel", "old"),
         ("RefineSearchFinishTimesKernel", "exact finish time"))
UNUSED = "exact finish time, maps with scripts (none of the nine searches uses it)"


def look_at_scratch(program, say):
    """Prints which size each search kernel takes: the first safe one of its entries, as the program does. False: one has none."""
    groups = {}
    for name, scratch in kernels(program):
        kind = next((text for part, text in KINDS if part in name), None)
        if kind is None: continue
        if kind == "exact finish time" and re.search(r"Lb[01]ELb[01]ELb1E", name): kind = UNUSED
        shift = re.search(r"Lm(0|64|128)E", name)
        groups.setdefault((kind, re.sub(r"Lm(0|64|128)E", "", name, count=1)), []).append((int(shift[1]) if shift else 0, scratch))
    if not any(kind.startswith(("new", "old")) for kind, _ in groups):
        say("No search kernel for a Radeon card was found in the program.")
        return False
    good, lines = True, {}
    for (kind, _), entries in sorted(groups.items()):
        sizes = [size for _, size in sorted(entries)]
        used = next((size for size in sizes if safe(size)), None)
        if used is None and kind not in (UNUSED, TABLE): good = False
        text = "%s bytes a thread" % format(used, ",") if used else "NO SAFE SIZE (%s)" % ", ".join(map(str, sizes))
        if text not in lines.setdefault(kind, []): lines[kind].append(text)
    say("Scratch memory that the search kernels are about to use:")
    for kind, texts in lines.items(): say("  %s: %s" % (kind, "; ".join(texts)))
    say("  All sizes that this test uses are safe." if good else "  Not every size is safe on Radeon cards.")
    return good


# ---- the build ----
def stop(text):
    print("\nSTOPPED: " + text)
    sys.exit(1)


def find_rocm(given):
    for place in (given, os.environ.get("ROCM_PATH"), os.environ.get("HIP_PATH"), "/opt/rocm", "/usr"):
        if place and os.path.exists(os.path.join(place, "include", "hip", "hip_runtime.h")): return os.path.realpath(place)
    stop("ROCm was not found. Install it, or name its folder with --rocm.")


def card_of(rocm):
    """The class and the name of the Radeon card with the most compute units, as the engine chooses it."""
    program = next((p for p in (os.path.join(rocm, "bin", "rocminfo"), shutil.which("rocminfo")) if p and os.path.exists(p)), None)
    if program is None: return None, "?"
    try:
        text = subprocess.run([program], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None, "?"
    best = (0, None, "?")
    for agent in text.split("Agent ")[1:]:
        gfx, name, units = (re.search(p, agent) for p in (r"\n\s+Name:\s+(gfx[0-9a-f]+)", r"Marketing Name:\s+(.+)", r"Compute Unit:\s+(\d+)"))
        if gfx and int(units[1]) if units else gfx: best = max(best, (int(units[1]) if units else 1, gfx[1], name[1].strip() if name else "?"))
    return best[1], best[2]


def build(o, rocm, gfx):
    for tool in ("cmake", "ninja"):
        if not shutil.which(tool): stop("%s was not found. 'pip install cmake ninja' brings both." % tool)
    version = re.search(r"(\d+)\.(\d+)", subprocess.run(["cmake", "--version"], capture_output=True, text=True).stdout)
    if (int(version[1]), int(version[2])) < (3, 30): stop("CMake 3.30 or newer is needed, this is %s. 'pip install cmake' brings a newer one." % version[0])
    if not os.path.exists(os.path.join(rocm, "include", "hipcub", "hipcub.hpp")) and "hipcub" not in o.hip_flags:
        stop("hipCUB was not found in %s. Install its package (hipcub-dev, hipcub-devel or hipcub)." % rocm)
    clang = next((c for c in (os.path.join(rocm, p, "clang++") for p in ("llvm/bin", "lib/llvm/bin")) if os.path.exists(c)), None) or os.environ.get("HIPCXX")
    if clang is None: stop("ROCm's clang++ was not found in %s. Name it in the variable HIPCXX." % rocm)
    os.makedirs(o.build, exist_ok=True)
    log = os.path.join(o.build, "build.log")
    # (ROCm's headers before those of another HIP in /usr/include, which a distribution may have brought in)
    flags = "--rocm-path=%s %s %s" % (rocm, "" if rocm == "/usr" else "-isystem %s/include" % rocm, o.hip_flags)
    configure = ["cmake", "-S", HERE, "-B", o.build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_HIP_PLATFORM=amd", "-DCMAKE_HIP_COMPILER=" + clang,
                 "-DCMAKE_HIP_COMPILER_ROCM_ROOT=" + rocm, "-DCMAKE_PREFIX_PATH=" + rocm, "-DCMAKE_HIP_ARCHITECTURES=" + gfx, "-DCMAKE_HIP_FLAGS=" + flags,
                 "-DFOREVERVALIDATOR_HIP_INCLUDE_DIR=" + rocm + "/include", "-DFOREVERVALIDATOR_ENABLE_HIP=ON", "-DFOREVERVALIDATOR_ENABLE_CUDA=OFF",
                 "-DFOREVERVALIDATOR_ENABLE_VULKAN=OFF", "-DFOREVERVALIDATOR_BUILD_CLI=OFF", "-DFOREVERVALIDATOR_BUILD_TESTS=OFF",
                 "-DFOREVERVALIDATOR_ENABLE_RELEASE_IPO=OFF"] + ["-D" + d for d in o.define]
    print("Building for %s with %d compilers at once (--jobs). The kernels are large: this takes a while. Log: %s" % (gfx, o.jobs, log), flush=True)
    started = time.time()
    with open(log, "w") as out:
        for command in (configure, ["cmake", "--build", o.build, "--target", "radeon-check", "-j", str(o.jobs)]):
            if subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, env=dict(os.environ, HIP_PLATFORM="amd", ROCM_PATH=rocm)).returncode == 0: continue
            out.flush()
            lines = open(log, errors="replace").readlines()
            print("".join([l for l in lines if re.search(r"error|Error|Could NOT", l)][:15] or lines[-15:]))
            stop("the build failed. Please send back %s." % log)
    print("Built in %.0f minutes." % ((time.time() - started) / 60.0))
    return os.path.join(o.build, "radeon-check")


# ---- the searches ----
def search(o, program, rocm):
    """Everything the program says, line by line; it is stopped when the time is over."""
    env = dict(os.environ, FOREVERVALIDATOR_CORE_SAYS="1", LD_LIBRARY_PATH=os.pathsep.join(filter(None, [rocm and rocm != "/usr" and rocm + "/lib", os.environ.get("LD_LIBRARY_PATH")])))
    env.pop("FOREVERVALIDATOR_NO_SEARCH_CORE", None)
    command = [program, o.packs, os.path.join(ROOT, "tests", "data"), os.path.join(HERE, "replays"), str(SECONDS - 5.0)] + (["cuda"] if o.cuda else [])
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=env)
    killed = []
    timer = threading.Timer(SECONDS, lambda: (killed.append(True), process.kill()))
    timer.start()
    lines = []
    for line in process.stdout:
        lines.append(line.rstrip("\n"))
        f = lines[-1].split("\t")
        if f[0] == "NEXT": print("  %s, %s kernels, %s attempts" % (f[1], f[2], f[3]), flush=True)
    code = process.wait()
    timer.cancel()
    return lines, "stopped after %.0f s" % SECONDS if killed else code


def report(lines, code, say):
    found, refused, last = {}, {}, None
    for line in lines:
        f = line.split("\t")
        if f[0] == "NEXT": last = (f[1], f[2], int(f[3]))
        elif f[0] == "C" and len(f) == 9: found[(f[1], f[2], int(f[3]))] = (float(f[4]), f[5], f[6], f[7], f[8].strip())
        elif line.startswith("no search core") and last and last[1] == "new": refused[last[0]] = line[len("no search core: "):]
    late = {tuple(l.split("\t")[1:4]) for l in lines if l.startswith("LATE\t") and l.count("\t") == 3}
    core = not all(name in refused for name, who, _ in found if who == "new") if found else False
    same = wrong = missing = 0

    def cell(name, who, size):
        nonlocal same, wrong, missing
        got = found.get((name, who, size))
        if got is None:
            missing += 1
            return "no time" if (name, who, str(size)) in late or (code == 0) else "did not run"
        if got[4] == KNOWN[size][name]:
            same += 1
            return "same, %s/s" % format(round(got[0]), ",")
        wrong += 1
        return "DIFFERENT (%s)" % got[4]

    say("| Search | New, 256 | Old, 256 | New, 4,100 | Old, 4,100 | New, 61,440 | Longest launch, ms | Card memory, MB |")
    say("|---|---|---|---|---|---|---|---|")
    for name in NAMES:
        largest = 15360 if name == "script-point" else 61440
        cells = [cell(name, "new", 256), cell(name, "old", 256), cell(name, "new", 4100), cell(name, "old", 4100), cell(name, "new", largest)]
        rows = [v for (n, _, _), v in found.items() if n == name]
        say("| %s | %s | %s | %s |" % (name, " | ".join(cells), max((float(v[1]) for v in rows), default=""), max((int(v[2]) for v in rows), default="")))
    say("(\"same\": the result is the known one; behind it attempts a second. script-point's largest batch is 15,360.)")
    if refused: say(("Without the new kernels: " if core else "This version has no new kernels for this card, so \"new\" and \"old\" are the same ones: ") + "; ".join("%s (%s)" % r for r in sorted(refused.items())))
    say("RESULT: %d the same as known, %d DIFFERENT, %d not run" % (same, wrong, missing) + ("" if code == 0 else "; the program ended with: %s, at: %s" % (code, " ".join(map(str, last)) if last else "its start")))
    return wrong == 0 and missing == 0 and code == 0


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--packs", required=True, help="folder with Stadium.pak, Island.pak ...")
    a.add_argument("--rocm", default="", help="ROCm's folder, if it isn't found by itself")
    a.add_argument("--gfx", default="", help="the card's class, if it isn't found by itself (gfx1201: RX 9070 and 9070 XT)")
    a.add_argument("--build", default=os.path.join(ROOT, "build", "radeon-check"), help="where to build")
    a.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)), help="compilers at once (each needs up to 2 GB)")
    a.add_argument("--build-only", action="store_true", help="build and show the scratch sizes; nothing runs on the card")
    a.add_argument("--out", default="radeon-check-result.txt")
    for hidden in ("--program", "--hip-flags"): a.add_argument(hidden, default="", help=argparse.SUPPRESS)
    a.add_argument("--define", action="append", default=[], help=argparse.SUPPRESS)
    a.add_argument("--cuda", action="store_true", help=argparse.SUPPRESS)      # (tests of this script on an NVIDIA card)
    a.add_argument("--no-scratch", action="store_true", help=argparse.SUPPRESS)
    o = a.parse_args()
    if not sys.platform.startswith("linux"): stop("this check is for Linux.")
    if not os.path.exists(os.path.join(o.packs, "Stadium.pak")): stop("there is no Stadium.pak in %s." % o.packs)
    rocm, gfx, name = "", o.gfx or "?", "?"
    if not o.no_scratch:
        rocm = find_rocm(o.rocm)
        found, name = card_of(rocm)
        gfx = o.gfx or found
        if not gfx: stop("rocminfo shows no Radeon card. If there is one, name its class with --gfx (gfx1201: RX 9070 XT).")
        print("Card: %s, %s. ROCm: %s" % (name, gfx, rocm))
    program = o.program or build(o, rocm, gfx)
    text = []

    def say(line=""):
        print(line, flush=True)
        text.append(line)

    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() if shutil.which("git") else ""
    release = next((open(p).read().strip() for p in (os.path.join(rocm, ".info", "version"),) if os.path.exists(p)), "?")
    say("ForeverValidator %s on a Radeon card: %s, %s, ROCm %s" % (commit, name, gfx, release))
    good = o.no_scratch or look_at_scratch(program, say)
    lines, code = [], 0
    if not good:
        say("RESULT: stopped before anything ran on the card, because of the scratch size.")
    elif not o.build_only:
        print("\nNine searches, at most a minute. The screen may stutter: each launch holds the card for about 30 ms.", flush=True)
        lines, code = search(o, program, rocm)
        say()
        good = report(lines, code, say)
    if not o.build_only:
        with open(o.out, "w") as f: f.write("\n".join(text + ["", "The program's own lines:"] + lines) + "\n")
        print("\nWritten to %s. Please send this file back." % os.path.abspath(o.out))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
