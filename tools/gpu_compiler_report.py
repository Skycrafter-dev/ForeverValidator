#!/usr/bin/env python3
"""What the compilers make of the GPU search, for cards that nobody here has.

Compiles the search kernels of both engines for one or more GPU generations and
prints, per kernel: registers, spills, stack, constant and shared memory, code
size, what the instructions are, and how many warps (waves) a multiprocessor
(SIMD) holds at once. No GPU is needed. Nothing here is a speed measurement.

    tools/gpu_compiler_report.py --cuda /opt/cuda128 --work DIR sm_50 sm_61 sm_75
    tools/gpu_compiler_report.py --rocm /opt/rocm-7.2.4 --work DIR gfx1030 gfx1100
    ... --engines exact,scripts,twin   --all (every kernel, not only the hot ones)
    ... --cap 64,80,96,128             the hot kernels again with these register caps
    ... --ptxas="-dlcm=ca"             more options for ptxas

The exact search's file holds eight simulation kernels of which ptxas works on
each for minutes: the file goes to PTX once, each kernel is then cut out of it
with what it calls (Slice) and given to ptxas alone. The result is the same as
from the whole file, a cap costs one kernel's time, and kernels run in parallel.
Everything is kept in --work by its command and inputs, so a second run is quick.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

CUDA_FLAGS = ["-std=c++17", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr", "--fmad=false", "--prec-div=true",
              "--prec-sqrt=true", "--ftz=false", "-Xcompiler=-ffp-contract=off", "-w"]
HOT = {
    "exact": [r"SimulateSearchCandidatesKernel.*CudaCandidatePhysicsState.*E3ELb1ELb0E", r"GenerateSearchCandidatesKernel"],
    "scripts": [r"SimulateSearchCandidatesKernel.*CudaCandidatePhysicsState.*ELb1ELb1E"],
    "twin": [r"SearchLanesKernel.*Li0E", r"."],
    "twin-inputs": [r"."],
}


class Arch:
    """A generation's register file and limits, per multiprocessor."""

    def __init__(self, warps, blocks, cards):
        self.warps, self.blocks, self.cards = warps, blocks, cards

    # 64K registers of 32 bits, a quarter for each scheduler; given out by 8 a thread
    def resident(self, registers, block=32):
        per_quarter = 16384 // (32 * max(8, (registers + 7) // 8 * 8))
        warps = min(self.warps, 4 * per_quarter)
        blocks = min(self.blocks, warps * 32 // block)
        return blocks * block // 32


# cards: name -> (multiprocessors, memory in GB)
CUDA_ARCHS = {
    "50": Arch(64, 32, {"GTX 750 Ti": (5, 2)}),
    "52": Arch(64, 32, {"GTX 970": (13, 4)}),
    "60": Arch(64, 32, {"P100": (56, 16)}),
    "61": Arch(64, 32, {"GTX 1060 3GB": (9, 3), "GTX 1060 6GB": (10, 6)}),
    "75": Arch(32, 16, {"GTX 1650": (14, 4), "T4": (40, 16)}),
    "80": Arch(64, 32, {"A100": (108, 40)}),
    "86": Arch(48, 16, {"RTX 3060": (28, 12)}),
    "89": Arch(48, 24, {"RTX 4060": (24, 8)}),
    "120": Arch(48, 24, {"RTX 5060": (30, 8)}),
}


def amd_waves(gfx, vgprs):
    """Waves of 32 lanes that a SIMD holds with this many vector registers (LLVM's AMDGPUBaseInfo)."""
    wide = gfx in ("gfx1100", "gfx1101", "gfx1151", "gfx1200", "gfx1201")
    total, step, most = (1536, 24, 16) if wide else (1024, 16, 16) if gfx.startswith("gfx103") or gfx.startswith("gfx11") else (1024, 8, 20)
    return min(most, total // max(step, -(-vgprs // step) * step))


def run(command, log, cwd=None):
    with open(log, "w") as out:
        out.write("$ " + " ".join(map(str, command)) + "\n")
        out.flush()
        code = subprocess.run([str(c) for c in command], stdout=out, stderr=subprocess.STDOUT, cwd=cwd).returncode
    if code:
        lines = pathlib.Path(log).read_text(errors="replace").split("\n")
        tail = "\n".join([line[:400] for line in lines[1:] if re.search(r"\berror\b", line, re.I)][:6] or [line[:400] for line in lines[-6:]])
        raise RuntimeError("exit code %d, see %s\n%s" % (code, log, tail))


def demangle(names):
    names = list(names)
    plain = [re.sub(r"^__nv_static_\d+__\w*?(?=_ZN)", "", n) for n in names]   # (separable compilation's prefix)
    out = subprocess.run(["c++filt"], input="\n".join(plain), capture_output=True, text=True).stdout.split("\n")
    return dict(zip(names, out))


def short(name):
    """A kernel's or function's name without parameters and namespaces."""
    name = name.replace("(anonymous namespace)::", "")
    name = re.sub(r"\((?:[\w:]+::)?CudaHandlingSpecialization\)(\d)", r"handling \1", name)
    depth, cut = 0, len(name)
    for i, c in enumerate(name):
        depth += (c == "<") - (c == ">")
        if c == "(" and depth == 0:
            cut = i
            break
    name = name[:cut]
    name = re.sub(r"(?:\w+::)+(?=[\w~])", "", name)
    return name.split(" ", 1)[1] if re.match(r"(void|bool|int|unsigned) ", name) else name


# ---- NVIDIA ----------------------------------------------------------------------------------------------------------

class Slice:
    """Cuts single kernels out of a PTX file, each with the functions it can reach."""

    def __init__(self, text):
        self.head, self.items = [], collections.OrderedDict()   # name -> [is entry, declarations, definition]
        i, n = 0, len(text)
        start = re.compile(r"^(?:\.(?:visible|extern|weak|common)\s+)*\.(func|entry)\b", re.M)
        while i < n:
            m = start.search(text, i)
            if m is None:
                self.head.append(text[i:])
                break
            self.head.append(text[i:m.start()])
            j = self._end(text, m.end())
            item = text[m.start():j]
            signature = item[:item.find("{")] if item.endswith("}") else item
            if m.group(1) == "entry":
                name = re.search(r"\.entry\s+([\w$]+)", signature).group(1)
            else:
                # (after the return value's own brackets)
                name = re.search(r"\.func\s*(?:\(.*?\)\s*)?(?:\.noinline\s+)?([\w$]+)", signature, re.S).group(1)
            entry = self.items.setdefault(name, [m.group(1) == "entry", "", ""])
            entry[2 if item.endswith("}") else 1] += item + "\n"
            if item.endswith("}"):   # (bodies stay in the file's order: some callees have no declaration)
                self.items.move_to_end(name)
            i = j
        self.names = set(self.items)

    @staticmethod
    def _end(text, i):
        """The end of the function that begins before i: its ';' or its closing brace."""
        depth, find = 0, re.compile(r'[{};]|"(?:[^"\\]|\\.)*"|//[^\n]*')
        while True:
            m = find.search(text, i)
            i = m.end()
            c = m.group()
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return i
            elif c == ";" and depth == 0:
                return i

    def entries(self):
        return [name for name, item in self.items.items() if item[0]]

    def cut(self, entry):
        head = "".join(self.head)
        word = re.compile(r"[A-Za-z_$][\w$]*")
        reached, todo = {entry}, [entry] + [w for w in set(word.findall(head)) if w in self.names and not self.items[w][0]]
        reached.update(todo)
        while todo:
            item = self.items[todo.pop()]
            for w in set(word.findall(item[1] + item[2])):
                if w in self.names and w not in reached:
                    reached.add(w)
                    todo.append(w)
        parts = [self.head[0]]
        # declarations first, then globals (they may name functions), then bodies in the file's order
        parts += [self.items[n][1] for n in self.items if n in reached and self.items[n][1]]
        parts += self.head[1:]
        parts += [self.items[n][2] for n in self.items if n in reached]
        return "".join(parts)


DOUBLE = re.compile(r"^(D(ADD|MUL|FMA|SETP|SET|MNMX|MMA)\b|F2F\.F(32|64)\.F64|F2F\.F64|I2F\.F64|F2I\.[\w.]*F64|MUFU\.\w+64H|I2D|F2D)")


def classify(op):
    if DOUBLE.match(op):
        return "double"
    base = op.split(".")[0]
    if base == "MUFU":
        return "root/reciprocal"
    if base in ("LDL", "STL"):
        return "local load" if base == "LDL" else "local store"
    if base in ("LDG", "LD", "LDGU"):
        return "global load"
    if base in ("STG", "ST"):
        return "global store"
    if base in ("LDS", "STS"):
        return "shared"
    if base in ("LDC", "LDCU"):
        return "constant load"
    if base.startswith("ATOM") or base == "RED" or base == "SUATOM":
        return "atomic"
    if base in ("CAL", "JCAL", "CALL", "PCAL"):
        return "call"
    if base in ("BRA", "BRX", "JMP", "JMX", "BRK", "CONT", "SYNC", "BSYNC", "BRANCH"):
        return "branch"
    if re.match(r"^F(ADD|MUL|FMA|MNMX|SETP|SET|CMP|CHK|SEL|SWZADD)", base) or base in ("RRO", "FFMA"):
        return "float"
    return "other"


def disassemble(nvdisasm, cubin):
    """Per kernel: counts of instructions by class, bytes, and per function inside of it."""
    process = subprocess.Popen([str(nvdisasm), "-c", str(cubin)], stdout=subprocess.PIPE, text=True, errors="replace")
    sections, section, part = {}, None, None
    code = re.compile(r"^\s+/\*([0-9a-f]{4,})\*/\s+(?:\{\s*)?(?:@!?U?P\w+\s+)?([A-Z][\w.]*)(.*)")
    # (paired instructions of the older generations: the second line of a pair begins with its own address too)
    pending = set()
    for line in process.stdout:
        if line.startswith(".text.") and line.rstrip().endswith(":"):
            section = sections.setdefault(line.strip()[6:-1], {"counts": collections.Counter(), "parts": collections.OrderedDict(), "slow": 0, "last": 0})
            part = section["parts"].setdefault("(kernel itself)", collections.Counter())
            continue
        if section is None:
            continue
        if line[0] in "$._" and line.rstrip().endswith(":"):
            label = line.strip()[:-1]
            if not label.startswith(".L"):
                if "$" in label[1:] and not label.startswith("$__internal"):
                    label = label.rsplit("$", 1)[1]
                part = section["parts"].setdefault(label, collections.Counter())
            continue
        m = code.match(line)
        if not m:
            continue
        op = m.group(2)
        if op in ("NOP",):
            continue
        kind = classify(op)
        section["counts"][kind] += 1
        section["counts"]["all"] += 1
        part[kind] += 1
        part["all"] += 1
        section["last"] = max(section["last"], int(m.group(1), 16))
        if kind == "call" and ("slowpath" in m.group(3) or "__cuda_sm" in m.group(3) or "__internal" in m.group(3)):
            section["slow"] += 1
    process.wait()
    return sections


def parse_ptxas(log):
    """ptxas -v: kernel -> registers, spills, stack, memories; and warnings."""
    kernels, current, props, warnings = {}, None, None, []
    for line in pathlib.Path(log).read_text(errors="replace").split("\n"):
        if "warning" in line.lower() and "deprecat" not in line and "removed in a future" not in line:
            warnings.append(line.strip()[:300])
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            current = kernels.setdefault(m.group(1), {"function spills": [0, 0]})
            continue
        m = re.search(r"Function properties for '?([\w$.]+)", line)
        if m:
            props = m.group(1)
            continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m and current is not None:
            if props in kernels:
                kernels[props].update({"frame": int(m.group(1)), "spill stores": int(m.group(2)), "spill loads": int(m.group(3))})
            else:   # a function that the kernel calls
                current["function spills"][0] += int(m.group(2))
                current["function spills"][1] += int(m.group(3))
            continue
        m = re.search(r"Used (\d+) registers", line)
        if m and current is not None:
            current["registers"] = int(m.group(1))
            stack = re.search(r"(\d+) bytes cumulative stack", line)
            current["stack"] = int(stack.group(1)) if stack else current.get("frame", 0)
            shared = re.search(r"(\d+) bytes smem", line)
            current["shared"] = int(shared.group(1)) if shared else 0
            current["constant"] = sum(int(x) for x in re.findall(r"(\d+) bytes cmem", line))
    return kernels, warnings


class Cuda:
    def __init__(self, options):
        self.o, self.bin = options, pathlib.Path(options.cuda) / "bin"
        self.repo = options.repo

    def units(self, engine):
        """(source, separable compilation, -maxrregcount, include folders, definitions)"""
        cuda = self.repo / "src/simulation/backends/cuda"
        base = [self.repo / "include", self.repo / "src"]
        if engine == "exact":
            return [(cuda / "cuda_search_executor.cu", False, None, base, [])]
        if engine == "scripts":
            return [(cuda / "cuda_search_scripts.cu", True, 96, base, [])]
        twin, folders = twin_folders(self.repo, self.o.work)
        if engine == "twin-inputs":
            return [(twin / "fv/twin_search_device.cu", False, None, folders + base, ["TW_CAR_NO_SSE3V=1"])]
        return [(twin / "gpu" / f, True, 128, folders + base, ["TW_CAR_NO_SSE3V=1"])
                for f in ("tw_gpu_session.cu", "tw_gpu_k_forces.cu", "tw_gpu_k_detect.cu", "tw_gpu_k_moving.cu",
                          "tw_gpu_k_respond.cu", "tw_gpu_k_scripts.cu")]

    def ptx(self, unit, arch):
        source, separable, cap, folders, definitions = unit
        flags = CUDA_FLAGS + ["-gencode", "arch=compute_%s,code=compute_%s" % (arch, arch), "--ptx"]
        flags += ["-rdc=true"] if separable else []
        flags += ["-maxrregcount=%d" % cap] if cap else []
        flags += ["-D" + d for d in definitions + self.o.define + ["FOREVERVALIDATOR_HAS_CUDA=1"]]
        flags += ["-I%s" % f for f in folders]
        out = self.o.work / ("%s-%s-%s.ptx" % (source.stem, arch, self.o.key(flags)))
        if not out.exists():
            partial = out.with_suffix(".part.ptx")
            run([self.bin / "nvcc", *flags, "-o", partial, source], out.with_suffix(".log"))
            partial.rename(out)
        return out

    def ptxas(self, ptx, arch, separable, cap, name=None):
        flags = ["-arch=sm_%s" % arch, "-m64", "-v", "--fmad", "false"] + self.o.ptxas
        flags += ["--compile-only"] if separable else []
        flags += ["-maxrregcount=%d" % cap] if cap else []
        key = hashlib.sha256((" ".join(flags) + str(ptx.stat().st_mtime_ns if name is None else "") + ptx.name).encode()).hexdigest()[:10]
        out = ptx.with_name("%s-%s.cubin" % (ptx.stem, key))
        log = out.with_suffix(".log")
        if not out.exists():
            partial = out.with_suffix(".part")
            run([self.bin / "ptxas", *flags, ptx, "-o", partial], log)
            partial.rename(out)
        return out, log

    def kernels(self, engine, arch, pool, cap=None):
        units = self.units(engine)
        if not units[0][1]:
            whole = self.ptx(units[0], arch)
            pieces = Slice(whole.read_text())
            wanted = [k for k in pieces.entries() if "cub" not in k[:12] and self.o.wants(engine, k)]
            jobs = []
            for k in wanted:
                text = pieces.cut(k)
                if cap:   # (ptxas follows the launch bounds in the file, not its own option)
                    text = re.sub(r"(?m)^\s*\.(minnctapersm|maxnreg)\s+\d+\s*$", "", text)
                    text = re.sub(r"(?m)(^\.maxntid [^\n]*$)", r"\1\n.maxnreg %d" % cap, text)
                piece = whole.with_name("%s-%s.ptx" % (whole.stem, hashlib.sha256(text.encode()).hexdigest()[:8]))
                if not piece.exists():
                    piece.write_text(text)
                jobs.append(pool.submit(self.one, piece, arch, False, cap))
            return [r for j in jobs for r in j.result()]
        # separable: every file for itself, then linked: only then the whole stack is known
        ptx = list(pool.map(lambda u: self.ptx(u, arch), units))
        made = list(pool.map(lambda a: self.ptxas(a[0], arch, True, cap or a[1][2]), zip(ptx, units)))
        linked = made[0][0].with_suffix(".linked.cubin")
        if not linked.exists():
            run([self.bin / "nvlink", "-arch=sm_%s" % arch, "-m64", "-v", *[m[0] for m in made], "-o", linked],
                linked.with_suffix(".log"))
        usage = subprocess.run([str(self.bin / "cuobjdump"), "-res-usage", str(linked)], capture_output=True, text=True).stdout
        found, warnings = {}, []
        spills = [0, 0]
        for _, log in made:
            per, w = parse_ptxas(log)
            found.update(per)
            warnings += w
            text = pathlib.Path(log).read_text(errors="replace")
            for m in re.finditer(r"(\d+) bytes spill stores, (\d+) bytes spill loads", text):
                spills[0] += int(m.group(1))
                spills[1] += int(m.group(2))
        sass = disassemble(self.bin / "nvdisasm", linked)
        shared_code = collections.Counter()
        for name, s in sass.items():
            if name not in found:
                shared_code.update(s["counts"])
        rows = []
        for m in re.finditer(r"Function ([\w$.]+):\s*\n\s*(.*)", usage):
            name, line = m.groups()
            if name not in found or not self.o.wants(engine, name):
                continue
            row = found[name]
            value = lambda what: int((re.search(what + r":\s*(\d+)", line) or [0, 0])[1])
            row.update({"name": name, "registers": value("REG"), "stack": value("STACK"), "shared": value(r"SHARED"),
                        "constant": sum(int(x) for x in re.findall(r"CONSTANT\[\d+\]:\s*(\d+)", line)), "warnings": warnings})
            row["counts"] = dict(sass.get(name, {}).get("counts", {}))
            row["slow"] = sass.get(name, {}).get("slow", 0)
            row["code"] = sass.get(name, {}).get("last", 0) + 8
            row["linked counts"] = dict(shared_code)
            row["function spills"] = spills
            row["parts"] = {n: dict(s["counts"]) for n, s in sass.items() if n not in found}
            rows.append(row)
        return rows

    def one(self, ptx, arch, separable, cap):
        cubin, log = self.ptxas(ptx, arch, separable, cap, name=ptx.name)
        found, warnings = parse_ptxas(log)
        kept = cubin.with_suffix(".json")
        if kept.exists():
            return json.loads(kept.read_text())
        sass = disassemble(self.bin / "nvdisasm", cubin)
        rows = []
        for name, row in found.items():
            s = sass.get(name)
            if s is None:
                continue
            row.update({"name": name, "counts": dict(s["counts"]), "slow": s["slow"], "code": s["last"] + 8, "warnings": warnings,
                        "parts": {n: dict(c) for n, c in s["parts"].items()}})
            rows.append(row)
        kept.write_text(json.dumps(rows))
        return rows


def twin_folders(repo, work):
    """The Twin's include folders, with the evaluator code its build cuts out of the exact search."""
    twin = repo / "src/twin"
    made = work / "twin-extracts"
    made.mkdir(parents=True, exist_ok=True)
    source = repo / "src/simulation/backends/cuda/cuda_search_executor.cu"
    for option, name in (("--judge", "twin_cuda_judge_extract.inc"), ("--device", "twin_cuda_search_extract_device.inc")):
        subprocess.run([sys.executable, str(twin / "fv/extract_cuda_search.py"), option, str(source), str(made / name)], check=True)
    return twin, [made] + [twin / d for d in ("gpu", "model", "math", "race", "world", "collide", "collide_c", "step", "atlas", "common", "fv", "api")] + [repo]


# ---- AMD -------------------------------------------------------------------------------------------------------------

class Hip:
    def __init__(self, options):
        self.o = options
        self.repo = options.repo
        self.checked = set()

    def tree(self, arch):
        """A copy of the sources with the HIP files made anew from the CUDA ones (one a target: two reports may run at once)."""
        copy = self.o.work / ("hip-tree-" + arch)
        if arch not in self.checked:
            shutil.rmtree(copy, ignore_errors=True)
            for part in ("src", "include", "tools", "tests"):
                shutil.copytree(self.repo / part, copy / part, symlinks=True,
                                ignore=shutil.ignore_patterns("data") if part == "tests" else None)
            run([sys.executable, copy / "tools/hipify_backend.py", "--hipify", self.o.hipify], self.o.work / ("hipify-%s.log" % arch))
            self.checked.add(arch)
        return copy

    def kernels(self, engine, arch, pool, cap=None):
        tree = self.tree(arch)
        generated, twin = tree / "src/simulation/backends/hip/generated", tree / "src/twin"
        folders = [tree / "include", tree / "src"]
        flags = ["-std=c++17", "-x", "hip", "--offload-arch=" + arch, "--offload-device-only", "-O3", "-DNDEBUG", "-w", "-ffp-contract=off",
                 "-fno-fast-math", "--rocm-path=" + str(self.o.rocm), "-isystem", pathlib.Path(self.o.rocm) / "include",
                 "-DFOREVERVALIDATOR_HAS_HIP=1", "-D__HIP_PLATFORM_AMD__=1", "-fno-gpu-rdc"]
        if engine == "exact":
            source = generated / "hip_search_executor.cu"
        elif engine == "scripts":
            source = generated / "hip_search_scripts.cu"
        else:
            _, more = twin_folders(tree, self.o.work)
            folders = [twin / "gpu/hip/include", twin / "gpu/hip"] + more + folders
            flags += ["-fhip-fp32-correctly-rounded-divide-sqrt", "-mno-wavefrontsize64", "-include", twin / "gpu/hip/tw_hip_compat.h", "-DTW_CAR_NO_SSE3V=1"]
            source = twin / ("gpu/hip/tw_gpu_session_hip.hip" if engine == "twin" else "fv/twin_search_device.cu")
        flags += ["-D" + d for d in self.o.define] + ["-I%s" % f for f in folders]
        out = self.o.work / ("%s-%s-%s.s" % (source.stem, arch, self.o.key(list(map(str, flags)))))
        if not out.exists():
            partial = out.with_suffix(".part.s")
            run([pathlib.Path(self.o.rocm) / "bin/hipcc", *flags, "-S", "-o", partial, source], out.with_suffix(".log"))
            partial.rename(out)
        return self.parse(out.read_text(errors="replace"), engine)

    def parse(self, text, engine):
        rows, at = [], text.find(".amdgpu_metadata")
        functions = {}
        for m in re.finditer(r"^([\w$.]+):\s*;\s*@[^\n]*\n(.*?)^\.Lfunc_end\d+:", text[:at], re.M | re.S):
            counts, scratch = collections.Counter(), 0
            for line in m.group(2).split("\n"):
                op = re.match(r"^\t([a-z]\w+)", line)
                if not op:
                    continue
                op = op.group(1)
                counts["all"] += 1
                kind = ("double" if "_f64" in op else "root/reciprocal" if re.match(r"v_(rcp|rsq|sqrt|div)_", op)
                        else "local load" if op.startswith("scratch_load") or (op.startswith("buffer_load") and "s[0:3]" in line)
                        else "local store" if op.startswith("scratch_store") or (op.startswith("buffer_store") and "s[0:3]" in line)
                        else "global load" if re.match(r"(global|flat)_load", op) else "global store" if re.match(r"(global|flat)_store", op)
                        else "shared" if op.startswith("ds_") else "constant load" if op.startswith("s_load") else "atomic" if "atomic" in op
                        else "call" if op.startswith("s_swappc") else "branch" if "branch" in op
                        else "float" if "_f32" in op else "other")
                counts[kind] += 1
            functions[m.group(1)] = counts
        for block in re.split(r"\n  - \.a", text[at:])[1:]:
            get = lambda key: (re.search(r"\n    \." + key + r":\s*'?([^\s']+)", "\n" + block) or [None, "0"])[1]
            name = get("name")
            if name == "0" or "rocprim" in name or not self.o.wants(engine, name.replace("Hip", "Cuda")):
                continue
            size = re.search(r"\.size\s+" + re.escape(name) + r",", text)
            code = re.search(re.escape(name) + r"\.codeLenInByte|codeLenInByte = (\d+)", text[text.find("\n" + name + ":"):])
            counts = functions.get(name, collections.Counter())
            rows.append({"name": name, "vgprs": int(get("vgpr_count")), "sgprs": int(get("sgpr_count")), "stack": int(get("private_segment_fixed_size")),
                         "shared": int(get("group_segment_fixed_size")), "constant": int(get("kernarg_segment_size")),
                         "spill stores": int(get("vgpr_spill_count")), "spill loads": int(get("sgpr_spill_count")),
                         "dynamic": get("uses_dynamic_stack"), "wave": int(get("wavefront_size")), "counts": dict(counts),
                         "parts": {n: dict(c) for n, c in functions.items() if n != name}, "code": int(code.group(1) or 0) if code else 0, "warnings": []})
        return rows


# ---- the report ------------------------------------------------------------------------------------------------------

def row_cuda(arch, engine, cap, r, names, block):
    a, c = CUDA_ARCHS[arch], collections.Counter(r["counts"])
    c.update(r.get("linked counts", {}))
    fs = r.get("function spills", [0, 0])
    warps = a.resident(r["registers"], block)
    reserve = ", ".join("%s %d MB" % (n, r["stack"] * a.warps * 32 * sms / 2 ** 20) for n, (sms, _) in a.cards.items())
    return ["sm_" + arch, engine + (" cap %d" % cap if cap else ""), short(names[r["name"]]), r["registers"], "%d of %d" % (warps, a.warps),
            "%d+%d / %d+%d" % (r.get("spill stores", 0), fs[0], r.get("spill loads", 0), fs[1]), r["stack"], reserve, r["shared"], r["constant"],
            "%d K" % (c["all"] / 1000 if c["all"] >= 1000 else 1), c["double"], "%d/%d" % (c["root/reciprocal"], r.get("slow", 0)), "%d/%d" % (c["local load"], c["local store"]),
            "%d/%d" % (c["global load"], c["global store"]), c["constant load"], c["call"]]


HEAD_CUDA = ["card class", "engine", "kernel", "registers", "warps at once", "spill bytes, stores/loads (kernel+functions)", "stack bytes",
             "local memory reserved", "shared", "constant", "instructions", "doubles", "roots, reciprocals / slow-path calls", "local loads/stores", "global loads/stores",
             "constant loads", "calls"]
HEAD_HIP = ["card class", "engine", "kernel", "VGPRs", "SGPRs", "waves at once (a SIMD)", "spills VGPR/SGPR", "scratch bytes", "dynamic stack", "LDS", "instructions (kernel+functions)",
            "doubles", "local loads/stores", "global loads/stores", "calls"]


def row_hip(arch, engine, r, names):
    c = collections.Counter(r["counts"])
    for p in r["parts"].values():
        c.update(p)
    return [arch, engine, short(names[r["name"]]), r["vgprs"], r["sgprs"], amd_waves(arch, r["vgprs"]), "%d/%d" % (r["spill stores"], r["spill loads"]), r["stack"], r["dynamic"],
            r["shared"], "%d K+%d K" % (r["counts"].get("all", 0) / 1000, (c["all"] - r["counts"].get("all", 0)) / 1000), c["double"],
            "%d/%d" % (c["local load"], c["local store"]), "%d/%d" % (c["global load"], c["global store"]), c["call"]]


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    return "\n".join(out + ["| " + " | ".join(str(x).replace("|", "/") for x in r) + " |" for r in rows])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("targets", nargs="+", help="sm_50 ... sm_120, gfx1030 ...")
    p.add_argument("--repo", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1])
    p.add_argument("--work", type=pathlib.Path, required=True, help="where PTX, objects and logs are kept")
    p.add_argument("--cuda", default=os.environ.get("CUDA_PATH", "/opt/cuda"))
    p.add_argument("--rocm", default=os.environ.get("ROCM_PATH", "/opt/rocm"))
    p.add_argument("--hipify", default="hipify-perl")
    p.add_argument("--engines", default="exact,twin")
    p.add_argument("--all", action="store_true")
    p.add_argument("--kernel", help="only kernels whose mangled name this finds")
    p.add_argument("--cap", default="")
    p.add_argument("--ptxas", action="append", default=[])
    p.add_argument("--define", "-D", action="append", default=[])
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--parts", type=int, default=0, help="also the N longest functions of each kernel")
    p.add_argument("--block", type=int, default=0, help="threads a block (default: 32 exact, 64 twin)")
    p.add_argument("--json", type=pathlib.Path)
    o = p.parse_args()
    o.work.mkdir(parents=True, exist_ok=True)
    o.work, o.repo = o.work.resolve(), o.repo.resolve()

    digest = hashlib.sha256()
    for f in sorted([*o.repo.glob("src/**/*"), *o.repo.glob("include/**/*")]):
        if f.is_file() and "hip/generated" not in str(f):
            digest.update(str(f.relative_to(o.repo)).encode() + f.read_bytes())
    sources = digest.hexdigest()
    o.key = lambda flags: hashlib.sha256((" ".join(flags) + sources).encode()).hexdigest()[:10]
    o.wants = lambda engine, k: (re.search(o.kernel, k) is not None if o.kernel else o.all or any(re.search(h, k) for h in HOT[engine][:1]))

    cuda, hip, tables, failures, dump = Cuda(o), Hip(o), {"cuda": [], "hip": []}, [], []
    parts, warnings = [], set()
    with concurrent.futures.ThreadPoolExecutor(o.jobs) as pool:
        for target in o.targets:
            nvidia = target.startswith("sm_")
            for engine in o.engines.split(","):
                for cap in [None] + ([int(x) for x in o.cap.split(",") if x] if nvidia else []):
                    try:
                        rows = (cuda if nvidia else hip).kernels(engine, target[3:] if nvidia else target, pool, cap)
                    except Exception as error:   # one kernel that does not compile must not hide the others
                        failures.append("%s %s%s: %s" % (target, engine, " cap %d" % cap if cap else "", str(error)))
                        continue
                    names = demangle({r["name"] for r in rows} | {n for r in rows for n in r["parts"]})
                    for r in rows:
                        warnings.update(target + ": " + w for w in r["warnings"])
                        dump.append({"target": target, "engine": engine, "cap": cap, **r})
                        if nvidia:
                            tables["cuda"].append(row_cuda(target[3:], engine, cap, r, names, o.block or (64 if engine == "twin" else 32)))
                        else:
                            tables["hip"].append(row_hip(target, engine, r, names))
                        longest = sorted(r["parts"].items(), key=lambda x: -x[1].get("all", 0))[:o.parts]
                        parts += [[target, short(names[r["name"]]), short(names.get(n, n)), c.get("all", 0), c.get("double", 0),
                                   c.get("local load", 0) + c.get("local store", 0), c.get("global load", 0)] for n, c in longest]
    if tables["cuda"]:
        print(table(HEAD_CUDA, tables["cuda"]) + "\n")
    if tables["hip"]:
        print(table(HEAD_HIP, tables["hip"]) + "\n")
    if parts:
        print(table(["card class", "kernel", "function", "instructions", "doubles", "local", "global loads"], parts) + "\n")
    for w in sorted(warnings):
        print("warning: " + w)
    for f in failures:
        print("FAILED: " + f)
    if o.json:
        o.json.write_text(json.dumps(dump))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
