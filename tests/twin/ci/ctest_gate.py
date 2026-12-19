"""Portable CTest launchers for bitwise repeatability and compiled FP policy.

All external commands are actual toolchain programs with argv, never a shell.
A missing tool, unreadable/absent object, or unreadable disassembly fails the
gate; it is not evidence that the object conforms to the policy.
"""
import argparse
from pathlib import Path
import re
import subprocess
import sys

LIBRARIES = ("tw_engine", "tw_collide", "tw_car", "tw_isa", "tw_math_audit",
             "tw_race", "tw_world", "tw_model")
TICK_LIBRARIES = {"tw_engine", "tw_collide", "tw_car", "tw_isa", "tw_math_audit"}
OPCODE = re.compile(r"^\s*[0-9a-fA-F]+:\s+([a-zA-Z][a-zA-Z0-9_.]*)", re.M)
FORBIDDEN = re.compile(r"v?(?:fn?m(?:add|sub)[a-z0-9]*|rcp(?:ps|ss|14|28)[a-z0-9]*|rsqrt(?:ps|ss|14|28)[a-z0-9]*)$")
INEXACT = ("sin cos tan asin acos atan atan2 exp exp2 expm1 log log2 log10 log1p "
           "pow hypot fma sincos").split()
EXACT = "sqrt fmod floor ceil trunc round lround rint lrint nearbyint ldexp frexp modf copysign fabs fmin fmax".split()
def c_symbols(roots):
    return {f + suffix for f in roots for suffix in ("", "f", "l")}
MATH = c_symbols(INEXACT + EXACT)
INEXACT_SYMBOLS = c_symbols(INEXACT)

def output(argv):
    # Preserve stdout bytes for repeatability; keep diagnostic stderr visible.
    return subprocess.run(argv, stdout=subprocess.PIPE, check=True).stdout

def repeat(argv):
    a, b = output(argv), output(argv)
    if a != b:
        raise ValueError(f"outputs differ: {len(a)} vs {len(b)} bytes")
    if not a:
        raise ValueError("the reference program did not emit any results")
    print(f"repeat: identical ({len(a)} bytes)")

def object_files(root, mode):
    if mode == "math":
        return [(p, "tw_math_audit") for p in root.rglob("tw_math_audit.cpp.*")
                if p.suffix.lower() in {".o", ".obj"}]
    result = []
    missing = []
    for library in LIBRARIES:
        folder = root / "CMakeFiles" / (library + ".dir")
        objects = [(p, library) for p in folder.rglob("*")
                   if p.is_file() and p.suffix.lower() in {".o", ".obj"}]
        if not objects:
            missing.append(library)
        result.extend(objects)
    if missing:
        raise ValueError("no compiled objects for required twin target(s): " + ", ".join(missing))
    result.extend((p, "tw_isa") for p in root.glob("tw_isa_*")
                  if p.is_file() and p.suffix.lower() in {".o", ".obj"})
    return result

def decoded(argv):
    return output(argv).decode("utf-8", errors="replace")

def audit(args):
    objects = sorted(object_files(Path(args.directory), args.mode))
    if not objects:
        raise ValueError("no matching compiled twin objects under " + args.directory)
    count = 0
    violations = []
    for path, library in objects:
        dis = decoded([args.objdump, "-d", "--no-show-raw-insn", str(path)])
        if "file format" not in dis:
            raise ValueError(f"unrecognized disassembly for {path.name}")
        opcodes = OPCODE.findall(dis)
        count += len(opcodes)
        syms = set()
        for line in decoded([args.nm, "-u", str(path)]).splitlines():
            if not line.split():
                continue
            # nm -u has just undefined symbols. Recognize import decoration
            # (__imp_sinf / __imp__sinf), a leading C underscore and stdcall @N.
            name = line.split()[-1]
            if name.startswith("__imp_"):
                name = name[len("__imp_"):]
            name = name.lstrip("_").split("@", 1)[0]
            if name in MATH:
                syms.add(name)
        bad = sorted({op for op in opcodes if FORBIDDEN.fullmatch(op.lower())})
        prohibited = (syms if args.mode == "math" else syms & INEXACT_SYMBOLS
                      if args.strict and library in TICK_LIBRARIES else set())
        if bad or prohibited:
            violations.append(f"{path}: forbidden opcodes {bad}; forbidden libm {sorted(prohibited)}")
        print(f"{library}/{path.name}: {len(opcodes)} instructions; libm {sorted(syms)}")
    if not count:
        raise ValueError("no decoded instructions in the selected object set")
    if violations:
        raise ValueError("\n".join(violations))
    print(f"audit: PASS ({len(objects)} objects, {count} instructions)")

def main(argv):
    if argv and argv[0] == "repeat" and len(argv) > 1:
        repeat(argv[1:])
    else:
        p = argparse.ArgumentParser()
        p.add_argument("mode", choices=("math", "objects"))
        p.add_argument("directory")
        p.add_argument("--objdump", required=True)
        p.add_argument("--nm", required=True)
        p.add_argument("--strict", action="store_true")
        audit(p.parse_args(argv))
if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        sys.exit(f"twin gate failed: {err}")
