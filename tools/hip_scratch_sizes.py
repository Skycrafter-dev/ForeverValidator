#!/usr/bin/env python3
"""Gives every AMD kernel in compiled files a scratch size its waves may run with.

    python3 tools/hip_scratch_sizes.py FILE...            changes the files in place (the build does, on every HIP object)
    python3 tools/hip_scratch_sizes.py --check FILE...    changes nothing; exit 1 when a size is unsafe or not known

A wave's scratch (its threads' stacks, rounded up to 1 KB, or 256 bytes from gfx11 on) follows the one before. Waves whole
multiples of 4 KB apart share the same few places of the memory system: measured on an RX 9070 XT, 4 KB 7% slower, 16 KB 3
times slower, 8 KB a display reset (src/simulation/backends/hip/hip_scratch_size.h, ScratchSizeSafe, the same rule). The size is whatever the
compiler needed, another one after any edit and on every target. So the stack each thread is GIVEN grows here by up to 48
bytes that no code uses: the kernel's descriptor and its metadata name the size, its code does not change.

A kernel with a dynamic stack has no size to correct: that is an error (a device function that calls itself does it).
FILE: objects, archives, shared objects, executables (uncompressed clang offload bundles) or bare code objects.
"""
import argparse
import re
import struct
import sys

BUNDLE = b"__CLANG_OFFLOAD_BUNDLE__"
SIZE_KEY = ".private_segment_fixed_size"


class Item:
    """A MessagePack value: what it is, and where its bytes are."""

    __slots__ = ("value", "at", "end")

    def __init__(self, value, at, end):
        self.value, self.at, self.end = value, at, end


def unpack(data, at):
    start, kind = at, data[at]
    at += 1

    def number(width):
        nonlocal at
        value = int.from_bytes(data[at:at + width], "big")
        at += width
        return value

    if kind < 0x80:
        value = kind
    elif kind < 0x90 or kind in (0xDE, 0xDF):
        value = {}
        for _ in range(kind & 15 if kind < 0x90 else number(2 if kind == 0xDE else 4)):
            key = unpack(data, at)
            item = unpack(data, key.end)
            value[key.value] = item
            at = item.end
    elif kind < 0xA0 or kind in (0xDC, 0xDD):
        value = []
        for _ in range(kind & 15 if kind < 0xA0 else number(2 if kind == 0xDC else 4)):
            item = unpack(data, at)
            value.append(item)
            at = item.end
    elif kind < 0xC0 or kind in (0xD9, 0xDA, 0xDB):
        size = kind & 31 if kind < 0xC0 else number({0xD9: 1, 0xDA: 2, 0xDB: 4}[kind])
        value = bytes(data[at:at + size]).decode("utf-8")
        at += size
    elif kind == 0xC0:
        value = None
    elif kind in (0xC2, 0xC3):
        value = kind == 0xC3
    elif 0xCC <= kind <= 0xCF:
        value = number(1 << (kind - 0xCC))
    elif 0xD0 <= kind <= 0xD3:
        width = 1 << (kind - 0xD0)
        value = number(width)
        value -= (1 << 8 * width) if value >> (8 * width - 1) else 0
    elif kind >= 0xE0:
        value = kind - 256
    else:
        raise ValueError(f"unexpected MessagePack type {kind:#x}")
    return Item(value, start, at)


def repack(data, item, value):
    """Writes another number over an unsigned one in the bytes it has. False: it needs more."""
    width = item.end - item.at - 1
    if value >= (0x80 if width == 0 else 1 << 8 * width):
        return False
    data[item.end - max(width, 1):item.end] = value.to_bytes(max(width, 1), "big")
    return True


def make_room(data, kernel, given):
    """Writes a size of 128 or more where the metadata has one byte for it: the kernel's language, which nothing reads, is
    said in fewer ("HIP" for "OpenCL C"), and what lies between moves. As long as before. False: not laid out as expected."""
    language, version, size = (kernel.get(key) for key in (".language", ".language_version", SIZE_KEY))
    if (language is None or version is None or language.value != "OpenCL C" or language.end - language.at != 9 or
            not isinstance(version.value, list) or not version.value or
            version.value[0].end - version.value[0].at != 1 or size.end - size.at != 1 or
            not language.end <= version.at < version.end <= size.at):
        return False
    major = version.value[0]
    moved = (b"\xa3HIP" + bytes(data[language.end:major.at]) + b"\xcc" + bytes(data[major.at:major.end]) +
             bytes(data[major.end:size.at]) + b"\xce" + given.to_bytes(4, "big"))
    if len(moved) != size.end - language.at:
        return False
    data[language.at:size.end] = moved
    return True


def images(data):
    """(target, start, size) of every AMD code object in the file."""
    position = 0
    while (start := data.find(BUNDLE, position)) >= 0:
        position = start + len(BUNDLE)
        if start + 32 > len(data):
            break
        count = struct.unpack_from("<Q", data, start + 24)[0]
        if not 0 < count <= 64:
            continue  # the magic string itself, e.g. inside the runtime
        cursor = start + 32
        for _ in range(count):
            offset, size, length = struct.unpack_from("<QQQ", data, cursor)
            label = bytes(data[cursor + 24:cursor + 24 + length]).decode("ascii", "replace")
            cursor += 24 + length
            if "amdgcn" in label and size:
                yield label.rsplit("--", 1)[-1].split(":", 1)[0], start + offset, size
    if data[:4] == b"\x7fELF" and struct.unpack_from("<H", data, 18)[0] == 224:
        yield "", 0, len(data)


class CodeObject:
    def __init__(self, data, start):
        self.data, self.start = data, start
        if data[start:start + 4] != b"\x7fELF":
            raise ValueError("not an ELF code object")
        self.kernels, self.target = None, ""
        programs, sections = struct.unpack_from("<QQ", data, start + 32)
        size, count, section_size, section_count = struct.unpack_from("<HHHH", data, start + 54)
        for index in range(count):
            header = start + programs + index * size
            if struct.unpack_from("<I", data, header)[0] == 4:  # PT_NOTE
                offset, _, _, length = struct.unpack_from("<QQQQ", data, header + 8)
                self._notes(start + offset, start + offset + length)
        if self.kernels is None:
            raise ValueError("no kernel metadata")
        # the kernels' descriptors: symbols KERNEL.kd
        self.descriptors = {}
        table = [struct.unpack_from("<IIQQQQII", data, start + sections + i * section_size) for i in range(section_count)]
        for kind_at in (2, 11):  # SHT_SYMTAB, SHT_DYNSYM
            for _, kind, _, _, offset, length, link, _ in table:
                if kind != kind_at:
                    continue
                strings = start + table[link][4]
                for at in range(start + offset, start + offset + length, 24):
                    name, _, _, section, value, _ = struct.unpack_from("<IBBHQQ", data, at)
                    end = data.find(b"\0", strings + name)
                    text = bytes(data[strings + name:end])
                    if text.endswith(b".kd") and 0 < section < section_count:
                        self.descriptors[text.decode()] = start + table[section][4] + value - table[section][3]

    def _notes(self, note, end):
        while note + 12 <= end:
            name_size, data_size, kind = struct.unpack_from("<III", self.data, note)
            content = note + 12 + (name_size + 3) // 4 * 4
            if kind == 32:  # NT_AMDGPU_METADATA
                root = unpack(self.data, content).value
                self.kernels = [item.value for item in root["amdhsa.kernels"].value] if "amdhsa.kernels" in root else []
                self.target = root["amdhsa.target"].value.rsplit("--", 1)[-1] if "amdhsa.target" in root else ""
            note = content + (data_size + 3) // 4 * 4


def spacing(size, wave):
    """Rounded up to 1 KB. (Never a multiple of 4 KB: then not with 256 bytes either.)"""
    return (size * wave + 1023) // 1024 * 1024


def safe(size, wave):
    return size == 0 or spacing(size, wave) % 4096 != 0


def larger(size, wave):
    """The next size that keeps the waves 1 KB or more off every multiple of 4 KB (stacks grow by 16 bytes)."""
    size = (size + 15) // 16 * 16
    while not (safe(size, wave) and size * wave % 4096 >= 1024):
        size += 16
    return size


def field(kernel, key, default=None):
    return kernel[key].value if key in kernel else default


def handle(path, check):
    with open(path, "rb") as file:
        data = bytearray(file.read())
    if b"CCOB" in data and BUNDLE not in data:
        return [f"{path}: compressed offload bundles (build with --no-offload-compress)"], 0, 0
    problems, count, changed = [], 0, 0
    for label, start, _ in list(images(data)):
        try:
            code = CodeObject(data, start)
        except (ValueError, IndexError, struct.error) as error:
            problems.append(f"{path} {label}: {error}")
            continue
        for kernel in code.kernels:
            count += 1
            name, size, wave = field(kernel, ".name"), field(kernel, SIZE_KEY), field(kernel, ".wavefront_size")
            where = f"{path} {label or code.target} {name}"
            if size is None or wave not in (32, 64):
                problems.append(f"{where}: scratch or wave size not known")
                continue
            if field(kernel, ".uses_dynamic_stack", False):
                problems.append(f"{where}: dynamic stack, its scratch size is not known (a device function calls itself?)")
                continue
            descriptor = code.descriptors.get(field(kernel, ".symbol"))
            if descriptor is None or struct.unpack_from("<I", data, descriptor + 4)[0] != size:
                problems.append(f"{where}: its descriptor does not say {size} bytes of scratch as its metadata does")
                continue
            if safe(size, wave):
                continue
            if check:
                problems.append(f"{where}: unsafe scratch: {size} bytes a thread, {spacing(size, wave)} a wave")
                continue
            given = larger(size, wave)
            if not repack(data, kernel[SIZE_KEY], given) and not make_room(data, kernel, given):
                problems.append(f"{where}: {given} bytes of scratch do not fit where the metadata says {size}")
                continue
            struct.pack_into("<I", data, descriptor + 4, given)
            changed += 1
            print(f"hip scratch: {label or code.target} {re.sub(r'E[A-Z].*', '', name)[:120]}: {size} -> {given} bytes a thread")
    if changed and not problems:
        with open(path, "wb") as file:
            file.write(data)
    return problems, count, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    problems = []
    for path in args.files:
        found, count, _ = handle(path, args.check)
        problems += found
        if args.check:
            print(f"{path}: {count} AMD kernels, {len(found)} with an unsafe or unknown scratch size")
    for problem in problems:
        print("error: " + problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
