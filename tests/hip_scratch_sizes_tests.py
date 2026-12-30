#!/usr/bin/env python3
"""tools/hip_scratch_sizes.py on a made-up AMD code object in an offload bundle (no compiler, no GPU)."""
import importlib.util
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

TOOL = pathlib.Path(__file__).resolve().parents[1] / "tools" / "hip_scratch_sizes.py"
spec = importlib.util.spec_from_file_location("hip_scratch_sizes", TOOL)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def pack(value):
    if value is True or value is False:
        return b"\xc3" if value else b"\xc2"
    if isinstance(value, int):
        return bytes([value]) if value < 128 else b"\xcc" + bytes([value]) if value < 256 else \
            b"\xcd" + value.to_bytes(2, "big") if value < 65536 else b"\xce" + value.to_bytes(4, "big")
    if isinstance(value, str):
        return (bytes([0xA0 | len(value)]) if len(value) < 32 else b"\xd9" + bytes([len(value)])) + value.encode()
    if isinstance(value, list):
        return bytes([0x90 | len(value)]) + b"".join(map(pack, value))
    return bytes([0x80 | len(value)]) + b"".join(pack(k) + pack(v) for k, v in value.items())


def code_object(kernels, language=False):
    """kernels: (name, scratch, dynamic stack)"""
    said = {".language": "OpenCL C", ".language_version": [2, 0]} if language else {}
    strings, symbols, descriptors = b"\0", bytes(24), b""
    for index, (name, size, _) in enumerate(kernels):
        symbols += struct.pack("<IBBHQQ", len(strings), 1, 0, 1, 0x1000 + 64 * index, 64)
        strings += name.encode() + b".kd\0"
        descriptors += struct.pack("<II", 0, size) + bytes(56)
    metadata = pack({"amdhsa.target": "amdgcn-amd-amdhsa--gfx1201", "amdhsa.kernels": [
        {**said, ".name": name, ".symbol": name + ".kd", ".private_segment_fixed_size": size, ".wavefront_size": 32,
         ".uses_dynamic_stack": dynamic} for name, size, dynamic in kernels]})
    note = struct.pack("<III", 7, len(metadata), 32) + b"AMDGPU\0\0" + metadata
    parts, at = [], 64 + 56
    for part in (note, descriptors, symbols, strings):
        parts.append((at, part))
        at += len(part)
    header = b"\x7fELF\x02\x01\x01" + bytes(9) + struct.pack("<HHIQQQIHHHHHH", 3, 224, 1, 0, 64, at, 0x4E, 64, 56, 1, 64, 4, 0)
    program = struct.pack("<IIQQQQQQ", 4, 4, parts[0][0], 0, 0, len(note), len(note), 4)

    def section(kind, address, part, link):
        return struct.pack("<IIQQQQIIQQ", 0, kind, 0, address, part[0], len(part[1]), link, 0, 1, 0)

    sections = bytes(64) + section(1, 0x1000, parts[1], 0) + section(11, 0, parts[2], 3) + section(3, 0, parts[3], 0)
    return header + program + b"".join(part for _, part in parts) + sections


def bundle(image):
    label = b"hipv4-amdgcn-amd-amdhsa--gfx1201"
    head = tool.BUNDLE + struct.pack("<QQQQ", 1, 4096, len(image), len(label)) + label
    return b"other bytes" + head + bytes(4096 - len(head)) + image + b"the end"


class HipScratchSizes(unittest.TestCase):
    def run_tool(self, kernels, *options, bare=False, language=False):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "kernels.o"
            image = code_object(kernels, language)
            path.write_bytes(image if bare else bundle(image))
            before = path.read_bytes()
            done = subprocess.run([sys.executable, str(TOOL), *options, str(path)], capture_output=True, text=True)
            data = path.read_bytes()
            self.assertEqual(len(before), len(data))
            sizes, self.languages = {}, []
            for _, start, _ in tool.images(data):
                code = tool.CodeObject(data, start)
                for kernel in code.kernels:
                    name = kernel[".name"].value
                    self.languages.append(kernel[".language"].value if language else "")
                    sizes[name] = kernel[".private_segment_fixed_size"].value
                    self.assertEqual(struct.unpack_from("<I", data, code.descriptors[name + ".kd"] + 4)[0], sizes[name])
            return done, sizes, before != data

    def test_rule(self):
        # bytes a thread that reset or slowed an RX 9070 XT, 32 threads a wave
        for size in (128, 256, 504, 512, 768, 3840, 5632, 10352, 15872, 69104):
            self.assertFalse(tool.safe(size, 32), size)
            given = tool.larger(size, 32)
            self.assertTrue(tool.safe(given, 32), size)
            self.assertTrue(size < given <= size + 48, (size, given))
            self.assertEqual(given % 16, 0)
        for size in (0, 16, 416, 664, 10336, 16568):
            self.assertTrue(tool.safe(size, 32), size)

    def test_only_unsafe_sizes_change(self):
        kernels = [("none", 0, False), ("small", 128, False), ("fine", 10336, False), ("slow", 10352, False),
                   ("hang", 69104, False)]
        for bare in (False, True):
            done, sizes, changed = self.run_tool(kernels, bare=bare)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertTrue(changed)
            self.assertEqual(sizes, {"none": 0, "small": 160, "fine": 10336, "slow": tool.larger(10352, 32),
                                     "hang": tool.larger(69104, 32)})

    def test_check_changes_nothing(self):
        done, _, changed = self.run_tool([("hang", 69104, False)], "--check")
        self.assertEqual((done.returncode, changed), (1, False))
        self.assertIn("unsafe scratch: 69104", done.stderr)
        self.assertEqual(self.run_tool([("fine", 10336, False)], "--check")[0].returncode, 0)

    def test_dynamic_stack_is_an_error(self):
        done, _, changed = self.run_tool([("recursive", 416, True), ("hang", 69104, False)])
        self.assertEqual((done.returncode, changed), (1, False))
        self.assertIn("dynamic stack", done.stderr)

    def test_language_makes_room(self):
        # as clang writes them: 116 bytes in one byte, 160 needs two; the kernels behind it stay readable
        done, sizes, changed = self.run_tool([("lists", 116, False), ("fine", 10336, False), ("tight", 100, False)], language=True)
        self.assertEqual((done.returncode, changed), (0, True), done.stderr)
        self.assertEqual(sizes, {"lists": 160, "fine": 10336, "tight": tool.larger(100, 32)})
        self.assertEqual(self.languages, ["HIP", "OpenCL C", "HIP"])

    def test_no_room_is_an_error(self):
        # 124 bytes: written as one byte below 128, 160 would need two
        done, _, changed = self.run_tool([("tight", 124, False)])
        self.assertEqual((done.returncode, changed), (1, False))


if __name__ == "__main__":
    unittest.main()
