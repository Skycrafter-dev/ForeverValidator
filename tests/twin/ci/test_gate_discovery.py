"""Portable coverage checks for the twin numerical audit (no compiler required)."""
from pathlib import Path
import tempfile
import unittest

from ctest_gate import LIBRARIES, object_files


class ObjectDiscoveryTest(unittest.TestCase):
    def test_partial_build_is_not_an_audit(self):
        for suffix in (".o", ".obj"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for lib in LIBRARIES:
                    folder = root / "CMakeFiles" / (lib + ".dir") / "src"
                    folder.mkdir(parents=True)
                    (folder / ("engine" + suffix)).touch()
                objects = object_files(root, "objects")
                self.assertEqual({lib for _, lib in objects}, set(LIBRARIES))
                # Simulate one target omitted by a selective/incomplete build, not a bad opcode.
                path = next(p for p, lib in objects if lib == "tw_car")
                path.unlink()
                with self.assertRaisesRegex(ValueError, "tw_car"):
                    object_files(root, "objects")


if __name__ == "__main__":
    unittest.main()
