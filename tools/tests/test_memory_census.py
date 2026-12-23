import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import memory_census as census

BOTH = census.READABLE | census.WRITABLE | census.GPU
BASE = 0x200000
RECORDS = [
    {"kind": "capture", "frames": 2, "truncated": 0, "header": None},
    {"kind": "range", "address": BASE, "bytes": 0x400000, "stored": 0x10000, "type": "watched", "protection": 4, "access": BOTH, "late": 0},
    {"kind": "range", "address": 0x10000, "bytes": 0x2000, "stored": 0, "type": "watched", "protection": 4, "access": census.READABLE | census.WRITABLE, "late": 0},
    {"kind": "submit", "ordinal": 2, "frame": 0, "flip": 1},
    {"kind": "submit", "ordinal": 4, "frame": 1, "flip": 0},
    {"kind": "submit", "ordinal": 6, "frame": 1, "flip": 1},
    {"kind": "writes", "group": 1, "frame": 0, "pages": [[BASE, 4096, 64, 1, 0], [BASE + 4096, 4096, 0, 0, 0], [0x10000, 4096, 100, 2, 0]]},
    {"kind": "writes", "group": 2, "frame": 1, "pages": [[BASE, 4096, 64, 1, 0], [BASE + 0x10000, 4096, 4096, 64, 0]]},
    {"kind": "writes", "group": 3, "frame": 1, "pages": [[BASE, 4096, 128, 2, 0], [BASE + 0x20000, 4096, 4096, 64, 1]]},
]


class MemoryCensusTests(unittest.TestCase):
    def setUp(self):
        self.census = {"capture": RECORDS[0], "range": RECORDS[1:3], "submit": RECORDS[3:6], "writes": RECORDS[6:]}
        self.frames = census.frame_writes(self.census, census.Ranges(self.census["range"]))
        self.changes = census.visible_changes(self.frames, 2)

    def test_only_changed_gpu_pages_are_sent(self):
        self.assertEqual([[len(group) for group in frame] for frame in self.changes], [[1], [2, 1]])

    def test_sending_counts_units_once_and_at_every_point(self):
        changed, rows = census.sending(self.changes, 2)
        self.assertEqual(changed, 64 + 64 + 4096 + 128)
        self.assertEqual(rows[0], ("64 B lines", "-", "2.1 KiB", "1.0x"))
        self.assertEqual(rows[1][1:3], ("6.0 KiB", "8.0 KiB"))
        self.assertEqual(rows[4][1:3], ("2.0 MiB", "3.0 MiB"))

    def test_repeats_and_quiet_memory(self):
        rows = census.stability(self.changes)
        self.assertEqual(rows[0], ("4.0 KiB", "2", "50.0%", 2))
        quiet = census.untouched(self.census, self.frames)
        self.assertEqual(quiet[0], ("64.0 KiB", "4.0 MiB", "3.8 MiB", "95.3%"))
        self.assertEqual(quiet[1], ("2.0 MiB", "4.0 MiB", "2.0 MiB", "50.0%"))

    def test_frames_keep_new_memory_apart(self):
        rows = census.per_frame(self.census, self.frames, 2)
        self.assertEqual(rows[0][:6], (0, 1, 1, 3, 2, "164 B"))
        self.assertEqual(rows[1], (1, 2, 2, 3, 3, "4.2 KiB", "4.2 KiB", "4.0 KiB"))

    def test_missing_flips_are_reported(self):
        lost = dict(self.census, capture={"kind": "capture", "frames": 0, "header": {"frames": 2}}, writes=[dict(group, frame=0) for group in self.census["writes"]])
        text = census.render(lost)
        self.assertIn("header counts 2 frames, but its command buffers show 0 flips", text)
        self.assertIn("1 frames, 1.0 submits and 3.0 points", text)
        self.assertNotIn("header counts", census.render(dict(lost, capture=dict(lost["capture"], frames=2))))

    def test_command_line(self):
        script = Path(census.__file__)
        with tempfile.TemporaryDirectory() as directory:
            records = Path(directory) / "memory.jsonl"
            records.write_text("".join(json.dumps(record) + "\n" for record in RECORDS), encoding="utf-8")
            done = subprocess.run([sys.executable, str(script), str(records)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("2 frames, 1.5 submits and 1.5 points with new CPU writes per frame.", done.stdout)
            self.assertIn("| CPU reads and writes, GPU reads | 1 | 4.0 MiB | 64.0 KiB |", done.stdout)
            self.assertNotIn(str(BASE), done.stdout)
            records.write_text("{}\n", encoding="utf-8")
            failed = subprocess.run([sys.executable, str(script), str(records)], capture_output=True, text=True)
            self.assertEqual(failed.returncode, 2)
            self.assertIn("line 1 is not a census record", failed.stderr)


if __name__ == "__main__":
    unittest.main()
