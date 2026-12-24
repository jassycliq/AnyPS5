import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import shader_census as census


def program(name, forms, **fields):
    record = {"hash": name, "type": 0, "instructions": sum(forms.values()), "failure": "none", "in_window": 0,
              "backward_branches": 0, "indirect_jumps": 0, "sh": {}, "forms": forms}
    record.update(fields)
    return record


COMPUTE = program("a", {"VOP2:3:plain": 4, "VOP3:331:neg+clamp": 1, "MIMG:32:2d+dmask15": 1, "SOPP:1:plain": 1}, backward_branches=2, sh={str(0x212): (0xF0 << 12) | (1 << 21)})
PIXEL = program("b", {"VOP2:3:sdwa+src0_b1": 2, "EXP:0:mrt+en15+done+vm": 1, "SOPP:1:plain": 1}, type=1, in_window=1, ends_in_call=1)
BROKEN = program("c", {"VOP2:3:plain": 1}, type=2, failure="unknown encoding")


class ShaderCensusTests(unittest.TestCase):
    def setUp(self):
        self.names = census.opcode_names()

    def write(self, directory, name, records):
        path = Path(directory) / name
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        return path

    def test_names_cover_both_encodings_of_an_opcode(self):
        self.assertEqual(self.names[("VOP2", 3)], "V_ADD_F32")
        self.assertEqual(self.names[("VOP3", 259)], "V_ADD_F32")
        self.assertEqual(self.names[("VOP3", 331)], "V_FMA_F32")
        self.assertEqual(self.names[("MIMG", 32)], "IMAGE_SAMPLE")

    def test_tags_name_opcodes_flags_and_control_flow(self):
        tags = census.program_tags(COMPUTE, self.names)
        self.assertEqual(tags["V_ADD_F32"], 4)
        self.assertEqual(tags["form:clamp"], 1)
        self.assertEqual(tags["form:dmask"], 1)
        self.assertEqual(tags["program:backward_branches"], 2)
        self.assertNotIn("program:indirect_jumps", tags)
        self.assertNotIn("program:ends_in_call", tags)

    def test_float_mode_reads_the_stage_register(self):
        mode = census.float_mode(COMPUTE)
        self.assertEqual(mode["f32 denormals"], "keep")
        self.assertEqual(mode["f16/f64 denormals"], "keep")
        self.assertEqual(mode["f32 rounding"], "nearest")
        self.assertEqual(mode["DX10 clamp"], "on")
        self.assertEqual(mode["IEEE mode"], "off")
        self.assertIsNone(census.float_mode(PIXEL))

    def test_programs_in_several_files_count_once(self):
        with tempfile.TemporaryDirectory() as directory:
            first = self.write(directory, "first.jsonl", [COMPUTE, dict(PIXEL, in_window=0)])
            second = self.write(directory, "second.jsonl", [PIXEL])
            programs = census.read_programs([first, second])
        self.assertEqual(set(programs), {"a", "b"})
        self.assertEqual(programs["b"]["in_window"], 1)

    def test_coverage_counts_the_opcodes_programs_need(self):
        order, users, needed = census.coverage({"a": COMPUTE, "b": PIXEL}, self.names)
        self.assertEqual(order[:2], ["S_ENDPGM", "V_ADD_F32"])
        self.assertEqual(users["V_ADD_F32"], 2)
        self.assertEqual(dict(needed)[100], len(order))
        self.assertLess(dict(needed)[50], len(order) + 1)

    def test_report_holds_counts_and_no_program_identity(self):
        text = census.render({"a1b2": dict(COMPUTE, hash="a1b2"), "b": PIXEL, "c": BROKEN}, self.names, census.Counter({"a1b2": 3, "other": 1}))
        self.assertIn("3 distinct programs, 1 not decoded to the end", text)
        self.assertIn("| f32 fused multiply-add (fma, fmac, fmamk, fmaak) | 1 | 33.3% | 1 | 100.0% |", text)
        self.assertIn("| sub-dword selects (SDWA) | 1 | 33.3% | 2 | 0.0% |", text)
        self.assertIn("| ends in a call that does not return | 1 | 33.3% | 1 | 0.0% |", text)
        self.assertIn("| unknown encoding | 1 |", text)
        self.assertNotIn("a1b2", text)

    def test_command_writes_the_summary_and_the_table(self):
        with tempfile.TemporaryDirectory() as directory:
            records = self.write(directory, "programs.jsonl", [COMPUTE, PIXEL])
            table = Path(directory) / "forms.csv"
            result = subprocess.run([sys.executable, str(Path(census.__file__)), str(records), "--csv", str(table)], capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("2 distinct programs", result.stdout)
            with table.open(encoding="utf-8", newline="") as stream:
                rows = {(row["opcode"], row["form"]): row for row in csv.DictReader(stream)}
            self.assertEqual(rows[("V_ADD_F32", "sdwa+src0_b1")]["pixel"], "1")
            self.assertEqual(rows[("S_ENDPGM", "plain")]["programs"], "2")

    def test_command_rejects_a_file_that_is_not_a_census(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.jsonl"
            path.write_text("{}\n", encoding="utf-8")
            result = subprocess.run([sys.executable, str(Path(census.__file__)), str(path)], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 2)
        self.assertIn("line 1 is not a census record", result.stderr)


if __name__ == "__main__":
    unittest.main()
