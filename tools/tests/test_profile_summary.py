import io
import json
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import profile_summary

PRESENT = "[present] %llu presents over 10 s (%llu dropped: no free swapchain image; %zu may trail on the GPU); %s p50 %.2f ms, p90 %.2f ms, max %.2f ms over %zu; per frame, presented or dropped: GPU busy %.1f ms, idle gaps %.1f ms (%llu batches without a completion record)\n"
RECORDER = "[recorder] %llu syncs waited %.1f s for the GPU in total (sources, count/wait: idle %llu/%.1fs)\n"
LOCK = "[lock] %s waited %.0f ms for the GPU mutex in %llu of %llu acquisitions (%.0f s); by site (acquisitions/waits, waited):%s%s\n"
BUDGET = "[import-heat] budget: %.1f of %.1f MiB pinned now (%.1f MiB open); at refusals (10 s): %llu, pinned %.1f to %.1f MiB, widest open %.1f MiB\n"


class Writer:
    def __init__(self):
        self.lines = [json.dumps({"profile": "aps5", "schema": 1})]
        self.formats = {}

    def add(self, t, fmt, values, text):
        if fmt not in self.formats:
            self.formats[fmt] = len(self.formats)
            self.lines.append(json.dumps({"f": self.formats[fmt], "format": fmt}))
        tag = text[1:text.index("]")] if text.startswith("[") else ""
        self.lines.append(json.dumps({"t": t, "tag": tag, "f": self.formats[fmt], "v": values, "text": text}))

    def write(self, directory, cut=False):
        path = Path(directory) / "stderr.profile.jsonl"
        text = "\n".join(self.lines) + "\n"
        path.write_text(text + ('{"t": 99' if cut else ""), encoding="utf-8")
        return path


def run(writer, windows=5):
    for window in range(windows):
        t = window * 10 + 5.0
        presents = 4 + window
        writer.add(t, PRESENT, [presents, 0, 1, "inflight_wait", 0.0, 0.1, 0.2, presents, 750.0 - window, 1400.0 - 10 * window, 0],
                   f"[present] {presents} presents over 10 s ...")
        writer.add(t + 1, RECORDER, [100 * (window + 1), 2.5 * (window + 1), 10, 0.1], "[recorder] ...")
        writer.add(t + 2, LOCK, ["draw", 30.0, 5, 50, 10.0, "", ""], "[lock] draw waited 30 ms ...")
        writer.add(t + 2, LOCK, ["committer", 12.0, 5, 50, 10.0, "", ""], "[lock] committer waited 12 ms ...")
        writer.add(t + 3, BUDGET, [11200.0, 11264.0, 64.0, 3000 + window, 11199.5, 11200.0, 0.1], "[import-heat] budget: ...")
        writer.add(t + 4, "%s\n", [f"[hooksync] {20 + window} pending-write syncs waited {300 + window} ms (10 s); ..."],
                   f"[hooksync] {20 + window} pending-write syncs waited {300 + window} ms (10 s); ...")
    return writer


class ProfileSummaryTest(unittest.TestCase):
    def test_spec_index_counts_positions_in_the_format(self):
        self.assertEqual(profile_summary.spec_index(PRESENT, " presents over ", "before"), 0)
        self.assertEqual(profile_summary.spec_index(PRESENT, "GPU busy ", "after"), 8)
        self.assertEqual(profile_summary.spec_index(BUDGET, "at refusals (10 s): ", "after"), 3)
        self.assertEqual(profile_summary.spec_index("a 100%% %d b %d", " b ", "after"), 1)
        self.assertEqual(profile_summary.spec_index("x %d, total %.1f (%.1f ms)", ", total ", "after+1"), 2)
        self.assertIsNone(profile_summary.spec_index(PRESENT, "not there", "after"))

    def test_headline_medians_sums_and_deltas(self):
        with tempfile.TemporaryDirectory() as directory:
            records = profile_summary.read_records(run(Writer()).write(directory))
        summary = profile_summary.summarize(records, last=2)
        rows = {row["metric"]: row for row in summary["metrics"]}
        self.assertEqual(summary["windows"], 5)
        self.assertEqual(rows["presents per report"]["last"], 7.5)
        self.assertAlmostEqual(summary["frame_seconds"]["last"], (10 / 7 + 10 / 8) / 2)
        self.assertEqual(rows["GPU idle gaps per frame"]["last"], 1365.0)
        self.assertEqual(rows["GPU mutex waits"]["run"], 42.0)
        self.assertEqual(rows["recorder GPU syncs"]["windows"], 4)
        self.assertEqual(rows["recorder GPU sync time"]["last"], 2.5)
        self.assertEqual(rows["import refusals"]["last"], 3003.5)
        self.assertEqual(rows["hook pending-write sync time"]["run"], 302.0)

    def test_frame_time_follows_the_time_between_present_reports(self):
        writer = Writer()
        for t, presents in ((20.0, 70), (32.0, 3), (43.5, 3), (55.5, 3), (67.5, 3), (78.0, 3)):
            writer.add(t, PRESENT, [presents, 0, 1, "inflight_wait", 0.0, 0.1, 0.2, presents, 1450.0, 1900.0, 300],
                       f"[present] {presents} presents over 10 s ...")
        with tempfile.TemporaryDirectory() as directory:
            records = profile_summary.read_records(writer.write(directory))
        summary = profile_summary.summarize(records, last=2)
        self.assertAlmostEqual(summary["frame_seconds"]["last"], 3.75)
        self.assertAlmostEqual(summary["frame_seconds"]["run"], 4.0)

    def test_cut_off_last_line_is_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            path = run(Writer(), windows=2).write(directory, cut=True)
            stderr = io.StringIO()
            with unittest.mock.patch("sys.stderr", stderr):
                records = profile_summary.read_records(path)
        self.assertEqual(len(records), 12)
        self.assertIn("not a JSON record", stderr.getvalue())

    def test_tag_listing_names_values_by_their_format(self):
        with tempfile.TemporaryDirectory() as directory:
            path = run(Writer(), windows=3).write(directory)
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(profile_summary.main([str(path), "--tag", "import-heat", "--last", "2"]), 0)
        text = output.getvalue()
        self.assertIn("[3] at refusals 10 s: 3001.5", text)
        self.assertIn("[0] import-heat budget: 11200", text)

    def test_json_headline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = run(Writer(), windows=2).write(directory)
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(profile_summary.main([str(path), "--json"]), 0)
        self.assertEqual(json.loads(output.getvalue())["windows"], 2)


if __name__ == "__main__":
    unittest.main()
