import argparse
import json
import re
import statistics
import sys
from pathlib import Path

DESCRIPTION = """Headline numbers of a run from its JSON profile records (<log stem>.profile.jsonl beside a redirected
stderr log, or aps5-profile.jsonl in the trace directory). Every profile line the driver prints is one record with
its tag, its format string and the values it printed, so a metric is read by position in the format, not by parsing
the text. Records are grouped into 10 s windows by their time; a metric that appears on several lines in one window
(one per thread or queue) is summed. Counters printed as totals since start-up are turned into per-window
differences. The report gives each metric's median over the last windows and over the whole run. A present report
closes at the first present 10 s or more after the previous one, so a report's frame time is the time since the
previous report divided by its presents, and the headline takes their median like the other metrics."""

SPEC = re.compile(r"%(?:%|[-+ #'0-9.]*(?:hh|h|ll|l|j|z|t|L|q)?[diouxXeEfFgGcspn])")

METRICS = (
    ("presents per report", "[present] ", "before", " presents over ", "sum", ""),
    ("GPU busy per frame", "[present] ", "after", "GPU busy ", "last", "ms"),
    ("GPU idle gaps per frame", "[present] ", "after", "idle gaps ", "last", "ms"),
    ("GPU time", "[gputime] ", "before", " ms of GPU time", "last", "ms"),
    ("draw packets", "[draw] driver phases", "after", "(10 s, ", "last", ""),
    ("draw driver time", "[draw] driver phases", "after+1", ", total ", "last", "ms"),
    ("dispatches", "[dispatch] driver phases", "after", "(10 s, ", "last", ""),
    ("dispatch driver time", "[dispatch] driver phases", "after+1", ", total ", "last", "ms"),
    ("indirect dispatch device-call time", "[indirect] ", "after", " indirect dispatches spent ", "last", "ms"),
    ("address-based builds", "[address] ", "before", " address-based builds (10 s)", "last", ""),
    ("BDA tables built", "[bda-table] build steps", "after", "(10 s, ", "last", ""),
    ("GPU mutex waits", "[lock] %s waited", "after", " waited ", "sum", "ms"),
    ("recorder GPU syncs", "[recorder] ", "before", " syncs waited ", "delta", ""),
    ("recorder GPU sync time", "[recorder] ", "after", " syncs waited ", "delta", "s"),
    ("import budget pinned", "[import-heat] budget:", "after", "budget: ", "last", "MiB"),
    ("import refusals", "[import-heat] budget:", "after", "at refusals (10 s): ", "last", ""),
    ("hot runs promoted", "[import-heat] hot reserve:", "after", "promoted ", "last", ""),
    ("copies of refused imports", "[upload-cache] imports:", "after", "import refused ", "last", ""),
    ("copied MiB of refused imports", "[upload-cache] imports:", "after+1", "import refused ", "last", "MiB"),
    ("copies outside imports, no refusal", "[upload-cache] imports:", "after", "no refusal ", "last", ""),
)

TEXT_METRICS = (
    ("hook pending-write syncs", re.compile(r"^\[hooksync\] (\d+) pending-write syncs waited (\d+) ms"), 1, "last", ""),
    ("hook pending-write sync time", re.compile(r"^\[hooksync\] (\d+) pending-write syncs waited (\d+) ms"), 2, "last", "ms"),
    ("late-binding serve time", re.compile(r"^\[late-binding\] .*?serve ([\d.]+) ms over (\d+) calls"), 1, "last", "ms"),
)


def spec_index(fmt, anchor, where):
    position = fmt.find(anchor)
    if position < 0:
        return None
    if where == "before":
        count = sum(1 for match in SPEC.finditer(fmt[:position]) if match.group(0) != "%%")
        return count - 1 if count else None
    offset = int(where.partition("+")[2] or 0)
    count = sum(1 for match in SPEC.finditer(fmt[:position + len(anchor)]) if match.group(0) != "%%")
    return count + offset


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def read_records(path):
    formats, records = {}, []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"warning: {path}:{line_number} is not a JSON record (a cut-off last line?)", file=sys.stderr)
                continue
            if "format" in record and "t" not in record:
                formats[record["f"]] = record["format"]
            elif "t" in record:
                if "format" not in record:
                    record["format"] = formats.get(record.get("f"), "")
                records.append(record)
    return records


def window_values(records, window_seconds):
    windows = {}
    cumulative = {}
    for record in records:
        window = int(record["t"] // window_seconds)
        fmt, values, text = record.get("format", ""), record.get("v"), record.get("text", "")
        slot = windows.setdefault(window, {})
        for name, prefix, where, anchor, combine, _ in METRICS:
            if not fmt.startswith(prefix) or values is None:
                continue
            index = spec_index(fmt, anchor, where)
            if index is None or index >= len(values) or number(values[index]) is None:
                continue
            value = values[index]
            if combine == "delta":
                key = (name, fmt[:fmt.find(anchor)] if anchor in fmt else fmt, text.split(" ")[0])
                previous = cumulative.get(key)
                cumulative[key] = value
                if previous is None or value < previous:
                    continue
                value = value - previous
                slot[name] = slot.get(name, 0) + value
            elif combine == "sum":
                slot[name] = slot.get(name, 0) + value
            else:
                slot[name] = value
        for name, pattern, group, _, _ in TEXT_METRICS:
            match = pattern.search(text)
            if match:
                slot[name] = float(match.group(group))
    return windows


def present_spans(records):
    spans, previous = [], None
    for record in records:
        fmt, values = record.get("format", ""), record.get("v")
        if not fmt.startswith("[present] ") or values is None:
            continue
        index = spec_index(fmt, " presents over ", "before")
        if index is None or index >= len(values) or number(values[index]) is None:
            continue
        if previous is not None:
            spans.append((record["t"] - previous, values[index]))
        previous = record["t"]
    return spans


def summarize(records, last, window_seconds=10.0):
    windows = window_values(records, window_seconds)
    ordered = sorted(windows)
    rows = []
    units = {name: unit for name, *_, unit in METRICS}
    units.update({name: unit for name, _, _, _, unit in TEXT_METRICS})
    for name in [metric[0] for metric in METRICS] + [metric[0] for metric in TEXT_METRICS]:
        series = [windows[window][name] for window in ordered if name in windows[window]]
        if not series:
            continue
        rows.append({"metric": name, "unit": units[name], "last": statistics.median(series[-last:]),
                     "run": statistics.median(series), "max": max(series), "windows": len(series)})
    frames = [seconds / presents for seconds, presents in present_spans(records) if presents > 0]
    frame = {"last": statistics.median(frames[-last:]), "run": statistics.median(frames)} if frames else None
    return {"windows": len(ordered), "seconds": records[-1]["t"] if records else 0.0, "frame_seconds": frame, "metrics": rows}


def fields(records, tag, last):
    by_format = {}
    for record in records:
        if record.get("tag") != tag or record.get("v") is None:
            continue
        by_format.setdefault(record["format"], []).append(record["v"])
    lines = []
    for fmt, series in by_format.items():
        recent = series[-last:]
        literal = SPEC.split(fmt)
        lines.append(f"{fmt.strip()[:120]}  ({len(series)} records)")
        for index in range(len(recent[0])):
            column = [values[index] for values in recent if index < len(values)]
            before = re.split(r"[;,]", literal[index] if index < len(literal) else "")[-1]
            label = " ".join(re.sub(r"[^A-Za-z0-9 .'-]+", " ", before).split()[-5:])
            numeric = [value for value in column if number(value) is not None]
            shown = f"{statistics.median(numeric):g}" if numeric and len(numeric) == len(column) else str(column[-1])[:60]
            lines.append(f"  [{index}] {label or '-'}: {shown}")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("records", help="the .profile.jsonl or aps5-profile.jsonl file of a run")
    parser.add_argument("--last", type=int, default=6, help="windows at the end of the run to take the median over (default 6, one minute)")
    parser.add_argument("--tag", help="list every value of the lines with this tag (median over --last records) instead of the headline")
    parser.add_argument("--json", action="store_true", help="print the headline as JSON")
    args = parser.parse_args(argv)
    if args.last < 1:
        parser.error("--last must be at least 1")
    records = read_records(Path(args.records))
    if not records:
        print("no profile records", file=sys.stderr)
        return 1
    if args.tag:
        print("\n".join(fields(records, args.tag, args.last)) or f"no structured records tagged [{args.tag}]")
        return 0
    summary = summarize(records, args.last)
    if args.json:
        print(json.dumps(summary, indent=1))
        return 0
    print(f"{summary['windows']} windows of 10 s over {summary['seconds']:.0f} s; medians of the last {args.last} windows and of the run")
    if summary["frame_seconds"]:
        print(f"  {'frame time (report time / presents)':38} {summary['frame_seconds']['last']:10.3f} {summary['frame_seconds']['run']:10.3f}  s")
    for row in summary["metrics"]:
        print(f"  {row['metric']:38} {row['last']:10.1f} {row['run']:10.1f}  {row['unit']:3} (max {row['max']:.1f}, {row['windows']} windows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
