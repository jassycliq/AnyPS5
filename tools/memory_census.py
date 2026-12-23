"""Summarize agc_memory_census output: how much memory the CPU writes between submits and what sending it to the GPU costs.

agc_memory_census <capture> --out memory.jsonl writes the captured ranges, the submits and every group of CPU writes.
This tool prints Markdown with sizes and counts only, no addresses. Changed bytes are the bytes that differ from the content
the capture last held, so a page that the GPU also wrote in between can count some of the GPU's bytes.
"""

import argparse
import bisect
from collections import defaultdict
import json
from pathlib import Path
import sys

READABLE, WRITABLE, GPU, GPU_WRITABLE = 1, 2, 4, 8
PAGE = 4096
LINE = 64
UNITS = (4096, 16384, 65536, 2097152)


def size(value):
    for unit, name in ((1 << 30, "GiB"), (1 << 20, "MiB"), (1 << 10, "KiB")):
        if value >= unit:
            return f"{value / unit:.1f} {name}"
    return f"{value:.0f} B"


def percent(part, whole):
    return "-" if not whole else f"{100 * part / whole:.1f}%"


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def access_name(access):
    cpu = "CPU " + ("reads and writes" if access & WRITABLE else "reads" if access & READABLE else "has no access")
    gpu = "GPU " + ("reads and writes" if access & GPU_WRITABLE else "reads" if access & GPU else "has no access")
    return f"{cpu}, {gpu}"


def read_census(path):
    census = {"capture": None, "range": [], "submit": [], "writes": []}
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                kind = record["kind"]
                if kind == "capture":
                    census["capture"] = record
                else:
                    census[kind].append(record)
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                raise ValueError(f"{path}: line {number} is not a census record: {error}") from error
    if census["capture"] is None:
        raise ValueError(f"{path}: no capture record")
    return census


class Ranges:
    def __init__(self, ranges):
        self.ranges = sorted(ranges, key=lambda item: item["address"])
        self.starts = [item["address"] for item in self.ranges]

    def access(self, address):
        index = bisect.bisect_right(self.starts, address) - 1
        if index >= 0 and address < self.starts[index] + self.ranges[index]["bytes"]:
            return self.ranges[index]["access"]
        following = index + 1
        if following < len(self.ranges) and self.starts[following] < address + PAGE:
            return self.ranges[following]["access"]
        return 0


def frame_writes(census, ranges):
    frames = defaultdict(list)
    for group in census["writes"]:
        frames[group["frame"]].append([(address, written, changed, lines, fresh, ranges.access(address)) for address, written, changed, lines, fresh in group["pages"]])
    return frames


def holds(census):
    rows = defaultdict(lambda: [0, 0, 0])
    for item in census["range"]:
        row = rows[item["access"]]
        row[0] += 1
        row[1] += item["bytes"]
        row[2] += item["stored"]
    return [(access_name(access), count, size(total), size(stored)) for access, (count, total, stored) in sorted(rows.items(), key=lambda entry: -entry[1][1])]


def per_frame(census, frames, count):
    submits = defaultdict(int)
    for submit in census["submit"]:
        submits[submit["frame"]] += 1
    rows = []
    for frame in range(count):
        groups = frames.get(frame, [])
        pages = [page for group in groups for page in group if not page[4]]
        rows.append((frame, submits[frame], sum(1 for group in groups if group), len(pages), sum(1 for page in pages if page[2]), size(sum(page[2] for page in pages)),
                     size(sum(page[3] for page in pages) * LINE), size(sum(page[2] for group in groups for page in group if page[4]))))
    return rows


def by_access(frames, count):
    rows = defaultdict(lambda: [0, 0, 0])
    for frame in range(count):
        for group in frames.get(frame, []):
            for _, _, changed, lines, fresh, access in group:
                if fresh or not changed:
                    continue
                row = rows[access]
                row[0] += 1
                row[1] += changed
                row[2] += lines
    total = sum(row[1] for row in rows.values())
    return [(access_name(access), f"{pages / count:.0f}", size(changed / count), size(lines * LINE / count), percent(changed, total)) for access, (pages, changed, lines) in sorted(rows.items(), key=lambda entry: -entry[1][1])]


def visible_changes(frames, count):
    return [[[page for page in group if page[2] and not page[4] and page[5] & GPU] for group in frames.get(frame, [])] for frame in range(count)]


def units_of(pages, unit):
    return {page[0] // unit for page in pages}


def sending(changes, count):
    changed = sum(page[2] for frame in changes for group in frame for page in group)
    lines = sum(page[3] for frame in changes for group in frame for page in group) * LINE
    rows = [(f"{LINE} B lines", "-", size(lines / count), f"{lines / changed:.1f}x" if changed else "-")]
    for unit in UNITS:
        once = sum(len(set().union(*(units_of(group, unit) for group in frame))) for frame in changes) * unit
        each = sum(len(units_of(group, unit)) for frame in changes for group in frame) * unit
        rows.append((f"{size(unit)} units", size(once / count), size(each / count), f"{each / changed:.1f}x" if changed else "-"))
    return changed, rows


def stability(changes):
    rows = []
    for unit in UNITS:
        sets = [set().union(*(units_of(group, unit) for group in frame)) for frame in changes]
        later = sets[1:]
        again = sum(len(current & previous) for previous, current in zip(sets, later))
        rows.append((size(unit), f"{sum(map(len, sets)) / len(sets):.0f}", percent(again, sum(map(len, later))), len(set().union(*sets))))
    return rows


def untouched(census, frames):
    written = {page[0] // PAGE for groups in frames.values() for group in groups for page in group}
    rows = []
    for unit in UNITS[2:]:
        blocks = {page * PAGE // unit for page in written}
        total = quiet = 0
        for item in census["range"]:
            if not item["access"] & GPU:
                continue
            first, last = item["address"], item["address"] + item["bytes"]
            total += item["bytes"]
            for block in range(first // unit, (last - 1) // unit + 1):
                if block not in blocks:
                    quiet += min(last, (block + 1) * unit) - max(first, block * unit)
        rows.append((size(unit), size(total), size(quiet), percent(quiet, total)))
    return rows


def render(census):
    ranges = Ranges(census["range"])
    frames = frame_writes(census, ranges)
    recorded = (census["capture"].get("header") or {}).get("frames")
    count = census["capture"]["frames"] or 1
    changes = visible_changes(frames, count)
    groups = sum(1 for frame in range(count) for group in frames.get(frame, []) if group)
    submits = sum(1 for submit in census["submit"] if submit["frame"] < count)
    lines = ["# Memory census", "", f"{count} frames, {submits / count:.1f} submits and {groups / count:.1f} points with new CPU writes per frame."]
    if recorded is not None and recorded != census["capture"]["frames"]:
        lines.append(f"The capture's header counts {recorded} frames, but its command buffers show {census['capture']['frames']} flips, so the split into frames is not reliable.")
    if census["capture"].get("truncated"):
        lines.append("The capture is truncated, so the last frames can be incomplete.")
    lines += ["", "## Memory in the capture", ""]
    lines += table(("Access", "Ranges", "Committed", "In 64 KiB blocks that are not zero"), holds(census))
    lines += ["", "## CPU writes per frame", "", "New memory is the first content of memory that was committed during the capture. The other columns leave it out.", ""]
    lines += table(("Frame", "Submits", "Points with writes", "Pages written", "Pages changed", "Bytes changed", "64 B lines changed", "New memory"), per_frame(census, frames, count))
    lines += ["", "## CPU writes by access, average per frame", ""]
    lines += table(("Access", "Pages changed", "Bytes changed", "64 B lines changed", "Share of bytes"), by_access(frames, count))
    changed, rows = sending(changes, count)
    lines += ["", "## Sending CPU writes to the GPU, average per frame", "", f"{size(changed / count)} per frame change in memory that the GPU can read. Sending every unit that holds a change moves:", ""]
    lines += table(("Unit", "Once per frame", "At every point with writes", "Against the bytes changed"), rows)
    lines += ["", "## How much of the written set repeats", ""]
    lines += table(("Unit", "Units per frame", "Also written the frame before", "Different units over the capture"), stability(changes))
    lines += ["", "## GPU memory without CPU writes", ""]
    lines += table(("Unit", "Memory the GPU can read", "In units the CPU did not write", "Share"), untouched(census, frames))
    return "\n".join(lines) + "\n"


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", type=Path, help="the file written by agc_memory_census")
    parser.add_argument("--output", type=Path, help="write the Markdown here instead of printing it")
    options = parser.parse_args(arguments)
    try:
        text = render(read_census(options.records))
        if options.output:
            options.output.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    except (OSError, ValueError, KeyError) as error:
        print(f"memory census: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
