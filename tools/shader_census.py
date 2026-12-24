"""Summarize agc_shader_census output: which instructions, forms and modes a set of guest programs uses.

agc_shader_census <capture> --out programs.jsonl writes one JSON line per distinct program. This tool counts programs and
instructions over any number of those files and prints Markdown. Programs that appear in several files count once.
The summary holds counts only: no hashes, addresses, constants or code. --csv writes the count of every opcode and form.
--uses reads JSON lines of {"hash":"<program>","uses":<n>} and adds the share of uses that each feature covers.
--record reads a pass record that agc_frame_replay --passes wrote and adds, for each feature, the share of the record's draws
and dispatches that run a program with it and the share of the time the GPU needed for them.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
FORM_TABLES = ("tools/rdna2_isa_forms.txt", "tools/gfx1013_isa_forms.txt")
STAGES = {0: "compute", 1: "pixel", 2: "vertex", 3: "hull", 4: "geometry back", 5: "hull back", 6: "geometry front", 7: "hull front"}
MODE_REGISTERS = {0: (0x212, 26), 1: (0x00A, 29), 2: (0x08A, 31), 4: (0x08A, 31), 6: (0x08A, 31), 3: (0x10A, 30), 5: (0x10A, 30), 7: (0x10A, 30)}
DENORMALS = ("flush in+out", "keep in, flush out", "flush in, keep out", "keep")
ROUNDS = ("nearest", "+inf", "-inf", "zero")
COVERAGE = (50, 80, 90, 95, 99, 100)
CROSS_LANE = re.compile(r"V_(READFIRSTLANE|READLANE|WRITELANE)_B32|V_MBCNT_\w+|V_PERMLANE\w+|form:(dpp8|row_\w+)")

FEATURES = (
    ("Arithmetic", (
        ("f32 unfused multiply-add (mad, mac, madmk, madak)", r"V_(MAD|MAC|MADMK|MADAK)_F32"),
        ("f32 fused multiply-add (fma, fmac, fmamk, fmaak)", r"V_(FMA|FMAC|FMAMK|FMAAK)_F32"),
        ("legacy multiply, zero times anything is zero", r"V_\w*LEGACY_F(16|32)"),
        ("f32 reciprocal, root, log, exp", r"V_(RCP|RCP_IFLAG|RSQ|SQRT|LOG|EXP)_F32"),
        ("f32 sine or cosine", r"V_(SIN|COS)_F32"),
        ("division helpers (div_scale, div_fmas, div_fixup)", r"V_DIV_\w+"),
        ("f16 arithmetic", r"V_\w+_F16\w*"),
        ("f64 arithmetic", r"V_\w+_F64\w*"),
        ("packed 16-bit math", r"VOP3P:.*"),
        ("cube map coordinates", r"V_CUBE\w+"),
        ("float to normalized packing", r"V_CVT_PK\w+|V_PACK_\w+"),
        ("64-bit integer multiply-add", r"V_MAD_[UI]64_\w+"),
    )),
    ("Modifiers", (
        ("clamp", r"form:clamp"),
        ("output modifier (mul2, mul4, div2)", r"form:(mul2|mul4|div2)"),
        ("negate or absolute", r"form:(neg|abs|neghi)"),
        ("sub-dword selects (SDWA)", r"form:sdwa"),
        ("op_sel halves", r"form:(opsel|opselhi)"),
        ("mode register writes", r"S_SETREG\w*|S_ROUND_MODE|S_DENORM_MODE"),
    )),
    ("Lanes and control flow", (
        ("lane reads and writes", r"V_(READFIRSTLANE|READLANE|WRITELANE)_B32"),
        ("lane counting (mbcnt)", r"V_MBCNT_\w+"),
        ("DPP quad permutes", r"form:quad_perm"),
        ("other DPP or permlane", r"form:(dpp8|row_\w+)|V_PERMLANE\w+"),
        ("64-lane program", r"program:wave64"),
        ("cross-lane operation (all but quad permutes) in a 64-lane program", r"program:wave64_cross_lane"),
        ("whole quad mode", r"S_WQM_\w+"),
        ("compare and write exec (cmpx)", r"V_CMPX_\w+"),
        ("exec save and combine", r"S_\w+SAVEEXEC\w*|S_\w+WREXEC\w*"),
        ("backward branch", r"program:backward_branches"),
        ("indirect jump or call", r"program:indirect_jumps"),
        ("ends in a call that does not return", r"program:ends_in_call"),
        ("relative register indexing", r"[SV]_MOVREL\w+"),
        ("workgroup barrier", r"S_BARRIER"),
    )),
    ("Memory", (
        ("scalar pointer load", r"S_LOAD_\w+"),
        ("scalar buffer load", r"S_BUFFER_LOAD_\w+"),
        ("untyped buffer load", r"BUFFER_LOAD_(DWORD|UBYTE|SBYTE|USHORT|SSHORT|SHORT)\w*"),
        ("formatted buffer load", r"BUFFER_LOAD_FORMAT\w+|TBUFFER_LOAD\w+"),
        ("buffer store", r"T?BUFFER_STORE\w+"),
        ("buffer atomic", r"BUFFER_ATOMIC\w+"),
        ("flat or global pointer access", r"(FLAT|GLOBAL)_\w+"),
        ("scratch", r"SCRATCH_\w+"),
        ("local data share", r"DS_(?!APPEND|CONSUME|GWS|ORDERED)\w+"),
        ("append or consume counters", r"DS_(APPEND|CONSUME)"),
        ("global data share", r"form:gds|DS_(GWS|ORDERED)\w+"),
        ("globally coherent access (glc)", r"form:glc"),
    )),
    ("Images", (
        ("image load", r"IMAGE_LOAD\w*"),
        ("image store", r"IMAGE_STORE\w*"),
        ("image atomic", r"IMAGE_ATOMIC\w+"),
        ("sample with implicit level", r"IMAGE_SAMPLE(_C)?(_CL)?(_O)?"),
        ("sample with bias", r"IMAGE_SAMPLE_\w*B(_CL)?(_O)?"),
        ("sample with explicit level or level zero", r"IMAGE_SAMPLE(_C)?_(L|LZ)(_O)?"),
        ("sample with gradients", r"IMAGE_SAMPLE_\w*C?D(_\w+)?"),
        ("depth compare sample", r"IMAGE_(SAMPLE|GATHER4)_C(_\w+)?"),
        ("gather", r"IMAGE_GATHER4\w*"),
        ("level of detail query", r"IMAGE_GET_LOD"),
        ("size query", r"IMAGE_GET_RESINFO"),
        ("multisample image", r"form:2d_msaa(_array)?"),
        ("16-bit data or addresses", r"form:(a16|d16)|IMAGE_\w+_G16\w*"),
        ("residency status (tfe, lwe)", r"form:(tfe|lwe)"),
        ("ray traversal", r"IMAGE_BVH\w+"),
    )),
    ("Exports", (
        ("color export", r"form:mrt"),
        ("depth, stencil or coverage export", r"form:mrtz"),
        ("position export", r"form:pos"),
        ("primitive export", r"form:prim"),
        ("parameter export", r"form:param"),
        ("messages", r"S_SENDMSG\w*"),
        ("attribute interpolation", r"V_INTERP\w+"),
    )),
)


def opcode_names(root=ROOT):
    names = {}
    for table in FORM_TABLES:
        for line in (root / table).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if line.startswith("#") or len(parts) != 4 or not parts[3].isdigit():
                continue
            name, encoding, form, number = parts[0], parts[1], parts[2], int(parts[3])
            if form == "base":
                names[(encoding, number)] = name
            elif form == "vop3":
                names[("VOP3", number)] = name
    return names


def read_programs(paths):
    programs = {}
    for path in paths:
        with Path(path).open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    program = json.loads(line)
                    key = program["hash"]
                    program["forms"]
                except (json.JSONDecodeError, KeyError, TypeError) as error:
                    raise ValueError(f"{path}: line {number} is not a census record: {error}") from error
                known = programs.setdefault(key, program)
                if known is not program:
                    known["in_window"] = max(known.get("in_window", 0), program.get("in_window", 0))
    return programs


def read_uses(path):
    uses = Counter()
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                uses[record["hash"]] += int(record["uses"])
    return uses


def read_record(directory):
    times = {}
    with (Path(directory) / "timings.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                timing = json.loads(line)
                times[timing["pass"]] = float(timing["idle_ms"])
    passes = []
    with (Path(directory) / "passes.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            entry = json.loads(line) if line.strip() else {}
            if entry.get("work"):
                uses = Counter()
                for program in entry.get("programs", ()):
                    uses[program.get("hash", "unregistered")] += int(program["uses"])
                passes.append((int(entry["work"]), times.get(entry["pass"], 0.0), uses))
    if not passes:
        raise ValueError(f"{directory}: the record holds no draw or dispatch")
    return passes


def split_form(form, names):
    encoding, number, flags = form.split(":", 2)
    name = names.get((encoding, int(number)), f"{encoding}_{number}") if encoding != "EXP" else "EXP"
    return encoding, name, () if flags == "plain" else tuple(flags.split("+"))


def wave_size(program):
    stage = program.get("type")
    if stage == 0:
        value, bit = program.get("dispatch_modifier"), 15
    elif stage == 1:
        value, bit = program.get("cx", {}).get(str(0x1B6)), 15
    else:
        value, bit = program.get("stages_en"), 22
    if value is None:
        return None
    return 32 if (value >> bit) & 1 else 64


def program_tags(program, names):
    tags = Counter()
    for form, count in program["forms"].items():
        encoding, name, flags = split_form(form, names)
        tags[name] += count
        tags[f"{encoding}:{name}"] += count
        for flag in flags:
            tags["form:" + re.sub(r"(?<=[a-z])\d+$", "", flag) if flag.startswith(("dmask", "nsa", "en", "msg", "fmt")) else f"form:{flag}"] += count
    for field in ("backward_branches", "indirect_jumps", "ends_in_call"):
        if program.get(field):
            tags[f"program:{field}"] += program[field]
    if wave_size(program) == 64:
        tags["program:wave64"] += 1
        crossing = sum(count for tag, count in tags.items() if CROSS_LANE.fullmatch(tag))
        if crossing:
            tags["program:wave64_cross_lane"] += crossing
    return tags


def float_mode(program):
    register = MODE_REGISTERS.get(program.get("type"))
    value = program.get("sh", {}).get(str(register[0])) if register else None
    if value is None:
        return None
    mode = (value >> 12) & 0xFF
    return {
        "f32 rounding": ROUNDS[mode & 3], "f16/f64 rounding": ROUNDS[(mode >> 2) & 3],
        "f32 denormals": DENORMALS[(mode >> 4) & 3], "f16/f64 denormals": DENORMALS[(mode >> 6) & 3],
        "DX10 clamp": "on" if (value >> 21) & 1 else "off", "IEEE mode": "on" if (value >> 23) & 1 else "off",
        "f16 overflow clamp": "on" if (value >> register[1]) & 1 else "off",
    }


def coverage(programs, names):
    needs = {}
    users = Counter()
    for key, program in programs.items():
        needs[key] = {split_form(form, names)[1] for form in program["forms"]}
        users.update(needs[key])
    order = [name for name, _ in sorted(users.items(), key=lambda item: (-item[1], item[0]))]
    rank = {name: index + 1 for index, name in enumerate(order)}
    required = sorted(max((rank[name] for name in needed), default=0) for needed in needs.values())
    result = []
    for percent in COVERAGE:
        if required:
            result.append((percent, required[min(len(required) - 1, max(0, -(-len(required) * percent // 100) - 1))]))
    return order, users, result


def percent(part, whole):
    return "-" if not whole else f"{100 * part / whole:.1f}%"


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def record_shares(passes, users):
    work = time = 0.0
    for count, milliseconds, uses in passes:
        share = min(1.0, max((uses[key] for key in uses if key in users), default=0) / count)
        work += count * share
        time += milliseconds * share
    return percent(work, sum(count for count, _, _ in passes)), percent(time, sum(milliseconds for _, milliseconds, _ in passes))


def render(programs, names, uses=None, top=40, passes=None):
    decoded = {key: program for key, program in programs.items() if program.get("failure", "none") == "none"}
    lines = ["# Shader census", ""]
    total = len(programs)
    lines.append(f"{total} distinct programs, {total - len(decoded)} not decoded to the end, "
                 f"{sum(program.get('instructions', 0) for program in programs.values())} instructions.")
    if uses is not None:
        known = sum(count for key, count in uses.items() if key in programs)
        lines.append(f"Uses counted for {sum(1 for key in uses if key in programs)} programs: {known} draws and dispatches "
                     f"({sum(uses.values()) - known} more name a program that is not in the census).")
    if passes is not None:
        missing = sum(1 for _, _, ran in passes if any(key not in programs for key in ran))
        lines.append(f"The record holds {sum(count for count, _, _ in passes)} draws and dispatches in {len(passes)} passes, and the GPU needed "
                     f"{sum(milliseconds for _, milliseconds, _ in passes):.1f} ms to finish them one by one. {missing} passes ran a program that is not in the census.")
    lines += ["", "## Stages", ""]
    stages = defaultdict(list)
    for program in programs.values():
        stages[program.get("type")].append(program)
    rows = []
    for stage, members in sorted(stages.items(), key=lambda item: str(item[0])):
        sizes = sorted(member.get("instructions", 0) for member in members)
        rows.append((STAGES.get(stage, f"type {stage}"), len(members), sizes[len(sizes) // 2], sizes[(len(sizes) * 9) // 10], sizes[-1],
                     sum(1 for member in members if member.get("scratch_dwords")), sum(1 for member in members if member.get("srt_dwords")), sum(1 for member in members if member.get("eud_dwords"))))
    lines += table(("Stage", "Programs", "Median instructions", "90th percentile", "Largest", "With scratch", "With SRT", "With extended user data"), rows)
    failures = Counter(program["failure"] for program in programs.values() if program.get("failure", "none") != "none")
    if failures:
        lines += ["", "## Not decoded", ""] + table(("Reason", "Programs"), failures.most_common())
    modes = defaultdict(Counter)
    without = 0
    for program in programs.values():
        mode = float_mode(program)
        if mode is None:
            without += 1
            continue
        for field, value in mode.items():
            modes[field][value] += 1
    if modes:
        lines += ["", "## Float modes at program start", ""]
        lines += table(("Mode", "Programs"), ((field, ", ".join(f"{value} {count}" for value, count in counter.most_common())) for field, counter in modes.items()))
        if without:
            lines.append(f"\n{without} programs carry no mode register.")
    tags = {key: program_tags(program, names) for key, program in programs.items()}
    total_uses = sum(count for key, count in (uses or {}).items() if key in programs)
    for title, features in FEATURES:
        rows = []
        for label, pattern in features:
            expression = re.compile(pattern)
            hits = {key: sum(count for tag, count in counter.items() if expression.fullmatch(tag)) for key, counter in tags.items()}
            users = [key for key, count in hits.items() if count]
            row = [label, len(users), percent(len(users), total), sum(hits.values())]
            if uses is not None:
                row.append(percent(sum(uses.get(key, 0) for key in users), total_uses))
            if passes is not None:
                row.extend(record_shares(passes, frozenset(users)))
            rows.append(row)
        lines += ["", f"## {title}", ""]
        lines += table(("Feature", "Programs", "Share", "Instructions") + (("Share of uses",) if uses is not None else ()) + (("Share of work", "Share of GPU time") if passes is not None else ()), rows)
    order, users, needed = coverage(decoded, names)
    lines += ["", "## Opcodes needed", ""]
    lines.append(f"{len(order)} distinct opcodes. Taking them in order of how many programs use them:")
    lines += [""] + table(("Programs covered", "Opcodes"), ((f"{share}%", count) for share, count in needed))
    occurrences = Counter()
    for program in decoded.values():
        for form, count in program["forms"].items():
            occurrences[split_form(form, names)[1]] += count
    lines += ["", f"## Most used opcodes (top {min(top, len(order))})", ""]
    lines += table(("Opcode", "Programs", "Share", "Instructions"), ((name, users[name], percent(users[name], len(decoded)), occurrences[name]) for name in order[:top]))
    return "\n".join(lines) + "\n"


def write_csv(path, programs, names):
    rows = defaultdict(lambda: [Counter(), 0])
    for program in programs.values():
        for form, count in program["forms"].items():
            encoding, name, flags = split_form(form, names)
            entry = rows[(encoding, name, "+".join(flags) or "plain")]
            entry[0][program.get("type")] += 1
            entry[1] += count
    stages = sorted(STAGES)
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["encoding", "opcode", "form", "programs", "instructions", *(STAGES[stage] for stage in stages)])
        for (encoding, name, form), (programs_by_stage, instructions) in sorted(rows.items(), key=lambda item: (-sum(item[1][0].values()), item[0])):
            writer.writerow([encoding, name, form, sum(programs_by_stage.values()), instructions, *(programs_by_stage[stage] for stage in stages)])


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", nargs="+", type=Path, help="files written by agc_shader_census")
    parser.add_argument("--uses", type=Path, help="JSON lines with how often each program ran")
    parser.add_argument("--record", type=Path, help="pass record whose work and GPU time weigh the features")
    parser.add_argument("--csv", type=Path, help="write the count of every opcode and form")
    parser.add_argument("--output", type=Path, help="write the Markdown here instead of printing it")
    parser.add_argument("--top", type=int, default=40, help="opcodes to list (default 40)")
    options = parser.parse_args(arguments)
    try:
        names = opcode_names()
        programs = read_programs(options.records)
        if not programs:
            raise ValueError("no census records")
        uses = read_uses(options.uses) if options.uses else None
        passes = read_record(options.record) if options.record else None
        text = render(programs, names, uses, options.top, passes)
        if options.csv:
            write_csv(options.csv, programs, names)
        if options.output:
            options.output.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"shader census: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
