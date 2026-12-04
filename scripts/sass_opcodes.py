#!/usr/bin/env python3
"""Extract per-opcode SASS instruction counts from ncu --page source CSV.

Usage:
  python scripts/sass_opcodes.py --source <source_csv> --shape <shape> [--ref <ref_csv> --ref-shape <shape>]...
  python scripts/sass_opcodes.py --source f1.csv --shape B8_D2048_L2048_N16 --ref cuda.csv --ref-shape B8_D2048_L2048_N16

Outputs markdown table of top opcodes as thread instructions per element, grouped by category.
"""

import argparse
import csv
import re
import sys
from collections import defaultdict


GROUPS = [
    ("global ld/st", ["LDG", "STG", "LDGSTS", "LDGDEPBAR"]),
    ("MUFU", ["MUFU"]),
    ("FFMA/FMUL/FADD", ["FFMA", "FMUL", "FADD"]),
    ("SHFL", ["SHFL"]),
    ("int/addr", ["IMAD", "IADD3", "LEA", "SHF", "LOP3"]),
    ("cmp/sel", ["ISETP", "FSETP", "SEL", "FSEL"]),
    ("conversions", ["F2F", "I2F", "F2I", "I2I", "FRND", "F2FP", "I2FP"]),
    ("MOV/PRMT", ["MOV", "PRMT"]),
    ("shared ld/st", ["LDS", "STS"]),
    ("branch/ctrl", ["BRA", "EXIT", "NOP", "BAR", "WARPSYNC", "YIELD", "BSSY", "BSYNC", "RET", "CALL"]),
    ("special", ["S2R", "CS2R", "R2P", "P2R", "VOTE", "REDUX"]),
]


def parse_n_elements(shape_str):
    m = re.match(r"B(\d+)_D(\d+)_L(\d+)_N(\d+)", shape_str)
    if not m:
        return None
    return int(m.group(1)) * int(m.group(2)) * int(m.group(3)) * int(m.group(4))


def parse_source_csv(path):
    """Parse ncu --page source --csv, return {opcode: total_thread_instructions}."""
    opcodes = defaultdict(int)
    with open(path) as f:
        reader = csv.reader(f)
        # Skip kernel name row
        try:
            next(reader)
        except StopIteration:
            return opcodes
        # Header row
        try:
            header = next(reader)
        except StopIteration:
            return opcodes

        try:
            source_col = header.index("Source")
        except ValueError:
            source_col = 1
        try:
            thread_inst_col = header.index("Thread Instructions Executed")
        except ValueError:
            thread_inst_col = 4

        for row in reader:
            if len(row) <= max(source_col, thread_inst_col):
                continue
            src = row[source_col].strip()
            m = re.match(r'\s*(\w+)', src)
            if not m:
                continue
            opcode = m.group(1).upper()
            try:
                thread_inst = int(row[thread_inst_col])
            except (ValueError, IndexError):
                continue
            opcodes[opcode] += thread_inst
    return opcodes


def build_opcode_table(profiles, top_n=20):
    """Build markdown table lines. profiles = [(label, {opcode: inst_per_elem}), ...]"""
    all_ops = set()
    for _, data in profiles:
        all_ops.update(data.keys())

    labels = [p[0] for p in profiles]
    lines = []
    lines.append("## SASS Opcode Breakdown (thread inst / element)")
    lines.append("")

    header = f"| {'Group':<20} | {'Opcode':<8} |"
    for lbl in labels:
        header += f" {lbl:>14} |"
    lines.append(header)
    sep = f"|{'-'*22}|{'-'*10}|"
    for _ in labels:
        sep += f"{'-'*16}|"
    lines.append(sep)

    seen = set()
    for group_name, group_ops in GROUPS:
        first = True
        for op in group_ops:
            if op not in all_ops:
                continue
            gname = group_name if first else ""
            row = f"| {gname:<20} | {op:<8} |"
            for _, data in profiles:
                v = data.get(op, 0)
                row += f" {v:>14.2f} |"
            lines.append(row)
            seen.add(op)
            first = False

    # Remaining (top by max across profiles)
    remaining = sorted(all_ops - seen,
                       key=lambda op: max(p[1].get(op, 0) for p in profiles),
                       reverse=True)
    for op in remaining[:5]:
        any_val = any(p[1].get(op, 0) > 0.01 for p in profiles)
        if any_val:
            row = f"| {'other':<20} | {op:<8} |"
            for _, data in profiles:
                v = data.get(op, 0)
                row += f" {v:>14.2f} |"
            lines.append(row)

    # Total
    lines.append(sep)
    row = f"| {'**TOTAL**':<20} | {'':<8} |"
    for _, data in profiles:
        total = sum(data.values())
        row += f" **{total:>12.1f}** |"
    lines.append(row)

    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Primary source CSV")
    parser.add_argument("--shape", required=True, help="Shape for primary")
    parser.add_argument("--ref", action="append", default=[], help="Reference source CSV(s)")
    parser.add_argument("--ref-shape", action="append", default=[], help="Shape for each ref")
    parser.add_argument("--ref-label", action="append", default=[], help="Label for each ref")
    parser.add_argument("--output", default=None, help="Output markdown file (default: stdout)")
    args = parser.parse_args()

    n_elem = parse_n_elements(args.shape)
    if not n_elem:
        print(f"ERROR: bad shape '{args.shape}'", file=sys.stderr)
        sys.exit(1)

    opcodes = parse_source_csv(args.source)
    per_elem = {op: count / n_elem for op, count in opcodes.items()}
    profiles = [("this", per_elem)]

    for i, ref_csv in enumerate(args.ref):
        ref_shape = args.ref_shape[i] if i < len(args.ref_shape) else args.shape
        ref_label = args.ref_label[i] if i < len(args.ref_label) else f"ref{i}"
        ref_n = parse_n_elements(ref_shape)
        if not ref_n:
            continue
        ref_opcodes = parse_source_csv(ref_csv)
        ref_per_elem = {op: count / ref_n for op, count in ref_opcodes.items()}
        profiles.append((ref_label, ref_per_elem))

    table_lines = build_opcode_table(profiles)

    if args.output:
        with open(args.output, 'w') as f:
            f.write("\n".join(table_lines) + "\n")
        print(f"Wrote {args.output}")
    else:
        print("\n".join(table_lines))


if __name__ == "__main__":
    main()
