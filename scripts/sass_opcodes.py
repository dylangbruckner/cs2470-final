#!/usr/bin/env python3
"""Extract per-opcode SASS instruction counts from ncu --page raw CSV.

Usage: python scripts/sass_opcodes.py <raw_csv> <shape> [<raw_csv2> <shape2> ...]

Outputs a table of top opcodes as thread instructions per element, grouped by category.
"""

import argparse
import csv
import re
import sys


CATEGORIES = {
    "global_ld": ["LDG", "LDGSTS", "LDGDEPBAR"],
    "global_st": ["STG", "STGSUL"],
    "shared_ld": ["LDS"],
    "shared_st": ["STS"],
    "local_ld": ["LDL"],
    "local_st": ["STL"],
    "MUFU": ["MUFU"],
    "FFMA": ["FFMA"],
    "FMUL": ["FMUL"],
    "FADD": ["FADD"],
    "SHFL": ["SHFL"],
    "IMAD": ["IMAD"],
    "IADD3": ["IADD3"],
    "LEA": ["LEA"],
    "SHF": ["SHF"],
    "LOP3": ["LOP3"],
    "ISETP": ["ISETP"],
    "FSETP": ["FSETP"],
    "SEL": ["SEL"],
    "FSEL": ["FSEL"],
    "F2F": ["F2F"],
    "I2F": ["I2F"],
    "F2I": ["F2I"],
    "I2I": ["I2I"],
    "MOV": ["MOV"],
    "PRMT": ["PRMT"],
    "BRA": ["BRA"],
    "EXIT": ["EXIT"],
    "NOP": ["NOP"],
    "BAR": ["BAR"],
    "WARPSYNC": ["WARPSYNC"],
    "YIELD": ["YIELD"],
    "CS2R": ["CS2R"],
    "S2R": ["S2R"],
}

GROUPS = {
    "global ld/st": ["LDG", "LDGSTS", "LDGDEPBAR", "STG", "STGSUL"],
    "shared ld/st": ["LDS", "STS"],
    "MUFU": ["MUFU"],
    "FFMA/FMUL/FADD": ["FFMA", "FMUL", "FADD"],
    "SHFL": ["SHFL"],
    "int/addr (IMAD/IADD3/LEA/SHF/LOP3)": ["IMAD", "IADD3", "LEA", "SHF", "LOP3"],
    "cmp/sel (ISETP/FSETP/SEL/FSEL)": ["ISETP", "FSETP", "SEL", "FSEL"],
    "conversions (F2F/I2F/F2I/I2I)": ["F2F", "I2F", "F2I", "I2I"],
    "MOV/PRMT": ["MOV", "PRMT"],
    "branch/ctrl": ["BRA", "EXIT", "NOP", "BAR", "WARPSYNC", "YIELD", "CS2R", "S2R"],
}


def parse_shape(s):
    m = re.match(r"B(\d+)_D(\d+)_L(\d+)_N(\d+)", s)
    if not m:
        return None
    return int(m.group(1)) * int(m.group(2)) * int(m.group(3)) * int(m.group(4))


def extract_opcodes(raw_csv_path):
    """Extract per-opcode warp instruction counts from raw CSV."""
    opcodes = {}
    with open(raw_csv_path, newline="") as f:
        reader = csv.reader(f)
        headers = next(reader)
        next(reader)  # units
        data = next(reader)

    prefix = "smsp__sass_inst_executed_op_"
    suffix = ".sum"
    for h, d in zip(headers, data):
        h = h.strip().strip('"')
        d = d.strip().strip('"')
        if h.startswith(prefix) and h.endswith(suffix):
            opcode = h[len(prefix):-len(suffix)].upper()
            try:
                count = float(d)
                if count > 0:
                    opcodes[opcode] = count
            except ValueError:
                pass
    return opcodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+",
                        help="Pairs: <raw_csv> <shape> ...")
    args = parser.parse_args()

    if len(args.inputs) % 2 != 0:
        print("ERROR: need pairs of <raw_csv> <shape>", file=sys.stderr)
        sys.exit(1)

    profiles = []
    for i in range(0, len(args.inputs), 2):
        raw_csv = args.inputs[i]
        shape_str = args.inputs[i + 1]
        n_elements = parse_shape(shape_str)
        if n_elements is None:
            print(f"ERROR: bad shape '{shape_str}'", file=sys.stderr)
            sys.exit(1)
        opcodes = extract_opcodes(raw_csv)
        profiles.append({
            "label": raw_csv.split("/")[-1].replace("_raw.csv", ""),
            "shape": shape_str,
            "n_elements": n_elements,
            "opcodes": opcodes,
        })

    # Collect all opcodes across profiles
    all_opcodes = set()
    for p in profiles:
        all_opcodes.update(p["opcodes"].keys())

    # Build grouped table
    print("## SASS Instruction Breakdown (thread instructions per element)")
    print()

    # Header
    labels = [p["label"] for p in profiles]
    header = f"{'Group':<40} {'Opcode':<10}"
    for lbl in labels:
        header += f" {lbl:>20}"
    print(header)
    print("-" * len(header))

    group_totals = {lbl: 0.0 for lbl in labels}
    seen_opcodes = set()

    for group_name, group_ops in GROUPS.items():
        group_has_data = False
        for op in group_ops:
            # Check all case variants
            for opc in all_opcodes:
                if opc.upper() == op.upper():
                    row = f"{'  ' + group_name if not group_has_data else '':<40} {opc:<10}"
                    for p in profiles:
                        count = p["opcodes"].get(opc, 0)
                        thread_inst = count * 32 / p["n_elements"] if p["n_elements"] > 0 else 0
                        row += f" {thread_inst:>20.2f}"
                        group_totals[p["label"]] += thread_inst
                    print(row)
                    seen_opcodes.add(opc)
                    group_has_data = True

    # Remaining opcodes not in any group
    remaining = all_opcodes - seen_opcodes
    if remaining:
        for opc in sorted(remaining):
            any_nonzero = False
            for p in profiles:
                if p["opcodes"].get(opc, 0) > 0:
                    any_nonzero = True
            if any_nonzero:
                row = f"{'  other':<40} {opc:<10}"
                for p in profiles:
                    count = p["opcodes"].get(opc, 0)
                    thread_inst = count * 32 / p["n_elements"] if p["n_elements"] > 0 else 0
                    row += f" {thread_inst:>20.2f}"
                print(row)

    # Totals
    print("-" * len(header))
    row = f"{'TOTAL':<40} {'':<10}"
    for p in profiles:
        total = sum(c * 32 / p["n_elements"] for c in p["opcodes"].values())
        row += f" {total:>20.2f}"
    print(row)


if __name__ == "__main__":
    main()
