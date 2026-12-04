#!/bin/bash
set -euo pipefail
# Extract per-SASS-opcode instruction counts from ncu --page source.
# Usage: extract_sass_source.sh
# Expects RUN_DIR set.

NCU=/usr/local/cuda-13.0/bin/ncu
OUT_DIR="${RUN_DIR:-.}/sass"
mkdir -p "$OUT_DIR"

# Use the SASS-profiled .ncu-rep files
declare -A REPS
REPS[v012_B8N16]="../20261203-190411-profile-sass-v012-b8n16/ncu/sass_v012_B8N16.ncu-rep"
REPS[v012_B8N128]="../20261203-190512-profile-sass-v012-b8n128/ncu/sass_v012_B8N128.ncu-rep"
REPS[cuda_B8N16]="../20261203-190608-profile-sass-cuda-b8n16/ncu/sass_cuda_B8N16.ncu-rep"
REPS[cuda_B8N128]="../20261203-190704-profile-sass-cuda-b8n128/ncu/sass_cuda_B8N128.ncu-rep"

for label in v012_B8N16 v012_B8N128 cuda_B8N16 cuda_B8N128; do
    rep="${REPS[$label]}"
    rep_path="$(cd "$(dirname "$RUN_DIR/$rep")" && pwd)/$(basename "$rep")"
    if [ ! -f "$rep_path" ]; then
        echo "SKIP: $rep_path not found"
        continue
    fi
    echo "==> Exporting source page: $label"
    $NCU --import "$rep_path" --page source --csv > "$OUT_DIR/${label}_source.csv" 2>/dev/null
    echo "  Lines: $(wc -l < "$OUT_DIR/${label}_source.csv")"
done

# Parse with Python
python3 - "$OUT_DIR" <<'PYEOF'
import csv
import re
import sys
from collections import defaultdict

out_dir = sys.argv[1]
profiles = {
    "v012_B8N16": ("B8_D2048_L2048_N16", 8*2048*2048*16),
    "v012_B8N128": ("B8_D2048_L2048_N128", 8*2048*2048*128),
    "cuda_B8N16": ("B8_D2048_L2048_N16", 8*2048*2048*16),
    "cuda_B8N128": ("B8_D2048_L2048_N128", 8*2048*2048*128),
}

GROUPS = {
    "global ld/st": ["LDG", "STG", "LDGSTS", "LDGDEPBAR"],
    "MUFU": ["MUFU"],
    "FFMA/FMUL/FADD": ["FFMA", "FMUL", "FADD"],
    "SHFL": ["SHFL"],
    "int/addr": ["IMAD", "IADD3", "LEA", "SHF", "LOP3"],
    "cmp/sel": ["ISETP", "FSETP", "SEL", "FSEL"],
    "conversions": ["F2F", "I2F", "F2I", "I2I", "FRND"],
    "MOV/PRMT": ["MOV", "PRMT"],
    "shared ld/st": ["LDS", "STS"],
    "branch/ctrl": ["BRA", "EXIT", "NOP", "BAR", "WARPSYNC", "YIELD", "BSSY", "BSYNC", "RET", "CALL"],
    "special": ["S2R", "CS2R", "R2P", "P2R", "VOTE", "REDUX"],
}

all_data = {}  # label -> {opcode: thread_inst_per_elem}

for label, (shape, n_elem) in profiles.items():
    src_file = f"{out_dir}/{label}_source.csv"
    try:
        with open(src_file) as f:
            reader = csv.reader(f)
            # Skip kernel name row
            next(reader)
            # Header row
            header = next(reader)
            source_col = header.index("Source") if "Source" in header else 1
            thread_inst_col = header.index("Thread Instructions Executed") if "Thread Instructions Executed" in header else 4
    except (FileNotFoundError, StopIteration, ValueError) as e:
        print(f"SKIP {label}: {e}", file=sys.stderr)
        continue

    opcodes = defaultdict(int)
    with open(src_file) as f:
        reader = csv.reader(f)
        next(reader)  # kernel name
        next(reader)  # header
        for row in reader:
            if len(row) <= max(source_col, thread_inst_col):
                continue
            src = row[source_col].strip()
            # Extract opcode from SASS: "      FFMA R5, R2, R3, R4"
            m = re.match(r'\s*(\w+)', src)
            if not m:
                continue
            opcode = m.group(1).upper()
            try:
                thread_inst = int(row[thread_inst_col])
            except (ValueError, IndexError):
                continue
            opcodes[opcode] += thread_inst

    per_elem = {}
    for op, count in opcodes.items():
        per_elem[op] = count / n_elem
    all_data[label] = per_elem

if not all_data:
    print("No data extracted")
    sys.exit(1)

# Collect all opcodes
all_ops = set()
for d in all_data.values():
    all_ops.update(d.keys())

# Print grouped table
labels = list(all_data.keys())
header = f"{'Group':<22} {'Opcode':<10}"
for lbl in labels:
    header += f" {lbl:>16}"
print(header)
print("-" * len(header))

seen = set()
for group_name, group_ops in GROUPS.items():
    first = True
    for op in group_ops:
        if op in all_ops:
            row = f"{'  '+group_name if first else '':<22} {op:<10}"
            for lbl in labels:
                v = all_data[lbl].get(op, 0)
                row += f" {v:>16.2f}"
            print(row)
            seen.add(op)
            first = False

# Remaining
remaining = sorted(all_ops - seen)
for op in remaining:
    any_val = any(all_data[lbl].get(op, 0) > 0.01 for lbl in labels)
    if any_val:
        row = f"{'  other':<22} {op:<10}"
        for lbl in labels:
            v = all_data[lbl].get(op, 0)
            row += f" {v:>16.2f}"
        print(row)

print("-" * len(header))
row = f"{'TOTAL':<22} {'':<10}"
for lbl in labels:
    total = sum(all_data[lbl].values())
    row += f" {total:>16.2f}"
print(row)
PYEOF

echo "==> Done"
