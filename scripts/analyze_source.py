"""Analyze ncu source CSV for per-opcode instruction attribution.
Group SASS instructions by address region to find hot code sections."""
import csv
import re
import sys
from collections import defaultdict

path = sys.argv[1]

bdln = 536870912  # B*D*L*N

instructions = []  # (addr_int, opcode, pred_on_inst, source_text)

with open(path, 'r') as f:
    reader = csv.reader(f)
    next(reader)  # kernel name
    header = next(reader)

    pred_col = None
    for i, h in enumerate(header):
        if h.strip() == 'Predicated-On Thread Instructions Executed':
            pred_col = i
            break

    for row in reader:
        if len(row) <= pred_col:
            continue
        addr_str = row[0].strip()
        source = row[1].strip()
        match = re.match(r'(?:@!?[UP]\d+\s+)?(\w+)', source)
        if not match:
            continue
        op = match.group(1)
        try:
            pred_inst = int(row[pred_col])
            addr_int = int(addr_str, 16) if addr_str.startswith('0x') else 0
        except (ValueError, IndexError):
            continue
        instructions.append((addr_int, op, pred_inst, source))

# Sort by address
instructions.sort(key=lambda x: x[0])

# Find FMUL, FFMA, FSEL with highest counts
print("=== FMUL hotspots (top 30) ===")
fmuls = [(i, addr, op, cnt, src) for i, (addr, op, cnt, src) in enumerate(instructions) if op == 'FMUL']
fmuls.sort(key=lambda x: -x[3])
for idx, (i, addr, op, cnt, src) in enumerate(fmuls[:30]):
    print(f'  {cnt/bdln:.4f}/elem  line#{i:4d}  0x{addr:x}  {src[:70]}')

print("\n=== FFMA hotspots (top 30) ===")
ffmas = [(i, addr, op, cnt, src) for i, (addr, op, cnt, src) in enumerate(instructions) if op == 'FFMA']
ffmas.sort(key=lambda x: -x[3])
for idx, (i, addr, op, cnt, src) in enumerate(ffmas[:30]):
    print(f'  {cnt/bdln:.4f}/elem  line#{i:4d}  0x{addr:x}  {src[:70]}')

print("\n=== FSEL hotspots (top 30) ===")
fsels = [(i, addr, op, cnt, src) for i, (addr, op, cnt, src) in enumerate(instructions) if op == 'FSEL']
fsels.sort(key=lambda x: -x[3])
for idx, (i, addr, op, cnt, src) in enumerate(fsels[:30]):
    print(f'  {cnt/bdln:.4f}/elem  line#{i:4d}  0x{addr:x}  {src[:70]}')

print("\n=== SHFL hotspots (top 15) ===")
shfls = [(i, addr, op, cnt, src) for i, (addr, op, cnt, src) in enumerate(instructions) if op == 'SHFL']
shfls.sort(key=lambda x: -x[3])
for idx, (i, addr, op, cnt, src) in enumerate(shfls[:15]):
    print(f'  {cnt/bdln:.4f}/elem  line#{i:4d}  0x{addr:x}  {src[:70]}')

# Group instructions into code regions based on address gaps
print("\n=== Code regions (by address, top hot regions) ===")
# Find the main loop body: region with highest total instruction density
region_start = instructions[0][0]
regions = []
current_region = []
for i, (addr, op, cnt, src) in enumerate(instructions):
    if i > 0 and addr - instructions[i-1][0] > 0x200:
        # Gap > 512 bytes, new region
        if current_region:
            regions.append(current_region)
        current_region = []
    current_region.append((addr, op, cnt, src))
if current_region:
    regions.append(current_region)

for ridx, region in enumerate(regions):
    total = sum(cnt for _, _, cnt, _ in region)
    if total / bdln < 0.5:
        continue
    fmul_sum = sum(cnt for _, op, cnt, _ in region if op == 'FMUL')
    ffma_sum = sum(cnt for _, op, cnt, _ in region if op == 'FFMA')
    fsel_sum = sum(cnt for _, op, cnt, _ in region if op == 'FSEL')
    shfl_sum = sum(cnt for _, op, cnt, _ in region if op == 'SHFL')
    start_addr = region[0][0]
    end_addr = region[-1][0]
    n_inst = len(region)
    print(f'Region {ridx}: 0x{start_addr:x}-0x{end_addr:x} ({n_inst} inst)')
    print(f'  total: {total/bdln:.2f}/elem  FMUL: {fmul_sum/bdln:.3f}  FFMA: {ffma_sum/bdln:.3f}  FSEL: {fsel_sum/bdln:.3f}  SHFL: {shfl_sum/bdln:.3f}')
