"""Quick bench result analysis."""
import json, math, sys

path = sys.argv[1]
with open(path) as f:
    data = json.load(f)

speedups = []
for r in data['records']:
    s = r['shape']
    tag = f"B{s['B']}_D{s['D']}_L{s['L']}_N{s['N']}"
    sp = r.get('speedup_vs_cuda_inrun', 0)
    impl = r.get('impl', r.get('impl_version', ''))
    if 'scan_v' in str(impl) or impl == 'triton':
        speedups.append(sp)
        print(f"{tag:30s} {sp:.4f}  ({impl})")

if speedups:
    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    worst = min(speedups)
    best = max(speedups)
    above_1 = sum(1 for s in speedups if s > 1.0)
    print(f"\nGeomean: {geomean:.4f}")
    print(f"Worst: {worst:.4f}, Best: {best:.4f}")
    print(f"Above 1.0x: {above_1}/{len(speedups)}")
else:
    print("No triton records found")
    # Show what impls exist
    impls = set(r.get('impl', r.get('impl_version', '?')) for r in data['records'])
    print(f"Available impls: {impls}")

print(f"env_drift: {data.get('env_drift', False)}")
print(f"Total records: {len(data['records'])}")
