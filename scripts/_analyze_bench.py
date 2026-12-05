#!/usr/bin/env python3
import json, math, sys

run_id = sys.argv[1]
with open(f'results/runs/{run_id}/result.json') as f:
    data = json.load(f)

print('env_drift:', data.get('env_drift'))
recs = [r for r in data['records'] if r['impl'] not in ('cuda', 'selective_scan_fn')]
n = len(recs)
geo_cuda = math.exp(sum(math.log(r['speedup_vs_cuda_inrun']) for r in recs) / n)
print(f'shapes: {n}')
print(f'geomean vs CUDA: {geo_cuda:.4f}x')

worst = min(recs, key=lambda r: r['speedup_vs_cuda_inrun'])
best = max(recs, key=lambda r: r['speedup_vs_cuda_inrun'])
ws = worst['shape']
bs = best['shape']
print(f'worst: B{ws["B"]}_D{ws["D"]}_L{ws["L"]}_N{ws["N"]} = {worst["speedup_vs_cuda_inrun"]:.4f}x')
print(f'best:  B{bs["B"]}_D{bs["D"]}_L{bs["L"]}_N{bs["N"]} = {best["speedup_vs_cuda_inrun"]:.4f}x')

print()
print('Per-shape detail (sorted by vs_cuda):')
for r in sorted(recs, key=lambda r: r['speedup_vs_cuda_inrun']):
    s = r['shape']
    print(f'  B{s["B"]}_D{s["D"]}_L{s["L"]}_N{s["N"]}: vs_cuda={r["speedup_vs_cuda_inrun"]:.4f}x')
