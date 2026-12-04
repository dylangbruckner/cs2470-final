#!/usr/bin/env python3
"""Compute best-of-both ceiling from e012 and e015 bench runs."""
import json, math

with open('results/runs/20261203-171902-bench-e012/result.json') as f:
    e012 = json.load(f)
with open('results/runs/20261203-192125-bench-e015/result.json') as f:
    e015 = json.load(f)

def get_speedups(data):
    out = {}
    for r in data['records']:
        if 'scan_v' in r.get('impl', ''):
            s = r['shape']
            key = f"B{s['B']}_D{s['D']}_L{s['L']}_N{s['N']}"
            out[key] = r['speedup_vs_cuda_inrun']
    return out

e012_sp = get_speedups(e012)
e015_sp = get_speedups(e015)

log_sum = 0
n = 0
print(f"{'Shape':<35} {'e012':>8} {'e015':>8} {'best':>8} {'winner':>6}")
for shape in sorted(e012_sp.keys()):
    v12 = e012_sp.get(shape, 0)
    v15 = e015_sp.get(shape, 0)
    best = max(v12, v15)
    winner = 'e015' if v15 > v12 else 'e012'
    print(f'{shape:<35} {v12:>8.4f} {v15:>8.4f} {best:>8.4f} {winner:>6}')
    log_sum += math.log(best)
    n += 1

ceiling = math.exp(log_sum / n)
geo_e012 = math.exp(sum(math.log(v) for v in e012_sp.values()) / len(e012_sp))
geo_e015 = math.exp(sum(math.log(v) for v in e015_sp.values()) / len(e015_sp))
print(f'\nGeomean e012: {geo_e012:.4f}')
print(f'Geomean e015: {geo_e015:.4f}')
print(f'Best-of-both ceiling: {ceiling:.4f}')
print(f'Ceiling / e012: {ceiling/geo_e012:.4f}')
