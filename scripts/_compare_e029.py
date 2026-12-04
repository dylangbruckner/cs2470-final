#!/usr/bin/env python3
"""Compare e029 vs e028 bench results."""
import json, math, sys

with open('results/runs/20261204-142944-bench-e029/result.json') as f:
    new = json.load(f)
with open('results/runs/20261204-130154-bench-e028/result.json') as f:
    old = json.load(f)

print('env_drift:', new.get('env_drift'))
impls = set(r['impl'] for r in new['records'])
print('impls in e029:', impls)

nr = {}
for r in new['records']:
    if r['impl'] != 'cuda':
        k = (r['shape']['B'], r['shape']['D'], r['shape']['L'], r['shape']['N'])
        nr[k] = r
oldr = {}
for r in old['records']:
    if r['impl'] != 'cuda':
        k = (r['shape']['B'], r['shape']['D'], r['shape']['L'], r['shape']['N'])
        oldr[k] = r

speedups = []
print()
print(f"{'Shape':30s} {'e029':>7s} {'e028':>7s} {'ratio':>7s}")
for k in sorted(nr.keys()):
    s_new = nr[k]['speedup_vs_cuda_inrun']
    s_old = oldr.get(k, {}).get('speedup_vs_cuda_inrun', 0)
    ratio = s_new / s_old if s_old else float('nan')
    speedups.append(s_new)
    name = f'B{k[0]}_D{k[1]}_L{k[2]}_N{k[3]}'
    print(f'{name:30s} {s_new:7.4f} {s_old:7.4f} {ratio:7.4f}')

geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
old_speedups = [oldr[k]['speedup_vs_cuda_inrun'] for k in sorted(oldr.keys())]
old_geomean = math.exp(sum(math.log(s) for s in old_speedups) / len(old_speedups))
print(f'Geomean: e029={geomean:.4f} e028={old_geomean:.4f} ratio={geomean/old_geomean:.4f}')
above = sum(1 for s in speedups if s > 1.0)
print(f'Shapes above 1.0x: {above}/{len(speedups)}')

# Count improved/regressed using per-shape noise bands
noise_improved = 0
noise_regressed = 0
for k in sorted(nr.keys()):
    s_new = nr[k]['speedup_vs_cuda_inrun']
    s_old = oldr.get(k, {}).get('speedup_vs_cuda_inrun', 0)
    if s_old == 0:
        continue
    ratio = s_new / s_old
    # Use 2% global noise band as default
    if ratio > 1.02:
        noise_improved += 1
    elif ratio < 0.98:
        noise_regressed += 1
print(f'Improved beyond 2%: {noise_improved}, Regressed beyond 2%: {noise_regressed}')
