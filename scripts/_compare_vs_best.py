#!/usr/bin/env python3
import json, math, sys

best_run = sys.argv[1]
new_run = sys.argv[2]

with open(f'results/runs/{best_run}/result.json') as f:
    d_best = json.load(f)
with open(f'results/runs/{new_run}/result.json') as f:
    d_new = json.load(f)

def key(r):
    s = r['shape']
    return (s['B'], s['D'], s['L'], s['N'])

best_map = {}
for r in d_best['records']:
    if r['impl'] not in ('cuda', 'selective_scan_fn'):
        best_map[key(r)] = r

new_map = {}
for r in d_new['records']:
    if r['impl'] not in ('cuda', 'selective_scan_fn'):
        new_map[key(r)] = r

print(f'{"Shape":>30s}  {"best_us":>8s}  {"new_us":>8s}  {"delta%":>7s}  {"verdict":>10s}')
improved = 0
regressed = 0
for k in sorted(best_map):
    if k in new_map:
        old_us = best_map[k]['median_us']
        new_us = new_map[k]['median_us']
        delta_pct = (old_us / new_us - 1) * 100
        tag = 'same'
        if delta_pct > 2: tag = 'IMPROVED'; improved += 1
        if delta_pct < -2: tag = 'REGRESSED'; regressed += 1
        b, d, l, n = k
        print(f'  B{b}_D{d}_L{l}_N{n}: {old_us:8.1f}  {new_us:8.1f}  {delta_pct:+7.2f}%  {tag:>10s}')

geo_best = math.exp(sum(math.log(best_map[k]['speedup_vs_cuda_inrun']) for k in best_map) / len(best_map))
geo_new = math.exp(sum(math.log(new_map[k]['speedup_vs_cuda_inrun']) for k in new_map) / len(new_map))
print(f'\nGeomean best: {geo_best:.4f}x, new: {geo_new:.4f}x, ratio: {geo_new/geo_best:.4f}x')
print(f'Improved beyond 2%: {improved}, Regressed beyond 2%: {regressed}')
print(f'G3(a): {"PASS" if geo_new/geo_best > 1.02 else "FAIL"} (need >2% geomean improvement)')
print(f'G3(b): {"PASS" if improved > 0 and regressed == 0 and geo_new >= geo_best else "FAIL"} (pareto: improved={improved}>0, regressed={regressed}==0, geomean not decreased)')
