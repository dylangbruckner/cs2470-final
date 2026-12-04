import json, math

f = open('/home/dylangbruckner/Harvard/2026-27/Fall/CS 2470/cs2470-final/results/runs/20261203-235203-bench-e020/result.json')
data = json.load(f)
recs = data['records']
speedups = []
for r in recs:
    s = r['speedup_vs_cuda_inrun']
    sh = r['shape']
    name = 'B%d_D%d_L%d_N%d' % (sh['B'], sh['D'], sh['L'], sh['N'])
    speedups.append((name, s, r['median_us']))

gm = math.exp(sum(math.log(s) for _, s, _ in speedups) / len(speedups))
print(f'geomean vs CUDA: {gm:.4f}')
worst = min(speedups, key=lambda x: x[1])
best_ = max(speedups, key=lambda x: x[1])
print(f'worst: {worst[0]} = {worst[1]:.4f}x ({worst[2]:.1f} us)')
print(f'best:  {best_[0]} = {best_[1]:.4f}x ({best_[2]:.1f} us)')
print()

f2 = open('/home/dylangbruckner/Harvard/2026-27/Fall/CS 2470/cs2470-final/results/runs/20261203-201935-bench-e017/result.json')
d2 = json.load(f2)
e017 = {}
for r in d2['records']:
    if 'scan_v016' in r['impl']:
        sh = r['shape']
        name = 'B%d_D%d_L%d_N%d' % (sh['B'], sh['D'], sh['L'], sh['N'])
        e017[name] = r['median_us']

print(f'{"shape":30s} {"e020 us":>8s}  {"e017 us":>8s}  {"ratio":>6s}  {"vs_cuda":>7s}')
for name, s, us in sorted(speedups, key=lambda x: x[1]):
    old = e017.get(name, 0)
    ratio = old / us if us > 0 and old > 0 else 0
    flag = ' REGRESS' if ratio < 0.98 else (' IMPROVE' if ratio > 1.02 else '')
    print(f'{name:30s} {us:8.1f}  {old:8.1f}  {ratio:.3f}x  {s:.4f}x{flag}')

ratios = []
for name, s, us in speedups:
    old = e017.get(name, 0)
    if old > 0 and us > 0:
        ratios.append(old / us)
gm_vs_best = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
print(f'\ngeomean e017/e020: {gm_vs_best:.4f}')
n_improve = sum(1 for r in ratios if r > 1.02)
n_regress = sum(1 for r in ratios if r < 0.98)
print(f'shapes improving (>2%): {n_improve}, regressing (<-2%): {n_regress}')
