"""Compare two bench results shape by shape."""
import json, math, sys

path_new = sys.argv[1]
path_best = sys.argv[2]
bands_path = sys.argv[3] if len(sys.argv) > 3 else None

with open(path_new) as f:
    new = json.load(f)
with open(path_best) as f:
    best = json.load(f)

# Build lookup for best
best_map = {}
for r in best['records']:
    s = r['shape']
    tag = f"B{s['B']}_D{s['D']}_L{s['L']}_N{s['N']}"
    impl = r.get('impl', r.get('impl_version', ''))
    if 'scan_v' in str(impl) or impl == 'triton':
        best_map[tag] = r['speedup_vs_cuda_inrun']

# Load noise bands if available
bands = {}
if bands_path:
    with open(bands_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            # Try to parse markdown table rows
            # Expected format varies; try common patterns

# Compare
improved = 0
regressed = 0
improved_beyond_noise = 0
regressed_beyond_noise = 0
new_speedups = []
best_speedups = []

for r in new['records']:
    s = r['shape']
    tag = f"B{s['B']}_D{s['D']}_L{s['L']}_N{s['N']}"
    impl = r.get('impl', r.get('impl_version', ''))
    if 'scan_v' not in str(impl) and impl != 'triton':
        continue
    sp_new = r['speedup_vs_cuda_inrun']
    sp_best = best_map.get(tag)
    if sp_best is None:
        continue
    new_speedups.append(sp_new)
    best_speedups.append(sp_best)
    delta_pct = (sp_new / sp_best - 1) * 100
    # Use 2% as default noise band (conservative)
    noise = 2.0
    status = ''
    if delta_pct > noise:
        status = 'IMPROVED'
        improved_beyond_noise += 1
    elif delta_pct < -noise:
        status = 'REGRESSED'
        regressed_beyond_noise += 1
    if delta_pct > 0:
        improved += 1
    else:
        regressed += 1
    print(f"{tag:30s}  new={sp_new:.4f}  best={sp_best:.4f}  delta={delta_pct:+.1f}%  {status}")

geo_new = math.exp(sum(math.log(s) for s in new_speedups) / len(new_speedups))
geo_best = math.exp(sum(math.log(s) for s in best_speedups) / len(best_speedups))
print(f"\nGeomean new: {geo_new:.4f}  best: {geo_best:.4f}  ratio: {geo_new/geo_best:.4f}")
print(f"Improved: {improved}/{len(new_speedups)}  Regressed: {regressed}/{len(new_speedups)}")
print(f"Beyond 2% noise: improved={improved_beyond_noise} regressed={regressed_beyond_noise}")
