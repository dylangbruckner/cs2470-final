# PORT_QUEUE.md — Pending port tasks between GPU models

## Pending port tasks

- **Port e040 to A10G**: scan_v036.py (broadcast strength reduction + boolean carry mask). Source: L4 1.099x. A10G current best: e034 (scan_v031.py, 1.115x). Portability: generic.
- **Transfer matrix fill (A10G only, verdict info)**: bench kernels/scan_v021.py and kernels/scan_v025.py on NVIDIA A10G (`bench.py --impl kernels/scan_v021.py --kind bench --exp transfer` and `bench.py --impl kernels/scan_v025.py --kind bench --exp transfer`). No gates, no leaderboard changes. Then re-run `scripts/make_figures.py`.

## Completed ports

- **e029 L4 referee**: CONFIRMED. check 20261205-042944-check-referee-e029, bench 20261205-043742-bench-referee-e029. Geomean 1.060x (original 1.050x, within noise). G6 passed.
- **e039 (port e034 to L4)**: REJECTED. scan_v031.py. Geomean 1.063x vs best 1.050x (+0.68%, within noise). BL=512 amortization makes strength reduction negligible on L4. Run: 20261205-045651-bench-e039.
- **e029-a10g**: Port of e028+e029 to A10G. scan_v026.py. ACCEPTED via G3(a). Geomean 1.091x (+2.0% over e024-a10g). Run: 20261204-194136-bench-e029-a10g. New A10G best.
- **e024-a10g**: Port of e023+e024 to A10G. scan_v022.py. ACCEPTED via G3(a). Geomean 1.070x (+3.7% over e017). Run: 20261204-162156-bench-e024-a10g.
