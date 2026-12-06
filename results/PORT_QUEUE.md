# PORT_QUEUE.md — Pending port tasks between GPU models

## Pending port tasks

None.

## Completed ports

- **e049 (port e040 to A10G)**: ACCEPTED via G3(a). scan_v036.py. Geomean 1.1386x (+3.34% over e034). Run: 20261206-030255-bench-final-a10g. New A10G best. Referee: 1.1395x.
- **Transfer matrix fill (A10G)**: v021 (20261206-030255-bench-transfer-v021), v025 (20261206-030255-bench-transfer-v025). Verdict: info.
- **e029 L4 referee**: CONFIRMED. check 20261205-042944-check-referee-e029, bench 20261205-043742-bench-referee-e029. Geomean 1.060x (original 1.050x, within noise). G6 passed.
- **e039 (port e034 to L4)**: REJECTED. scan_v031.py. Geomean 1.063x vs best 1.050x (+0.68%, within noise). BL=512 amortization makes strength reduction negligible on L4. Run: 20261205-045651-bench-e039.
- **e029-a10g**: Port of e028+e029 to A10G. scan_v026.py. ACCEPTED via G3(a). Geomean 1.091x (+2.0% over e024-a10g). Run: 20261204-194136-bench-e029-a10g. New A10G best.
- **e024-a10g**: Port of e023+e024 to A10G. scan_v022.py. ACCEPTED via G3(a). Geomean 1.070x (+3.7% over e017). Run: 20261204-162156-bench-e024-a10g.
