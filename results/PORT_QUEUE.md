# PORT_QUEUE.md — Pending port tasks between GPU models

## Pending port tasks

- **NVIDIA L4: G6 referee for e029**. Run `check.py --best` then `bench.py --impl kernels/scan_v026.py --kind bench --exp referee-e029`. Pass: add referee run_id to e029 entry in experiments.jsonl and LOG.md. Fail: restore L4 leaderboard row to e028 (scan_v025.py, run 20261204-130154-bench-e028, 1.0103x) and mark e029 reverted.
- **NVIDIA L4: port e034** (broadcast strength reduction). scan_v031.py. Run G0-G3+G4 on L4 against L4 best (scan_v026.py, 1.050x). Source: e034 on A10G, accepted via G3(a), 1.115x.

## Completed ports

- **e029-a10g**: Port of e028+e029 to A10G. scan_v026.py. ACCEPTED via G3(a). Geomean 1.091x (+2.0% over e024-a10g). Run: 20261204-194136-bench-e029-a10g. New A10G best.
- **e024-a10g**: Port of e023+e024 to A10G. scan_v022.py. ACCEPTED via G3(a). Geomean 1.070x (+3.7% over e017). Run: 20261204-162156-bench-e024-a10g.
