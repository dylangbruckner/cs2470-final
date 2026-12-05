# PORT_QUEUE.md — Pending port tasks between GPU models

## Pending port tasks

- **e029 -> A10G**: Port 2D carry + log2 fusion (scan_v026.py) to A10G. Source: e029 (L4, accepted via G3(a)). scan_v026.py includes both e028 (log2 fusion) and e029 (2D carry) changes. Run v026 on A10G against A10G best (e024-a10g, scan_v022.py). Supersedes e028 port. **In progress via agent_loop.**
- **NVIDIA L4: G6 referee for e029**. Run `check.py --best` then `bench.py --impl kernels/scan_v026.py --kind bench --exp referee-e029`. Pass: add referee run_id to e029 entry in experiments.jsonl and LOG.md. Fail: restore L4 leaderboard row to e028 (scan_v025.py, run 20261204-130154-bench-e028, 1.0103x) and mark e029 reverted.

## Completed ports

- **e024-a10g**: Port of e023+e024 to A10G. scan_v022.py. ACCEPTED via G3(a). Geomean 1.070x (+3.7% over e017). Run: 20261204-162156-bench-e024-a10g. New A10G best.
