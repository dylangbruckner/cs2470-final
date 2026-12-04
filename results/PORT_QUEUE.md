# PORT_QUEUE.md — Pending port tasks between GPU models

## Pending port tasks

- **Port e023 to NVIDIA A10G**: Split kernel by dstate (EVEN_N + scratch carry for N>=32). Source: e023 on L4 (scan_v021.py). Apply same idea on top of A10G's current best (e017, scan_v016.py). Expected: same directional gains (N>=32 improved, N=16 unchanged). The kernel is already generic (scan_v021.py works on both), so this is a bench-only port — run G0-G5 on A10G with scan_v021.py.
- **Port e024 to NVIDIA A10G**: EVEN_N constexpr for small-N kernel. Source: e024 on L4 (scan_v022.py). Generic change — scan_v022.py works on both GPUs. Bench-only port: run G0-G5 on A10G with scan_v022.py. Expected: similar N=16 improvement (+5-10%) since both GPUs are issue-bound at N=16.
