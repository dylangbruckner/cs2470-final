# PORT_QUEUE.md — Pending port tasks between GPU models

## Pending port tasks

- **e028 -> A10G**: Port log2-domain softplus fusion (scan_v025.py) to A10G. Source: e028 (L4, accepted via G3(b)). Apply same change on top of A10G best (e024-a10g, scan_v022.py).

## Completed ports

- **e024-a10g**: Port of e023+e024 to A10G. scan_v022.py. ACCEPTED via G3(a). Geomean 1.070x (+3.7% over e017). Run: 20261204-162156-bench-e024-a10g. New A10G best.
