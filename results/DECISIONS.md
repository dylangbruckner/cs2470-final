# DECISIONS.md — Architectural Decision Records

## ADR-001: Edit locally, rsync code snapshots to cluster (no git on cluster)
**Date:** 2026-12-02  
**Context:** The cluster is accessed via SSH through a VPN that drops frequently. Interactive editing on the cluster is fragile. Git operations require connectivity.  
**Decision:** All editing happens locally. Each `remote.sh submit` rsyncs the repo into `$RROOT/runs/<run_id>/code/`, creating an immutable snapshot per run. No git is installed or used on the cluster.  
**Alternatives considered:** Git on the cluster (rejected: adds complexity, requires connectivity for push/pull), shared filesystem editing (rejected: risky with VPN drops).  
**Consequences:** Every run is fully reproducible from its snapshot. Disk usage grows linearly with runs but snapshots are small (code only, no data). `--from-snapshot` re-runs use the original code.

## ADR-002: Filesystem job queue with detached worker
**Date:** 2026-12-02  
**Context:** The VPN drops kill SSH sessions. GPU work must survive disconnects. The cluster has a shared filesystem (`/shared/home/`) visible from login and compute nodes.  
**Decision:** A worker script (`cluster/worker.sh`) runs inside a Slurm allocation as a persistent process. It polls `$RROOT/queue/pending/` for `.job` files, claims them atomically via `mv`, and executes them. The laptop submits jobs by rsyncing code and dropping a job file. No live SSH connection is needed during execution.  
**Alternatives considered:** Direct `srun` per job (rejected: dies with VPN), Slurm array jobs (rejected: doesn't support arbitrary commands or dynamic submission).  
**Consequences:** Jobs are fire-and-forget. The worker processes them in order. If the worker dies, stale `running/` jobs are recovered on restart. The heartbeat file lets `status.sh` monitor liveness.

## ADR-003: GPU model heterogeneity and per-GPU lineages
**Date:** 2026-12-02  
**Context:** Every Slurm node is labeled `gpu:l4:1`, but actual GPUs are either NVIDIA L4 (sm_89, ~300 GB/s) or NVIDIA A10G (sm_86, ~600 GB/s). There is no way to request a specific model. Job 27688 landed on an A10G.  
**Decision:** Per PLAN.md §8.5, each GPU model has its own optimization lineage: its own baseline, leaderboard row, and chain of experiments. Kernel files share a global numbering. Speedups are always measured against an in-run CUDA baseline on the same GPU. Cross-model comparisons use each model's own baseline.  
**Alternatives considered:** Single lineage with normalization (rejected: bandwidth and architecture differ too much for meaningful normalized comparison).  
**Consequences:** The first time a worker lands on a new GPU model, baselines are run automatically. Accepted ideas are ported between models as experiments. The final report covers all measured models.

## ADR-004: Environment choices — pinned stack
**Date:** 2026-12-02  
**Context:** Driver 580.126.20, CUDA 13.0, gcc 11.5 (no C++20). Need PyTorch + Triton + mamba-ssm on both A10G (sm_86) and L4 (sm_89).  
**Decision:** Python 3.11, torch 2.6.0+cu124, triton 3.2.0, mamba-ssm 2.2.4 (prebuilt wheel from GitHub releases: cu12, torch2.6, cxx11abiFALSE), transformers<4.46. No causal-conv1d (only needed for e2e stretch goal). Installed via `uv pip` with a constraints file pinning torch==2.6.0 to prevent upgrades.  
**Alternatives considered:**
- torch 2.15.0 (latest): requires C++20, which gcc 11.5 cannot provide. Rejected.
- mamba-ssm 2.3.x: forces torch ≥2.15 and triton ≥3.5, hitting the C++20 wall. Rejected.
- mamba-ssm 2.2.2: its setup.py tries to download a prebuilt wheel for the exact cu+torch combo; 404 for cu124+torch2.6. Source build from git worked but had ABI issues with causal-conv1d. 2.2.4 has the matching prebuilt wheel.
- causal-conv1d: v1.7.0 ABI mismatch with torch 2.6.0 (cxx11abiFALSE vs TRUE); v1.5.0/1.4.0 build failures with CUDA 13.0. Skipped — only needed for e2e stretch goal.
- Building from source with conda cuda-toolkit 12.4: works for mamba-ssm but contaminates the env with conflicting nvidia packages. Using prebuilt wheel avoids this entirely.  
**Consequences:** Clean env, fast install (~5 min via uv), prebuilt CUDA kernels for both sm_86 and sm_89. ncu must be called by full path `/usr/local/cuda-13.0/bin/ncu` to avoid shadowing by conda toolkits if ever installed.

## ADR-005: Worker successor via sbatch from compute node
**Date:** 2026-12-02  
**Context:** Queue waits on gpu partition are 1-2+ hours. Worker has 12h time limit. Submitting successor near the limit leaves a gap with no GPU. Verified: `sbatch` works from compute nodes.  
**Decision:** Worker submits successor 3 hours before its time limit. When successor reaches state R, old worker finishes current job, stops claiming, and exits. `gpu_alloc.sh` (called by every `remote.sh submit`) is the backup: if no worker exists when submitting a job, it submits one. This covers the case where the compute-node sbatch fails.  
**Alternatives considered:** Submitting from laptop only (rejected: requires SSH connectivity at the right time). Submitting at the last minute (rejected: 1-2h queue gap).  
**Consequences:** Near-continuous GPU access with brief overlap of two allocations during handoff. Worker log records handoff including new node and gpu_model.
