# PLAN.md — Mamba selective-scan optimization on the class cluster GPUs (NVIDIA L4 / A10G)

This is the spec for Claude Code. Read it fully before doing anything. Also read `CLUSTER.md`, the course labs in `labs/`, `CLAUDE.md` (once it exists) and `results/STATE.md` (once it exists).

---

## 1. Goal

Write the fastest *correct* Mamba1 selective-scan **forward** kernel in Triton for the class cluster's GPUs.

**Every GPU node has the same Slurm label (`gpu:l4:1`), but a job may get either GPU model:**
- **NVIDIA L4:** Ada, sm_89, about 300 GB/s spec bandwidth.
- **NVIDIA A10G:** Ampere, sm_86, about 600 GB/s spec bandwidth.

Slurm can't request a specific type: there are no features or GRES types to select on. Everything in this plan is therefore keyed by **GPU model** (§2.3, §5).
- Never compare absolute numbers across models.
- Never hard-code specs; read them from ncu device attributes and the per-model table in `harness/gpus.yaml`.
- The kernel must be correct on both models, and Triton autotuning must key its configs by device.
- Baseline to beat: the `mamba-ssm` CUDA kernel (`selective_scan_fn`).
- Correctness oracle: `selective_scan_ref`, computed in FP32.

Optional stretch goals, only after the primary goal is done:
1. A `d_state` sweep (16 → 128).
2. Retuning the Mamba2 SSD Triton kernels (`mamba_chunk_scan_combined`) for the L4.
3. End-to-end prefill speedup in mamba-130m.

The CUDA kernel already fuses softplus(Δ) + bias, the discretization, the D skip connection and the z gate. Our kernel must fuse the same operations. Real wins come from:
- tile/config tuning per GPU model (SM count, shared memory and bandwidth differ between the L4 and the A10G)
- `d_state` > 16
- BF16 inputs/outputs with FP32 state accumulation

---

## 2. Infrastructure

### 2.1 Where things live
| What | Source of truth | Notes |
|---|---|---|
| Code, harness, docs | **Laptop** repo (git) | Claude Code runs here. Edit only locally. |
| Run outputs | **Cluster** `RROOT=/shared/home/dyb587/mamba-opt` | Permanent. Mirrored to laptop `results/runs/`. |
| Backup | **GitHub** | Code plus all text/JSON results. Not the big binaries. |

How things move:
- **Code → cluster:** an `rsync` snapshot per run, into that run's own directory. There is no git on the cluster and no editing on the cluster.
- **Results → laptop:** `rsync` pull, never with `--delete`.

### 2.2 Connectivity
- SSH needs the Cisco VPN, which drops occasionally.
- SSH alias `hu` (`dyb587@login.ood.huit.harvard.edu`).
  - Login is non-interactive: no password or Duo prompt once the VPN is up.
  - No ControlMaster is used, because stale control sockets after VPN drops broke `ssh hu`.
- **Reachability test:** `ssh -o BatchMode=yes -o ConnectTimeout=15 hu true`.
  - Every ssh call, and rsync via `-e`, uses `-o BatchMode=yes -o ConnectTimeout=15`, so a dead connection fails fast instead of hanging on a prompt.
- **Treat these as UNREACHABLE (exit 75):**
  - ssh exit code 255
  - rsync exit codes 12, 30, 35 or 255
  - a timeout
  - "Broken pipe" or "Connection reset"
- **Recovery is automatic.** Retry every 2 minutes. Claude never types credentials. If BatchMode login ever fails with an authentication error (not a network error), stop and tell the human.
- **Nothing important may depend on a live SSH connection.** All GPU work runs inside a Slurm job on the cluster, detached from ssh. A dropped VPN must never kill a run.
- Never run Claude, builds or heavy work on the login node. The login node only receives ssh commands for `sbatch`, `squeue`, `rsync` and file operations.

### 2.3 Cluster facts
- **GPU partition:** `-p gpu --gres=gpu:1`.
  - Every node is labelled `gpu:l4:1`, but the GPU is **either an L4 or an A10G**. Verified 2026-12-02: node gpu-dy-gpu-cr-7 had an A10G.
  - Driver 580.126.20, CUDA 13.0, ncu 2025.3.1.
  - Every run records `nvidia-smi --query-gpu=name` as `gpu_model`.
  - Do not cancel and resubmit jobs to fish for a particular GPU type, because queue waits are long.
  - Nodes `gpu-dy-gpu-cr-[1-300]` have 8 CPUs and about 30 GB RAM each.
  - **Do not pass `--mem`.** `--mem=32G` is rejected.
  - `-c 8` takes the whole node.
- **Partition MaxTime:** 2 days. The worker uses `-t 12:00:00`.
- **The partition is contended.** Jobs can wait in `PD (Priority)` for a long time before starting. Never assume a GPU is available right after submitting.
- **Nodes are cloud-provisioned.** A new job sits in state `CF` (configuring) for several minutes before `R`. Never `srun` into a job that isn't `R`.
- **Different jobs may land on different physical nodes.** Every measurement must record the node name. Speedups are always computed against a CUDA baseline timed **in the same job** (§5).
- **Profilers:** `export PATH=/usr/local/cuda-13.0/bin:$PATH` for `ncu`/`nsys`. The labs show ncu works on these L4s.
- **Conda:** use `mamba create`/`mamba activate`, as in the labs. Non-interactive shells must initialise conda first, with `eval "$(conda shell.bash hook)"` or by sourcing `~/.bashrc`.

### 2.4 GPU worker (runs on the cluster, survives disconnects)
`cluster/worker.sbatch`:
- Header: `#SBATCH -p gpu --gres=gpu:1 -c 8 -t 12:00:00 -J mamba-worker -o $RROOT/worker/slurm-%j.out`
  - 12 h rather than 24 h, because shorter jobs are scheduled sooner on the contended partition.
  - The worker hands off to a successor near its time limit (below), so this costs nothing.
  - Once a node is held, keep it.
- Body: runs `cluster/worker.sh`.

`cluster/worker.sh` is a single-consumer job queue on the shared filesystem:
- **Directories:**
  - `$RROOT/queue/{pending,running,done}/`
  - `$RROOT/worker/heartbeat`
  - `$RROOT/worker/worker.log`
- **On start:** move any stale `running/*` jobs back to `pending/` and increment their attempt count. A job interrupted twice goes to `done/` with state `INTERRUPTED`.
- **Loop:**
  1. Touch the heartbeat at least every 30 s.
  2. Claim the oldest `pending/*.job` with an atomic `mv` into `running/`.
  3. Run it with a timeout (default 2 h; the job file can override it), with the conda env activated and the CUDA PATH set. `cwd` is the run's `code/` snapshot.
  4. Send stdout and stderr to the run dir.
  5. Write `status.json` with `{state, exit_code, start, end, node, slurm_job_id, attempt}`.
  6. Move the job file to `done/`.
- **One job at a time.** The GPU is never shared between measurements, so no flock is needed.
- **The heartbeat file records** `gpu_model`, node and slurm_job_id, so `status.sh` can show which GPU the worker currently has.
- **On start, check the GPU model.** If `results/baselines/<gpu_model>/` has no frozen baseline yet, put the baseline suite (§5) at the front of the queue before any other job. Then queue the **seeding** procedure (§8.5) for that model.
- **Near the time limit:** when less than (longest job timeout + 10 min) remains, stop claiming jobs. If `sbatch` works from compute nodes, submit a successor worker before exiting. Otherwise `gpu_alloc.sh` restarts the worker on the next submit.

### 2.5 Laptop-side scripts
`scripts/gpu_alloc.sh` ensures exactly one worker job exists (pending or running) and returns immediately:
1. Check `squeue -h -u dyb587 -n mamba-worker -o "%i %t %r"`.
2. If none exists, `sbatch --parsable cluster/worker.sbatch`.
3. Write `JOBID=` to `.env` (gitignored).
4. Print the state. If it is `PD`, also print the reason and Slurm's estimated start (`scontrol show job $JOBID | grep StartTime`).
5. Never block waiting for `R`. The GPU partition is contended, and jobs can sit in `PD (Priority)` for a long time. The queue on the shared filesystem holds submitted jobs until the worker starts.

`remote.sh exec` is the only command that needs the worker in state `R`. If the worker is `PD` or `CF`, `exec` exits with code 2 and a message.

`scripts/remote.sh` subcommands:
- **`submit --kind <setup|check|bench|profile|sweep|e2e|baseline> --exp <exp_id|none> [--timeout S] -- <cmd...>`:**
  1. Check reachability, retrying with backoff for up to 10 min.
  2. Run `gpu_alloc.sh`.
  3. Create `run_id = YYYYMMDD-HHMMSS-<kind>-<exp_id>`.
  4. Rsync the repo into `$RROOT/runs/<run_id>/code/`, excluding `.git/ results/ third_party/ labs/ .env`.
  5. Write `meta.json` with:
     - run_id, kind, exp_id, cmd
     - git_sha and dirty flag, plus `code.diff` (the `git diff HEAD` patch) when dirty
     - sha256 of `harness/` (from `harness/MANIFEST.sha256`)
     - submit time
  6. Drop the job file into `queue/pending/`, print `run_id`, and return immediately.
- **`wait <run_id> [--timeout S]`:** poll `status.json`, tolerating ssh failures with backoff. Then pull that run's results.
  - **A pending worker is normal.** While the worker is `PD`/`CF`, keep waiting and print the reason and estimated start every few minutes.
  - **The default `--timeout` covers queue time, not just run time:** 12 h for bench, check and profile runs. Exit codes:
  - `0`: success
  - `1`: the job failed
  - `75`: unreachable beyond the retry budget
  - `124`: timed out
- **`run ...`:** submit + wait.
- **`run --from-snapshot <run_id>`:** re-run an old run from its code snapshot, for reproduction.
- **`exec -- <cmd>`:** a quick synchronous `srun --jobid=$JOBID --overlap ...` for trivial checks like `nvidia-smi` or `ls`. **Never use it for measurements or anything longer than about a minute.**

Other laptop-side scripts:
- **`scripts/pull_results.sh`:** `rsync -a $RROOT/runs/ results/runs/`, never with `--delete`.
- **`scripts/status.sh`:** prints:
  - the worker's Slurm state; if pending, its reason and estimated start time
  - the heartbeat age
  - the queue contents
  - the last 10 runs with their states

**Exit code 75 means "cluster unreachable, nothing failed."** Every caller must pause and wait. It must never be treated as a failure, and nothing is ever reverted because of it.

### 2.6 Environment
- Conda env `mamba-opt` with Python 3.11. Environment setup runs as queued jobs (`--kind setup`), so long builds survive disconnects.
- **torch:** choose a build whose CUDA version the installed driver supports. Check `nvidia-smi` first.
- **causal-conv1d and mamba-ssm:** prefer prebuilt wheels that match torch. If you must build, build for **both** GPU models: `TORCH_CUDA_ARCH_LIST="8.6;8.9"`, with an nvcc whose CUDA major version matches torch's. The driver supports CUDA 13.0, so a cu12.x or cu13.0 torch build both work.
- **One env serves both GPU models.** Verify the setup on whichever model the worker has, and re-verify the first time a worker lands on the other model.
- **`third_party/mamba`:** a git submodule of state-spaces/mamba, read-only, for reading source. Pin it to the tag of the installed mamba-ssm.
- **Record:** `env/SETUP.md` (exact commands), `env/pip-freeze.txt`, `env/conda-env.yml`.

---

## 3. Repo layout
```
PLAN.md  CLUSTER.md  labs/  CLAUDE.md  .env (gitignored)
.claude/settings.json
.claude/agents/profile-analyst.md   # read-only: ncu summary → ranked bottlenecks with metric evidence
.claude/agents/auditor.md           # reviews a candidate diff for harness gaming before acceptance
prompts/iterate.md
env/
cluster/worker.sbatch  cluster/worker.sh
harness/                # LOCKED after human review
  MANIFEST.sha256  ref.py  shapes.yaml  tolerances.json  check.py  bench.py  roofline.py
kernels/                # scan_v000.py, scan_v001.py, ... never overwrite an existing version; dispatch.py picks the best per device
scripts/
  remote.sh gpu_alloc.sh pull_results.sh status.sh checkpoint.sh
  check.sh bench.sh profile.sh nsys.sh summarize_ncu.py sweep.py
  index_runs.py compare_runs.py verify_run.py tried.py agent_loop.sh make_figures.py
results/
  STATE.md  LOG.md  DECISIONS.md  TAGS.md  SCHEMA.md  PORT_QUEUE.md
  experiments.jsonl  leaderboard.csv  runs_index.csv
  baselines/  (BASELINE.md, baseline_runs.json, peak.json)
  runs/<run_id>/        # mirror of $RROOT/runs
  agent_logs/
report/figures/
```

---

## 4. Results, logging and data organisation

### 4.1 Run directory
Each run lives in `$RROOT/runs/<run_id>/`, mirrored to `results/runs/<run_id>/`:
- **`meta.json`:**
  - submit-time fields (§2.5)
  - environment: GPU name, driver, CUDA, torch, triton and mamba-ssm versions, node, slurm_job_id
  - `nvidia-smi` readings taken before and after the run: SM clock, memory clock, temperature and power
  - start and end times
- **`status.json`**, `stdout.log`, `stderr.log`
- **`code/`** (snapshot, gitignored) and `code.diff`
- **`result.json`:** schema in §4.2. Written by the harness, never by hand.
- **`ncu/`:** `<tag>.ncu-rep` (gitignored), `<tag>.csv`, `<tag>.summary.md`
- **`nsys/`** (binaries gitignored)

### 4.2 `result.json` schema v1
Document the schema in `results/SCHEMA.md`. Bump `schema_version` on any change.
```json
{"schema_version": 1, "run_id": "...", "kind": "bench", "exp_id": "e007",
 "env_drift": false, "noise_band": 0.02,
 "records": [{"impl": "triton", "impl_version": "scan_v007", "shape": {"B":8,"D":2048,"L":2048,"N":16,"dtype":"bf16"},
   "correct": true, "max_abs_err": 0.0, "max_rel_err": 0.0, "max_abs_err_vs_cuda": 0.0,
   "median_us": 0.0, "p10_us": 0.0, "p90_us": 0.0, "trials_us": [], "n_reps": 0,
   "bytes_min": 0, "gbps": 0.0, "pct_measured_bw": 0.0,
   "speedup_vs_cuda_inrun": 0.0, "speedup_vs_best": 0.0}]}
```

### 4.3 Aggregation and comparison
- **`scripts/index_runs.py`:** rebuilds `results/runs_index.csv` from `results/runs/*/` with one row per run × impl × shape, flat columns including the meta fields. It is idempotent and always rebuildable. **Every chart and table reads only from `runs_index.csv`, `experiments.jsonl`, `results/baselines/` and the ncu summaries.**
- **`scripts/compare_runs.py <run_a> <run_b>`:** per-shape table of deltas, each marked inside or outside the noise band.
- **`scripts/verify_run.py <run_id>`:** recomputes every summary number in `result.json` from the raw `trials_us` and checks it matches. It also checks that the leaderboard and LOG entries referencing that run quote the same numbers.

### 4.4 What goes in git
- **Commit:**
  - code and harness
  - `results/runs/*/{meta,status,result}.json`, logs, `code.diff`, ncu `*.csv`/`*.summary.md`
  - the state, log and decision files, `runs_index.csv`, figures
- **Gitignore:** `*.ncu-rep`, `*.nsys-rep`, `results/runs/*/code/`, `.env`. These stay permanently on the cluster and in the laptop mirror.

---

## 5. Baselines (Phase B — before any Triton code)

**Baselines are per GPU model.**
- Everything in this section is stored under `results/baselines/<gpu_model>/`, for example `NVIDIA_L4/` and `NVIDIA_A10G/`.
- Run the full suite on the first model the worker gets. Run it again automatically the first time a worker lands on the other model (§2.4).
- Every comparison (G1, G3, the leaderboard, figures) uses the baseline for the run's own `gpu_model`.

### 5.1 Implementations
1. `selective_scan_ref` in FP32. This is the correctness oracle.
2. `selective_scan_ref` eager with BF16 inputs.
3. `torch.compile`d ref.
4. mamba-ssm CUDA `selective_scan_fn(u, delta, A, B, C, D, z, delta_bias, delta_softplus=True)`. **This is the kernel to beat.**

### 5.2 Hardware ceilings
- Measured copy bandwidth: a large `copy_`, 5 trials, stored in `results/baselines/<gpu_model>/peak.json`.
- Spec numbers from `harness/gpus.yaml`:
  - L4: 300 GB/s, 30.3 TFLOPS FP32, sm_89.
  - A10G: 600 GB/s, 31.2 TFLOPS FP32, sm_86.
  - Verify SM count, shared memory and L2 size against ncu device attributes and record them.
- Clocks and cache sizes from ncu device attributes.

### 5.3 Timing
- Time all shapes with 5 independent trials, spread over at least 2 separate worker jobs, ideally on different nodes.
- Compute the per-shape coefficient of variation (CV), both within a job and across nodes.
- Define the **noise band** = max(2%, 2 × the cross-node CV) per shape. Store it in `BASELINE.md`.

### 5.4 Profiles
- `ncu --set full` on the CUDA kernel for 4 representative shapes:
  - small L
  - large L
  - large d_inner
  - one d_state sweep point
- `nsys` of one mamba-130m forward pass.

### 5.5 Outputs
- `results/baselines/BASELINE.md`: auto-generated tables, roofline placement, noise bands and the run_ids used.
- `results/baselines/baseline_runs.json`: the frozen list of baseline run_ids.
- **Frozen.** If the environment changes (driver, torch, mamba-ssm), create baseline v2 and record why in `DECISIONS.md`. Never overwrite v1.

### 5.6 Every later `bench` run
Every later bench run re-times the CUDA kernel **in the same job**, interleaved ABAB with the candidate. Speedups come from these paired timings. If in-run CUDA differs from the frozen baseline by more than its noise band, set `env_drift: true`, and the run cannot be used to accept anything.

---

## 6. Harness (built in Phase B, then locked by the human)

**`shapes.yaml`:**
- `d_inner` ∈ {1536, 2048, 4096, 5120}, `L` ∈ {512, 2048, 8192}, `B` ∈ {1, 8}, `N` = 16
- Plus a d_state sweep N ∈ {16, 32, 64, 128} at d_inner=2048, L=2048, B=8.
- BF16 for u, Δ, B, C and z; FP32 for A and D.

**`check.py`:**
- **Integrity:** first verify that `harness/` matches `MANIFEST.sha256`, and abort if it doesn't.
- **Accuracy:** compare against FP32 `selective_scan_ref` on all shapes, using fixed seeds plus one fresh random seed per run, and compare against CUDA output.
  - Tolerances come from `tolerances.json`: 2× the CUDA kernel's own max error vs FP32 ref, measured once in Phase B.
- **Output sanity:**
  - no NaN or Inf
  - output shape, dtype and contiguity are correct
- **Anti-caching:** call twice with different inputs; the outputs must differ, and each must be correct.
- **Interface:** `--impl <path>` checks one kernel; `--best` checks the leaderboard's best. Exit 0 only if everything passes.

**`bench.py`:**
- **Timing:** `triton.testing.do_bench`, median, with warmup. It flushes L2 between reps. Run 3 trials, ABAB-interleaved with in-run CUDA.
- **Bytes model:**
  - u, Δ, z and out: each B·D·L in the input dtype
  - B and C: each B·N·L
  - A and D
- **Report:** GB/s and % of measured bandwidth.
- **Output:** writes `result.json` into the run dir.
- **`--profile-only`:** a few iterations without timing, for use under ncu.

**`roofline.py`:** ceilings per `gpu_model`: spec bandwidth, measured bandwidth and the FP32 ceiling, taken from `gpus.yaml` and `peak.json`.

**`gpus.yaml`:** a per-model spec table, part of the locked harness.

**`bench.py` and `check.py`** record `gpu_model` and look up that model's baseline and tolerances. Tolerances are measured per model, so `tolerances.json` is keyed by model.

---

## 7. Verification protocol

Every candidate passes these gates in order. A failed gate ends the experiment, and the result is logged either way.

| Gate | Check | Who |
|---|---|---|
| **G0 Integrity** | Harness hash matches MANIFEST. Snapshot `code.diff` vs the last commit touches only `kernels/` (and `results/`). | `check.py` + agent |
| **G1 Baseline sanity** | In-run CUDA timing within the noise band of the frozen baseline **for the same `gpu_model`** (`env_drift == false`). If that model has no frozen baseline yet, run the baseline suite first. Otherwise re-run later; result untrusted. | `bench.py` |
| **G2 Correctness** | All shapes and seeds within tolerance vs the FP32 ref and vs CUDA; no NaN/Inf; dtype and shape correct; anti-caching passes. | `check.py` |
| **G3 Performance** | Paired speedup vs in-run CUDA and vs current best, 3 trials. Accepted if *either* criterion holds: (a) geomean improvement over the best exceeds the noise band, OR (b) Pareto improvement — at least one shape improves beyond its per-shape noise band (or the global band if per-shape is unavailable), no shape regresses beyond its noise band, and the geomean does not decrease. Rule added 2026-12-04 (ADR-017) after seeing e019 and e021 results; e019/e021 themselves were NOT retroactively accepted. Every LOG entry for an accepted experiment states which criterion — (a) or (b) — it passed. | `bench.py` + agent |
| **G4 Mechanism** | Before running, write **predicted** ncu changes (e.g., "DRAM throughput % up, sectors/request down"). After the ncu run, compare with **observed**. A speedup without the predicted mechanism gets verdict `unexplained`; it is not accepted as best until it is explained and re-verified. | agent + `profile-analyst` |
| **G5 Audit** | `auditor` subagent reviews the diff for gaming: computing less than the full output, caching or precomputing across calls, shape or dtype special-casing that matches only benchmark shapes, touching anything outside `kernels/`. | `auditor` |
| **G6 Referee** | `agent_loop.sh` re-runs G0–G3 in a **fresh job**, outside the agent's control. Failure → kernel changes reverted, logged `REVERTED`. | loop script |
| **G7 Human** | Before any number enters the report: `verify_run.py <run_id>` passes, and the human spot-checks. Any run can be reproduced with `remote.sh run --from-snapshot <run_id>`. | human |

---

## 8. Decision and experiment tracking (never repeat work)

### 8.1 `results/experiments.jsonl`
An append-only registry with one JSON object per experiment. Entries are updated in place only to fill in later gates. Fields:
- `exp_id` (`e001`, ...), `date`, `target_gpu` (the `gpu_model` it was developed and judged on), `parent_exp` (within the same model's lineage, or the seed source), `kernel_file`
- `portability` ∈ {`generic`, `gpu_specific`, `unknown`}: the agent's judgement of whether the idea depends on hardware such as SM count, shared memory size, bandwidth or architecture features, with one line of reasoning
- `hypothesis`, `tags` (only from the fixed vocabulary in `results/TAGS.md`), `params`
- `predicted_effect` (timing + ncu), `prior_related` (exp_ids found by `tried.py`), `diff_vs_prior` (what is different from those)
- `run_ids` (one per gate), `gates_passed`
- `verdict` ∈ {`accepted`, `rejected`, `incorrect`, `unexplained`, `env_drift`, `aborted`, `reverted`, `seeded`}
- `metrics` (geomean speedup vs CUDA and vs best, plus the worst shape)
- `lesson` (one sentence: what we learned), `status` (`in_progress` | `complete`)

### 8.2 Starting tag vocabulary (`TAGS.md`)
`tiling block_d num_warps num_stages chunk_L vectorize layout precision fusion dstate registers smem pipelining recompute autotune launch_config other`

Add new tags only with a one-line definition.

### 8.3 Other tracking files
- **`results/LOG.md`:** a human-readable narrative, one section per experiment, appended at the same time as the jsonl entry. Format: `## eNNN — <hypothesis>`, then evidence → prediction → change → results table → verdict → lesson → next.
- **`results/DECISIONS.md`:** ADR-style records of project-level decisions: shapes, tolerances, baseline versions, scope changes, environment changes, harness changes. Each has context, decision, alternatives considered, consequences and date.
- **`results/leaderboard.csv`:** the current best overall (geomean) and per shape, **per `gpu_model`**, with exp_id, run_id and kernel_file.
  - Each model has its own lineage and its own current best (§8.5).
  - The final report states results for every model measured.

### 8.4 `scripts/tried.py`
`scripts/tried.py --tags a,b --text "keywords"` searches `experiments.jsonl` and `DECISIONS.md`. It prints matching experiments with their verdict, metrics and lesson.

**Rule:** before implementing any new idea, run `tried.py` and fill `prior_related`. `tried.py` shows each match's `target_gpu`, and `--gpu <model>` filters by it.
- If a near-duplicate was already rejected **on the same model**, choose something else, or write in `diff_vs_prior` exactly what differs and why the outcome could change.
- If it was rejected **on the other model**, it may be retried. `diff_vs_prior` must name the hardware difference that could change the outcome, for example "A10G has 2× bandwidth, so the compute-side change may now matter".
- Never re-run an `incorrect` idea without stating the fix. Correctness bugs are not GPU-specific unless shown otherwise.

### 8.5 Per-GPU lineages, seeding and porting
Each GPU model has its **own optimization lineage**:
- its own chain of `parent_exp` links
- its own leaderboard row
- its own current best

Kernel files share one global numbering (`kernels/scan_vNNN.py`), and a version may be best on more than one model. Never force a single kernel onto every model.

**Seeding a model the first time a worker lands on it**, after its baseline is frozen:
1. **Candidates:**
   - the current best of every other model
   - each other model's last 3 accepted versions
   - `scan_v000` (the simple kernel)
2. Run G0–G3 for every candidate on the new model, in one queued job if possible.
3. The fastest **correct** candidate becomes the new model's starting point. Record it as an experiment with:
   - `verdict: seeded`
   - `target_gpu` = the new model
   - `parent_exp` = the source experiment
   - a table of every candidate's correctness and speedup on the new model
4. If no candidate beats in-run CUDA, still seed from the fastest correct one, and record that the other model's optimizations did not transfer.
5. Log this in `DECISIONS.md`, including which candidates transferred and which didn't, with the ncu evidence for the biggest differences.

**Porting accepted ideas between models:**
- When an experiment is accepted on model A and its `portability` is `generic` or `unknown`, append a **port task** to `results/PORT_QUEUE.md` for every other model that has a lineage. A port task applies the same idea on top of model B's current best, as a new kernel version.
- Ideas marked `gpu_specific` are not ported automatically. Record them in the lesson.
- Port tasks are ordinary experiments (`target_gpu` = B) and go through all gates. Their LOG entries cite the source experiment.
- Either outcome of a port is useful evidence for the report: an idea that helps on one GPU and hurts on the other is a finding.

**Which lineage to work on:**
- Always the `gpu_model` the worker currently has, which `status.sh` reports.
- Before choosing a new idea for that model, do any pending port tasks for it.

**Final deliverable:** `kernels/dispatch.py` selects the leaderboard's best version for the current device, using `torch.cuda.get_device_name()`, and falls back to the best `generic` version for unknown devices.

---

## 9. Checkpointing and resilience (VPN drops, usage limits, crashes)

- **`results/STATE.md`** is always current and short. It holds:
  - current phase
  - current best (exp_id, run_id)
  - **in-flight run_ids** (submitted but not yet collected)
  - the experiment in progress and which gate it is at
  - the exact next step
  - open questions for the human

  Update it at every boundary: after a submit, after collecting results, after each gate, after a verdict.
- **Write as you go.** Log and registry entries are written immediately after each gate, never batched at the end. A dead session may leave at most one experiment `in_progress`, and STATE.md must say which.
- **Every session (interactive or `-p`) starts by:**
  1. reading STATE.md
  2. running `scripts/status.sh`
  3. collecting results of in-flight runs (`remote.sh wait`)
  4. completing any half-recorded entry

  Only then does anything new start.
- **`scripts/checkpoint.sh "<msg>"`** runs: `pull_results.sh` → `index_runs.py` → `git add -A` (respecting .gitignore) → `git commit` → `git push`. A push failure is non-fatal and retried at the next checkpoint. Call it:
  - after every experiment verdict
  - after Phase B
  - at least every ~30 minutes of interactive work
  - before any long wait

  `agent_loop.sh` calls it after every iteration.
- **On exit code 75 (unreachable):**
  1. Stop launching new work.
  2. Update STATE.md.
  3. Run `checkpoint.sh` (the local commit succeeds even if the push fails).
  4. Wait.

  Already-queued runs keep going on the cluster. `agent_loop.sh` retries the reachability test every 2 minutes for up to 8 hours and resumes automatically when it passes. If the cluster has been unreachable for more than 15 minutes, it sends one `notify-send` asking the human to check the VPN.
- **Usage limits or a crashed `claude -p`:** the loop sees a nonzero exit, sleeps 30 min and retries, up to 6 times. Because state is in files, the next session resumes from STATE.md.
- **Never revert kernel files** because of exit code 75, usage limits or crashes. Revert only on a referee (G6) failure.

---

## 10. Agent rules (copy into CLAUDE.md, keep CLAUDE.md short)

1. Start every session with the startup steps in §9.
2. NEVER modify `harness/`, `cluster/` or `scripts/remote.sh`. If one looks wrong, write the concern to STATE.md under open questions and stop.
3. GPU work only through `scripts/remote.sh`. Use `exec` only for trivial checks.
4. Read only `*.summary.md` for ncu results. Never read the raw `.csv` or `.ncu-rep`. Use the `profile-analyst` subagent to interpret them.
5. One hypothesis per experiment. Use a new file `kernels/scan_vNNN.py` copied from its parent. Never edit an existing version.
6. Before implementing, run `tried.py` and record `prior_related` and `diff_vs_prior`.
7. Write `predicted_effect` before running anything.
8. Run gates G0 → G5 in order, logging after each one.
9. Update STATE.md at every boundary, and run `checkpoint.sh` after every verdict.
10. Never time a kernel and run ncu in the same run.
11. Never claim a number that isn't in a `result.json`. Always cite the run_id next to it.
12. Prefer the top untried item in CLAUDE.md's **Ideas queue**, which the human curates.

---

## 11. Profiling scripts
- **`profile.sh <impl> <shape> <tag>`**, submitted as `--kind profile`:
  1. `ncu --set full --import-source yes -k regex:<kernel> --launch-skip 5 --launch-count 1 -f -o ncu/<tag>` running `bench.py --profile-only`
  2. Export with `ncu --import ncu/<tag>.ncu-rep --page details --csv > ncu/<tag>.csv`
  3. Run `summarize_ncu.py`
- **`summarize_ncu.py`** writes a summary of 40 lines or fewer containing:
  - duration
  - DRAM % and SM %
  - achieved vs theoretical occupancy
  - registers per thread and shared memory per block
  - L1 and L2 hit rates
  - sectors per request
  - top 3 warp stall reasons
  - ncu rule warnings
  - a delta column vs the current best's summary for the same shape
- **`nsys.sh`:** `nsys profile -t cuda,nvtx --stats=true` for end-to-end views.
- **`sweep.py`:** plain grid search over Triton configs, as one queued job. The results land in `result.json` like any bench run. No agent involvement.

---

## 12. Autonomous loop — `scripts/agent_loop.sh N`
The human runs it under `systemd-inhibit --what=sleep:idle:handle-lid-switch`. Each iteration:
1. **Preflight:** run the reachability test (§2.2). If it fails, enter the wait/notify path in §9. Then run `gpu_alloc.sh`. If the worker is still `PD`, don't start the agent yet: poll every 5 min until the worker is `R`, so no usage is spent waiting on the scheduler.
2. **Agent:** `claude -p "$(cat prompts/iterate.md)" --max-turns 80 --output-format json --permission-mode acceptEdits > results/agent_logs/iter_<timestamp>.json`. On a nonzero exit, apply the backoff in §9.
3. **Referee (G6):** `remote.sh run --kind check --exp <best> -- python harness/check.py --best`, then the same with `--kind bench` and `bench.py --best`.
   - `--best` means the leaderboard best **for the worker's current `gpu_model`**.
   - If the worker changed models since the iteration began, the referee waits for the original model to come back: the result must be judged on the same model that produced it.
   - Exit 75 → wait path, no revert.
   - Fail → `git checkout -- kernels/ && git clean -fdq kernels/`, then mark the experiment `reverted` in the jsonl and LOG.
4. **Save:** `checkpoint.sh "loop iter <i>: <exp_id> <verdict>"`.

**`prompts/iterate.md`:** do exactly ONE experiment, end to end:
1. Do the §9 startup steps. Read the worker's current `gpu_model` from `status.sh`; that is this iteration's `target_gpu`.
   - If that model has no frozen baseline, do the baseline suite (§5) instead and stop.
   - If it has a baseline but has never been seeded, do seeding (§8.5) instead and stop.
2. Use the `profile-analyst` subagent on the summary of the current best for `target_gpu`.
3. Pick a hypothesis: a pending port task for `target_gpu` from `PORT_QUEUE.md` first, otherwise the Ideas queue.
4. Run `tried.py`.
5. Write a jsonl stub (`in_progress`, with the prediction) and update STATE.md.
6. Implement the next `kernels/scan_vNNN.py`.
7. Run G0 → G5, logging after each gate.
8. If the result is a new best, update the leaderboard.
9. Write the lesson, update STATE.md, run `checkpoint.sh`, and stop.

---

## 13. Figures — `scripts/make_figures.py`
It reads only `runs_index.csv`, `experiments.jsonl` and `results/baselines/`. Each figure is saved as PNG + PDF to `report/figures/`, along with the CSV slice it was drawn from.

**Every figure is split or faceted by `gpu_model`.** Never mix models in one series. Where both models have data, add a cross-model comparison figure showing speedup vs in-run CUDA for each model.
1. Roofline: ref, CUDA and each accepted Triton version, against the spec and measured ceilings.
2. Speedup heatmaps vs CUDA over (L × d_inner), plus a d_state panel.
3. Before/after ncu table for the CUDA kernel, the first Triton version and the best.
4. Agent trajectory: best-so-far geomean per experiment. Jumps are labelled by hypothesis; reverted, incorrect and unexplained attempts are marked.
5. Noise analysis: in-run CUDA timings across all runs and nodes.
6. mamba-130m prefill breakdown, if done.

---

## 14. `.claude/settings.json`
- Allow:
  - `Bash(./scripts/:*)`, `Bash(python:*)`, `Bash(git add:*)`, `Bash(git commit:*)`, `Bash(git status:*)`, `Bash(git diff:*)`, `Bash(git log:*)`, `Bash(ssh -o BatchMode=yes:*)`
  - `Edit(kernels/**)`, `Edit(results/**)`, `Edit(report/**)`, `Edit(CLAUDE.md)`
- Deny:
  - `Edit(harness/**)`, `Write(harness/**)`, `Edit(cluster/**)`, `Edit(scripts/remote.sh)`
  - `Bash(git push:*)` (pushing happens only via `checkpoint.sh`), `Bash(rm -rf:*)`, `Bash(scancel:*)`

---

## 15. Human operator actions
When one of these is needed, Claude asks for it in STATE.md and in chat, then waits:
- **VPN dropped:** reconnect the Cisco VPN. That's all; scripts reconnect on their own. Verified 2026-12-02: a detached run on the cluster survived a VPN drop.
- **Wi-Fi drops cause most VPN drops.** Disable Wi-Fi power saving (NetworkManager `wifi.powersave = 2`), or use ethernet for overnight runs.
- **After harness review:** `chmod -R a-w harness/`, regenerate `MANIFEST.sha256`, and commit "lock harness".
- **Overnight runs:** `systemd-inhibit --what=sleep:idle:handle-lid-switch ./scripts/agent_loop.sh N`
- **Each morning:** curate the Ideas queue in CLAUDE.md, answer the open questions in STATE.md, and run `checkpoint.sh`.
