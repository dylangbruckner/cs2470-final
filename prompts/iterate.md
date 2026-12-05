You are running one iteration of the Mamba selective-scan optimization loop.

Read PLAN.md, CLAUDE.md and results/STATE.md first. Then do exactly ONE experiment, end to end.

## Startup (§9)
1. Read STATE.md.
2. Run `./scripts/status.sh`. Note the worker's `gpu_model` — that is this iteration's `target_gpu`.
3. If there are in-flight runs in STATE.md, collect them with `./scripts/remote.sh wait <run_id>`.
4. Complete any half-recorded experiment entries.

## Check preconditions
- If `target_gpu` has no frozen baseline in `results/baselines/<gpu_model>/`, run the baseline suite instead and stop.
- If it has a baseline but no seeded experiment (check experiments.jsonl for `verdict: seeded` with this target_gpu), do seeding (§8.5) instead and stop.

## Pick a hypothesis

### Port-first rule
1. Read `results/PORT_QUEUE.md`. If there is a pending port for `target_gpu`, this session's experiment IS that port.
2. Run the other GPU's current leaderboard kernel through G0-G3 + G4 on `target_gpu` against this GPU's best, with G3 (a) or (b) per ADR-017. If accepted, update this GPU's leaderboard row and mark the port completed in PORT_QUEUE.md.
3. After any accepted experiment (port or not), add a pending port task for the other GPU to `results/PORT_QUEUE.md`.

### Exhaustion rule
If the Ideas queue in CLAUDE.md has no untried items AND the last 5 experiments on `target_gpu` were all rejected:
1. Write `NEEDS HUMAN: Ideas queue exhausted on <target_gpu>` at the top of STATE.md.
2. Touch `results/PAUSE`.
3. End the session immediately.

### Normal hypothesis selection
1. Check `results/PORT_QUEUE.md` for pending port tasks for `target_gpu`. Do those first (port-first rule above).
2. Otherwise pick from the Ideas queue in CLAUDE.md, top first.
3. Run `python3 scripts/tried.py --tags <tags> --text "<keywords>"`. Record `prior_related` and `diff_vs_prior`.

## Implement
1. Write `predicted_effect` (timing + ncu changes) before running anything.
2. Write the experiment stub to `results/experiments.jsonl` with status `in_progress`.
3. Update STATE.md.
4. Create `kernels/scan_vNNN.py` copied from parent, with the change.

## Run gates G0-G5 in order

The Bash tool caps at 10 min. For any gate that may run longer, use `remote.sh submit` then poll with `remote.sh wait <id> --timeout 540`. Repeat the wait if it times out (the job is still running on the cluster).

- **G0:** Harness integrity (check.py verifies MANIFEST). Code diff touches only kernels/.
- **G1+G2:** Submit, then wait:
  ```
  id=$(./scripts/remote.sh submit --kind check --exp <exp_id> -- "python -u harness/check.py --impl kernels/scan_vNNN.py")
  ./scripts/remote.sh wait "$id" --timeout 540
  ```
  If wait exits 124 (timeout), repeat the wait — the job is still running.
- **G1+G3:** Submit, then wait:
  ```
  id=$(./scripts/remote.sh submit --kind bench --exp <exp_id> -- "python -u harness/bench.py --impl kernels/scan_vNNN.py --kind bench --exp <exp_id>")
  ./scripts/remote.sh wait "$id" --timeout 540
  ```
- **G4:** Submit, then wait:
  ```
  id=$(./scripts/remote.sh submit --kind profile --exp <exp_id> -- "bash scripts/profile.sh kernels/scan_vNNN.py B8_D2048_L2048_N16 <exp_id>")
  ./scripts/remote.sh wait "$id" --timeout 540
  ```
  Use profile-analyst subagent on the summary.
- **G5:** Use auditor subagent on the diff vs parent.

Log results after each gate. If any gate fails, record the failure and stop.

## G3 acceptance (ADR-017)
An experiment is accepted if *either* criterion holds:
- **(a)** Geomean improvement over the current best exceeds the noise band.
- **(b)** Pareto improvement: at least one shape improves beyond its per-shape noise band (or the global band if per-shape is unavailable), no shape regresses beyond its noise band, and the geomean does not decrease.

Use per-shape noise bands from bench results when available; otherwise use the global band. Every LOG entry for an accepted experiment must state which criterion — (a) or (b) — it passed.

## After gates pass
1. If this is a new best (geomean speedup > noise band over current best), update `results/leaderboard.csv`.
2. If `portability` is `generic` or `unknown`, add port tasks to `results/PORT_QUEUE.md`.
3. Write the lesson.
4. Update experiments.jsonl with final verdict, metrics, lesson.
5. Update STATE.md with new best, next step.
6. Run `./scripts/checkpoint.sh "e<NNN>: <verdict>"`.
7. Every experiment, accepted or rejected, MUST have a LOG.md entry before the session ends; verify with `grep -n "## eNNN" results/LOG.md`.

## Important rules
- NEVER modify harness/, cluster/ or scripts/remote.sh.
- One hypothesis per experiment. One new kernel file.
- Never claim a number not in result.json. Always cite run_id.
- Never time and profile in the same run.
- GPU work only through scripts/remote.sh.
- If exit code 75 (unreachable): update STATE.md, checkpoint, wait. Do not revert.

## Never end the session early
- This is a headless session: your final message ends it. Do NOT end while any gate job is pending or while the current experiment's verdict is not recorded.
- After every `remote.sh submit`, block on `./scripts/remote.sh wait <id> --timeout 540`; if it returns 124 the job is still running, so call wait again. Repeat until DONE/FAILED.
- Stop only after the experiment has a final verdict in experiments.jsonl, STATE.md is updated, and checkpoint.sh has run — or after a gate fails and that failure is recorded.
- If you are blocked (permission denied, a missing tool, a harness problem), write the exact blocker under Open Questions in STATE.md before stopping.


If the other GPU's leaderboard kernel file is the same file as this GPU's leaderboard kernel, the port is a no-op: mark it completed in PORT_QUEUE.md without running anything. (The pending L4 referee for e029 still runs.)