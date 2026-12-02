# STATE.md

## Current Phase
Infrastructure setup complete (PLAN.md §2). Ready for Phase B (baselines).

## Current Best
None yet (no kernels written)

## In-Flight Runs
None

## Experiment In Progress
None

## Selective Scan Verification (run 20261202-145659-setup-none, NVIDIA A10G)
- (a) FP32 inputs: max_abs_err=7.629e-05, max_rel_err=2.416e-05, output_abs_max=83.73
- (b) BF16 inputs: max_abs_err=4.660e-01, max_rel_err=4.269e-03, output_abs_max=130.53
- ncu profiling works via /usr/local/cuda-13.0/bin/ncu

## Next Step
1. Pin third_party/mamba submodule to mamba-ssm 2.2.4 tag
2. Build harness (Phase B)
3. Run baselines on NVIDIA A10G

## Open Questions
- None

## Worker
- Job 27688, node gpu-dy-gpu-cr-7, GPU: NVIDIA A10G
- Started 2026-12-02T15:19 UTC
