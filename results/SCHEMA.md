# Result JSON Schema v2

Per PLAN.md §4.2. Bump from v1: nested trials, per-trial medians, paired speedup.

## Schema Version: 2

```json
{
  "schema_version": 2,
  "run_id": "20261202-143000-bench-e007",
  "kind": "bench",
  "exp_id": "e007",
  "gpu_model": "NVIDIA A10G",
  "env_drift": false,
  "records": [
    {
      "impl": "triton",
      "impl_version": "scan_v007",
      "shape": {"B": 8, "D": 2048, "L": 2048, "N": 16, "dtype": "bf16"},
      "correct": true,
      "max_abs_err": 0.0,
      "max_rel_err": 0.0,
      "max_abs_err_vs_cuda": 0.0,
      "median_us": 0.0,
      "p10_us": 0.0,
      "p90_us": 0.0,
      "trial_medians_us": [0.0, 0.0, 0.0, 0.0, 0.0],
      "cv_of_medians": 0.0,
      "trials_us": [[0.0], [0.0], [0.0], [0.0], [0.0]],
      "n_trials": 5,
      "n_reps": 250,
      "bytes_min": 0,
      "gbps": 0.0,
      "pct_measured_bw": 0.0,
      "cuda_median_us": 0.0,
      "cuda_trial_medians_us": [0.0, 0.0, 0.0, 0.0, 0.0],
      "cuda_cv_of_medians": 0.0,
      "cuda_trials_us": [[0.0], [0.0], [0.0], [0.0], [0.0]],
      "speedup_vs_cuda_inrun": 0.0,
      "speedup_min": 0.0,
      "speedup_max": 0.0,
      "speedup_vs_best": 0.0
    }
  ]
}
```

## Field Reference

### Top-level

| Field | Type | Description |
|---|---|---|
| `schema_version` | int | `2` |
| `run_id` | string | `YYYYMMDD-HHMMSS-<kind>-<exp_id>` |
| `kind` | string | `bench`, `check`, `profile`, `sweep`, `e2e`, `baseline`, `setup` |
| `exp_id` | string | Experiment id or `none` |
| `gpu_model` | string | GPU name from `torch.cuda.get_device_name()` |
| `env_drift` | bool | True if in-run CUDA drifted from frozen baseline |

### Record fields

| Field | Type | Description |
|---|---|---|
| `impl` | string | `triton`, `cuda`, `ref` |
| `impl_version` | string | Kernel version tag |
| `shape` | object | `B`, `D`, `L`, `N`, `dtype` |
| `correct` | bool | Passed correctness vs FP32 ref |
| `median_us` | float | Overall median µs |
| `p10_us` / `p90_us` | float | 10th/90th percentile µs |
| `trial_medians_us` | list[float] | Per-trial medians (n_trials values) |
| `cv_of_medians` | float | CV of trial medians (the noise statistic) |
| `trials_us` | list[list[float]] | Nested: `[[n_rep reps] × n_trials]` |
| `n_trials` | int | Number of independent trials |
| `n_reps` | int | Total reps (n_trials × reps_per_trial) |
| `bytes_min` | int | Minimum bytes from bytes model |
| `gbps` | float | GB/s from bytes_min / median_us |
| `pct_measured_bw` | float | % of measured peak bandwidth |
| `cuda_median_us` | float | In-run CUDA overall median (when paired) |
| `cuda_trial_medians_us` | list[float] | In-run CUDA per-trial medians |
| `cuda_cv_of_medians` | float | In-run CUDA CV of trial medians |
| `cuda_trials_us` | list[list[float]] | In-run CUDA nested reps |
| `speedup_vs_cuda_inrun` | float | median(cuda_trial_med_t / impl_trial_med_t) — paired per-trial |
| `speedup_min` / `speedup_max` | float | Range of per-trial ratios |
| `speedup_vs_best` | float | vs leaderboard best for this shape+GPU |

### Changes from v1
- `trials_us` changed from flat list to nested `[[reps] × trials]`
- Added `trial_medians_us`, `cv_of_medians`, `n_trials`
- Added `cuda_trial_medians_us`, `cuda_cv_of_medians`
- `speedup_vs_cuda_inrun` now median of per-trial ratios (paired), not ratio of overall medians
- Added `speedup_min`, `speedup_max`
