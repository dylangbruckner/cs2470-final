# Result JSON Schema v1

Per PLAN.md §4.2, every benchmark run produces a `result.json` conforming to this schema.

## Schema Version: 1

```json
{
  "schema_version": 1,
  "run_id": "20261202-143000-bench-e007",
  "kind": "bench",
  "exp_id": "e007",
  "env_drift": false,
  "noise_band": 0.02,
  "records": [
    {
      "impl": "triton",
      "impl_version": "scan_v007",
      "shape": {
        "B": 8,
        "D": 2048,
        "L": 2048,
        "N": 16,
        "dtype": "bf16"
      },
      "correct": true,
      "max_abs_err": 0.0,
      "max_rel_err": 0.0,
      "max_abs_err_vs_cuda": 0.0,
      "median_us": 0.0,
      "p10_us": 0.0,
      "p90_us": 0.0,
      "trials_us": [],
      "n_reps": 0,
      "bytes_min": 0,
      "gbps": 0.0,
      "pct_measured_bw": 0.0,
      "speedup_vs_cuda_inrun": 0.0,
      "speedup_vs_best": 0.0
    }
  ]
}
```

## Field Reference

### Top-level

| Field | Type | Description |
|---|---|---|
| `schema_version` | int | Always `1` for this version |
| `run_id` | string | Unique run identifier: `YYYYMMDD-HHMMSS-<kind>-<exp_id>` |
| `kind` | string | One of: `bench`, `check`, `profile`, `sweep`, `e2e`, `baseline`, `setup` |
| `exp_id` | string | Experiment identifier (e.g. `e007`) or `none` |
| `env_drift` | bool | True if the environment changed between baseline and this run |
| `noise_band` | float | Acceptable noise threshold (fraction); measurements within this band are not considered significant |

### Record fields

| Field | Type | Description |
|---|---|---|
| `impl` | string | Implementation name: `triton`, `cuda`, `ref` |
| `impl_version` | string | Kernel version tag (e.g. `scan_v007`) |
| `shape` | object | Input dimensions: `B`, `D`, `L`, `N`, `dtype` |
| `correct` | bool | Passed correctness check against FP32 reference |
| `max_abs_err` | float | Max absolute error vs FP32 reference |
| `max_rel_err` | float | Max relative error vs FP32 reference |
| `max_abs_err_vs_cuda` | float | Max absolute error vs CUDA kernel |
| `median_us` | float | Median kernel time in microseconds |
| `p10_us` | float | 10th percentile time in microseconds |
| `p90_us` | float | 90th percentile time in microseconds |
| `trials_us` | list[float] | All trial times in microseconds |
| `n_reps` | int | Number of repetitions |
| `bytes_min` | int | Minimum bytes transferred (theoretical) |
| `gbps` | float | Achieved throughput in GB/s |
| `pct_measured_bw` | float | Percentage of measured peak device bandwidth |
| `speedup_vs_cuda_inrun` | float | Speedup relative to CUDA kernel timed in the same run |
| `speedup_vs_best` | float | Speedup relative to best known result for this shape and GPU |
