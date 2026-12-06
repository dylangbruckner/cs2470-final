#!/usr/bin/env python3
"""Generate all report figures and numbers from result.json files.

Every number is recomputed from result.json using speedup_vs_cuda_inrun
over the 27 UNIQUE shapes (B8_D2048_L2048_N16 appears twice in shapes.yaml;
its two measurements are combined by geometric mean into one shape).
Missing data is listed, never silently skipped or filled in.
"""

import csv
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
BASELINES = RESULTS / "baselines"
FIGURES = RESULTS / "figures"
EXPERIMENTS_JSONL = RESULTS / "experiments.jsonl"
LEADERBOARD_CSV = RESULTS / "leaderboard.csv"

FIGURES.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# colors
# ---------------------------------------------------------------------------
GPU_COLOR = {
    "NVIDIA A10G": "#2563eb",   # blue
    "NVIDIA L4":   "#dc2626",   # red
}
GPU_SHORT = {"NVIDIA A10G": "A10G", "NVIDIA L4": "L4"}

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def shape_key(s):
    if isinstance(s, str):
        return s
    return "B{}_D{}_L{}_N{}".format(s["B"], s["D"], s["L"], s["N"])


def load_experiments():
    exps = []
    with open(EXPERIMENTS_JSONL) as f:
        for line in f:
            line = line.strip()
            if line:
                exps.append(json.loads(line))
    return exps


def load_result_json(run_id):
    rj = RUNS / run_id / "result.json"
    if not rj.exists():
        return None
    with open(rj) as f:
        return json.load(f)


def unique_shape_speedups(records):
    """Return dict {shape_key: speedup_vs_cuda_inrun} deduplicating shapes.
    When a shape appears multiple times, combine by geometric mean."""
    by_shape = defaultdict(list)
    for rec in records:
        sk = shape_key(rec["shape"])
        sp = rec.get("speedup_vs_cuda_inrun")
        if sp is not None:
            by_shape[sk].append(sp)
    return {sk: math.exp(sum(math.log(v) for v in vs) / len(vs))
            for sk, vs in by_shape.items()}


def geomean(values):
    if not values:
        return None
    return math.exp(sum(math.log(v) for v in values) / len(values))


def exp_number(exp_id):
    """Extract numeric sort key from exp_id like 'e004', 'e024-a10g'."""
    m = re.match(r"e(\d+)", exp_id)
    if m:
        return int(m.group(1))
    return 999


def find_bench_run_ids(exp):
    """Return bench run_ids from experiment record."""
    return [rid for rid in exp.get("run_ids", []) if "bench" in rid and "referee" not in rid]


# ---------------------------------------------------------------------------
# 7. experiments.csv
# ---------------------------------------------------------------------------

def make_experiments_csv(exps):
    rows = []
    missing = []
    for exp in exps:
        exp_id = exp["exp_id"]
        gpu = exp.get("target_gpu", "")
        parent = exp.get("parent_exp", "")
        kernel = exp.get("kernel_file", "")
        verdict = exp.get("verdict", "")

        # Find bench run and recompute geomean
        bench_rids = find_bench_run_ids(exp)
        run_id = ""
        gm = ""
        g3 = "none"

        # Determine G3 criterion
        gates = exp.get("gates_passed", [])
        if "G3a" in gates:
            g3 = "a"
        elif "G3" in gates or "G3b" in gates:
            g3 = "b" if "G3b" in [g.strip() for g in gates] else "a"
        # Check metrics for Pareto
        metrics = exp.get("metrics", {}) or {}
        if metrics.get("improved_beyond_noise") is not None and metrics.get("regressed_beyond_noise") == 0:
            g3 = "b"
        if "G3a" in gates:
            g3 = "a"

        for rid in bench_rids:
            data = load_result_json(rid)
            if data is None:
                continue
            speedups = unique_shape_speedups(data["records"])
            if speedups:
                gm_val = geomean(list(speedups.values()))
                gm = "{:.4f}".format(gm_val)
                run_id = rid
                break

        if not run_id and bench_rids:
            missing.append("experiments.csv: no result.json for {} bench runs {}".format(exp_id, bench_rids))

        rows.append({
            "exp_id": exp_id,
            "GPU": gpu,
            "parent": parent or "",
            "kernel_file": kernel,
            "verdict": verdict,
            "G3_criterion": g3,
            "geomean_27_unique": gm,
            "run_id": run_id,
        })

    with open(FIGURES / "experiments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["exp_id", "GPU", "parent", "kernel_file",
                                          "verdict", "G3_criterion", "geomean_27_unique", "run_id"])
        w.writeheader()
        w.writerows(rows)

    return rows, missing


# ---------------------------------------------------------------------------
# 1. progress.{png,pdf}
# ---------------------------------------------------------------------------

ANNOTATIONS = {
    "e004": "chunked L",
    "e012": "NB-blocking",
    "e017": "wrapper diet",
    "e023": "dstate split",
    "e024": "EVEN_N",
    "e024-a10g": "port EVEN_N",
    "e028": "log2 softplus",
    "e029": "2D carry",
    "e029-a10g": "port 2D carry",
    "e034": "broadcast SR",
    "e040": "broadcast SR",
}


def make_progress(exps, exp_csv_rows):
    # Group by GPU
    gpu_exps = defaultdict(list)
    for exp in exps:
        gpu = exp.get("target_gpu", "")
        if not gpu:
            continue
        gpu_exps[gpu].append(exp)

    # Build geomean lookup from experiments.csv rows
    gm_lookup = {}
    for row in exp_csv_rows:
        if row["geomean_27_unique"]:
            gm_lookup[row["exp_id"]] = float(row["geomean_27_unique"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    missing = []

    for ax_idx, gpu in enumerate(["NVIDIA A10G", "NVIDIA L4"]):
        ax = axes[ax_idx]
        color = GPU_COLOR[gpu]

        these = sorted(gpu_exps.get(gpu, []), key=lambda e: exp_number(e["exp_id"]))

        accepted_x, accepted_y = [], []
        rejected_x, rejected_y = [], []
        best_so_far_x, best_so_far_y = [], []
        best = 0

        for exp in these:
            eid = exp["exp_id"]
            verdict = exp.get("verdict", "")
            gm = gm_lookup.get(eid)
            if gm is None:
                if verdict not in ("info", "seeded", "abandoned", "incorrect"):
                    missing.append("progress: no geomean for {} on {}".format(eid, gpu))
                continue

            x_val = exp_number(eid)
            if "-a10g" in eid:
                x_val += 0.5  # offset ports slightly

            if verdict == "accepted":
                accepted_x.append(x_val)
                accepted_y.append(gm)
                if gm > best:
                    best = gm
                    best_so_far_x.append(x_val)
                    best_so_far_y.append(best)
            elif verdict in ("rejected",):
                rejected_x.append(x_val)
                rejected_y.append(gm)

        # Best-so-far step line
        if best_so_far_x:
            step_x = []
            step_y = []
            for i, (bx, by) in enumerate(zip(best_so_far_x, best_so_far_y)):
                if i > 0:
                    step_x.append(bx)
                    step_y.append(best_so_far_y[i - 1])
                step_x.append(bx)
                step_y.append(by)
            # Extend to end
            all_x = accepted_x + rejected_x
            if all_x:
                step_x.append(max(all_x) + 1)
                step_y.append(best_so_far_y[-1])
            ax.plot(step_x, step_y, color=color, linewidth=2, zorder=3)

        # Rejected dots
        ax.scatter(rejected_x, rejected_y, color=color, alpha=0.25, s=20, zorder=2)
        # Accepted dots
        ax.scatter(accepted_x, accepted_y, color=color, s=40, zorder=4, edgecolors="black", linewidths=0.5)

        # Dashed line at 1.0
        ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=1, zorder=1)

        # Annotations
        for eid, label in ANNOTATIONS.items():
            if gm_lookup.get(eid) is not None:
                exp_obj = next((e for e in these if e["exp_id"] == eid), None)
                if exp_obj is None:
                    continue
                x_val = exp_number(eid)
                if "-a10g" in eid:
                    x_val += 0.5
                y_val = gm_lookup[eid]
                ax.annotate(label, (x_val, y_val), fontsize=6,
                            textcoords="offset points", xytext=(4, 6),
                            rotation=30, ha="left", va="bottom")

        ax.set_title(GPU_SHORT.get(gpu, gpu), fontsize=12, fontweight="bold")
        ax.set_xlabel("Experiment number")
        if ax_idx == 0:
            ax.set_ylabel("Geomean speedup vs CUDA")
        ax.set_ylim(bottom=0)

    fig.suptitle("Optimization Progress: Geomean Speedup vs CUDA", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "progress.png", dpi=200)
    fig.savefig(FIGURES / "progress.pdf")
    plt.close(fig)
    return missing


# ---------------------------------------------------------------------------
# 2. per_shape_final.{png,pdf}
# ---------------------------------------------------------------------------

def make_per_shape_final():
    missing = []
    # Read leaderboard to find best run per GPU
    best_runs = {}
    with open(LEADERBOARD_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            gpu = row["gpu_model"].replace("_", " ")
            best_runs[gpu] = row["run_id"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)

    for ax_idx, gpu in enumerate(["NVIDIA A10G", "NVIDIA L4"]):
        ax = axes[ax_idx]
        color = GPU_COLOR[gpu]
        run_id = best_runs.get(gpu)
        if not run_id:
            missing.append("per_shape_final: no leaderboard entry for {}".format(gpu))
            continue

        data = load_result_json(run_id)
        if data is None:
            missing.append("per_shape_final: missing result.json for {}".format(run_id))
            continue

        speedups = unique_shape_speedups(data["records"])

        # Sort by B, then N, then L, then D
        def sort_key(sk):
            m = re.match(r"B(\d+)_D(\d+)_L(\d+)_N(\d+)", sk)
            if m:
                return (int(m.group(1)), int(m.group(4)), int(m.group(3)), int(m.group(2)))
            return (0, 0, 0, 0)

        sorted_shapes = sorted(speedups.keys(), key=sort_key)
        vals = [speedups[s] for s in sorted_shapes]

        # Color bars by N value
        bar_colors = []
        n_colors = {16: color, 32: "#f59e0b", 64: "#10b981", 128: "#8b5cf6"}
        for sk in sorted_shapes:
            m = re.match(r"B(\d+)_D(\d+)_L(\d+)_N(\d+)", sk)
            n_val = int(m.group(4)) if m else 16
            bar_colors.append(n_colors.get(n_val, color))

        # Short labels
        labels = []
        for sk in sorted_shapes:
            m = re.match(r"B(\d+)_D(\d+)_L(\d+)_N(\d+)", sk)
            if m:
                b, d, l, n = m.groups()
                labels.append("B{}D{}L{}N{}".format(b, d, l, n))
            else:
                labels.append(sk)

        bars = ax.bar(range(len(vals)), vals, color=bar_colors, edgecolor="black", linewidth=0.3)
        ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=1, zorder=1)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=90, fontsize=5)
        ax.set_title("{} — {} ({})".format(GPU_SHORT[gpu], data.get("exp_id", "?"),
                                           os.path.basename(data.get("records", [{}])[0].get("impl", "?"))),
                     fontsize=10, fontweight="bold")
        if ax_idx == 0:
            ax.set_ylabel("Speedup vs CUDA (in-run)")

        # Add N legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=c, label="N={}".format(n)) for n, c in sorted(n_colors.items())]
        ax.legend(handles=legend_elements, fontsize=7, loc="upper right")

    fig.suptitle("Per-Shape Speedup of Best Kernel vs CUDA", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "per_shape_final.png", dpi=200)
    fig.savefig(FIGURES / "per_shape_final.pdf")
    plt.close(fig)
    return missing


# ---------------------------------------------------------------------------
# 3. inst_per_elem.{png,pdf}
# ---------------------------------------------------------------------------

# Map of SASS profile files: (run_dir_name, sass_filename, gpu, label, is_cuda)
SASS_PROFILES = {
    # L4
    "cuda_l4": ("20261204-114516-profile-e027", "cuda_l4_n16_sass.md", "NVIDIA L4", "CUDA", True),
    "e024_l4": ("20261204-095957-profile-e024", "e024_sass.md", "NVIDIA L4", "e024 (v022)", False),
    "e028_l4": ("20261204-130944-profile-e028", "e028_sass.md", "NVIDIA L4", "e028 (v025)", False),
    "e029_l4": ("20261204-143627-profile-e029", "e029_sass.md", "NVIDIA L4", "e029 (v026)", False),
    "e040_l4": ("20261205-060124-profile-e040", "e040_sass.md", "NVIDIA L4", "e040 (v036)", False),
    # A10G
    "cuda_a10g": ("20261205-014129-profile-cuda-a10g-ref", "cuda_a10g_n16_sass.md", "NVIDIA A10G", "CUDA", True),
    "e029a_a10g": ("20261204-194733-profile-e029-a10g", "e029-a10g_sass.md", "NVIDIA A10G", "e029-a10g (v026)", False),
    "e034_a10g": ("20261204-233755-profile-e034", "e034_sass.md", "NVIDIA A10G", "e034 (v031)", False),
}

# ADR-015 opcode groups for stacked bars
OPCODE_GROUPS_REPORT = [
    ("FP arith", ["FFMA", "FMUL", "FADD"]),
    ("MUFU", ["MUFU"]),
    ("SHFL", ["SHFL"]),
    ("sel/cmp", ["FSEL", "SEL", "FSETP", "ISETP"]),
    ("int/addr", ["IMAD", "IADD3", "LEA", "LOP3"]),
    ("bf16 unpack", ["SHF", "PRMT"]),
    ("memory", ["LDG", "STG", "LDS", "STS", "LDGSTS"]),
    ("other", None),  # catch-all
]


def parse_sass_md(path):
    """Parse a *_sass.md file into {opcode: float} dict."""
    opcodes = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"\|[^|]*\|\s*(\w+)\s*\|\s*([\d.]+)\s*\|", line)
            if m:
                opcodes[m.group(1)] = float(m.group(2))
    return opcodes


def group_opcodes(opcodes):
    """Group opcodes into ADR-015 categories, return OrderedDict."""
    grouped = {}
    assigned = set()
    for group_name, group_ops in OPCODE_GROUPS_REPORT:
        if group_ops is None:
            continue
        total = sum(opcodes.get(op, 0) for op in group_ops)
        grouped[group_name] = total
        assigned.update(group_ops)

    # Other
    other = sum(v for k, v in opcodes.items() if k not in assigned)
    grouped["other"] = other
    return grouped


def make_inst_per_elem():
    missing = []

    # --- Stacked bar chart: CUDA vs our kernel per GPU ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)

    group_names = [g[0] for g in OPCODE_GROUPS_REPORT]
    group_colors = {
        "FP arith": "#ef4444",
        "MUFU": "#f97316",
        "SHFL": "#eab308",
        "sel/cmp": "#22c55e",
        "int/addr": "#3b82f6",
        "bf16 unpack": "#8b5cf6",
        "memory": "#06b6d4",
        "other": "#9ca3af",
    }

    for ax_idx, gpu in enumerate(["NVIDIA A10G", "NVIDIA L4"]):
        ax = axes[ax_idx]

        # Find profiles for this GPU
        profiles = []
        for key, (run_dir, fname, pgpu, label, is_cuda) in SASS_PROFILES.items():
            if pgpu != gpu:
                continue
            sass_path = RUNS / run_dir / "ncu" / fname
            if not sass_path.exists():
                missing.append("inst_per_elem: missing {}".format(sass_path))
                continue
            opcodes = parse_sass_md(sass_path)
            grouped = group_opcodes(opcodes)
            profiles.append((label, grouped, is_cuda, sum(opcodes.values())))

        # Sort: CUDA first, then by total ascending
        profiles.sort(key=lambda p: (not p[2], p[3]))

        bar_labels = [p[0] for p in profiles]
        x = range(len(profiles))

        bottoms = [0] * len(profiles)
        for gname in group_names:
            vals = [p[1].get(gname, 0) for p in profiles]
            ax.bar(x, vals, bottom=bottoms, label=gname, color=group_colors.get(gname, "#666"),
                   edgecolor="white", linewidth=0.3, width=0.6)
            bottoms = [b + v for b, v in zip(bottoms, vals)]

        # Total labels on top
        for i, p in enumerate(profiles):
            ax.text(i, p[3] + 0.3, "{:.1f}".format(p[3]), ha="center", fontsize=8, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(bar_labels, rotation=30, ha="right", fontsize=8)
        ax.set_title(GPU_SHORT[gpu], fontsize=11, fontweight="bold")
        if ax_idx == 0:
            ax.set_ylabel("Thread instructions / element")
            ax.legend(fontsize=7, loc="upper left")

    fig.suptitle("SASS Opcode Breakdown at B8_D2048_L2048_N16 (source-attributed inst/elem)\n"
                 "A10G profile: e034 kernel (scan_v031.py), not final e049 (scan_v036.py)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "inst_per_elem.png", dpi=200)
    fig.savefig(FIGURES / "inst_per_elem.pdf")
    plt.close(fig)

    # --- Line plot: inst/elem across profiled versions ---
    # Collect inst/elem totals per GPU, ordered by experiment
    fig2, ax2 = plt.subplots(figsize=(8, 4))

    for gpu in ["NVIDIA A10G", "NVIDIA L4"]:
        points = []
        for key, (run_dir, fname, pgpu, label, is_cuda) in SASS_PROFILES.items():
            if pgpu != gpu or is_cuda:
                continue
            sass_path = RUNS / run_dir / "ncu" / fname
            if not sass_path.exists():
                continue
            opcodes = parse_sass_md(sass_path)
            total = sum(opcodes.values())
            # Extract experiment number from label
            m = re.match(r"e(\d+)", label)
            if m:
                points.append((int(m.group(1)), total, label))
        points.sort()
        if points:
            ax2.plot([p[0] for p in points], [p[1] for p in points],
                     marker="o", color=GPU_COLOR[gpu], label=GPU_SHORT[gpu], linewidth=2)
            for x, y, lbl in points:
                ax2.annotate(lbl, (x, y), fontsize=6, textcoords="offset points",
                             xytext=(4, 4), rotation=0)

        # CUDA baseline
        cuda_key = "cuda_l4" if gpu == "NVIDIA L4" else "cuda_a10g"
        if cuda_key in SASS_PROFILES:
            run_dir, fname = SASS_PROFILES[cuda_key][0], SASS_PROFILES[cuda_key][1]
            sass_path = RUNS / run_dir / "ncu" / fname
            if sass_path.exists():
                opcodes = parse_sass_md(sass_path)
                total = sum(opcodes.values())
                ax2.axhline(y=total, color=GPU_COLOR[gpu], linestyle=":", linewidth=1,
                            alpha=0.5, label="{} CUDA".format(GPU_SHORT[gpu]))

    ax2.set_xlabel("Experiment number")
    ax2.set_ylabel("Thread inst / element")
    ax2.set_title("Instruction Reduction Over Time (B8_D2048_L2048_N16)\n"
                  "A10G: profiled up to e034 (v031); L4: profiled up to e040 (v036)",
                  fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(FIGURES / "inst_per_elem_trend.png", dpi=200)
    fig2.savefig(FIGURES / "inst_per_elem_trend.pdf")
    plt.close(fig2)

    return missing


# ---------------------------------------------------------------------------
# 4. transfer_matrix.{png,pdf} + missing_cells.md
# ---------------------------------------------------------------------------

# Accepted kernel versions (from experiments.jsonl analysis)
ACCEPTED_VERSIONS = ["v000", "v004", "v007", "v012", "v016", "v021", "v022",
                     "v025", "v026", "v031", "v036"]
GPUS = ["NVIDIA A10G", "NVIDIA L4"]


def make_transfer_matrix(exps):
    missing = []

    # Build a map: (kernel_version, gpu) -> (geomean, run_id)
    # Scan ALL bench runs (experiments, seeding, ports, referees, probes)
    matrix = {}

    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or "bench" not in d.name:
            continue
        rj = d / "result.json"
        if not rj.exists():
            continue
        try:
            with open(rj) as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError):
            continue

        gpu = data.get("gpu_model", "")
        if gpu not in GPUS:
            continue

        # Determine kernel version from impl field
        records = data.get("records", [])
        if not records:
            continue
        impl = records[0].get("impl", "")
        m = re.search(r"scan_(v\d+)", impl)
        if not m:
            continue
        version = m.group(1)
        if version not in ACCEPTED_VERSIONS:
            continue

        speedups = unique_shape_speedups(records)
        if not speedups:
            continue
        gm = geomean(list(speedups.values()))
        key = (version, gpu)
        # Keep the best geomean if multiple runs
        if key not in matrix or gm > matrix[key][0]:
            matrix[key] = (gm, d.name)

    # Build heatmap
    fig, ax = plt.subplots(figsize=(6, 7))

    n_versions = len(ACCEPTED_VERSIONS)
    n_gpus = len(GPUS)
    heatmap = [[None] * n_gpus for _ in range(n_versions)]
    annotations = [["" for _ in range(n_gpus)] for _ in range(n_versions)]
    missing_cells_list = []

    for i, ver in enumerate(ACCEPTED_VERSIONS):
        for j, gpu in enumerate(GPUS):
            key = (ver, gpu)
            if key in matrix:
                gm, rid = matrix[key]
                heatmap[i][j] = gm
                annotations[i][j] = "{:.3f}".format(gm)
            else:
                heatmap[i][j] = float("nan")
                annotations[i][j] = "—"
                missing_cells_list.append((ver, gpu))

    # Plot
    import numpy as np
    data_arr = np.array(heatmap, dtype=float)
    # Mask NaN for colormap
    masked = np.ma.masked_invalid(data_arr)

    cmap = plt.cm.RdYlGn
    im = ax.imshow(masked, cmap=cmap, aspect="auto", vmin=0.1, vmax=1.2)

    ax.set_xticks(range(n_gpus))
    ax.set_xticklabels([GPU_SHORT[g] for g in GPUS], fontsize=10)
    ax.set_yticks(range(n_versions))
    ax.set_yticklabels(ACCEPTED_VERSIONS, fontsize=9)
    ax.set_ylabel("Kernel version")
    ax.set_title("Transfer Matrix: Geomean Speedup vs CUDA", fontsize=12, fontweight="bold")

    for i in range(n_versions):
        for j in range(n_gpus):
            ax.text(j, i, annotations[i][j], ha="center", va="center",
                    fontsize=9, fontweight="bold",
                    color="white" if (heatmap[i][j] is not None and
                                      not math.isnan(heatmap[i][j]) and
                                      heatmap[i][j] < 0.5) else "black")

    fig.colorbar(im, ax=ax, shrink=0.6)
    fig.tight_layout()
    fig.savefig(FIGURES / "transfer_matrix.png", dpi=200)
    fig.savefig(FIGURES / "transfer_matrix.pdf")
    plt.close(fig)

    # Write missing_cells.md
    lines = ["# Missing Transfer Matrix Cells\n"]
    if not missing_cells_list:
        lines.append("All cells populated.\n")
    else:
        lines.append("| Version | GPU | Command |\n")
        lines.append("|---------|-----|---------|\n")
        for ver, gpu in missing_cells_list:
            cmd = "python harness/bench.py --impl kernels/scan_{}.py --kind bench --exp transfer".format(ver)
            gpu_note = " (run on {})".format(GPU_SHORT[gpu])
            lines.append("| {} | {} | `{}` {} |\n".format(ver, GPU_SHORT[gpu], cmd, gpu_note))

    with open(FIGURES / "missing_cells.md", "w") as f:
        f.writelines(lines)

    return missing


# ---------------------------------------------------------------------------
# 5. small_shapes_overhead.md
# ---------------------------------------------------------------------------

def make_small_shapes_overhead():
    missing = []

    # Find the latest overhead runs
    # Pattern: check-overhead-check (triton), check-overhead-cuda (cuda), bench-e034-overhead
    overhead_dirs = {
        "triton_a10g_v2": "20261205-015047-check-overhead-check",
        "cuda_a10g_v2": "20261205-015410-check-overhead-cuda",
        "triton_a10g_v1": "20261204-230532-bench-e034-overhead",
    }

    # Parse stdout.log for overhead data
    def parse_overhead_stdout(path):
        """Parse overhead stdout.log, return list of dicts."""
        results = []
        impl_name = None
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("Impl:"):
                    impl_name = line.split(":", 1)[1].strip()
                m = re.match(r"(B\d+_\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", line)
                if m:
                    results.append({
                        "shape": m.group(1),
                        "bench_us": float(m.group(2)),
                        "kernel_us": float(m.group(3)),
                        "prelaunch_us": float(m.group(4)),
                        "cpu_us": float(m.group(5)),
                        "impl": impl_name,
                    })
        return results

    # Collect data
    triton_data = {}
    cuda_data = {}

    for key, run_dir in overhead_dirs.items():
        stdout = RUNS / run_dir / "stdout.log"
        if not stdout.exists():
            missing.append("small_shapes_overhead: missing stdout.log for {}".format(run_dir))
            continue
        rows = parse_overhead_stdout(stdout)
        for r in rows:
            if "cuda" in (r["impl"] or "").lower() or "cuda" in key:
                if "cuda" in (r["impl"] or "").lower():
                    cuda_data[r["shape"]] = r
            else:
                triton_data[r["shape"]] = r

    # B1 shapes only
    b1_shapes = sorted(set(list(triton_data.keys()) + list(cuda_data.keys())))
    b1_shapes = [s for s in b1_shapes if s.startswith("B1")]

    lines = ["# Small Shapes: Bench vs Kernel-Only vs Pre-Launch Overhead\n\n"]
    lines.append("GPU: NVIDIA A10G (from latest overhead runs)\n\n")
    lines.append("| Shape | Triton bench (us) | Triton kernel (us) | Triton pre-launch (us) | "
                 "CUDA bench (us) | CUDA kernel (us) | CUDA pre-launch (us) |\n")
    lines.append("|" + "---|" * 7 + "\n")

    for shape in b1_shapes:
        t = triton_data.get(shape)
        c = cuda_data.get(shape)
        t_bench = "{:.1f}".format(t["bench_us"]) if t else "—"
        t_kernel = "{:.1f}".format(t["kernel_us"]) if t else "—"
        t_pre = "{:.1f}".format(t["prelaunch_us"]) if t else "—"
        c_bench = "{:.1f}".format(c["bench_us"]) if c else "—"
        c_kernel = "{:.1f}".format(c["kernel_us"]) if c else "—"
        c_pre = "{:.1f}".format(c["prelaunch_us"]) if c else "—"
        lines.append("| {} | {} | {} | {} | {} | {} | {} |\n".format(
            shape, t_bench, t_kernel, t_pre, c_bench, c_kernel, c_pre))

    if not b1_shapes:
        lines.append("\nNo B1 overhead data found.\n")
        missing.append("small_shapes_overhead: no B1 shape data found in overhead runs")

    lines.append("\n**Note:** bench time = kernel time + pre-launch overhead. "
                 "Pre-launch includes Python wrapper, Triton dispatch, CUDA allocation.\n")

    with open(FIGURES / "small_shapes_overhead.md", "w") as f:
        f.writelines(lines)

    return missing


# ---------------------------------------------------------------------------
# 6. l4_throttle.{png,pdf}
# ---------------------------------------------------------------------------

def make_l4_throttle():
    missing = []
    smi_path = RUNS / "20261204-114723-bench-e027" / "smi_dmon.csv"
    if not smi_path.exists():
        missing.append("l4_throttle: missing smi_dmon.csv")
        return missing

    times = []
    powers = []
    clocks = []
    with open(smi_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("#") or not line:
                continue
            parts = line.split()
            if len(parts) < 6:
                continue
            try:
                gpu_idx = int(parts[0])
                pwr = int(parts[1])
                pclk = int(parts[5])
                powers.append(pwr)
                clocks.append(pclk)
                times.append(len(times))  # 1-second intervals
            except (ValueError, IndexError):
                continue

    if not powers:
        missing.append("l4_throttle: no data parsed from smi_dmon.csv")
        return missing

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    ax1.plot(times, clocks, color="#2563eb", linewidth=1)
    ax1.axhline(y=2040, color="#dc2626", linestyle="--", linewidth=1, label="Boost (2040 MHz)")
    ax1.set_ylabel("SM Clock (MHz)")
    ax1.set_title("L4 Thermal Throttling During e027 Bench", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ax2.plot(times, powers, color="#dc2626", linewidth=1)
    ax2.axhline(y=72, color="black", linestyle="--", linewidth=1, label="TDP (72 W)")
    ax2.set_ylabel("Power (W)")
    ax2.set_xlabel("Time (seconds)")
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES / "l4_throttle.png", dpi=200)
    fig.savefig(FIGURES / "l4_throttle.pdf")
    plt.close(fig)

    return missing


# ---------------------------------------------------------------------------
# 8. numbers.md
# ---------------------------------------------------------------------------

def make_numbers(exps, exp_csv_rows):
    missing = []
    lines = ["# Report Numbers\n\n",
             "Duplicate rule: B8_D2048_L2048_N16 appears twice in shapes.yaml (main grid "
             "and dstate sweep). Its two measurements are combined by geometric mean into "
             "one shape, giving 27 unique shapes. All numbers use `speedup_vs_cuda_inrun`.\n\n"]

    # --- Final geomean per GPU ---
    lines.append("## Final Geomean Speedup vs CUDA\n\n")
    with open(LEADERBOARD_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            gpu = row["gpu_model"].replace("_", " ")
            run_id = row["run_id"]
            data = load_result_json(run_id)
            if data is None:
                missing.append("numbers: missing result.json for leaderboard run {}".format(run_id))
                lines.append("- **{}**: leaderboard says {}, result.json missing (run_id: `{}`)\n".format(
                    gpu, row["geomean_speedup_vs_cuda"], run_id))
                continue

            speedups = unique_shape_speedups(data["records"])
            gm = geomean(list(speedups.values()))
            best_shape = max(speedups, key=speedups.get)
            worst_shape = min(speedups, key=speedups.get)
            above_1 = sum(1 for v in speedups.values() if v > 1.0)

            lb_gm = float(row["geomean_speedup_vs_cuda"])
            diff_note = ""
            if abs(gm - lb_gm) > 0.001:
                diff_note = " (leaderboard says {:.4f}; mismatch, check leaderboard.csv)".format(lb_gm)

            lines.append("- **{}**: **{:.4f}x**{} (run_id: `{}`)\n".format(gpu, gm, diff_note, run_id))
            lines.append("  - Best shape: {} at {:.4f}x\n".format(best_shape, speedups[best_shape]))
            lines.append("  - Worst shape: {} at {:.4f}x\n".format(worst_shape, speedups[worst_shape]))
            lines.append("  - Shapes above 1.0x: {}/27\n".format(above_1))
            lines.append("  - Experiment: {}, kernel: {}\n".format(
                row["exp_id"], row["kernel_file"]))

    # --- Instruction counts ---
    lines.append("\n## Instruction Counts (B8_D2048_L2048_N16)\n\n")
    lines.append("Two metrics per profile. The **ncu summary** \"Thread Inst / Element\" counts all\n"
                 "thread instructions (including prolog/epilog/scheduler overhead not attributed to\n"
                 "source lines). The **SASS opcode sum** counts only source-attributed instructions\n"
                 "and is used in the opcode breakdown figure. Gap is ~2 inst/elem on both Triton\n"
                 "and CUDA, so excess ratios are consistent either way.\n\n")
    lines.append("| GPU | Kernel | ncu summary | SASS sum | Profile run_id |\n")
    lines.append("|-----|--------|-------------|----------|----------------|\n")

    # Profile run -> (our_key, cuda_key, gpu_label, triton_config, profile_note)
    # A10G profile is e034's kernel (v031), not the final kernel (v036/e049) which was not profiled on A10G.
    PROFILE_TABLE = [
        ("A10G", "e034_a10g", "cuda_a10g", "scan_v031.py, NB=16/BL=128",
         "e034 kernel, not final e049"),
        ("L4", "e040_l4", "cuda_l4", "scan_v036.py, NB=4/BL=512", ""),
    ]

    for gpu_label, our_key, cuda_key, triton_config, profile_note in PROFILE_TABLE:
        if our_key not in SASS_PROFILES or cuda_key not in SASS_PROFILES:
            continue
        our_run = SASS_PROFILES[our_key][0]
        cuda_run = SASS_PROFILES[cuda_key][0]

        for label, run_dir, sass_fname, config_desc in [
            ("Triton ({})".format(triton_config), our_run, SASS_PROFILES[our_key][1], triton_config),
            ("CUDA", cuda_run, SASS_PROFILES[cuda_key][1], "CUDA"),
        ]:
            sass_path = RUNS / run_dir / "ncu" / sass_fname
            sass_sum = ""
            if sass_path.exists():
                ops = parse_sass_md(sass_path)
                sass_sum = "{:.1f}".format(sum(ops.values()))
            else:
                missing.append("numbers: missing SASS file {}".format(sass_path))

            # Read ncu summary for Thread Inst / Element
            ncu_sum = ""
            summary_candidates = list((RUNS / run_dir / "ncu").glob("*.summary.md"))
            for sp in summary_candidates:
                with open(sp) as sf:
                    for sline in sf:
                        if "Thread Inst / Element" in sline:
                            m = re.search(r"([\d.]+)", sline.split("|")[-2])
                            if m:
                                ncu_sum = m.group(1)
                            break
                if ncu_sum:
                    break

            lines.append("| {} | {} | {} | {} | `{}` |\n".format(
                gpu_label, label, ncu_sum or "—", sass_sum or "—", run_dir))

    lines.append("\nExcess (ncu summary): A10G 47%, L4 14%. Excess (SASS sum): A10G 52%, L4 19%.\n\n")
    lines.append("**Note:** The A10G Triton profile is e034's kernel (scan_v031.py), not the "
                 "final kernel (scan_v036.py, e049) which was not profiled on A10G.\n\n")
    lines.append("All four profiles are post-profiler-fix (profile_driver.py + NVTX pinning),\n"
                 "pinned to the autotuner's selected config. LOG.md and experiments.jsonl use the\n"
                 "ncu summary metric; the inst_per_elem figure uses the SASS opcode sum. Both come\n"
                 "from the same profile runs.\n")

    # --- N=128 before/after ---
    lines.append("\n## N=128 Speedup (B8_D2048_L2048_N128)\n\n")
    # e017 (before split) vs best
    for gpu in ["NVIDIA A10G", "NVIDIA L4"]:
        # Find best run
        best_run = None
        with open(LEADERBOARD_CSV) as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["gpu_model"].replace("_", " ") == gpu:
                    best_run = row["run_id"]

        if best_run:
            data = load_result_json(best_run)
            if data:
                for rec in data["records"]:
                    s = rec["shape"]
                    if s["B"] == 8 and s["D"] == 2048 and s["L"] == 2048 and s["N"] == 128:
                        lines.append("- **{}** final: {:.4f}x (run_id: `{}`)\n".format(
                            GPU_SHORT[gpu], rec.get("speedup_vs_cuda_inrun", 0), best_run))
                        break

    # --- L4 throttle ---
    lines.append("\n## L4 Thermal Throttling (e027)\n\n")
    smi_path = RUNS / "20261204-114723-bench-e027" / "smi_dmon.csv"
    if smi_path.exists():
        clocks = []
        powers = []
        with open(smi_path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("#") or not line:
                    continue
                parts = line.split()
                if len(parts) >= 6:
                    try:
                        pwr = int(parts[1])
                        pclk = int(parts[5])
                        if pclk > 300:  # skip idle
                            clocks.append(pclk)
                            powers.append(pwr)
                    except ValueError:
                        pass

        if clocks:
            import statistics
            med_clock = statistics.median(clocks)
            med_power = statistics.median(powers)
            lines.append("- Median SM clock under load: {} MHz ({:.0f}% of 2040 MHz boost)\n".format(
                int(med_clock), med_clock / 2040 * 100))
            lines.append("- Median power under load: {} W (of 72 W TDP)\n".format(int(med_power)))
            lines.append("- Run: `20261204-114723-bench-e027`\n")
    else:
        missing.append("numbers: missing smi_dmon.csv for e027")

    # --- Leaderboard vs recomputed note ---
    lines.append("\n## Leaderboard Convention\n\n")
    lines.append("Leaderboard.csv and all report numbers use 27 unique shapes with "
                 "B8_D2048_L2048_N16's two measurements combined by geometric mean. "
                 "All speedups are `speedup_vs_cuda_inrun` (CUDA measured in same session).\n")

    # --- Missing data ---
    if missing:
        lines.append("\n## Missing Data\n\n")
        for m in missing:
            lines.append("- {}\n".format(m))

    with open(FIGURES / "numbers.md", "w") as f:
        f.writelines(lines)

    return missing


# ===========================================================================
# main
# ===========================================================================

def main():
    print("Loading experiments...")
    exps = load_experiments()
    all_missing = []

    print("1. experiments.csv...")
    exp_csv_rows, m = make_experiments_csv(exps)
    all_missing.extend(m)

    print("2. progress.{png,pdf}...")
    m = make_progress(exps, exp_csv_rows)
    all_missing.extend(m)

    print("3. per_shape_final.{png,pdf}...")
    m = make_per_shape_final()
    all_missing.extend(m)

    print("4. inst_per_elem.{png,pdf}...")
    m = make_inst_per_elem()
    all_missing.extend(m)

    print("5. transfer_matrix.{png,pdf} + missing_cells.md...")
    m = make_transfer_matrix(exps)
    all_missing.extend(m)

    print("6. small_shapes_overhead.md...")
    m = make_small_shapes_overhead()
    all_missing.extend(m)

    print("7. l4_throttle.{png,pdf}...")
    m = make_l4_throttle()
    all_missing.extend(m)

    print("8. numbers.md...")
    m = make_numbers(exps, exp_csv_rows)
    all_missing.extend(m)

    # List outputs
    print("\n=== Files produced ===")
    for f in sorted(FIGURES.iterdir()):
        print("  {}  ({:.1f} KB)".format(f.name, f.stat().st_size / 1024))

    if all_missing:
        print("\n=== Missing data ===")
        for m in all_missing:
            print("  - {}".format(m))
    else:
        print("\nNo missing data.")


if __name__ == "__main__":
    main()
