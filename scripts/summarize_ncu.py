#!/usr/bin/env python3
"""Read an NCU CSV export and write a compact summary (<=40 lines).

Usage:
    python scripts/summarize_ncu.py <ncu_csv> <output_md> [--baseline <baseline_csv>]
"""

import argparse
import csv
import sys
from pathlib import Path


def parse_ncu_csv(path: str) -> dict[str, str]:
    """Parse an NCU details CSV into a metric-name -> value dict."""
    metrics: dict[str, str] = {}
    with open(path, newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            # NCU CSVs have varied column layouts; the metric name is
            # typically col 0 or col 3 depending on the export.  We store
            # every row keyed by the first text column that looks like a
            # metric name (contains a dot or slash).
            for i, cell in enumerate(row):
                if "." in cell or "/" in cell:
                    # value is typically the next numeric-looking column
                    for j in range(i + 1, len(row)):
                        val = row[j].strip().replace(",", "")
                        if val and (val.replace(".", "", 1).replace("-", "", 1).isdigit() or val.endswith("%")):
                            metrics[cell.strip()] = val
                            break
                    else:
                        # Fall back: store the cell right after the name
                        if i + 1 < len(row):
                            metrics[cell.strip()] = row[i + 1].strip()
                    break
    return metrics


def get(metrics: dict[str, str], *candidates: str, default: str = "n/a") -> str:
    for c in candidates:
        for key, val in metrics.items():
            if c.lower() in key.lower():
                return val
    return default


def build_summary(metrics: dict[str, str], baseline: dict[str, str] | None) -> list[str]:
    """Build summary lines."""

    def fmt(label: str, value: str, baseline_value: str | None = None) -> str:
        line = f"| {label:<40} | {value:>14} |"
        if baseline is not None:
            delta = ""
            if baseline_value and baseline_value != "n/a" and value != "n/a":
                try:
                    v = float(value.rstrip("%"))
                    b = float(baseline_value.rstrip("%"))
                    if b != 0:
                        delta = f"{((v - b) / b) * 100:+.1f}%"
                except ValueError:
                    pass
            line += f" {delta:>10} |"
        return line

    lines: list[str] = []
    lines.append("# NCU Profile Summary")
    lines.append("")

    header = f"| {'Metric':<40} | {'Value':>14} |"
    sep = f"|{'-' * 42}|{'-' * 16}|"
    if baseline is not None:
        header += f" {'Delta':>10} |"
        sep += f"{'-' * 12}|"
    lines.append(header)
    lines.append(sep)

    duration = get(metrics, "gpu__time_duration.sum", "sm__cycles_elapsed.avg")
    b_duration = get(baseline, "gpu__time_duration.sum", "sm__cycles_elapsed.avg") if baseline else None
    lines.append(fmt("Duration", duration, b_duration))

    dram_pct = get(metrics, "dram__throughput.avg.pct_of_peak_sustained")
    b_dram = get(baseline, "dram__throughput.avg.pct_of_peak_sustained") if baseline else None
    lines.append(fmt("DRAM %", dram_pct, b_dram))

    sm_pct = get(metrics, "sm__throughput.avg.pct_of_peak_sustained", "sm__pipe_tensor_op_hmma")
    b_sm = get(baseline, "sm__throughput.avg.pct_of_peak_sustained") if baseline else None
    lines.append(fmt("SM %", sm_pct, b_sm))

    occ_achieved = get(metrics, "sm__warps_active.avg.pct_of_peak_sustained", "launch__occupancy_per_register_count")
    b_occ = get(baseline, "sm__warps_active.avg.pct_of_peak_sustained") if baseline else None
    lines.append(fmt("Achieved Occupancy", occ_achieved, b_occ))

    occ_theo = get(metrics, "sm__maximum_warps_per_active_cycle", "launch__occupancy_limit")
    b_occ_t = get(baseline, "sm__maximum_warps_per_active_cycle") if baseline else None
    lines.append(fmt("Theoretical Occupancy", occ_theo, b_occ_t))

    regs = get(metrics, "launch__registers_per_thread")
    b_regs = get(baseline, "launch__registers_per_thread") if baseline else None
    lines.append(fmt("Registers / Thread", regs, b_regs))

    smem = get(metrics, "launch__shared_mem_per_block_allocated", "shared_mem_per_block")
    b_smem = get(baseline, "launch__shared_mem_per_block_allocated") if baseline else None
    lines.append(fmt("Shared Mem / Block", smem, b_smem))

    l1_hit = get(metrics, "l1tex__t_sector_hit_rate.pct", "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_hit_rate")
    b_l1 = get(baseline, "l1tex__t_sector_hit_rate.pct") if baseline else None
    lines.append(fmt("L1 Hit Rate", l1_hit, b_l1))

    l2_hit = get(metrics, "lts__t_sector_hit_rate.pct", "lts__t_sectors_hit_rate")
    b_l2 = get(baseline, "lts__t_sector_hit_rate.pct") if baseline else None
    lines.append(fmt("L2 Hit Rate", l2_hit, b_l2))

    sectors = get(metrics, "l1tex__average_t_sectors_per_request_pipe_lsu", "l1tex__t_sectors_per_request")
    b_sec = get(baseline, "l1tex__average_t_sectors_per_request_pipe_lsu") if baseline else None
    lines.append(fmt("Sectors / Request", sectors, b_sec))

    lines.append("")
    lines.append("## Top Warp Stall Reasons")
    stalls: list[tuple[str, float]] = []
    for key, val in metrics.items():
        if "smsp__warp_issue_stalled" in key.lower() or "smsp__warps_issue_stalled" in key.lower():
            try:
                stalls.append((key, float(val.rstrip("%"))))
            except ValueError:
                pass
    stalls.sort(key=lambda x: x[1], reverse=True)
    for name, pct in stalls[:3]:
        short = name.split(".")[-2] if "." in name else name
        lines.append(f"- {short}: {pct:.1f}%")
    if not stalls:
        lines.append("- (none found in CSV)")

    # NCU rule warnings (rows whose metric name contains "rule" or "warning")
    warnings = [v for k, v in metrics.items() if "rule" in k.lower() or "warning" in k.lower()]
    if warnings:
        lines.append("")
        lines.append("## NCU Rule Warnings")
        for w in warnings[:5]:
            lines.append(f"- {w}")

    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize an NCU CSV export")
    parser.add_argument("csv_path", help="Path to the NCU CSV export")
    parser.add_argument("output", help="Path to write the summary markdown")
    parser.add_argument("--baseline", default=None, help="Path to a baseline NCU CSV for delta column")
    args = parser.parse_args()

    if not Path(args.csv_path).exists():
        print(f"Error: {args.csv_path} not found", file=sys.stderr)
        sys.exit(1)

    metrics = parse_ncu_csv(args.csv_path)
    baseline = parse_ncu_csv(args.baseline) if args.baseline else None

    lines = build_summary(metrics, baseline)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.output} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
