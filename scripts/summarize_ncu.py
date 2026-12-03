#!/usr/bin/env python3
"""Read an NCU CSV export (ncu 2025.3 --page details --csv) and write a compact summary.

Also accepts --raw <raw_csv> for stall-reason breakdown (--page raw --csv).

Usage:
    python scripts/summarize_ncu.py <ncu_csv> <output_md> [--baseline <baseline_csv>] [--raw <raw_csv>]
"""

import argparse
import csv
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Parser for ncu 2025.3 CSV (--page details --csv)
# Columns: ID, Process ID, Process Name, Host Name, Kernel Name, Context,
#          Stream, Block Size, Grid Size, Device, CC, Section Name,
#          Metric Name, Metric Unit, Metric Value, Rule Name, Rule Type,
#          Rule Description, Estimated Speedup Type, Estimated Speedup
# ---------------------------------------------------------------------------

def parse_ncu_csv(path: str) -> tuple[dict[tuple[str, str], str], list[dict[str, str]]]:
    """Parse an NCU details-page CSV.

    Returns:
        metrics: dict mapping (section_name, metric_name) -> metric_value
        rules:   list of dicts with keys rule_name, rule_type, rule_desc,
                 speedup_type, speedup, section
    """
    metrics: dict[tuple[str, str], str] = {}
    rules: list[dict[str, str]] = []

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return metrics, rules
        for row in reader:
            section = row.get("Section Name", "").strip()
            name = row.get("Metric Name", "").strip()
            value = row.get("Metric Value", "").strip()
            unit = row.get("Metric Unit", "").strip()
            rule_name = row.get("Rule Name", "").strip()

            if name and value:
                # Store with unit appended for context
                display = f"{value} {unit}".strip() if unit else value
                metrics[(section, name)] = display
                # Also store bare numeric value for computation
                metrics[("_bare", f"{section}::{name}")] = value

            if rule_name:
                rules.append({
                    "section": section,
                    "rule_name": rule_name,
                    "rule_type": row.get("Rule Type", "").strip(),
                    "rule_desc": row.get("Rule Description", "").strip(),
                    "speedup_type": row.get("Estimated Speedup Type", "").strip(),
                    "speedup": row.get("Estimated Speedup", "").strip(),
                })

    return metrics, rules


def parse_raw_csv(path: str) -> dict[str, str]:
    """Parse an NCU raw-page CSV for stall metrics.

    Raw CSV has the same column layout but includes internal metric names
    like smsp__warps_issue_stalled_* in the Metric Name column.
    """
    stalls: dict[str, str] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return stalls
        for row in reader:
            name = row.get("Metric Name", "").strip()
            value = row.get("Metric Value", "").strip()
            if "stall" in name.lower() and "pct" in name.lower():
                stalls[name] = value
            elif "warp_issue_stalled" in name.lower() or "warps_issue_stalled" in name.lower():
                stalls[name] = value
    return stalls


# ---------------------------------------------------------------------------
# Metric lookup helpers
# ---------------------------------------------------------------------------

def get_metric(
    metrics: dict[tuple[str, str], str],
    section: str,
    name: str,
) -> str | None:
    """Exact lookup by (section, metric_name)."""
    return metrics.get((section, name))


def get_bare(
    metrics: dict[tuple[str, str], str],
    section: str,
    name: str,
) -> str | None:
    """Get bare numeric value (no unit)."""
    return metrics.get(("_bare", f"{section}::{name}"))


def require(value: str | None, label: str) -> str:
    """Fail loudly if a required field is missing."""
    if value is None:
        print(f"FATAL: required metric '{label}' not found in CSV", file=sys.stderr)
        sys.exit(1)
    return value


# ---------------------------------------------------------------------------
# Summary builder
# ---------------------------------------------------------------------------

def build_summary(
    metrics: dict[tuple[str, str], str],
    rules: list[dict[str, str]],
    baseline_metrics: dict[tuple[str, str], str] | None,
    stalls: dict[str, str] | None,
) -> list[str]:
    """Build summary lines."""

    def fmt(label: str, value: str, baseline_value: str | None = None) -> str:
        line = f"| {label:<40} | {value:>20} |"
        if baseline_metrics is not None:
            delta = ""
            if baseline_value and value:
                try:
                    v = float(value.split()[0].rstrip("%").replace(",", ""))
                    b = float(baseline_value.split()[0].rstrip("%").replace(",", ""))
                    if b != 0:
                        delta = f"{((v - b) / b) * 100:+.1f}%"
                except ValueError:
                    pass
            line += f" {delta:>10} |"
        return line

    def m(section: str, name: str) -> str | None:
        return get_metric(metrics, section, name)

    def bm(section: str, name: str) -> str | None:
        if baseline_metrics is None:
            return None
        return get_metric(baseline_metrics, section, name)

    SOL = "GPU Speed Of Light Throughput"
    MEM = "Memory Workload Analysis"
    LAUNCH = "Launch Statistics"
    OCC = "Occupancy"
    SCHED = "Scheduler Statistics"

    lines: list[str] = []
    lines.append("# NCU Profile Summary")
    lines.append("")

    header = f"| {'Metric':<40} | {'Value':>20} |"
    sep = f"|{'-' * 42}|{'-' * 22}|"
    if baseline_metrics is not None:
        header += f" {'Delta':>10} |"
        sep += f"{'-' * 12}|"
    lines.append(header)
    lines.append(sep)

    # Duration
    duration = require(m(SOL, "Duration"), "Duration")
    lines.append(fmt("Duration", duration, bm(SOL, "Duration")))

    # DRAM Throughput %
    dram_pct = require(m(SOL, "DRAM Throughput"), "DRAM Throughput")
    lines.append(fmt("DRAM Throughput", dram_pct, bm(SOL, "DRAM Throughput")))

    # Memory Throughput % (L1/TEX dominated)
    mem_pct = require(m(SOL, "Memory Throughput"), "Memory Throughput")
    lines.append(fmt("Memory Throughput (SOL)", mem_pct, bm(SOL, "Memory Throughput")))

    # SM Throughput %
    sm_pct = require(m(SOL, "Compute (SM) Throughput"), "Compute (SM) Throughput")
    lines.append(fmt("SM Throughput", sm_pct, bm(SOL, "Compute (SM) Throughput")))

    # L1/TEX Cache Throughput %
    l1_tput = m(SOL, "L1/TEX Cache Throughput")
    if l1_tput:
        lines.append(fmt("L1/TEX Cache Throughput", l1_tput, bm(SOL, "L1/TEX Cache Throughput")))

    # Achieved / Theoretical Occupancy
    occ_achieved = require(m(OCC, "Achieved Occupancy"), "Achieved Occupancy")
    lines.append(fmt("Achieved Occupancy", occ_achieved, bm(OCC, "Achieved Occupancy")))

    occ_theo = require(m(OCC, "Theoretical Occupancy"), "Theoretical Occupancy")
    lines.append(fmt("Theoretical Occupancy", occ_theo, bm(OCC, "Theoretical Occupancy")))

    # Registers / Thread
    regs = require(m(LAUNCH, "Registers Per Thread"), "Registers Per Thread")
    lines.append(fmt("Registers / Thread", regs, bm(LAUNCH, "Registers Per Thread")))

    # Shared Memory / Block (static + dynamic + driver)
    smem_static = m(LAUNCH, "Static Shared Memory Per Block")
    smem_dynamic = m(LAUNCH, "Dynamic Shared Memory Per Block")
    smem_driver = m(LAUNCH, "Driver Shared Memory Per Block")
    # Sum meaningful parts; filter out "0" and "0 byte/block"
    smem_parts = []
    for label, val in [("static", smem_static), ("dynamic", smem_dynamic), ("driver", smem_driver)]:
        if val and not val.startswith("0"):
            smem_parts.append(f"{val} ({label})")
    smem_display = ", ".join(smem_parts) if smem_parts else "0"
    lines.append(fmt("Shared Mem / Block", smem_display,
                      bm(LAUNCH, "Static Shared Memory Per Block")))

    # L1 Hit Rate
    l1_hit = require(m(MEM, "L1/TEX Hit Rate"), "L1/TEX Hit Rate")
    lines.append(fmt("L1 Hit Rate", l1_hit, bm(MEM, "L1/TEX Hit Rate")))

    # L2 Hit Rate
    l2_hit = require(m(MEM, "L2 Hit Rate"), "L2 Hit Rate")
    lines.append(fmt("L2 Hit Rate", l2_hit, bm(MEM, "L2 Hit Rate")))

    # Mem Busy and Max Bandwidth (proxy for coalescing efficiency)
    mem_busy = m(MEM, "Mem Busy")
    max_bw = m(MEM, "Max Bandwidth")
    mem_tput = m(MEM, "Memory Throughput")
    if mem_busy:
        lines.append(fmt("Mem Busy", mem_busy, bm(MEM, "Mem Busy")))
    if max_bw:
        lines.append(fmt("Max Bandwidth", max_bw, bm(MEM, "Max Bandwidth")))
    if mem_tput:
        lines.append(fmt("Memory Throughput (abs)", mem_tput, bm(MEM, "Memory Throughput")))

    # Spilling
    spill = m(MEM, "Local Memory Spilling Requests")
    if spill:
        lines.append(fmt("Spill Requests", spill, bm(MEM, "Local Memory Spilling Requests")))

    # Scheduler stats
    active_warps = m(SCHED, "Active Warps Per Scheduler")
    eligible_warps = m(SCHED, "Eligible Warps Per Scheduler")
    if active_warps:
        lines.append(fmt("Active Warps / Scheduler", active_warps, bm(SCHED, "Active Warps Per Scheduler")))
    if eligible_warps:
        lines.append(fmt("Eligible Warps / Scheduler", eligible_warps, bm(SCHED, "Eligible Warps Per Scheduler")))

    # Grid/Block info
    grid = m(LAUNCH, "Grid Size")
    block = m(LAUNCH, "Block Size")
    sms = m(LAUNCH, "# SMs")
    waves = m(LAUNCH, "Waves Per SM")
    if grid:
        lines.append(fmt("Grid Size", grid, bm(LAUNCH, "Grid Size")))
    if block:
        lines.append(fmt("Block Size", block, bm(LAUNCH, "Block Size")))
    if sms:
        lines.append(fmt("# SMs", sms, bm(LAUNCH, "# SMs")))
    if waves:
        lines.append(fmt("Waves Per SM", waves, bm(LAUNCH, "Waves Per SM")))

    # ----- Top Warp Stall Reasons (from raw CSV) -----
    lines.append("")
    lines.append("## Top Warp Stall Reasons")
    if stalls:
        ranked: list[tuple[str, float]] = []
        for name, val in stalls.items():
            try:
                ranked.append((name, float(val.rstrip("%").replace(",", ""))))
            except ValueError:
                pass
        ranked.sort(key=lambda x: x[1], reverse=True)
        for name, pct in ranked[:5]:
            # Extract short stall reason from metric name
            # e.g. smsp__warps_issue_stalled_long_scoreboard_per_warp_active.pct -> long_scoreboard
            short = name
            for prefix in ("smsp__warps_issue_stalled_", "smsp__warp_issue_stalled_"):
                if prefix in name:
                    short = name.split(prefix)[-1].split("_per_")[0].split(".")[0]
                    break
            lines.append(f"- {short}: {pct:.1f}%")
    else:
        lines.append("- (not available; re-export with --page raw --csv to get stall breakdown)")

    # ----- NCU Rule Warnings -----
    if rules:
        lines.append("")
        lines.append("## NCU Rule Warnings")
        for r in rules:
            desc = r["rule_desc"]
            if not desc:
                continue
            # Truncate long descriptions to first sentence
            first_sentence = desc.split(". ")[0] + "."
            speedup = ""
            if r["speedup"] and r["speedup"] not in ("", "INF"):
                speedup = f" (est. {r['speedup_type']} speedup: {r['speedup']}%)"
            elif r["speedup_type"]:
                speedup = f" [{r['speedup_type']}]"
            lines.append(f"- **{r['rule_name']}** ({r['section']}): {first_sentence}{speedup}")

    return lines


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize an NCU CSV export (ncu 2025.3)")
    parser.add_argument("csv_path", help="Path to the NCU --page details --csv export")
    parser.add_argument("output", help="Path to write the summary markdown")
    parser.add_argument("--baseline", default=None, help="Baseline details CSV for delta column")
    parser.add_argument("--raw", default=None, help="Raw-page CSV (--page raw --csv) for stall reasons")
    args = parser.parse_args()

    if not Path(args.csv_path).exists():
        print(f"Error: {args.csv_path} not found", file=sys.stderr)
        sys.exit(1)

    metrics, rules = parse_ncu_csv(args.csv_path)
    if not metrics:
        print(f"Error: no metrics parsed from {args.csv_path} — is this an ncu --page details --csv?", file=sys.stderr)
        sys.exit(1)

    baseline_metrics = None
    if args.baseline:
        if not Path(args.baseline).exists():
            print(f"Error: baseline {args.baseline} not found", file=sys.stderr)
            sys.exit(1)
        baseline_metrics, _ = parse_ncu_csv(args.baseline)

    stalls = None
    if args.raw:
        if not Path(args.raw).exists():
            print(f"Error: raw CSV {args.raw} not found", file=sys.stderr)
            sys.exit(1)
        stalls = parse_raw_csv(args.raw)

    lines = build_summary(metrics, rules, baseline_metrics, stalls)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.output} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
