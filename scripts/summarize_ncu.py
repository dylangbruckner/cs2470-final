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


def parse_raw_csv(path: str) -> tuple[dict[str, str], dict[str, str]]:
    """Parse an NCU raw-page CSV (wide format: metrics as columns).

    ncu --page raw --csv produces a wide CSV:
      Row 0: header (metric names as column headers)
      Row 1: units
      Row 2+: data rows (one per kernel invocation)

    Returns:
        raw: dict mapping metric_name -> value string (first data row only)
        units: dict mapping metric_name -> unit string
    """
    raw: dict[str, str] = {}
    units_map: dict[str, str] = {}
    with open(path, newline="") as f:
        reader = csv.reader(f)
        try:
            headers = next(reader)
        except StopIteration:
            return raw, units_map
        # Read units row
        try:
            units_row = next(reader)
        except StopIteration:
            return raw, units_map
        # Read first data row
        try:
            data = next(reader)
        except StopIteration:
            return raw, units_map
        for col_name, unit, value in zip(headers, units_row, data):
            col_name = col_name.strip().strip('"')
            unit = unit.strip().strip('"')
            value = value.strip().strip('"')
            if value:
                raw[col_name] = value
            if unit:
                units_map[col_name] = unit
    return raw, units_map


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

def _extract_fp32_from_rules(rules: list[dict[str, str]]) -> tuple[int | None, int | None]:
    """Extract fused/non-fused FP32 instruction counts from FPInstructions rule."""
    import re
    for r in rules:
        if r["rule_name"] == "FPInstructions":
            m = re.search(r"(\d+)\s+fused\s+and\s+(\d+)\s+non-fused", r["rule_desc"])
            if m:
                return int(m.group(1)), int(m.group(2))
    return None, None


def parse_shape(shape_str: str) -> dict[str, int] | None:
    """Parse a shape tag like B8_D2048_L2048_N16 into {B:8, D:2048, L:2048, N:16}."""
    import re
    m = re.findall(r"([BDLN])(\d+)", shape_str)
    if not m:
        return None
    return {k: int(v) for k, v in m}


def _raw_to_gb(raw_metrics, raw_units, metric_name):
    """Convert a raw byte metric to GB, respecting the unit from the CSV."""
    val_str = raw_metrics.get(metric_name)
    if not val_str:
        return None
    try:
        val = float(val_str)
    except ValueError:
        return None
    unit = raw_units.get(metric_name, "byte").lower()
    if "gbyte" in unit:
        return val
    elif "mbyte" in unit:
        return val / 1e3
    elif "kbyte" in unit:
        return val / 1e6
    else:  # byte
        return val / 1e9


def build_summary(
    metrics: dict[tuple[str, str], str],
    rules: list[dict[str, str]],
    baseline_metrics: dict[tuple[str, str], str] | None,
    raw_metrics: dict[str, str] | None,
    raw_units: dict[str, str] | None = None,
    shape: dict[str, int] | None = None,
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

    # Thread instructions per element (requires raw CSV + shape)
    if raw_metrics and shape:
        try:
            warp_inst = float(raw_metrics.get("smsp__inst_executed.sum", "0"))
            n_elements = shape["B"] * shape["D"] * shape["L"] * shape["N"]
            if warp_inst > 0 and n_elements > 0:
                thread_inst = warp_inst * 32
                per_elem = thread_inst / n_elements
                lines.append(fmt("Thread Inst / Element", f"{per_elem:.1f}",
                                  None))
        except (ValueError, KeyError):
            pass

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

    # Local load/store instructions (from raw CSV)
    if raw_metrics:
        local_ld = raw_metrics.get("sass__inst_executed_local_loads", "0")
        local_st = raw_metrics.get("sass__inst_executed_local_stores", "0")
        lines.append(fmt("Local Loads (inst)", local_ld, None))
        lines.append(fmt("Local Stores (inst)", local_st, None))

    # L2 -> L1 read bytes (unit varies: Mbyte or Gbyte depending on magnitude)
    if raw_metrics and raw_units:
        l2_to_l1_gb = _raw_to_gb(raw_metrics, raw_units, "l1tex__m_xbar2l1tex_read_bytes.sum")
        if l2_to_l1_gb is not None:
            lines.append(fmt("L2 -> L1 Read", f"{l2_to_l1_gb:.3f} GB", None))

    # DRAM read + write bytes and ratio to bytes model (unit varies per magnitude)
    if raw_metrics and raw_units:
        rd_gb = _raw_to_gb(raw_metrics, raw_units, "dram__bytes_read.sum")
        wr_gb = _raw_to_gb(raw_metrics, raw_units, "dram__bytes_write.sum")
        if rd_gb is not None and wr_gb is not None:
            total_gb = rd_gb + wr_gb
            lines.append(fmt("DRAM Read", f"{rd_gb:.3f} GB", None))
            lines.append(fmt("DRAM Write", f"{wr_gb:.3f} GB", None))
            lines.append(fmt("DRAM Total", f"{total_gb:.3f} GB", None))
            if shape:
                elem = 2  # bf16
                bmin = (4 * shape["B"] * shape["D"] * shape["L"] * elem +
                        2 * shape["B"] * shape["N"] * shape["L"] * elem +
                        shape["D"] * shape["N"] * 4 +
                        shape["D"] * 4)
                bmin_gb = bmin / 1e9
                ratio = total_gb / bmin_gb if bmin_gb > 0 else 0
                lines.append(fmt("DRAM / Model Bytes", f"{ratio:.2f}x ({bmin_gb:.3f} GB model)", None))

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

    # ----- Pipe Utilization (from raw CSV) -----
    lines.append("")
    lines.append("## Pipe Utilization (% of peak, elapsed)")
    if raw_metrics:
        pipe_prefix = "sm__inst_executed_pipe_"
        pipe_suffix = ".avg.pct_of_peak_sustained_elapsed"
        pipes: list[tuple[str, float]] = []
        for name, val in raw_metrics.items():
            if pipe_prefix in name and name.endswith(pipe_suffix) \
                    and not name.startswith("SM_") and not name.startswith("pmsampling"):
                pipe_name = name.replace(pipe_prefix, "").replace(pipe_suffix, "")
                try:
                    pipes.append((pipe_name, float(val)))
                except ValueError:
                    pass
        # Also check smsp fma sub-pipes
        smsp_prefix = "smsp__inst_executed_pipe_"
        for name, val in raw_metrics.items():
            if smsp_prefix in name and name.endswith(pipe_suffix) and not name.startswith("SM_"):
                pipe_name = name.replace(smsp_prefix, "").replace(pipe_suffix, "")
                # Skip if already covered by sm__ version
                if not any(p[0] == pipe_name for p in pipes):
                    try:
                        pipes.append((pipe_name + " (smsp)", float(val)))
                    except ValueError:
                        pass
        pipes.sort(key=lambda x: x[1], reverse=True)
        for pipe_name, pct in pipes[:5]:
            lines.append(f"- {pipe_name}: {pct:.2f}%")

        # Issue Slots Busy / Executed IPC
        issue_active = raw_metrics.get("sm__issue_active.avg.pct_of_peak_sustained_elapsed")
        ipc_active = raw_metrics.get("sm__inst_executed.avg.per_cycle_active")
        ipc_elapsed = raw_metrics.get("sm__inst_executed.avg.per_cycle_elapsed")
        inst_pct = raw_metrics.get("sm__inst_executed.avg.pct_of_peak_sustained_elapsed")
        if issue_active or ipc_active:
            lines.append("")
            lines.append("## Issue Slots / IPC")
            if issue_active:
                lines.append(f"- Issue Slots Busy: {float(issue_active):.2f}%")
            if inst_pct:
                lines.append(f"- Executed Inst (% of peak): {float(inst_pct):.2f}%")
            if ipc_active:
                lines.append(f"- IPC (active cycles): {float(ipc_active):.3f}")
            if ipc_elapsed:
                lines.append(f"- IPC (elapsed cycles): {float(ipc_elapsed):.3f}")
    else:
        lines.append("- (not available; re-export with --page raw --csv)")

    # ----- Instruction Mix (from raw CSV + details rules) -----
    lines.append("")
    lines.append("## Instruction Mix")
    if raw_metrics:
        elapsed_avg = 0.0
        try:
            elapsed_avg = float(raw_metrics.get("sm__cycles_elapsed.avg", "0"))
        except ValueError:
            pass
        total_warp_inst = 0.0
        try:
            total_warp_inst = float(raw_metrics.get("smsp__inst_executed.sum", "0"))
        except ValueError:
            pass

        mix: list[tuple[str, float]] = []  # (label, warp_inst_count)

        # Warp-level op counts (memory ops)
        warp_op_prefix = "smsp__sass_inst_executed_op_"
        for name, val in raw_metrics.items():
            if name.startswith(warp_op_prefix) and name.endswith(".sum"):
                op = name[len(warp_op_prefix):-len(".sum")]
                try:
                    mix.append((op, float(val)))
                except ValueError:
                    pass
        # Branch
        try:
            branch = float(raw_metrics.get("smsp__inst_executed_op_branch.sum", "0"))
            if branch > 0:
                mix.append(("branch", branch))
        except ValueError:
            pass

        # FP32 instructions: prefer authoritative counts from FPInstructions rule
        fp32_fused, fp32_nonfused = _extract_fp32_from_rules(rules)
        if fp32_fused is not None and fp32_nonfused is not None:
            mix.append(("fp32_fused (fma)", fp32_fused))
            mix.append(("fp32_nonfused (add/mul/other)", fp32_nonfused))
        elif elapsed_avg > 0:
            # Fallback: estimate from thread-level per_cycle_elapsed rates
            thread_op_suffix = ".sum.per_cycle_elapsed"
            thread_op_prefix = "smsp__sass_thread_inst_executed_op_"
            for name, val in raw_metrics.items():
                if name.startswith(thread_op_prefix) and name.endswith(thread_op_suffix):
                    op = name[len(thread_op_prefix):-len(thread_op_suffix)]
                    try:
                        rate = float(val)
                        if rate > 0:
                            total_thread = rate * elapsed_avg
                            mix.append((op + " (est)", total_thread / 32.0))
                    except ValueError:
                        pass

        accounted = sum(c for _, c in mix)
        if total_warp_inst > 0 and accounted < total_warp_inst:
            mix.append(("other (int/cvt/pred/ctrl)", total_warp_inst - accounted))

        mix.sort(key=lambda x: x[1], reverse=True)
        for op, count in mix[:8]:
            pct = count / total_warp_inst * 100 if total_warp_inst > 0 else 0
            lines.append(f"- {op}: {count:,.0f} ({pct:.1f}%)")
        if total_warp_inst > 0:
            lines.append(f"- **total warp instructions: {total_warp_inst:,.0f}**")
    else:
        lines.append("- (not available; re-export with --page raw --csv)")

    # ----- Top Warp Stall Reasons (from raw CSV) -----
    lines.append("")
    lines.append("## Top Warp Stall Reasons")
    if raw_metrics:
        # Use pcsamp stall counts (absolute), normalize to percentages
        pcsamp_prefix = "smsp__pcsamp_warps_issue_stalled_"
        stall_counts: list[tuple[str, float]] = []
        total_samples = 0.0
        for name, val in raw_metrics.items():
            if name.startswith(pcsamp_prefix) and "_not_issued" not in name:
                try:
                    count = float(val)
                    reason = name[len(pcsamp_prefix):]
                    stall_counts.append((reason, count))
                    total_samples += count
                except ValueError:
                    pass
        if stall_counts and total_samples > 0:
            stall_counts.sort(key=lambda x: x[1], reverse=True)
            for reason, count in stall_counts[:5]:
                lines.append(f"- {reason}: {count / total_samples * 100:.1f}%")
        else:
            # Fallback: ratio-based stall metrics
            ratio_prefix = "smsp__average_warps_issue_stalled_"
            ratio_suffix = "_per_issue_active.ratio"
            stall_ratios: list[tuple[str, float]] = []
            for name, val in raw_metrics.items():
                if name.startswith(ratio_prefix) and name.endswith(ratio_suffix):
                    reason = name[len(ratio_prefix):-len(ratio_suffix)]
                    try:
                        stall_ratios.append((reason, float(val)))
                    except ValueError:
                        pass
            stall_ratios.sort(key=lambda x: x[1], reverse=True)
            for reason, ratio in stall_ratios[:5]:
                lines.append(f"- {reason}: {ratio:.3f} (warps/issue)")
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
    parser.add_argument("--shape", default=None,
                        help="Shape tag e.g. B8_D2048_L2048_N16 for per-element metrics")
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

    raw_metrics = None
    raw_units = None
    if args.raw:
        if not Path(args.raw).exists():
            print(f"Error: raw CSV {args.raw} not found", file=sys.stderr)
            sys.exit(1)
        raw_metrics, raw_units = parse_raw_csv(args.raw)

    shape = parse_shape(args.shape) if args.shape else None
    lines = build_summary(metrics, rules, baseline_metrics, raw_metrics, raw_units=raw_units, shape=shape)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.output} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
