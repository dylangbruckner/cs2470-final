#!/usr/bin/env python3
"""Search past experiments and decisions.

Per PLAN.md §8.4: query results/experiments.jsonl and results/DECISIONS.md
for past experiments by tags, text keywords, or GPU model.

Usage:
    python scripts/tried.py --tags scan_v003,occupancy --text "register pressure" --gpu L4
"""

import argparse
import json
import re
import sys
from pathlib import Path

EXPERIMENTS_PATH = Path("results/experiments.jsonl")
DECISIONS_PATH = Path("results/DECISIONS.md")


def search_experiments(tags: list[str] | None, text: str | None, gpu: str | None) -> list[dict]:
    """Search experiments.jsonl for matching entries."""
    if not EXPERIMENTS_PATH.exists():
        return []

    matches = []
    with open(EXPERIMENTS_PATH) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                print(f"Warning: invalid JSON on line {line_num}", file=sys.stderr)
                continue

            # Filter by tags
            if tags:
                entry_tags = set(entry.get("tags", []))
                if isinstance(entry.get("tags"), str):
                    entry_tags = {entry["tags"]}
                if not any(t in entry_tags for t in tags):
                    # Also check if tag appears anywhere in the entry text
                    entry_str = json.dumps(entry).lower()
                    if not any(t.lower() in entry_str for t in tags):
                        continue

            # Filter by text keywords
            if text:
                entry_str = json.dumps(entry).lower()
                keywords = text.lower().split()
                if not all(kw in entry_str for kw in keywords):
                    continue

            # Filter by GPU model
            if gpu:
                entry_gpu = str(entry.get("target_gpu", entry.get("gpu", ""))).lower()
                if gpu.lower() not in entry_gpu:
                    # Also check in the full entry
                    entry_str = json.dumps(entry).lower()
                    if gpu.lower() not in entry_str:
                        continue

            matches.append(entry)
    return matches


def search_decisions(tags: list[str] | None, text: str | None, gpu: str | None) -> list[str]:
    """Search DECISIONS.md for matching sections."""
    if not DECISIONS_PATH.exists():
        return []

    content = DECISIONS_PATH.read_text()
    # Split on headings
    sections = re.split(r"(?=^#{1,3}\s)", content, flags=re.MULTILINE)

    matches = []
    for section in sections:
        section = section.strip()
        if not section:
            continue

        section_lower = section.lower()
        matched = True

        if tags:
            if not any(t.lower() in section_lower for t in tags):
                matched = False

        if text and matched:
            keywords = text.lower().split()
            if not all(kw in section_lower for kw in keywords):
                matched = False

        if gpu and matched:
            if gpu.lower() not in section_lower:
                matched = False

        if matched:
            matches.append(section)

    return matches


def print_experiment(exp: dict) -> None:
    """Print a single experiment entry."""
    exp_id = exp.get("exp_id", "?")
    verdict = exp.get("verdict", exp.get("status", "?"))
    lesson = exp.get("lesson", exp.get("notes", ""))
    target_gpu = exp.get("target_gpu", exp.get("gpu", "?"))
    tags = exp.get("tags", [])
    if isinstance(tags, list):
        tags = ", ".join(tags)

    metrics = {}
    for key in ("speedup", "median_us", "pct_measured_bw", "max_abs_err"):
        if key in exp:
            metrics[key] = exp[key]

    print(f"  [{exp_id}] verdict={verdict}  gpu={target_gpu}  tags={tags}")
    if metrics:
        print(f"    metrics: {metrics}")
    if lesson:
        print(f"    lesson: {lesson}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Search past experiments and decisions")
    parser.add_argument("--tags", default=None, help="Comma-separated tags to search for")
    parser.add_argument("--text", default=None, help="Free-text keywords to search for")
    parser.add_argument("--gpu", default=None, help="GPU model to filter by (e.g. L4, A10G)")
    args = parser.parse_args()

    tags = [t.strip() for t in args.tags.split(",")] if args.tags else None

    # Search experiments.jsonl
    exp_matches = search_experiments(tags, args.text, args.gpu)
    if exp_matches:
        print(f"=== Experiments ({len(exp_matches)} matches) ===")
        for exp in exp_matches:
            print_experiment(exp)
        print()
    elif EXPERIMENTS_PATH.exists():
        print("No matching experiments found in experiments.jsonl")
        print()

    # Search DECISIONS.md
    dec_matches = search_decisions(tags, args.text, args.gpu)
    if dec_matches:
        print(f"=== Decisions ({len(dec_matches)} matching sections) ===")
        for section in dec_matches:
            # Print first 5 lines of each section
            lines = section.split("\n")
            for line in lines[:5]:
                print(f"  {line}")
            if len(lines) > 5:
                print(f"  ... ({len(lines) - 5} more lines)")
            print()
    elif DECISIONS_PATH.exists():
        print("No matching sections found in DECISIONS.md")

    if not exp_matches and not dec_matches:
        print("No results found.")
        sys.exit(1)


if __name__ == "__main__":
    main()
