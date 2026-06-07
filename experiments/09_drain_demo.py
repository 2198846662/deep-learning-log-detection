from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.paths import METRICS_DIR, RAW_LOG_PATH, ensure_output_dirs


LINE_PATTERN = re.compile(
    r"^(?P<date>\d{6})\s+"
    r"(?P<time>\d{6})\s+"
    r"(?P<pid>\d+)\s+"
    r"(?P<level>[A-Z]+)\s+"
    r"(?P<component>[^:]+):\s+"
    r"(?P<content>.*)$"
)


def parse_hdfs_line(line: str) -> dict[str, str] | None:
    match = LINE_PATTERN.match(line.strip())
    if not match:
        return None
    return match.groupdict()


def build_template_miner() -> TemplateMiner:
    config = TemplateMinerConfig()
    config.drain_depth = 5
    config.drain_sim_th = 0.4
    config.parametrize_numeric_tokens = True
    config.masking_instructions = [
        MaskingInstruction(r"blk_-?\d+", "BLOCK"),
        MaskingInstruction(r"/?\d{1,3}(?:\.\d{1,3}){3}:\d+", "IP_PORT"),
        MaskingInstruction(r"job_\d+_\d+", "JOB"),
    ]
    return TemplateMiner(config=config)


def run_demo(raw_log: Path, max_lines: int) -> dict[str, object]:
    miner = build_template_miner()
    parsed_lines = 0
    skipped_lines = 0

    with raw_log.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, start=1):
            if line_no > max_lines:
                break

            parsed = parse_hdfs_line(line)
            if parsed is None:
                skipped_lines += 1
                continue

            parsed_lines += 1
            miner.add_log_message(parsed["content"])

    clusters = sorted(
        miner.drain.clusters,
        key=lambda cluster: cluster.size,
        reverse=True,
    )

    templates = [
        {
            "cluster_id": int(cluster.cluster_id),
            "size": int(cluster.size),
            "template": cluster.get_template(),
        }
        for cluster in clusters
    ]

    return {
        "raw_log": str(raw_log),
        "max_lines": max_lines,
        "parsed_lines": parsed_lines,
        "skipped_lines": skipped_lines,
        "cluster_count": len(templates),
        "top_templates": templates[:20],
        "all_templates": templates,
    }


def write_outputs(result: dict[str, object]) -> None:
    ensure_output_dirs()
    summary_path = METRICS_DIR / "drain_demo_summary.json"
    templates_path = METRICS_DIR / "drain_demo_templates.csv"

    summary = {key: value for key, value in result.items() if key != "all_templates"}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    templates = result["all_templates"]
    with templates_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["cluster_id", "size", "template"])
        writer.writeheader()
        writer.writerows(templates)

    print(f"wrote {summary_path.relative_to(PROJECT_ROOT)}")
    print(f"wrote {templates_path.relative_to(PROJECT_ROOT)}")
    print(
        json.dumps(
            {
                "parsed_lines": result["parsed_lines"],
                "cluster_count": result["cluster_count"],
                "top_templates": result["top_templates"][:5],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Drain3 parsing demo on raw HDFS logs.")
    parser.add_argument("--raw-log", type=Path, default=RAW_LOG_PATH)
    parser.add_argument("--max-lines", type=int, default=20000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_demo(raw_log=args.raw_log, max_lines=args.max_lines)
    write_outputs(result)


if __name__ == "__main__":
    main()
