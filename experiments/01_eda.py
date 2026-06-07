import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.paths import FIGURES_DIR, METRICS_DIR, PROCESSED_DIR, ensure_output_dirs


def save_class_distribution(labels: np.ndarray, output_path: Path) -> dict:
    counts = np.bincount(labels, minlength=2)
    ratios = counts / counts.sum()

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Normal", "Anomaly"], counts, color=["#4C78A8", "#F58518"])
    ax.set_title("HDFS Class Distribution")
    ax.set_ylabel("Number of block traces")

    for bar, ratio in zip(bars, ratios):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(bar.get_height()):,}\n{ratio:.2%}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    return {
        "normal": int(counts[0]),
        "anomaly": int(counts[1]),
        "normal_ratio": float(ratios[0]),
        "anomaly_ratio": float(ratios[1]),
    }


def save_sequence_length_distribution(lengths: np.ndarray, output_path: Path) -> dict:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(lengths, bins=60, color="#4C78A8", ax=ax)
    ax.axvline(np.percentile(lengths, 95), color="#E45756", linestyle="--", label="P95")
    ax.axvline(np.percentile(lengths, 99), color="#72B7B2", linestyle="--", label="P99")
    ax.set_title("Original Sequence Length Distribution")
    ax.set_xlabel("Events per block trace")
    ax.set_ylabel("Number of traces")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    return {
        "min": int(lengths.min()),
        "max": int(lengths.max()),
        "mean": float(lengths.mean()),
        "p50": float(np.percentile(lengths, 50)),
        "p95": float(np.percentile(lengths, 95)),
        "p99": float(np.percentile(lengths, 99)),
    }


def save_event_frequency(event_counts: np.ndarray, output_path: Path) -> dict:
    totals = event_counts.sum(axis=0)
    event_ids = np.arange(1, event_counts.shape[1] + 1)
    order = np.argsort(totals)[::-1]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar([f"E{i}" for i in event_ids[order]], totals[order], color="#54A24B")
    ax.set_title("Event Template Frequency")
    ax.set_xlabel("Event template")
    ax.set_ylabel("Total occurrences")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    top_events = [
        {"event": f"E{int(event_ids[idx])}", "count": int(totals[idx])}
        for idx in order[:10]
    ]
    return {
        "total_events": int(totals.sum()),
        "top_events": top_events,
    }


def save_latency_distribution(latency: np.ndarray, output_path: Path) -> dict:
    log_latency = np.log1p(latency)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(log_latency, bins=80, color="#B279A2", ax=ax)
    ax.set_title("Latency Distribution")
    ax.set_xlabel("log1p(latency)")
    ax.set_ylabel("Number of traces")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    return {
        "min": float(latency.min()),
        "max": float(latency.max()),
        "mean": float(latency.mean()),
        "p50": float(np.percentile(latency, 50)),
        "p95": float(np.percentile(latency, 95)),
        "p99": float(np.percentile(latency, 99)),
    }


def save_time_interval_distribution(
    time_intervals: np.ndarray,
    sequence_lengths: np.ndarray,
    output_path: Path,
    max_points: int = 500_000,
    seed: int = 42,
) -> dict:
    mask = np.arange(time_intervals.shape[1])[None, :] < sequence_lengths[:, None]
    values = time_intervals[mask]
    nonzero = values[values > 0]

    rng = np.random.default_rng(seed)
    plot_values = nonzero
    if len(plot_values) > max_points:
        plot_values = rng.choice(plot_values, size=max_points, replace=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(np.log1p(plot_values), bins=80, color="#F2CF5B", ax=ax)
    ax.set_title("Non-zero Time Interval Distribution")
    ax.set_xlabel("log1p(time interval)")
    ax.set_ylabel("Number of intervals")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    return {
        "num_valid_intervals": int(values.size),
        "num_nonzero_intervals": int(nonzero.size),
        "zero_ratio_in_valid_positions": float((values == 0).mean()),
        "nonzero_min": float(nonzero.min()) if nonzero.size else 0.0,
        "nonzero_max": float(nonzero.max()) if nonzero.size else 0.0,
        "nonzero_mean": float(nonzero.mean()) if nonzero.size else 0.0,
        "nonzero_p50": float(np.percentile(nonzero, 50)) if nonzero.size else 0.0,
        "nonzero_p95": float(np.percentile(nonzero, 95)) if nonzero.size else 0.0,
        "nonzero_p99": float(np.percentile(nonzero, 99)) if nonzero.size else 0.0,
    }


def run(processed_path: Path, seed: int) -> None:
    ensure_output_dirs()
    sns.set_theme(style="whitegrid")

    data = np.load(processed_path)
    labels = data["labels"]
    event_counts = data["event_counts"]
    latency = data["latency"]
    time_intervals = data["time_intervals"]
    sequence_lengths = data["sequence_lengths"]
    original_lengths = data["original_sequence_lengths"]

    summary = {
        "class_distribution": save_class_distribution(
            labels, FIGURES_DIR / "class_distribution.png"
        ),
        "sequence_length": save_sequence_length_distribution(
            original_lengths, FIGURES_DIR / "sequence_length_distribution.png"
        ),
        "event_frequency": save_event_frequency(
            event_counts, FIGURES_DIR / "event_frequency.png"
        ),
        "latency": save_latency_distribution(
            latency, FIGURES_DIR / "latency_distribution.png"
        ),
        "time_interval": save_time_interval_distribution(
            time_intervals,
            sequence_lengths,
            FIGURES_DIR / "time_interval_distribution.png",
            seed=seed,
        ),
    }

    (METRICS_DIR / "eda_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate HDFS EDA figures.")
    parser.add_argument(
        "--processed-path",
        type=Path,
        default=PROCESSED_DIR / "hdfs_processed.npz",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.processed_path, args.seed)


if __name__ == "__main__":
    main()
