from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "outputs" / "metrics"

RESULT_FILES = [
    ("Frequency MLP", "frequency_mlp_metrics.json", "event counts"),
    ("Manual RNN", "manual_rnn_metrics.json", "template sequence"),
    ("LSTM Baseline", "lstm_baseline_metrics.json", "template sequence"),
    ("Fusion Model", "fusion_model_metrics.json", "template + time + counts + latency"),
    ("Fusion no time/latency", "fusion_no_time_metrics.json", "template + counts"),
    ("Fusion no count", "fusion_no_count_metrics.json", "template + time + latency"),
]


def load_row(model_name: str, file_name: str, features: str) -> dict[str, object]:
    path = METRICS_DIR / file_name
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    test = payload["test_metrics"]
    cm = test["confusion_matrix"]
    return {
        "model": model_name,
        "features": features,
        "best_epoch": payload.get("best_epoch"),
        "threshold": test.get("threshold"),
        "accuracy": test.get("accuracy"),
        "precision": test.get("precision"),
        "recall": test.get("recall"),
        "f1": test.get("f1"),
        "roc_auc": test.get("roc_auc"),
        "pr_auc": test.get("pr_auc"),
        "tn": cm[0][0],
        "fp": cm[0][1],
        "fn": cm[1][0],
        "tp": cm[1][1],
        "parameter_count": payload.get("parameter_count"),
        "training_seconds": payload.get("training_seconds"),
        "metrics_file": file_name,
    }


def main() -> None:
    rows = [load_row(*spec) for spec in RESULT_FILES]
    rows = sorted(rows, key=lambda row: float(row["f1"]), reverse=True)

    json_path = METRICS_DIR / "model_comparison.json"
    csv_path = METRICS_DIR / "model_comparison.csv"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {json_path.relative_to(ROOT)}")
    print(f"wrote {csv_path.relative_to(ROOT)}")
    for row in rows:
        print(
            f"{row['model']}: "
            f"F1={float(row['f1']):.6f}, "
            f"Recall={float(row['recall']):.6f}, "
            f"Precision={float(row['precision']):.6f}, "
            f"FP={row['fp']}, FN={row['fn']}"
        )


if __name__ == "__main__":
    main()
