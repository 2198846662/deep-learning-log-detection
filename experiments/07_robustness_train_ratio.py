from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import HDFSDataset, fit_numeric_stats, load_processed_npz
from src.models.fusion_model import FusionLogAnomalyModel
from src.training.metrics import best_f1_threshold, binary_classification_metrics
from src.utils.paths import CHECKPOINTS_DIR, METRICS_DIR, ensure_output_dirs
from src.utils.seed import set_seed


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def stratified_subset(
    indices: np.ndarray,
    labels: np.ndarray,
    ratio: float,
    seed: int,
) -> np.ndarray:
    if not 0 < ratio <= 1:
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")

    rng = np.random.default_rng(seed)
    selected_parts = []
    for label in (0, 1):
        label_indices = indices[labels[indices] == label]
        sample_size = max(1, int(round(len(label_indices) * ratio)))
        selected = rng.choice(label_indices, size=sample_size, replace=False)
        selected_parts.append(selected)

    selected_idx = np.concatenate(selected_parts).astype(np.int64)
    rng.shuffle(selected_idx)
    return selected_idx


def build_ratio_loaders(
    arrays: dict[str, np.ndarray],
    train_idx: np.ndarray,
    batch_size: int,
    num_workers: int,
) -> dict[str, DataLoader]:
    stats = fit_numeric_stats(arrays, train_idx)
    datasets = {
        "train": HDFSDataset(arrays, train_idx, stats),
        "val": HDFSDataset(arrays, arrays["val_idx"], stats),
        "test": HDFSDataset(arrays, arrays["test_idx"], stats),
    }

    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in tqdm(loader, desc="train", leave=False):
        batch = move_batch(batch, device)
        labels = batch["label"]

        optimizer.zero_grad(set_to_none=True)
        logits = model(
            batch["events"],
            batch["length"],
            batch["time_intervals"],
            batch["event_counts"],
            batch["latency"],
        )
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        batch_size = labels.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    return total_loss / total_samples


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    scores = []
    labels = []

    for batch in tqdm(loader, desc="eval", leave=False):
        batch = move_batch(batch, device)
        y = batch["label"]
        logits = model(
            batch["events"],
            batch["length"],
            batch["time_intervals"],
            batch["event_counts"],
            batch["latency"],
        )
        loss = criterion(logits, y)

        batch_size = y.shape[0]
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        scores.append(torch.sigmoid(logits).detach().cpu().numpy())
        labels.append(y.detach().cpu().numpy())

    return (
        total_loss / total_samples,
        np.concatenate(labels).astype(np.uint8),
        np.concatenate(scores).astype(np.float32),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def positive_class_weight(labels: np.ndarray, train_idx: np.ndarray) -> float:
    selected_labels = labels[train_idx]
    positives = float(selected_labels.sum())
    negatives = float(len(selected_labels) - positives)
    return negatives / max(positives, 1.0)


def run_one_ratio(
    args: argparse.Namespace,
    arrays: dict[str, np.ndarray],
    ratio: float,
    device: torch.device,
) -> dict[str, object]:
    ratio_seed = args.seed + int(round(ratio * 1000))
    set_seed(ratio_seed)

    train_idx = stratified_subset(arrays["train_idx"], arrays["labels"], ratio, ratio_seed)
    loaders = build_ratio_loaders(
        arrays=arrays,
        train_idx=train_idx,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = FusionLogAnomalyModel(
        num_events=args.num_events,
        embedding_dim=args.embedding_dim,
        template_hidden_dim=args.template_hidden_dim,
        time_hidden_dim=args.time_hidden_dim,
        count_hidden_dim=args.count_hidden_dim,
        fusion_hidden_dim=args.fusion_hidden_dim,
        dropout=args.dropout,
    ).to(device)

    pos_weight_value = positive_class_weight(arrays["labels"], train_idx)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight_value, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    history = []
    best_state = None
    best_epoch = 0
    best_val_f1 = -1.0
    best_threshold = 0.5
    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        val_loss, y_val, val_score = evaluate(model, loaders["val"], criterion, device)
        threshold, val_metrics = best_f1_threshold(y_val, val_score)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_threshold": threshold,
                "val_metrics": val_metrics,
            }
        )

        print(
            f"ratio={ratio:.2f} epoch={epoch} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_f1={val_metrics['f1']:.4f} "
            f"val_recall={val_metrics['recall']:.4f} threshold={threshold:.3f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_epoch = epoch
            best_threshold = threshold
            best_state = {
                "model": model.state_dict(),
                "epoch": epoch,
                "threshold": threshold,
                "val_metrics": val_metrics,
                "train_ratio": ratio,
            }

    if best_state is None:
        raise RuntimeError("No model state was captured during training.")

    model.load_state_dict(best_state["model"])
    test_loss, y_test, test_score = evaluate(model, loaders["test"], criterion, device)
    test_metrics = binary_classification_metrics(y_test, test_score, threshold=best_threshold)
    elapsed = time.perf_counter() - start_time

    ratio_tag = f"{int(round(ratio * 100)):02d}"
    checkpoint_path = CHECKPOINTS_DIR / f"fusion_train_ratio_{ratio_tag}.pt"
    torch.save(best_state, checkpoint_path)

    return {
        "experiment": "train_ratio_robustness",
        "model": "FusionLogAnomalyModel",
        "device": str(device),
        "train_ratio": ratio,
        "train_samples": int(len(train_idx)),
        "train_anomalies": int(arrays["labels"][train_idx].sum()),
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_threshold": best_threshold,
        "pos_weight": pos_weight_value,
        "parameter_count": count_parameters(model),
        "training_seconds": elapsed,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "history": history,
        "checkpoint": str(checkpoint_path),
    }


def write_outputs(results: list[dict[str, object]]) -> None:
    json_path = METRICS_DIR / "robustness_train_ratio_metrics.json"
    csv_path = METRICS_DIR / "robustness_train_ratio_metrics.csv"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = []
    for item in results:
        metrics = item["test_metrics"]
        cm = metrics["confusion_matrix"]
        rows.append(
            {
                "train_ratio": item["train_ratio"],
                "train_samples": item["train_samples"],
                "train_anomalies": item["train_anomalies"],
                "best_epoch": item["best_epoch"],
                "threshold": item["best_threshold"],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "tn": cm[0][0],
                "fp": cm[0][1],
                "fn": cm[1][0],
                "tp": cm[1][1],
                "training_seconds": item["training_seconds"],
            }
        )

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {json_path.relative_to(PROJECT_ROOT)}")
    print(f"wrote {csv_path.relative_to(PROJECT_ROOT)}")
    for row in rows:
        print(
            f"ratio={float(row['train_ratio']):.2f}: "
            f"F1={float(row['f1']):.6f}, "
            f"Recall={float(row['recall']):.6f}, "
            f"Precision={float(row['precision']):.6f}, "
            f"FP={row['fp']}, FN={row['fn']}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run train-ratio robustness experiments.")
    parser.add_argument("--processed-path", type=Path, default=None)
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-events", type=int, default=30)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--template-hidden-dim", type=int, default=128)
    parser.add_argument("--time-hidden-dim", type=int, default=64)
    parser.add_argument("--count-hidden-dim", type=int, default=64)
    parser.add_argument("--fusion-hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    ensure_output_dirs()
    args = parse_args()
    arrays = load_processed_npz(args.processed_path)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    results = []
    for ratio in args.ratios:
        results.append(run_one_ratio(args, arrays, ratio, device))

    write_outputs(results)


if __name__ == "__main__":
    main()
