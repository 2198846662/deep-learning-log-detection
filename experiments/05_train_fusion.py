import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import build_dataloaders, load_processed_npz
from src.models.fusion_model import FusionLogAnomalyModel
from src.training.metrics import best_f1_threshold, binary_classification_metrics
from src.utils.paths import CHECKPOINTS_DIR, METRICS_DIR, ensure_output_dirs
from src.utils.seed import set_seed


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def train_one_epoch(
    model: nn.Module,
    loader,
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
    loader,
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


def positive_class_weight(processed_path: Path | None = None) -> float:
    arrays = load_processed_npz(processed_path)
    labels = arrays["labels"][arrays["train_idx"]]
    positives = float(labels.sum())
    negatives = float(len(labels) - labels.sum())
    return negatives / max(positives, 1.0)


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def run(args: argparse.Namespace) -> None:
    ensure_output_dirs()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    loaders, _ = build_dataloaders(
        processed_path=args.processed_path,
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
        use_time=not args.no_time,
        use_count=not args.no_count,
        use_latency=not args.no_latency,
    ).to(device)

    pos_weight_value = positive_class_weight(args.processed_path)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight_value, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    history = []
    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0
    best_threshold = 0.5
    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer, device)
        val_loss, y_val, val_score = evaluate(model, loaders["val"], criterion, device)
        threshold, val_metrics = best_f1_threshold(y_val, val_score)
        val_metrics_at_05 = binary_classification_metrics(y_val, val_score, threshold=0.5)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_threshold": threshold,
                "val_metrics": val_metrics,
                "val_metrics_at_0_5": val_metrics_at_05,
            }
        )

        print(
            f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_f1={val_metrics['f1']:.4f} val_recall={val_metrics['recall']:.4f} "
            f"threshold={threshold:.3f}"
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
                "model_config": {
                    "num_events": args.num_events,
                    "embedding_dim": args.embedding_dim,
                    "template_hidden_dim": args.template_hidden_dim,
                    "time_hidden_dim": args.time_hidden_dim,
                    "count_hidden_dim": args.count_hidden_dim,
                    "fusion_hidden_dim": args.fusion_hidden_dim,
                    "dropout": args.dropout,
                    "use_time": not args.no_time,
                    "use_count": not args.no_count,
                    "use_latency": not args.no_latency,
                },
            }

    if best_state is None:
        raise RuntimeError("No model state was captured during training.")

    model.load_state_dict(best_state["model"])
    test_loss, y_test, test_score = evaluate(model, loaders["test"], criterion, device)
    test_metrics = binary_classification_metrics(y_test, test_score, threshold=best_threshold)
    test_metrics_at_05 = binary_classification_metrics(y_test, test_score, threshold=0.5)

    elapsed = time.perf_counter() - start_time
    checkpoint_path = CHECKPOINTS_DIR / f"{args.run_name}.pt"
    torch.save(best_state, checkpoint_path)

    result = {
        "model": "FusionLogAnomalyModel",
        "device": str(device),
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_threshold": best_threshold,
        "pos_weight": pos_weight_value,
        "parameter_count": count_parameters(model),
        "training_seconds": elapsed,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "test_metrics_at_0_5": test_metrics_at_05,
        "history": history,
        "checkpoint": str(checkpoint_path),
    }

    output_path = METRICS_DIR / f"{args.run_name}_metrics.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ["best_epoch", "best_threshold", "test_metrics"]}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fusion anomaly detection model.")
    parser.add_argument("--processed-path", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-events", type=int, default=30)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--template-hidden-dim", type=int, default=128)
    parser.add_argument("--time-hidden-dim", type=int, default=64)
    parser.add_argument("--count-hidden-dim", type=int, default=64)
    parser.add_argument("--fusion-hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--no-time", action="store_true", help="Disable the time-interval CNN branch.")
    parser.add_argument("--no-count", action="store_true", help="Disable the event-count MLP branch.")
    parser.add_argument("--no-latency", action="store_true", help="Disable the latency scalar feature.")
    parser.add_argument("--run-name", type=str, default="fusion_model")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
