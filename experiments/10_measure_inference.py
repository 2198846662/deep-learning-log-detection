from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import build_dataloaders
from src.models.fusion_model import FusionLogAnomalyModel
from src.utils.paths import CHECKPOINTS_DIR, METRICS_DIR, ensure_output_dirs


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    ensure_output_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    loaders, _ = build_dataloaders(
        processed_path=args.processed_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    checkpoint_path = args.checkpoint or CHECKPOINTS_DIR / "fusion_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = checkpoint.get("model_config", {})
    model = FusionLogAnomalyModel(**model_config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    test_loader = loaders["test"]
    batches = list(test_loader)

    for batch in batches[: args.warmup_batches]:
        batch = move_batch(batch, device)
        _ = model(
            batch["events"],
            batch["length"],
            batch["time_intervals"],
            batch["event_counts"],
            batch["latency"],
        )

    synchronize(device)
    start = time.perf_counter()
    sample_count = 0
    batch_count = 0

    for batch in batches:
        batch = move_batch(batch, device)
        _ = model(
            batch["events"],
            batch["length"],
            batch["time_intervals"],
            batch["event_counts"],
            batch["latency"],
        )
        sample_count += int(batch["label"].shape[0])
        batch_count += 1

    synchronize(device)
    elapsed = time.perf_counter() - start
    result = {
        "model": "FusionLogAnomalyModel",
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "batch_size": args.batch_size,
        "warmup_batches": args.warmup_batches,
        "test_samples": sample_count,
        "test_batches": batch_count,
        "total_inference_seconds": elapsed,
        "samples_per_second": sample_count / elapsed,
        "milliseconds_per_trace": elapsed * 1000.0 / sample_count,
    }

    output_path = METRICS_DIR / "inference_speed.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure fusion model inference speed.")
    parser.add_argument("--processed-path", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--warmup-batches", type=int, default=5)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
