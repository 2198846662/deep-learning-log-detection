from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.utils.paths import PROCESSED_DIR


SplitName = Literal["train", "val", "test"]


@dataclass(frozen=True)
class NumericStats:
    count_mean: np.ndarray
    count_std: np.ndarray
    latency_mean: float
    latency_std: float


def _safe_std(values: np.ndarray, axis=None) -> np.ndarray:
    std = values.std(axis=axis)
    return np.where(std < 1e-6, 1.0, std)


def load_processed_npz(path: Path | str | None = None) -> dict[str, np.ndarray]:
    """Load preprocessed HDFS arrays into memory."""
    npz_path = Path(path) if path is not None else PROCESSED_DIR / "hdfs_processed.npz"
    with np.load(npz_path) as data:
        return {key: data[key] for key in data.files}


def fit_numeric_stats(arrays: dict[str, np.ndarray], indices: np.ndarray) -> NumericStats:
    """Fit normalization statistics on the training split only."""
    train_counts = np.log1p(arrays["event_counts"][indices]).astype(np.float32)
    train_latency = np.log1p(arrays["latency"][indices]).astype(np.float32)

    return NumericStats(
        count_mean=train_counts.mean(axis=0),
        count_std=_safe_std(train_counts, axis=0),
        latency_mean=float(train_latency.mean()),
        latency_std=float(_safe_std(train_latency)),
    )


class HDFSDataset(Dataset):
    """PyTorch dataset for preprocessed HDFS block traces."""

    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        indices: np.ndarray,
        stats: NumericStats,
        include_block_id: bool = False,
    ) -> None:
        self.arrays = arrays
        self.indices = indices.astype(np.int64)
        self.stats = stats
        self.include_block_id = include_block_id

    def __len__(self) -> int:
        return int(self.indices.shape[0])

    def __getitem__(self, item: int) -> dict[str, torch.Tensor] | dict:
        idx = int(self.indices[item])

        event_counts = np.log1p(self.arrays["event_counts"][idx]).astype(np.float32)
        event_counts = (event_counts - self.stats.count_mean) / self.stats.count_std

        latency = np.log1p(self.arrays["latency"][idx]).astype(np.float32)
        latency = (latency - self.stats.latency_mean) / self.stats.latency_std

        sample = {
            "events": torch.as_tensor(self.arrays["event_sequences"][idx], dtype=torch.long),
            "time_intervals": torch.as_tensor(
                np.log1p(self.arrays["time_intervals"][idx]), dtype=torch.float32
            ),
            "event_counts": torch.as_tensor(event_counts, dtype=torch.float32),
            "latency": torch.as_tensor([latency], dtype=torch.float32),
            "length": torch.as_tensor(self.arrays["sequence_lengths"][idx], dtype=torch.long),
            "label": torch.as_tensor(self.arrays["labels"][idx], dtype=torch.float32),
            "sample_index": torch.as_tensor(idx, dtype=torch.long),
        }

        if self.include_block_id:
            sample["block_id"] = str(self.arrays["block_ids"][idx])

        return sample


def build_datasets(
    processed_path: Path | str | None = None,
    include_block_id: bool = False,
) -> tuple[dict[SplitName, HDFSDataset], NumericStats]:
    """Build train/val/test datasets using train-only normalization stats."""
    arrays = load_processed_npz(processed_path)
    stats = fit_numeric_stats(arrays, arrays["train_idx"])

    datasets: dict[SplitName, HDFSDataset] = {
        "train": HDFSDataset(
            arrays, arrays["train_idx"], stats, include_block_id=include_block_id
        ),
        "val": HDFSDataset(
            arrays, arrays["val_idx"], stats, include_block_id=include_block_id
        ),
        "test": HDFSDataset(
            arrays, arrays["test_idx"], stats, include_block_id=include_block_id
        ),
    }
    return datasets, stats


def build_dataloaders(
    processed_path: Path | str | None = None,
    batch_size: int = 256,
    num_workers: int = 0,
    include_block_id: bool = False,
) -> tuple[dict[SplitName, DataLoader], NumericStats]:
    """Build train/val/test DataLoaders."""
    datasets, stats = build_datasets(
        processed_path=processed_path,
        include_block_id=include_block_id,
    )

    loaders: dict[SplitName, DataLoader] = {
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
    return loaders, stats
