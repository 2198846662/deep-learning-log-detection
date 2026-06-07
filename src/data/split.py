from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class SplitIndices:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def stratified_train_val_test_split(
    labels: np.ndarray,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> SplitIndices:
    """Return stratified train/validation/test indices."""
    total = train_size + val_size + test_size
    if not np.isclose(total, 1.0):
        raise ValueError(f"Split sizes must sum to 1.0, got {total}")

    indices = np.arange(len(labels))
    train_idx, temp_idx, _, y_temp = train_test_split(
        indices,
        labels,
        train_size=train_size,
        random_state=seed,
        stratify=labels,
    )

    relative_val_size = val_size / (val_size + test_size)
    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=relative_val_size,
        random_state=seed,
        stratify=y_temp,
    )

    return SplitIndices(
        train=np.sort(train_idx),
        val=np.sort(val_idx),
        test=np.sort(test_idx),
    )
