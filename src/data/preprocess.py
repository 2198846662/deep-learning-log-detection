import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.parsers import (
    event_count_columns,
    label_to_int,
    pad_or_truncate,
    parse_event_sequence,
    parse_float_sequence,
)
from src.data.split import stratified_train_val_test_split
from src.utils.paths import (
    ANOMALY_LABEL_PATH,
    EVENT_OCCURRENCE_PATH,
    EVENT_TRACES_PATH,
    PROCESSED_DIR,
    ensure_output_dirs,
)
from src.utils.seed import set_seed


@dataclass(frozen=True)
class PreprocessConfig:
    max_len: int = 50
    seed: int = 42
    train_size: float = 0.70
    val_size: float = 0.15
    test_size: float = 0.15


def load_hdfs_frames() -> pd.DataFrame:
    """Load and align HDFS trace, count, and anomaly label files."""
    traces = pd.read_csv(
        EVENT_TRACES_PATH,
        usecols=["BlockId", "Features", "TimeInterval", "Latency"],
    )
    labels = pd.read_csv(ANOMALY_LABEL_PATH).rename(columns={"Label": "TargetLabel"})

    count_cols = event_count_columns()
    counts = pd.read_csv(
        EVENT_OCCURRENCE_PATH,
        usecols=["BlockId", *count_cols],
    )

    data = traces.merge(labels, on="BlockId", how="inner", validate="one_to_one")
    data = data.merge(counts, on="BlockId", how="inner", validate="one_to_one")

    if len(data) != len(labels):
        raise ValueError(
            f"Merged sample count mismatch: merged={len(data)}, labels={len(labels)}"
        )

    return data


def build_arrays(data: pd.DataFrame, max_len: int) -> dict[str, np.ndarray]:
    """Convert aligned HDFS dataframe rows to model-ready numpy arrays."""
    n_samples = len(data)
    count_cols = event_count_columns()

    event_sequences = np.zeros((n_samples, max_len), dtype=np.int16)
    time_intervals = np.zeros((n_samples, max_len), dtype=np.float32)
    sequence_lengths = np.zeros(n_samples, dtype=np.int16)
    original_sequence_lengths = np.zeros(n_samples, dtype=np.int16)

    iterator = tqdm(
        data[["Features", "TimeInterval"]].itertuples(index=False),
        total=n_samples,
        desc="Parsing sequences",
    )

    for idx, row in enumerate(iterator):
        events = parse_event_sequence(row.Features)
        intervals = parse_float_sequence(row.TimeInterval)

        original_sequence_lengths[idx] = len(events)
        sequence_lengths[idx] = min(len(events), max_len)
        event_sequences[idx] = np.asarray(
            pad_or_truncate(events, max_len, pad_value=0),
            dtype=np.int16,
        )
        time_intervals[idx] = np.asarray(
            pad_or_truncate(intervals, max_len, pad_value=0.0),
            dtype=np.float32,
        )

    labels = data["TargetLabel"].map(label_to_int).to_numpy(dtype=np.uint8)
    event_counts = data[count_cols].to_numpy(dtype=np.float32)
    latency = data["Latency"].to_numpy(dtype=np.float32)
    block_ids = data["BlockId"].astype(str).to_numpy(dtype="U32")

    return {
        "block_ids": block_ids,
        "labels": labels,
        "event_sequences": event_sequences,
        "time_intervals": time_intervals,
        "sequence_lengths": sequence_lengths,
        "original_sequence_lengths": original_sequence_lengths,
        "event_counts": event_counts,
        "latency": latency,
    }


def summarize(arrays: dict[str, np.ndarray], config: PreprocessConfig) -> dict:
    labels = arrays["labels"]
    lengths = arrays["sequence_lengths"]
    original_lengths = arrays["original_sequence_lengths"]
    event_counts = arrays["event_counts"]

    normal_count = int((labels == 0).sum())
    anomaly_count = int((labels == 1).sum())
    n_samples = int(labels.shape[0])

    return {
        "config": asdict(config),
        "num_samples": n_samples,
        "num_normal": normal_count,
        "num_anomaly": anomaly_count,
        "normal_ratio": normal_count / n_samples,
        "anomaly_ratio": anomaly_count / n_samples,
        "num_event_templates": int(event_counts.shape[1]),
        "sequence_length": {
            "min_original": int(original_lengths.min()),
            "max_original": int(original_lengths.max()),
            "mean_original": float(original_lengths.mean()),
            "p50_original": float(np.percentile(original_lengths, 50)),
            "p95_original": float(np.percentile(original_lengths, 95)),
            "p99_original": float(np.percentile(original_lengths, 99)),
            "num_truncated": int((original_lengths > config.max_len).sum()),
            "truncated_ratio": float((original_lengths > config.max_len).mean()),
            "max_after_truncation": int(lengths.max()),
        },
        "array_shapes": {
            name: list(value.shape)
            for name, value in arrays.items()
            if hasattr(value, "shape")
        },
    }


def save_outputs(
    arrays: dict[str, np.ndarray],
    config: PreprocessConfig,
    output_dir: Path = PROCESSED_DIR,
) -> None:
    ensure_output_dirs()
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = stratified_train_val_test_split(
        arrays["labels"],
        train_size=config.train_size,
        val_size=config.val_size,
        test_size=config.test_size,
        seed=config.seed,
    )

    np.savez_compressed(
        output_dir / "hdfs_processed.npz",
        **arrays,
        train_idx=splits.train,
        val_idx=splits.val,
        test_idx=splits.test,
    )

    split_payload = {
        "train_idx": splits.train.tolist(),
        "val_idx": splits.val.tolist(),
        "test_idx": splits.test.tolist(),
    }
    (output_dir / "splits.json").write_text(
        json.dumps(split_payload, ensure_ascii=False),
        encoding="utf-8",
    )

    metadata = summarize(arrays, config)
    metadata["splits"] = {
        "train": int(len(splits.train)),
        "val": int(len(splits.val)),
        "test": int(len(splits.test)),
        "train_anomaly": int(arrays["labels"][splits.train].sum()),
        "val_anomaly": int(arrays["labels"][splits.val].sum()),
        "test_anomaly": int(arrays["labels"][splits.test].sum()),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run(config: PreprocessConfig) -> None:
    set_seed(config.seed)
    data = load_hdfs_frames()
    arrays = build_arrays(data, config.max_len)
    save_outputs(arrays, config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess HDFS_v1 for experiments.")
    parser.add_argument("--max-len", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-size", type=float, default=0.70)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PreprocessConfig(
        max_len=args.max_len,
        seed=args.seed,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
    )
    run(config)


if __name__ == "__main__":
    main()
