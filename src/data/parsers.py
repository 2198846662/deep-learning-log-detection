import ast
from collections.abc import Sequence

import numpy as np


PAD_ID = 0


def label_to_int(label: str) -> int:
    """Map HDFS labels to binary targets: Normal=0, Anomaly=1."""
    normalized = label.strip().lower()
    if normalized == "normal":
        return 0
    if normalized == "anomaly":
        return 1
    raise ValueError(f"Unknown label: {label!r}")


def parse_event_sequence(value: str) -> list[int]:
    """Parse a string like '[E5,E22,E3]' into integer event ids."""
    text = value.strip()
    if not text or text == "[]":
        return []

    if not (text.startswith("[") and text.endswith("]")):
        raise ValueError(f"Invalid event sequence: {value!r}")

    body = text[1:-1].strip()
    if not body:
        return []

    event_ids: list[int] = []
    for token in body.split(","):
        token = token.strip()
        if not token.startswith("E"):
            raise ValueError(f"Invalid event token {token!r} in {value!r}")
        event_ids.append(int(token[1:]))
    return event_ids


def parse_float_sequence(value: str) -> list[float]:
    """Parse a CSV string field containing a Python-style float list."""
    text = value.strip()
    if not text or text == "[]":
        return []
    parsed = ast.literal_eval(text)
    if not isinstance(parsed, list):
        raise ValueError(f"Expected a list, got {type(parsed).__name__}: {value!r}")
    return [float(item) for item in parsed]


def pad_or_truncate(
    sequence: Sequence[int] | Sequence[float],
    max_len: int,
    pad_value: int | float = PAD_ID,
) -> list[int] | list[float]:
    """Pad or truncate a sequence to exactly max_len elements."""
    values = list(sequence[:max_len])
    if len(values) < max_len:
        values.extend([pad_value] * (max_len - len(values)))
    return values


def sequence_mask(lengths: Sequence[int], max_len: int) -> np.ndarray:
    """Create a boolean mask where True marks real sequence positions."""
    lengths_array = np.asarray(lengths)
    positions = np.arange(max_len)
    return positions[None, :] < lengths_array[:, None]


def event_count_columns(max_event_id: int = 29) -> list[str]:
    """Return HDFS event count column names E1..E29."""
    return [f"E{i}" for i in range(1, max_event_id + 1)]
