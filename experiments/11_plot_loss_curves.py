from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "outputs" / "metrics"
FIGURES_DIR = ROOT / "outputs" / "figures"

MODEL_FILES = [
    ("Frequency MLP", "frequency_mlp_metrics.json"),
    ("Manual RNN", "manual_rnn_metrics.json"),
    ("LSTM Baseline", "lstm_baseline_metrics.json"),
    ("Fusion Model", "fusion_model_metrics.json"),
]


def load_history(file_name: str) -> dict[str, list[float]]:
    path = METRICS_DIR / file_name
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    history = payload.get("history", [])
    if not history:
        raise ValueError(f"No training history found in {path}")

    return {
        "epoch": [int(row["epoch"]) for row in history],
        "train_loss": [float(row["train_loss"]) for row in history],
        "val_loss": [float(row["val_loss"]) for row in history],
    }


def setup_axes(title: str):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    return fig, ax


def plot_single_model(model_name: str, history: dict[str, list[float]]) -> Path:
    fig, ax = setup_axes(f"{model_name} training and validation loss")
    ax.plot(history["epoch"], history["train_loss"], marker="o", label="Train loss")
    ax.plot(history["epoch"], history["val_loss"], marker="s", label="Validation loss")
    ax.legend()
    fig.tight_layout()

    output_path = FIGURES_DIR / f"loss_curve_{model_name.lower().replace(' ', '_')}.png"
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_all_models(histories: dict[str, dict[str, list[float]]]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.flatten()

    for ax, (model_name, history) in zip(axes, histories.items()):
        ax.plot(history["epoch"], history["train_loss"], marker="o", label="Train")
        ax.plot(history["epoch"], history["val_loss"], marker="s", label="Validation")
        ax.set_title(model_name)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("BCE loss")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()

    fig.suptitle("Training and validation loss curves", y=1.02)
    fig.tight_layout()
    output_path = FIGURES_DIR / "loss_curves_all_models.png"
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    histories = {
        model_name: load_history(file_name)
        for model_name, file_name in MODEL_FILES
    }

    output_paths = [plot_all_models(histories)]
    for model_name, history in histories.items():
        output_paths.append(plot_single_model(model_name, history))

    for path in output_paths:
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
