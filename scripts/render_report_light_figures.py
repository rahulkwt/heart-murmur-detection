"""Render report figures from saved project results without retraining models."""

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEST = ROOT / "results/figures/light"
plt.style.use("default")
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "text.color": "#202020",
    "axes.labelcolor": "#202020", "xtick.color": "#202020",
    "ytick.color": "#202020", "font.size": 12,
})
COLORS = ["#426b89", "#208268", "#b66a2c", "#8261a5"]


def save(fig, relative):
    path = DEST / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path.relative_to(ROOT))


def comparison(frame, relative):
    frame = frame.set_index("Model")
    cols = ["Accuracy", "Macro-F1", "Present recall", "Macro ROC-AUC"]
    ax = frame[cols].T.plot.bar(figsize=(13, 5), rot=0, ylim=(0, 1.12), color=COLORS)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set(title="Held-out patient comparison", ylabel="Score")
    ax.legend(title="Model", loc="upper center", ncol=2, fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dddddd", linewidth=0.6)
    ax.figure.tight_layout()
    save(ax.figure, relative)


def main():
    patients = pd.read_csv(ROOT / "data/processed/patient_index.csv")
    counts = patients.murmur_label.value_counts().reindex(["Absent", "Present", "Unknown"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(counts.index, counts.values, color=["#4682b4", "#d96b5e", "#bd9200"])
    ax.set(title="Patient Murmur Labels", xlabel="Murmur label", ylabel="Patients")
    fig.tight_layout()
    save(fig, "data_exploration/murmur_distribution.png")

    baseline = pd.read_csv(ROOT / "results/metrics/baseline_comparison.csv")
    comparison(baseline.loc[baseline.Split.eq("test")], "model_analysis/baseline_comparison.png")
    comparison(pd.read_csv(ROOT / "results/metrics/transfer_learning_test.csv"),
               "transfer_learning/transfer_learning_comparison.png")

    matrix = pd.read_csv(ROOT / "results/metrics/CNN_patient_confusion_matrix.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix.values, cmap="Blues")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=matrix.columns,
           yticklabels=matrix.index, xlabel="Predicted Label", ylabel="True Label",
           title="CNN - Patient-Level Confusion Matrix")
    for (row, col), value in np.ndenumerate(matrix.values):
        ax.text(col, row, str(value), ha="center", va="center", fontsize=16,
                color="white" if value > matrix.values.max() / 2 else "#17365d")
    fig.tight_layout()
    save(fig, "evaluation/CNN_confusion_matrix.png")

    history = pd.read_csv(ROOT / "results/metrics/cnn_training_history.csv")
    best = int(history.loc[history.val_loss.idxmin(), "epoch"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history.epoch, history.loss, "o-", label="Train")
    ax.plot(history.epoch, history.val_loss, "o-", label="Validation")
    ax.axvline(best, color="#555555", linestyle="--", label=f"Best epoch {best}")
    ax.set(title="CNN loss per epoch", xlabel="Epoch", ylabel="Loss")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save(fig, "model_training/cnn_loss_curves.png")

    # Notebook 04 retains the three-decimal result table, not full-precision
    # validation predictions. Preserve those displayed scores without retraining.
    notebook = json.loads((ROOT / "notebooks/04_noise_augmentation.ipynb").read_text())
    text = "\n".join("".join(o.get("data", {}).get("text/plain", []))
                     for c in notebook["cells"] for o in c.get("outputs", []))
    scores = []
    for name in ["Clean CNN", "Noise-augmented CNN"]:
        match = re.search(re.escape(name) + r"\s+141\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", text)
        if not match:
            raise ValueError(f"Missing notebook results for {name}")
        scores.append([float(match[3]), float(match[2])])
    noise = pd.DataFrame(scores, index=["Clean CNN", "Noise-augmented CNN"],
                         columns=["Present recall", "Macro-F1"])
    ax = noise.T.plot.bar(rot=0, ylim=(0, 1.05), color=COLORS[:2], figsize=(6.4, 4.8))
    ax.set(title="Patient-level validation results", ylabel="Score")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.figure.tight_layout()
    save(ax.figure, "noise_augmentation/noise_augmentation_comparison.png")

    # Execute only the existing notebook's example-selection/plot cell;
    # it reads saved predictions and two raw windows, never fits a model.
    from src.evaluation.aggregate_patients import aggregate_patients
    from src.evaluation.comparison import window_index
    from src.preprocessing.audio_preprocessing import iter_recording_windows
    from src.models.features import extract_log_mel
    from src.config import WINDOW_SECONDS

    example_notebook = json.loads((ROOT / "notebooks/06_model_analysis.ipynb").read_text())
    cells = ["".join(c["source"]) for c in example_notebook["cells"]
             if "cnn_detected_vs_missed.png" in "".join(c["source"])]
    if len(cells) != 1:
        raise ValueError("Expected exactly one saved example-selection cell")
    folder = DEST / "model_analysis"
    folder.mkdir(parents=True, exist_ok=True)
    context = dict(root=ROOT, outputs=ROOT / "results", Path=Path, pd=pd, plt=plt,
                   aggregate_patients=aggregate_patients, window_index=window_index,
                   iter_recording_windows=iter_recording_windows,
                   extract_log_mel=extract_log_mel, WINDOW_SECONDS=WINDOW_SECONDS,
                   FIGURES_DIR=folder)
    exec(compile(cells[0], "notebook_06_example_plot", "exec"), context)
    # Re-save at report resolution before closing the existing notebook figure.
    save(context["fig"], "model_analysis/cnn_detected_vs_missed.png")


if __name__ == "__main__":
    main()
