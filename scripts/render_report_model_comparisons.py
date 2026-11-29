"""Build aligned test comparisons and validation-history plots for the report."""

import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from render_report_light_figures import ROOT, COLORS, plt, save
from src.config import LABELS
from src.evaluation.aggregate_patients import aggregate_patients, metrics
from src.evaluation.comparison import compare_models, window_index


def bars(scores, names, path, title):
    columns = ["Accuracy", "Macro-F1", "Present recall", "Macro ROC-AUC"]
    ax = scores.loc[names, columns].T.plot.bar(
        figsize=(12, 4.7), rot=0, ylim=(0, 1.13), color=COLORS, width=0.75
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=9, padding=3)
    ax.set(title=title, ylabel="Score")
    ax.legend(loc="upper center", ncol=2, fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.figure.tight_layout()
    save(ax.figure, path)


def matrices(patients, names, path):
    rows = 1 if len(names) == 3 else 2
    cols = 3 if rows == 1 else 2
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3.9) if rows == 1 else (9, 8),
                             layout="constrained")
    for ax, name in zip(np.asarray(axes).ravel(), names):
        p = patients[name]
        matrix = confusion_matrix(p.true_label, p.pred_label, labels=LABELS)
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=105)
        ax.set(xticks=range(3), yticks=range(3), xticklabels=LABELS,
               yticklabels=LABELS, xlabel="Predicted label", ylabel="True label", title=name)
        for (r, c), value in np.ndenumerate(matrix):
            ax.text(c, r, str(value), ha="center", va="center", fontsize=13,
                    color="white" if value > 52.5 else "#17365d")
        print(name, matrix.tolist())
    save(fig, path)


def main():
    files = {
        "Logistic Regression": "logistic_regression_windows.csv",
        "Random Forest": "random_forest_windows.csv",
        "Original CNN": "cnn_windows.csv",
        "YAMNet transfer": "yamnet_windows.csv",
        "CardioPHON transfer": "cardiophon_windows.csv",
        "Revised CNN": "location_aware_cnn_windows.csv",
    }
    predictions = {name: pd.read_csv(ROOT / "results/predictions" / filename,
                                    dtype={"subject_id": str, "recording_id": str})
                   for name, filename in files.items()}
    reference = window_index(predictions["Original CNN"])
    for table in predictions.values():
        pd.testing.assert_frame_equal(reference, window_index(table))
    scores, patients = compare_models(predictions, "test")
    assert scores.Patients.eq(142).all()
    revised = metrics(patients["Revised CNN"])
    expected = json.loads((ROOT / "results/metrics/location_aware_cnn_test.json").read_text())[0]
    for key, value in expected.items():
        assert np.isclose(revised[key], value), (key, revised[key], value)
    scores.to_csv(ROOT / "results/metrics/report_model_comparison.csv")
    baseline = ["Logistic Regression", "Random Forest", "Original CNN"]
    variants = ["Original CNN", "YAMNet transfer", "CardioPHON transfer", "Revised CNN"]
    bars(scores, baseline, "report/baseline_comparison.png", "Feature-based baselines versus original CNN")
    bars(scores, variants, "report/cnn_variants_comparison.png", "Original CNN, frozen-transfer classifiers, and revised CNN")
    matrices(patients, baseline, "report/baseline_confusion_matrices.png")
    matrices(patients, variants, "report/cnn_variants_confusion_matrices.png")

    cardio = pd.read_csv(ROOT / "results/metrics/cardiophon_training_history.csv")
    notebook = json.loads((ROOT / "notebooks/07_location_aware_training.ipynb").read_text())
    text = "\n".join("".join(o.get("text", []))
                     for c in notebook["cells"] for o in c.get("outputs", []))
    trial = text.split("=== Trial 3/5:")[1].split("=== Trial 4/5:")[0]
    losses = [float(x) for x in re.findall(r"val_loss: ([0-9.]+)", trial)]
    assert len(losses) == 25, len(losses)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, title, values, selected in [
        (axes[0], "CardioPHON classifier head", cardio.val_loss.to_numpy(),
         int(cardio.val_loss.argmin()) + 1),
        (axes[1], "Revised CNN: selected trial", np.array(losses), 19),
    ]:
        epochs = np.arange(1, len(values) + 1)
        ax.plot(epochs, values, "o-", color=COLORS[1], markersize=4)
        ax.axvline(selected, linestyle="--", color="#555555", label=f"Restored epoch {selected}")
        ax.set(title=title, xlabel="Epoch", ylabel="Window validation cross-entropy")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=10)
        print(title, "restored epoch", selected, "min loss epoch", int(np.argmin(values))+1)
    save(fig, "report/validation_loss_comparison.png")
    print(scores.to_string())


if __name__ == "__main__":
    main()
