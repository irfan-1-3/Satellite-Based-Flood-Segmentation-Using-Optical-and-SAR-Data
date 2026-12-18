"""Standalone unseen-event evaluation: threshold calibration on validation, flip TTA, held-out event test, plots.

    HOLDOUT=harbin MODEL_VARIANT=dualseg_rb python evaluate.py

    python evaluate.py
    python evaluate.py --checkpoint /path/to/checkpoint_best.pth --output-dir /kaggle/working/v8_eval

In a notebook, ``%run evaluate.py`` leaves the Version 4 diagnostic names in
the namespace: ``history``, ``test_metrics``, ``TN``, ``FP``, ``FN``, ``TP``
(calibrated TTA result), plus ``raw_test_metrics``, ``best_threshold``,
``results``, ``model``, ``data`` and ``device``.

Protocol (no test leakage):
  1. sweep tau over [0.35, 0.65] on the VALIDATION split with 4-flip TTA and
     keep the tau* that maximises flood IoU (ties: F1);
  2. evaluate the TEST split once: argmax 0.50 without TTA (the Version 4
     protocol), TTA at 0.50, and TTA at the locked tau*.

Runs single-process on one GPU; preprocessing statistics come from the
checkpoint, so no statistics pass and no pretrained download are needed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    DECODER_DIM,
    MODEL_ID,
    MODEL_NAME,
    NUM_CLASSES,
    NUM_WORKERS,
    SEED,
    TTA_ENABLED,
    V4_BASELINE,
    V7_BASELINE,
    HOLDOUT,
    MODEL_VARIANT,
)
from dataset import prepare_data
from losses import FloodCompositeLoss
from model import build_model
from training import (
    load_inference_weights,
    print_evaluation_report,
    print_history_summary,
    run_calibrated_evaluation,
)


# ============================================================
# PLOTS
# ============================================================

def _finish(figure, output_dir: Path, filename: str) -> None:
    figure.tight_layout()
    figure.savefig(output_dir / filename, dpi=150)
    plt.show()
    plt.close(figure)


def plot_confusion_matrix(metrics: dict, title: str, output_dir: Path, filename: str) -> None:
    """Version 4 layout: rows = ground truth, columns = prediction, [[TN, FP], [FN, TP]]."""
    matrix = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=np.float64)
    row_share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1.0)
    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    image = axis.imshow(row_share, cmap="Blues", vmin=0.0, vmax=1.0)
    figure.colorbar(image, ax=axis, label="Share of ground-truth class")
    axis.set_xticks([0, 1], ["Background", "Flood"])
    axis.set_yticks([0, 1], ["Background", "Flood"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Ground truth")
    axis.set_title(title)
    names = (("TN", "FP"), ("FN", "TP"))
    for row in range(2):
        for column in range(2):
            axis.text(
                column, row,
                f"{names[row][column]}\n{int(matrix[row, column]):,}\n{row_share[row, column]:.2%}",
                ha="center", va="center",
                color="white" if row_share[row, column] > 0.5 else "black",
            )
    _finish(figure, output_dir, filename)


def plot_class_iou(results: dict, output_dir: Path) -> None:
    variants = [
        ("V4 baseline", V4_BASELINE),
        ("V7 (TTA 0.475)", V7_BASELINE),
        ("V8 raw 0.50", results["test_raw"]),
        ("V8 TTA 0.50", results["test_tta"]),
        (f"V8 TTA tau*={results['threshold']:.2f}", results["test_calibrated"]),
    ]
    keys = (("bg_iou", "Background IoU"), ("flood_iou", "Flood IoU"), ("miou", "mIoU"))
    positions = np.arange(len(keys))
    width = 0.8 / len(variants)
    figure, axis = plt.subplots(figsize=(10, 6))
    for index, (name, metrics) in enumerate(variants):
        values = [metrics[key] for key, _ in keys]
        bars = axis.bar(positions + (index - (len(variants) - 1) / 2) * width, values, width, label=name)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 0.002, f"{value:.4f}",
                      ha="center", va="bottom", fontsize=7, rotation=90)
    axis.set_xticks(positions, [label for _, label in keys])
    axis.set_ylim(0.75, 1.02)
    axis.set_ylabel("IoU")
    axis.set_title("Per-class IoU on the test split")
    axis.grid(axis="y", alpha=0.3)
    axis.legend(loc="lower right")
    _finish(figure, output_dir, "class_iou.png")


def plot_threshold_sweep(results: dict, output_dir: Path) -> None:
    sweep = results["val_sweep"]
    thresholds = [entry["threshold"] for entry in sweep]
    figure, axis = plt.subplots(figsize=(10, 6))
    for key, label in (("flood_iou", "Flood IoU"), ("f1", "F1"), ("precision", "Precision"),
                       ("recall", "Recall"), ("miou", "mIoU")):
        axis.plot(thresholds, [entry[key] for entry in sweep], marker="o", markersize=3, label=label)
    axis.axvline(results["threshold"], linestyle="--", color="black",
                 label=f"tau* = {results['threshold']:.2f}")
    axis.axvline(0.5, linestyle=":", color="gray", label="0.50")
    axis.set_xlabel("Flood probability threshold")
    axis.set_ylabel("Score")
    axis.set_title("Validation threshold calibration" + (" (4-flip TTA)" if results["tta"] else ""))
    axis.grid(True, alpha=0.3)
    axis.legend()
    _finish(figure, output_dir, "threshold_sweep.png")


def _series(history: dict, key: str):
    """(epochs, values) with missing entries dropped, so partial histories still plot."""
    pairs = [(epoch, value) for epoch, value in zip(history.get("epoch", []), history.get(key, []))
             if value is not None]
    return [epoch for epoch, _ in pairs], [value for _, value in pairs]


def plot_history(history: dict, output_dir: Path) -> None:
    """The Version 4 history plots plus the class-level curves."""
    if not history.get("epoch"):
        print("History is empty: skipping history plots.")
        return

    def line_plot(curves, ylabel, title, filename, mark=None, log_scale=False):
        figure, axis = plt.subplots(figsize=(10, 6))
        for key, label in curves:
            epochs, values = _series(history, key)
            if values:
                axis.plot(epochs, values, label=label)
        if mark is not None:
            key, chooser, label = mark
            epochs, values = _series(history, key)
            if values:
                index = int(chooser(values))
                axis.scatter(epochs[index], values[index], s=70, zorder=3,
                             label=f"{label}: epoch {epochs[index]} = {values[index]:.4f}")
        if log_scale:
            axis.set_yscale("log")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(True, alpha=0.3)
        axis.legend()
        _finish(figure, output_dir, filename)

    line_plot((("train_loss", "Training loss"), ("val_loss", "Validation loss")),
              "Loss", "Training vs validation loss", "history_loss.png",
              mark=("val_loss", np.argmin, "Best validation loss"))
    line_plot((("train_miou", "Training mIoU"), ("miou", "Validation mIoU")),
              "mIoU", "Training vs validation mIoU", "history_miou.png",
              mark=("miou", np.argmax, "Best validation mIoU"))
    line_plot((("train_flood_iou", "Training flood IoU"), ("flood_iou", "Validation flood IoU"),
               ("bg_iou", "Validation background IoU")),
              "IoU", "Class-level IoU", "history_class_iou.png",
              mark=("flood_iou", np.argmax, "Best validation flood IoU"))
    line_plot((("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")),
              "Score", "Validation metrics", "history_metrics.png")
    line_plot((("fp", "False positives"), ("fn", "False negatives")),
              "Pixels", "Validation error pixels", "history_errors.png")
    line_plot((("lr", "Learning rate"),), "Learning rate", "Learning rate schedule",
              "history_lr.png", log_scale=True)


# ============================================================
# MAIN
# ============================================================

def main(arguments=None) -> dict:
    parser = argparse.ArgumentParser(description="Unseen-event calibrated TTA evaluation")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / MODEL_NAME / "checkpoint_best.pth")
    parser.add_argument("--output-dir", type=Path, default=CHECKPOINT_DIR / MODEL_NAME / "evaluation")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE * 2)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    options, _ = parser.parse_known_args(arguments)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    tta = TTA_ENABLED and not options.no_tta
    options.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | checkpoint: {options.checkpoint}")

    checkpoint = torch.load(options.checkpoint, map_location="cpu", weights_only=False)
    history = checkpoint.get("history", {})
    preprocessing = checkpoint["preprocessing"]

    data = prepare_data(batch_size=options.batch_size, num_workers=options.num_workers, seed=SEED,
                        preprocessing=preprocessing)
    variant = checkpoint.get("model_variant", MODEL_VARIANT)
    if checkpoint.get("holdout", HOLDOUT) != HOLDOUT:
        raise ValueError(f"Checkpoint was trained with HOLDOUT={checkpoint.get('holdout')!r}, but HOLDOUT={HOLDOUT!r}.")
    model = build_model(
        variant,
        model_id=checkpoint.get("model_id", MODEL_ID),
        decoder_dim=checkpoint.get("decoder_dim", DECODER_DIM),
        num_classes=checkpoint.get("num_classes", NUM_CLASSES),
        pretrained=False,   # every weight comes from the checkpoint
    )
    source = load_inference_weights(model, checkpoint)
    model = model.to(device).eval()
    criterion = FloodCompositeLoss(data["class_weights"]).to(device)
    print("\nCheckpoint loaded successfully.")
    print(f"Checkpoint epoch : {checkpoint['epoch'] + 1} (0-indexed {checkpoint['epoch']})")
    print(f"Weights          : {source}")
    print(f"TTA              : {tta}")
    print(f"Validation tiles : {len(data['val_dataset'])}")
    print(f"Test tiles       : {len(data['test_dataset'])}")

    results = run_calibrated_evaluation(
        model, data["val_loader"], data["test_loader"], criterion, device, use_amp=use_amp, tta=tta,
    )
    results.update({
        "checkpoint": str(options.checkpoint), "checkpoint_epoch": int(checkpoint["epoch"]),
        "weights_source": source, "v4_baseline": V4_BASELINE, "v7_baseline": V7_BASELINE,
    })

    print_history_summary(history)
    print_evaluation_report(
        results, {"V7 random": V7_BASELINE}, current_name=HOLDOUT,
        comparison_title=f"RANDOM SPLIT (V7, all events) vs UNSEEN EVENT ({HOLDOUT}, {variant})",
    )

    results_path = options.output_dir / "test_results.json"
    results_path.write_text(json.dumps(results, indent=2))
    print(f"Saved: {results_path}")

    if not options.no_plots:
        plot_confusion_matrix(results["test_raw"], "Test confusion matrix: argmax 0.50, no TTA",
                              options.output_dir, "confusion_matrix_raw.png")
        plot_confusion_matrix(results["test_calibrated"],
                              f"Test confusion matrix: TTA, tau* = {results['threshold']:.2f}",
                              options.output_dir, "confusion_matrix_calibrated.png")
        plot_class_iou(results, options.output_dir)
        plot_threshold_sweep(results, options.output_dir)
        plot_history(history, options.output_dir)
        print(f"Plots saved in: {options.output_dir}")

    final = results["test_calibrated"]
    return {
        "results": results, "history": history, "model": model, "data": data, "device": device,
        "best_threshold": results["threshold"],
        "raw_test_metrics": results["test_raw"], "test_metrics": final,
        "TN": final["tn"], "FP": final["fp"], "FN": final["fn"], "TP": final["tp"],
    }


if __name__ == "__main__":
    globals().update(main())
