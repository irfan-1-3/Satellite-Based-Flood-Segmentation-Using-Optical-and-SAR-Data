"""Version 7 error analysis: where do the remaining errors come from, and what would reach the target?

    python error_analysis.py                      # analyse the VALIDATION split (default)
    python error_analysis.py --split test --target 0.93

In a notebook: ``%run error_analysis.py`` (or ``!python error_analysis.py``).
Standalone: it only imports the existing Version 7 modules and changes nothing in them.

What it reports (all on one split, at the validation-selected threshold, 4-flip TTA):
  1. Gap to target: how many error pixels must disappear to reach ``--target`` mIoU.
  2. Error decomposition
       - by ground-truth component size (missed vs partially covered flood bodies),
       - by predicted component size (hallucinated blobs vs over-extension),
       - by distance to the ground-truth boundary (1 px, 2 px, ... far),
       - by model confidence (confidently wrong vs uncertain),
       - by tile flood fraction and by worst tiles (error concentration).
  3. "What if" ceilings: metrics if one error family were fixed perfectly. A family that
     alone reaches the target is where to work; a family that cannot is not the lever.
  4. A realistic post-processing sweep (remove predicted blobs smaller than m px): m is
     chosen on VALIDATION and then reported once on TEST.
  5. Files: summary JSON, per-tile CSV, summary figure, gallery of the worst tiles.

Diagnostics on the test split guide the next experiment but must not be used to tune;
the default is validation for that reason.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

from config import (
    BATCH_SIZE, CHECKPOINT_DIR, DECODER_DIM, MODEL_ID, MODEL_NAME, NUM_CLASSES, NUM_WORKERS, SEED, TTA_ENABLED,
)
from dataset import prepare_data
from model import DualStreamCrossModalSegFormer
from training import load_inference_weights, metrics_from_counts, predict

MAX_DISTANCE = 16                                   # boundary-distance buckets 1..15 and ">= 16"
PROBABILITY_BINS = 20
GT_SIZE_EDGES = (10, 50, 200, 1000)                  # component-size bins: <10, 10-49, 50-199, 200-999, >=1000
SMALL_BLOB = 50                                      # "tiny component" threshold used by the what-if ceilings
MIN_SIZE_GRID = (0, 2, 3, 5, 8, 10, 15, 20, 30, 50, 75, 100)


# ============================================================
# COLLECTION
# ============================================================

@torch.no_grad()
def collect(model, loader, device, use_amp: bool, tta: bool):
    """Flood probability (N, H, W) float16 and ground truth (N, H, W) uint8 for a whole split."""
    model.eval()
    probabilities, targets = [], []
    for images, masks in loader:
        _, probability = predict(model, images.to(device, non_blocking=True), device, use_amp, tta)  # (B, H, W)
        probabilities.append(probability.float().cpu().numpy().astype(np.float16))
        targets.append(masks.numpy().astype(np.uint8))
    return np.concatenate(probabilities), np.concatenate(targets)


def global_counts(probabilities: np.ndarray, targets: np.ndarray, threshold: float):
    tp = tn = fp = fn = 0
    for probability, target in zip(probabilities, targets):
        prediction = probability.astype(np.float32) >= threshold
        truth = target == 1
        tp += int((prediction & truth).sum())
        fp += int((prediction & ~truth).sum())
        fn += int((~prediction & truth).sum())
        tn += int((~prediction & ~truth).sum())
    return tp, tn, fp, fn


def select_threshold(probabilities, targets, grid=None):
    """Threshold maximising flood IoU on the given split (used on validation only)."""
    grid = grid if grid is not None else [round(float(t), 4) for t in np.arange(0.30, 0.7001, 0.025)]
    scored = [(metrics_from_counts(*global_counts(probabilities, targets, t))["flood_iou"], -abs(t - 0.5), t) for t in grid]
    return max(scored)[2]


# ============================================================
# PER-TILE ANALYSIS
# ============================================================

def analyse(probabilities: np.ndarray, targets: np.ndarray, threshold: float) -> dict:
    """One pass over the tiles; returns everything the report needs."""
    count = len(targets)
    tile = {key: np.zeros(count, dtype=np.int64) for key in ("gt", "tp", "fp", "fn")}
    gt_size, gt_hit, pred_size, pred_hit = [], [], [], []
    fp_by_distance = np.zeros(MAX_DISTANCE + 1, dtype=np.int64)
    fn_by_distance = np.zeros(MAX_DISTANCE + 1, dtype=np.int64)
    fp_by_probability = np.zeros(PROBABILITY_BINS, dtype=np.int64)
    fn_by_probability = np.zeros(PROBABILITY_BINS, dtype=np.int64)
    total_pixels = 0

    for index in range(count):
        probability = probabilities[index].astype(np.float32)
        truth = targets[index] == 1
        prediction = probability >= threshold
        hit, false_positive, false_negative = prediction & truth, prediction & ~truth, ~prediction & truth
        total_pixels += truth.size
        tile["gt"][index], tile["tp"][index] = truth.sum(), hit.sum()
        tile["fp"][index], tile["fn"][index] = false_positive.sum(), false_negative.sum()

        for mask, sizes, hits in ((truth, gt_size, gt_hit), (prediction, pred_size, pred_hit)):
            labels, number = ndimage.label(mask)
            if number:
                sizes.append(np.bincount(labels.ravel(), minlength=number + 1)[1:])
                hits.append(np.bincount(labels[hit], minlength=number + 1)[1:])

        if false_positive.any() or false_negative.any():
            if truth.any() and not truth.all():
                distance = np.where(truth, ndimage.distance_transform_edt(truth), ndimage.distance_transform_edt(~truth))
            else:
                distance = np.full(truth.shape, float(MAX_DISTANCE))
            bucket = np.minimum(np.rint(distance), MAX_DISTANCE).astype(np.int64)
            fp_by_distance += np.bincount(bucket[false_positive], minlength=MAX_DISTANCE + 1)
            fn_by_distance += np.bincount(bucket[false_negative], minlength=MAX_DISTANCE + 1)
            slot = np.minimum((probability * PROBABILITY_BINS).astype(np.int64), PROBABILITY_BINS - 1)
            fp_by_probability += np.bincount(slot[false_positive], minlength=PROBABILITY_BINS)
            fn_by_probability += np.bincount(slot[false_negative], minlength=PROBABILITY_BINS)

    flat = lambda parts: np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    tp, fp, fn = int(tile["tp"].sum()), int(tile["fp"].sum()), int(tile["fn"].sum())
    return {
        "threshold": threshold, "tile": tile, "tp": tp, "fp": fp, "fn": fn, "tn": total_pixels - tp - fp - fn,
        "gt_size": flat(gt_size), "gt_hit": flat(gt_hit), "pred_size": flat(pred_size), "pred_hit": flat(pred_hit),
        "fp_by_distance": fp_by_distance, "fn_by_distance": fn_by_distance,
        "fp_by_probability": fp_by_probability, "fn_by_probability": fn_by_probability,
    }


def counts(result: dict):
    return result["tp"], result["tn"], result["fp"], result["fn"]


def corrected(result: dict, fix_fn: int = 0, fix_fp: int = 0) -> dict:
    """Metrics if ``fix_fn`` false negatives became TP and ``fix_fp`` false positives became TN."""
    tp, tn, fp, fn = counts(result)
    return metrics_from_counts(tp + fix_fn, tn + fix_fp, fp - fix_fp, fn - fix_fn)


# ============================================================
# REPORT SECTIONS
# ============================================================

def required_reduction(result: dict, target: float):
    """Fraction of FP and FN (removed proportionally) needed to reach the target mIoU."""
    low, high = 0.0, 1.0
    if corrected(result, result["fn"], result["fp"])["miou"] < target:
        return None
    for _ in range(40):
        middle = (low + high) / 2.0
        reached = corrected(result, int(result["fn"] * middle), int(result["fp"] * middle))["miou"]
        low, high = (low, middle) if reached >= target else (middle, high)
    return high


def size_table(sizes: np.ndarray, hits: np.ndarray, errors_if_missed: str, total_error: int) -> list:
    """Rows per component-size bin. For GT components the error is FN pixels, for predicted ones FP pixels."""
    edges = (0,) + GT_SIZE_EDGES + (10 ** 9,)
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        chosen = (sizes >= max(low, 1)) & (sizes < high)
        if not chosen.any():
            rows.append({"bin": f"{low}-{high - 1}" if high < 10 ** 9 else f">={low}", "components": 0})
            continue
        error_pixels = int((sizes[chosen] - hits[chosen]).sum())
        rows.append({
            "bin": f"{low}-{high - 1}" if high < 10 ** 9 else f">={low}",
            "components": int(chosen.sum()), "pixels": int(sizes[chosen].sum()),
            "no_overlap_pct": float((hits[chosen] == 0).mean() * 100.0),
            "error_pixels": error_pixels, "error_share_pct": error_pixels / max(total_error, 1) * 100.0,
            "no_overlap_error_pixels": int(sizes[chosen][hits[chosen] == 0].sum()),
        })
    return rows


def print_table(title: str, header: list, rows: list) -> None:
    print(f"\n{title}")
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(header)]
    print("  ".join(f"{h:>{w}}" for h, w in zip(header, widths)))
    for row in rows:
        print("  ".join(f"{str(c):>{w}}" for c, w in zip(row, widths)))


def report(result: dict, target: float) -> dict:
    base = metrics_from_counts(*counts(result))
    summary = {"threshold": result["threshold"], "baseline": base, "target_miou": target}
    errors = result["fp"] + result["fn"]
    print("=" * 100)
    print(f"BASELINE at tau={result['threshold']:.3f}: flood IoU {base['flood_iou']:.4f} | mIoU {base['miou']:.4f} | "
          f"bg IoU {base['bg_iou']:.4f} | FP {result['fp']:,} | FN {result['fn']:,}")

    # 1. gap to target --------------------------------------------------------------------------
    needed_flood = 2.0 * target - base["bg_iou"]
    fraction = required_reduction(result, target)
    print(f"\n[1] GAP TO {target:.2%} mIoU: flood IoU must rise {base['flood_iou']:.4f} -> about {needed_flood:.4f} "
          f"(+{needed_flood - base['flood_iou']:.4f}) with background IoU unchanged.")
    if fraction is None:
        print("    Not reachable even with zero errors on this split.")
    else:
        print(f"    Removing FP and FN proportionally: {fraction:.1%} of all errors "
              f"({int(fraction * result['fp']):,} FP + {int(fraction * result['fn']):,} FN pixels) must disappear.")
    summary["required_error_reduction"] = fraction

    # 2a. by GT component size --------------------------------------------------------------
    gt_rows = size_table(result["gt_size"], result["gt_hit"], "FN", result["fn"])
    print_table("[2a] FALSE NEGATIVES by ground-truth flood-component size "
                "(no_overlap = component never touched by the prediction)",
                ["size_px", "components", "flood_px", "no_overlap_%", "FN_px", "FN_share_%", "FN_in_missed_px"],
                [[r["bin"], f"{r['components']:,}"] + (
                    [f"{r['pixels']:,}", f"{r['no_overlap_pct']:.1f}", f"{r['error_pixels']:,}",
                     f"{r['error_share_pct']:.1f}", f"{r['no_overlap_error_pixels']:,}"] if r["components"] else ["-"] * 5)
                 for r in gt_rows])
    pred_rows = size_table(result["pred_size"], result["pred_hit"], "FP", result["fp"])
    print_table("[2b] FALSE POSITIVES by predicted-component size "
                "(no_overlap = a blob with no ground truth under it, i.e. hallucinated)",
                ["size_px", "components", "pred_px", "no_overlap_%", "FP_px", "FP_share_%", "FP_in_blobs_px"],
                [[r["bin"], f"{r['components']:,}"] + (
                    [f"{r['pixels']:,}", f"{r['no_overlap_pct']:.1f}", f"{r['error_pixels']:,}",
                     f"{r['error_share_pct']:.1f}", f"{r['no_overlap_error_pixels']:,}"] if r["components"] else ["-"] * 5)
                 for r in pred_rows])
    summary["gt_component_table"], summary["pred_component_table"] = gt_rows, pred_rows

    # 2c. boundary distance -----------------------------------------------------------------
    fp_d, fn_d = result["fp_by_distance"], result["fn_by_distance"]
    labels = [str(d) for d in range(1, 6)] + ["6-9", "10-15", f">={MAX_DISTANCE}"]
    groups = [[1], [2], [3], [4], [5], [6, 7, 8, 9], list(range(10, MAX_DISTANCE)), [MAX_DISTANCE]]
    distance_rows = []
    for label, group in zip(labels, groups):
        fp_here, fn_here = int(fp_d[group].sum()), int(fn_d[group].sum())
        distance_rows.append([label, f"{fp_here:,}", f"{fp_here / max(result['fp'], 1) * 100:.1f}",
                              f"{fn_here:,}", f"{fn_here / max(result['fn'], 1) * 100:.1f}"])
    print_table("[2c] ERRORS by distance (px) to the nearest ground-truth class boundary",
                ["dist_px", "FP_px", "FP_%", "FN_px", "FN_%"], distance_rows)
    summary["boundary_share_within_2px"] = float((fp_d[:3].sum() + fn_d[:3].sum()) / max(errors, 1))

    # 2d. confidence ------------------------------------------------------------------------
    fp_p, fn_p = result["fp_by_probability"], result["fn_by_probability"]
    step = PROBABILITY_BINS // 5
    conf_rows = []
    for k in range(5):
        sl = slice(k * step, (k + 1) * step)
        conf_rows.append([f"{k * 0.2:.1f}-{(k + 1) * 0.2:.1f}", f"{int(fp_p[sl].sum()):,}", f"{int(fn_p[sl].sum()):,}"])
    print_table("[2d] ERRORS by predicted flood probability (FP live in high bins, FN in low bins)",
                ["prob", "FP_px", "FN_px"], conf_rows)

    # 2e. tiles -----------------------------------------------------------------------------
    tile = result["tile"]
    tile_error = tile["fp"] + tile["fn"]
    order = np.argsort(-tile_error)
    share = lambda q: tile_error[order[: max(int(len(order) * q), 1)]].sum() / max(tile_error.sum(), 1) * 100.0
    print(f"\n[2e] ERROR CONCENTRATION: worst 1% of tiles hold {share(0.01):.1f}% of error pixels, "
          f"worst 5% hold {share(0.05):.1f}%, worst 10% hold {share(0.10):.1f}%.")
    fraction_flood = tile["gt"] / float(targets_shape_pixels(result))
    bins = [("empty (0)", fraction_flood == 0), ("<1%", (fraction_flood > 0) & (fraction_flood < 0.01)),
            ("1-5%", (fraction_flood >= 0.01) & (fraction_flood < 0.05)),
            ("5-20%", (fraction_flood >= 0.05) & (fraction_flood < 0.20)), (">=20%", fraction_flood >= 0.20)]
    tile_rows = []
    for name, chosen in bins:
        tp, fp, fn = int(tile["tp"][chosen].sum()), int(tile["fp"][chosen].sum()), int(tile["fn"][chosen].sum())
        tile_rows.append([name, f"{int(chosen.sum()):,}", f"{tp + fn:,}", f"{fp:,}", f"{fn:,}",
                          f"{tp / max(tp + fp + fn, 1):.4f}" if tp + fn else "-"])
    print_table("     by tile flood fraction", ["flood_frac", "tiles", "flood_px", "FP_px", "FN_px", "flood_IoU"], tile_rows)
    summary["error_share_worst_5pct_tiles"] = float(share(0.05))

    # 3. what-if ceilings ---------------------------------------------------------------------
    gt_size, gt_hit, pred_size, pred_hit = result["gt_size"], result["gt_hit"], result["pred_size"], result["pred_hit"]
    uncertain = slice(int(0.2 * PROBABILITY_BINS), int(0.8 * PROBABILITY_BINS))
    worst5 = order[: max(int(len(order) * 0.05), 1)]
    boundary = lambda k: corrected(result, int(fn_d[: k + 1].sum()), int(fp_d[: k + 1].sum()))
    scenarios = [
        ("baseline", base),
        ("fix boundary errors within 1 px", boundary(1)),
        ("fix boundary errors within 2 px", boundary(2)),
        ("fix boundary errors within 3 px", boundary(3)),
        (f"fix FN of GT blobs < {SMALL_BLOB} px", corrected(result, int((gt_size - gt_hit)[gt_size < SMALL_BLOB].sum()))),
        (f"fix FN+FP of all blobs < {SMALL_BLOB} px", corrected(
            result, int((gt_size - gt_hit)[gt_size < SMALL_BLOB].sum()),
            int((pred_size - pred_hit)[pred_size < SMALL_BLOB].sum()))),
        ("fix hallucinated FP blobs (no GT overlap)", corrected(result, 0, int(pred_size[pred_hit == 0].sum()))),
        ("fix fully missed GT blobs", corrected(result, int(gt_size[gt_hit == 0].sum()))),
        ("fix uncertain errors (p in 0.2-0.8)", corrected(result, int(fn_p[uncertain].sum()), int(fp_p[uncertain].sum()))),
        ("fix confident errors (p<0.2 FN, p>=0.8 FP)", corrected(
            result, int(fn_p[: int(0.2 * PROBABILITY_BINS)].sum()), int(fp_p[int(0.8 * PROBABILITY_BINS):].sum()))),
        ("fix worst 5% of tiles", corrected(result, int(tile["fn"][worst5].sum()), int(tile["fp"][worst5].sum()))),
    ]
    rows = [[name, f"{m['flood_iou']:.4f}", f"{m['miou']:.4f}", f"{m['miou'] - base['miou']:+.4f}",
             "YES" if m["miou"] >= target else "no"] for name, m in scenarios]
    print_table(f"[3] WHAT-IF CEILINGS (family fixed perfectly) -- reaches {target:.2%} mIoU?",
                ["scenario", "flood_IoU", "mIoU", "delta", "target"], rows)
    summary["scenarios"] = {name: m for name, m in scenarios}
    best = max(scenarios[1:], key=lambda item: item[1]["miou"])
    print(f"    Largest single family: '{best[0]}' -> mIoU {best[1]['miou']:.4f}.")
    return summary


def targets_shape_pixels(result: dict) -> int:
    """Pixels per tile, recovered from the counts so no extra argument has to be threaded through."""
    tile = result["tile"]
    return (result["tp"] + result["tn"] + result["fp"] + result["fn"]) // len(tile["gt"])


# ============================================================
# POST-PROCESSING SWEEP (validation -> test)
# ============================================================

def min_size_sweep(result: dict, sizes=MIN_SIZE_GRID) -> list:
    out = []
    for minimum in sizes:
        removed = result["pred_size"] < minimum
        hit = int(result["pred_hit"][removed].sum())
        wrong = int((result["pred_size"][removed] - result["pred_hit"][removed]).sum())
        tp, tn, fp, fn = counts(result)
        out.append({"min_size": minimum, **metrics_from_counts(tp - hit, tn + wrong, fp - wrong, fn + hit)})
    return out


def report_postprocessing(val_result: dict, test_result: dict) -> dict:
    val_sweep, test_sweep = min_size_sweep(val_result), min_size_sweep(test_result)
    best = max(val_sweep, key=lambda e: (e["flood_iou"], -e["min_size"]))
    chosen = next(e for e in test_sweep if e["min_size"] == best["min_size"])
    base = test_sweep[0]
    print("\n[4] POST-PROCESSING: remove predicted blobs smaller than m px (m chosen on validation)")
    print_table("", ["m_px", "val_flood_IoU", "test_flood_IoU", "test_mIoU"],
                [[e["min_size"], f"{e['flood_iou']:.4f}", f"{t['flood_iou']:.4f}", f"{t['miou']:.4f}"]
                 for e, t in zip(val_sweep, test_sweep)])
    print(f"    validation picks m={best['min_size']}: test flood IoU {base['flood_iou']:.4f} -> {chosen['flood_iou']:.4f} "
          f"({chosen['flood_iou'] - base['flood_iou']:+.4f}), mIoU {base['miou']:.4f} -> {chosen['miou']:.4f}")
    return {"chosen_min_size": best["min_size"], "val": val_sweep, "test": test_sweep, "test_at_chosen": chosen}


# ============================================================
# FIGURES / FILES
# ============================================================

def plot_summary(result: dict, summary: dict, split: str, output_dir: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(15, 10))
    distances = np.arange(1, MAX_DISTANCE + 1)
    axes[0, 0].bar(distances - 0.2, result["fp_by_distance"][1:] / max(result["fp"], 1) * 100, 0.4, label="FP")
    axes[0, 0].bar(distances + 0.2, result["fn_by_distance"][1:] / max(result["fn"], 1) * 100, 0.4, label="FN")
    axes[0, 0].set(xlabel=f"distance to GT boundary (px, last bar = >={MAX_DISTANCE})", ylabel="% of that error type",
                   title="Errors by boundary distance")
    axes[0, 0].legend()

    rows = summary["gt_component_table"]
    positions = np.arange(len(rows))
    axes[0, 1].bar(positions - 0.2, [r.get("error_share_pct", 0) for r in rows], 0.4, label="FN share (GT blob size)")
    rows_p = summary["pred_component_table"]
    axes[0, 1].bar(positions + 0.2, [r.get("error_share_pct", 0) for r in rows_p], 0.4, label="FP share (predicted blob size)")
    axes[0, 1].set_xticks(positions, [r["bin"] for r in rows])
    axes[0, 1].set(xlabel="component size (px)", ylabel="% of that error type", title="Errors by component size")
    axes[0, 1].legend()

    centers = (np.arange(PROBABILITY_BINS) + 0.5) / PROBABILITY_BINS
    axes[1, 0].plot(centers, result["fp_by_probability"], label="FP pixels")
    axes[1, 0].plot(centers, result["fn_by_probability"], label="FN pixels")
    axes[1, 0].set(xlabel="predicted flood probability", ylabel="error pixels", yscale="log",
                   title="Errors by model confidence")
    axes[1, 0].legend()

    scenarios = list(summary["scenarios"].items())
    axes[1, 1].barh([name for name, _ in scenarios][::-1], [m["miou"] for _, m in scenarios][::-1])
    axes[1, 1].axvline(summary["target_miou"], color="red", linestyle="--", label=f"target {summary['target_miou']:.2f}")
    axes[1, 1].set_xlim(min(m["miou"] for _, m in scenarios) - 0.005, 1.0)
    axes[1, 1].set(xlabel="mIoU if fixed perfectly", title="What-if ceilings")
    axes[1, 1].legend()
    figure.suptitle(f"Version 7 error analysis ({split} split, tau={result['threshold']:.3f})")
    figure.tight_layout()
    figure.savefig(output_dir / f"error_summary_{split}.png", dpi=140)
    plt.show()
    plt.close(figure)


def plot_worst_tiles(result, probabilities, targets, raw_dataset, split: str, output_dir: Path, rows: int = 8) -> None:
    """Optical RGB (pre-flood), SAR HH, ground truth, prediction, error map for the worst tiles."""
    tile = result["tile"]
    order = np.argsort(-(tile["fp"] + tile["fn"]))[:rows]
    figure, axes = plt.subplots(len(order), 5, figsize=(15, 3.0 * len(order)))
    for row, index in enumerate(order):
        raw, _ = raw_dataset[int(index)]
        raw = raw.numpy()
        rgb = raw[[0, 1, 2]].transpose(1, 2, 0)
        low, high = np.percentile(rgb, (2, 98))
        rgb = np.clip((rgb - low) / max(high - low, 1e-6), 0, 1)
        hh = raw[4]
        hh = hh if (hh < 0).any() else np.log10(np.maximum(hh, 1e-6))
        truth = targets[index] == 1
        prediction = probabilities[index].astype(np.float32) >= result["threshold"]
        error = np.zeros(truth.shape + (3,))
        error[prediction & ~truth] = (1, 0, 0)
        error[~prediction & truth] = (0, 0.4, 1)
        error[prediction & truth] = (0.75, 0.75, 0.75)
        iou = tile["tp"][index] / max(tile["tp"][index] + tile["fp"][index] + tile["fn"][index], 1)
        for column, (image, title, cmap) in enumerate((
                (rgb, "optical RGB (pre-flood)", None), (hh, "SAR HH", "gray"), (truth, "ground truth", "gray"),
                (prediction, "prediction", "gray"), (error, f"FP red / FN blue | tile {index} IoU {iou:.2f}", None))):
            axes[row, column].imshow(image, cmap=cmap)
            axes[row, column].set_title(title, fontsize=8)
            axes[row, column].axis("off")
    figure.tight_layout()
    figure.savefig(output_dir / f"worst_tiles_{split}.png", dpi=110)
    plt.show()
    plt.close(figure)


def write_tile_csv(result: dict, split: str, output_dir: Path) -> None:
    tile = result["tile"]
    with open(output_dir / f"tiles_{split}.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tile", "flood_px", "tp", "fp", "fn", "flood_iou"])
        for index in range(len(tile["gt"])):
            tp, fp, fn = int(tile["tp"][index]), int(tile["fp"][index]), int(tile["fn"][index])
            writer.writerow([index, int(tile["gt"][index]), tp, fp, fn, f"{tp / (tp + fp + fn):.6f}" if tp + fp + fn else ""])


# ============================================================
# MAIN
# ============================================================

def main(arguments=None) -> dict:
    parser = argparse.ArgumentParser(description="Version 7 error analysis")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / MODEL_NAME / "checkpoint_best.pth")
    parser.add_argument("--output-dir", type=Path, default=CHECKPOINT_DIR / MODEL_NAME / "error_analysis")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--target", type=float, default=0.93, help="target mIoU")
    parser.add_argument("--tau", type=float, default=None, help="threshold; default = best flood IoU on validation")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE * 2)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    options, _ = parser.parse_known_args(arguments)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, tta = device.type == "cuda", TTA_ENABLED and not options.no_tta
    options.output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(options.checkpoint, map_location="cpu", weights_only=False)
    data = prepare_data(batch_size=options.batch_size, num_workers=options.num_workers, seed=SEED,
                        preprocessing=checkpoint["preprocessing"])
    model = DualStreamCrossModalSegFormer(
        model_id=checkpoint.get("model_id", MODEL_ID), decoder_dim=checkpoint.get("decoder_dim", DECODER_DIM),
        num_classes=checkpoint.get("num_classes", NUM_CLASSES), pretrained=False)
    source = load_inference_weights(model, checkpoint)
    model = model.to(device).eval()
    print(f"Device {device} | checkpoint epoch (0-indexed) {checkpoint['epoch']} | weights {source} | TTA {tta}")

    print("Collecting validation probabilities...")
    val_probabilities, val_targets = collect(model, data["val_loader"], device, use_amp, tta)
    print("Collecting test probabilities...")
    test_probabilities, test_targets = collect(model, data["test_loader"], device, use_amp, tta)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    tau = options.tau if options.tau is not None else select_threshold(val_probabilities, val_targets)
    print(f"Threshold tau = {tau:.3f} ({'given' if options.tau is not None else 'selected on validation'})")

    print("Analysing tiles (connected components + distance transforms)...")
    val_result = analyse(val_probabilities, val_targets, tau)
    test_result = analyse(test_probabilities, test_targets, tau)

    result, probabilities, targets = ((val_result, val_probabilities, val_targets) if options.split == "val"
                                      else (test_result, test_probabilities, test_targets))
    raw_dataset = data["val_dataset"] if options.split == "val" else data["test_dataset"]
    summary = report(result, options.target)
    summary["postprocessing"] = report_postprocessing(val_result, test_result)
    summary.update({"split": options.split, "checkpoint": str(options.checkpoint), "tta": bool(tta)})

    (options.output_dir / f"error_analysis_{options.split}.json").write_text(json.dumps(summary, indent=2, default=float))
    write_tile_csv(result, options.split, options.output_dir)
    if not options.no_plots:
        plot_summary(result, summary, options.split, options.output_dir)
        plot_worst_tiles(result, probabilities, targets, raw_dataset, options.split, options.output_dir)
    print(f"\nSaved to: {options.output_dir}")
    return {"summary": summary, "val_result": val_result, "test_result": test_result, "tau": tau}


if __name__ == "__main__":
    globals().update(main())
