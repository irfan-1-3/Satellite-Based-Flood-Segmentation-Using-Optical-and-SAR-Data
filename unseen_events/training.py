"""DDP + AMP training, exact global metrics, calibrated inference (unseen-event experiments).

Rules enforced here:
* fp16 autocast + GradScaler (Tesla T4 / Turing has no bfloat16).
* ``nn.SyncBatchNorm.convert_sync_batchnorm`` is applied before the DDP wrap.
* No batch-averaged metrics: raw TP / TN / FP / FN pixel counts are summed over
  the whole epoch, reduced across ranks with ``dist.all_reduce(SUM)`` in
  float64, and only then turned into ratios.
* ``checkpoint_best.pth`` is selected by validation flood IoU (class 1).
* Every epoch entry of ``checkpoint["history"]`` has the 11 Version 4 keys plus
  ``flood_iou``, ``bg_iou``, ``tp``, ``tn``, ``fp``, ``fn``.
"""

from __future__ import annotations

import copy
import datetime
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm.auto import tqdm

from config import THRESHOLD_MAX, THRESHOLD_MIN, THRESHOLD_STEP

# The 11 Version 4 keys, in Version 4 order, then the class-level additions.
V4_HISTORY_KEYS = (
    "epoch", "train_loss", "train_accuracy", "train_miou", "val_loss",
    "accuracy", "precision", "recall", "f1", "miou", "lr",
)
CLASS_HISTORY_KEYS = ("flood_iou", "bg_iou", "tp", "tn", "fp", "fn")
EXTRA_HISTORY_KEYS = ("train_flood_iou", "train_total_loss")
HISTORY_KEYS = V4_HISTORY_KEYS + CLASS_HISTORY_KEYS + EXTRA_HISTORY_KEYS

# Dihedral flip TTA: identity, horizontal, vertical, horizontal + vertical.
TTA_FLIPS = ((), (-1,), (-2,), (-2, -1))


# ============================================================
# DDP SETUP / HELPERS
# ============================================================

def setup_ddp():
    """Initialise DDP when launched by torchrun; otherwise run on GPU 0.

    Returns: local_rank, rank, world_size, device
    """
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU.")
    launch_keys = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")
    if all(key in os.environ for key in launch_keys):
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", rank=rank, world_size=world_size,
                                    timeout=datetime.timedelta(hours=3))
        if rank == 0:
            for gpu in range(torch.cuda.device_count()):
                print(f"GPU {gpu}: {torch.cuda.get_device_name(gpu)}")
            print(f"DDP initialised: world_size={world_size}")
        return local_rank, rank, world_size, torch.device("cuda", local_rank)
    torch.cuda.set_device(0)
    print("No torchrun launcher detected: single-process training on GPU 0.")
    return 0, 0, 1, torch.device("cuda", 0)


def is_ddp() -> bool:
    return dist.is_available() and dist.is_initialized()


def is_main_process() -> bool:
    return not is_ddp() or dist.get_rank() == 0


def get_rank() -> int:
    return dist.get_rank() if is_ddp() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_ddp() else 1


def unwrap(model):
    """Underlying module of a DDP-wrapped model (so saved keys have no 'module.' prefix)."""
    return model.module if isinstance(model, DDP) else model


get_model_for_save = unwrap  # Version 4 name


def autocast(device: torch.device, enabled: bool):
    return torch.amp.autocast("cuda", dtype=torch.float16, enabled=enabled and device.type == "cuda")


def reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    """Sum a tensor of raw counts / loss sums across all ranks, in float64."""
    tensor = tensor.to(torch.float64)
    if is_ddp():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


# ============================================================
# METRICS FROM GLOBAL CONFUSION COUNTS
# ============================================================

def metrics_from_counts(tp: int, tn: int, fp: int, fn: int) -> dict:
    """All ratios from raw pixel counts. Positive class = flood (1)."""
    tp, tn, fp, fn = int(tp), int(tn), int(fp), int(fn)
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    bg_iou = tn / (tn + fp + fn) if tn + fp + fn else 0.0
    flood_iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {
        "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
        "miou": (bg_iou + flood_iou) / 2.0, "flood_iou": flood_iou, "bg_iou": bg_iou,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


calculate_metrics_from_counts = metrics_from_counts  # Version 4 name


def confusion_counts(flood_prediction: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Boolean flood prediction (B, H, W) and mask (B, H, W) -> int64 [tp, tn, fp, fn]."""
    flood_target = masks == 1
    tp = (flood_prediction & flood_target).sum()
    tn = (~flood_prediction & ~flood_target).sum()
    fp = (flood_prediction & ~flood_target).sum()
    fn = (~flood_prediction & flood_target).sum()
    return torch.stack((tp, tn, fp, fn))


# ============================================================
# EMA OF MODEL WEIGHTS
# ============================================================

class ModelEMA:
    """Exponential moving average of the weights, used for validation and checkpoints.

    Under DDP every rank holds identical weights after each optimiser step, so
    each rank keeps its own (identical) EMA copy and no extra synchronisation
    is needed. BatchNorm running statistics are copied, not averaged.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9995):
        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)
        self.decay = decay
        self.updates = 0
        self._parameter_pairs = list(zip(self.module.parameters(), model.parameters()))
        self._buffer_pairs = list(zip(self.module.buffers(), model.buffers()))

    @torch.no_grad()
    def update(self):
        self.updates += 1
        decay = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for average, current in self._parameter_pairs:
            average.lerp_(current.detach(), 1.0 - decay)
        for average, current in self._buffer_pairs:
            average.copy_(current)

    def state_dict(self) -> dict:
        return {"module": self.module.state_dict(), "updates": self.updates}

    def load_state_dict(self, state: dict) -> None:
        self.module.load_state_dict(state["module"])
        self.updates = int(state.get("updates", 0))


# ============================================================
# INFERENCE: TTA, EVALUATION, THRESHOLD CALIBRATION
# ============================================================

@torch.no_grad()
def predict(model: nn.Module, images: torch.Tensor, device: torch.device, use_amp: bool = True, tta: bool = False):
    """Returns (identity-view logits (B, 2, H, W), flood probability (B, H, W)).

    With ``tta=True`` the probability is the mean over the four dihedral flips
    (orig, hflip, vflip, hvflip); each view's prediction is flipped back first.
    """
    identity_logits, probability_sum = None, None
    views = TTA_FLIPS if tta else ((),)
    for flip_dims in views:
        view = images.flip(flip_dims) if flip_dims else images            # (B, 10, H, W)
        with autocast(device, use_amp):
            logits = model(view)                                           # (B, 2, H, W)
        probability = torch.softmax(logits.float(), dim=1)[:, 1]           # (B, H, W)
        if flip_dims:
            probability = probability.flip(flip_dims)                      # undo the flip
        else:
            identity_logits = logits.float()
        probability_sum = probability if probability_sum is None else probability_sum + probability
    return identity_logits, probability_sum / len(views)


@torch.no_grad()
def evaluate_model(model, loader, criterion, device, use_amp=True, threshold=None, tta=False):
    """Exact, DDP-safe evaluation. Returns (metrics, loss).

    * ``threshold=None`` and ``tta=False``: ``argmax`` prediction (Version 4 behaviour).
    * otherwise: flood probability >= ``threshold`` (0.50 when not given).

    The loss is the main loss term averaged per sample over all ranks.
    """
    model = unwrap(model)
    model.eval()
    counts = torch.zeros(4, dtype=torch.long, device=device)              # tp, tn, fp, fn
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    samples = 0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits, probability = predict(model, images, device, use_amp, tta)
        if criterion is not None:
            loss_sum += criterion(logits, masks).double() * images.shape[0]
        if threshold is None and not tta:
            flood_prediction = logits.argmax(dim=1) == 1
        else:
            flood_prediction = probability >= (0.5 if threshold is None else threshold)
        counts += confusion_counts(flood_prediction, masks)
        samples += images.shape[0]
    stats = reduce_sum(torch.cat((
        counts.double(), loss_sum.reshape(1), torch.tensor([samples], dtype=torch.float64, device=device),
    )))
    tp, tn, fp, fn = (int(value) for value in stats[:4].tolist())
    loss = stats[4].item() / max(stats[5].item(), 1.0)
    return metrics_from_counts(tp, tn, fp, fn), loss


def make_thresholds(start=THRESHOLD_MIN, end=THRESHOLD_MAX, step=THRESHOLD_STEP):
    return [round(float(value), 4) for value in np.arange(start, end + step / 2.0, step)]


@torch.no_grad()
def threshold_sweep(model, loader, device, thresholds=None, use_amp=True, tta=False):
    """Metrics at every threshold from one pass, exact and DDP-safe.

    Instead of storing every probability, pixels are counted into the
    histogram bins defined by the thresholds, separately for flood and
    background ground truth. The histograms are summed across ranks and
    cumulative sums give TP / FP / FN / TN at every threshold.
    """
    model = unwrap(model)
    model.eval()
    thresholds = make_thresholds() if thresholds is None else sorted(thresholds)
    edges = torch.tensor(thresholds, dtype=torch.float32, device=device)
    bins = len(thresholds) + 1
    histogram = torch.zeros(2 * bins, dtype=torch.long, device=device)   # [background bins | flood bins]
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        _, probability = predict(model, images, device, use_amp, tta)     # (B, H, W)
        # bin = number of thresholds <= probability, so prediction at threshold k is "bin > k".
        bin_index = torch.bucketize(probability.contiguous(), edges, right=True)
        flat = bin_index.reshape(-1) + (masks.reshape(-1) == 1).long() * bins
        histogram += torch.bincount(flat, minlength=2 * bins)
    histogram = reduce_sum(histogram).view(2, bins)
    background, flood = histogram[0], histogram[1]
    # Pixels predicted flood at threshold k = bins k+1 .. end.
    flood_above = flood.flip(0).cumsum(0).flip(0)
    background_above = background.flip(0).cumsum(0).flip(0)
    results = []
    for index, threshold in enumerate(thresholds):
        tp = flood_above[index + 1].item()
        fp = background_above[index + 1].item()
        fn = flood.sum().item() - tp
        tn = background.sum().item() - fp
        results.append({"threshold": threshold, **metrics_from_counts(tp, tn, fp, fn)})
    return results


def select_threshold(sweep: list) -> dict:
    """Entry maximising flood IoU (ties broken by F1, then by distance to 0.50)."""
    return max(sweep, key=lambda entry: (entry["flood_iou"], entry["f1"], -abs(entry["threshold"] - 0.5)))


@torch.no_grad()
def run_calibrated_evaluation(model, val_loader, test_loader, criterion, device, use_amp=True, tta=True):
    """Validation-only threshold calibration, then one locked test evaluation.

    Returns a JSON-serialisable dictionary with:
      * ``test_raw``:        argmax (0.50), no TTA  -- Version 4 protocol
      * ``test_tta``:        TTA at 0.50
      * ``test_calibrated``: TTA at tau*, where tau* was chosen on validation only
    """
    val_sweep = threshold_sweep(model, val_loader, device, use_amp=use_amp, tta=tta)
    best = select_threshold(val_sweep)
    tau = best["threshold"]
    test_raw, test_loss = evaluate_model(model, test_loader, criterion, device, use_amp)
    test_tta, _ = evaluate_model(model, test_loader, None, device, use_amp, threshold=0.5, tta=tta)
    test_calibrated, _ = evaluate_model(model, test_loader, None, device, use_amp, threshold=tau, tta=tta)
    return {
        "tta": bool(tta), "threshold": tau, "val_sweep": val_sweep, "val_at_threshold": best,
        "test_loss": test_loss, "test_raw": test_raw, "test_tta": test_tta,
        "test_calibrated": test_calibrated,
    }


# ============================================================
# VERSION 4 STYLE REPORTS
# ============================================================

REPORT_WIDTH = 65
METRIC_LABELS = (
    ("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"),
    ("miou", "mIoU"), ("flood_iou", "Flood IoU"), ("bg_iou", "Background IoU"),
)


def print_banner(title: str, width: int = REPORT_WIDTH) -> None:
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


def print_metric_block(title: str, metrics: dict, header_lines=(), prefix: str = "") -> None:
    """One Version 4 notebook block: header lines, one metric per line, then the confusion counts."""
    print_banner(title)
    for label, value in header_lines:
        print(f"{label:<20} : {value}")
    if header_lines:
        print()
    for key, label in METRIC_LABELS:
        if key in metrics:
            print(f"{prefix + label:<20} : {metrics[key]:.6f}")
    if all(key in metrics for key in ("tn", "fp", "fn", "tp")):
        print("\nConfusion Counts")
        print("-" * 35)
        for key in ("tn", "fp", "fn", "tp"):
            print(f"{key.upper():<20} : {int(metrics[key]):,}")
    print("=" * REPORT_WIDTH)


def print_version_comparison(current: dict, baselines: dict, current_name: str = "V8",
                             title: str = "COMPARISON WITH PREVIOUS VERSIONS (test split)") -> None:
    """Metric table against earlier versions plus the change from the most recent one (last baseline)."""
    names = list(baselines) + [current_name]
    columns = [baselines[name] for name in baselines] + [current]
    reference_name = list(baselines)[-1]
    reference = baselines[reference_name]
    width = 14
    total = 18 + width * (len(names) + 1)
    print("\n" + "=" * total)
    print(title)
    print("=" * total)
    print(f"{'Metric':<18}" + "".join(f"{name:>{width}}" for name in names) + f"{'vs ' + reference_name:>{width}}")
    print("-" * total)
    for key, label in METRIC_LABELS:
        row = "".join(f"{metrics[key]:>{width}.6f}" for metrics in columns)
        print(f"{label:<18}" + row + f"{(current[key] - reference[key]) * 100:>+{width - 3}.2f} pt")
    pixel_totals = {sum(int(metrics[key]) for key in ("tp", "tn", "fp", "fn")) for metrics in columns}
    if len(pixel_totals) > 1:
        # Different test sets (for example a random split vs one held-out event): raw counts are not comparable.
        print("(confusion counts omitted: the compared test sets have different sizes)")
        print("=" * total)
        return
    for key in ("tp", "fp", "fn"):
        row = "".join(f"{int(metrics[key]):>{width},}" for metrics in columns)
        print(f"{key.upper():<18}" + row + f"{int(current[key]) - int(reference[key]):>+{width},}")
    errors = [int(metrics["fp"]) + int(metrics["fn"]) for metrics in columns]
    print(f"{'FP + FN':<18}" + "".join(f"{value:>{width},}" for value in errors) + f"{errors[-1] - errors[-2]:>+{width},}")
    print("=" * total)


def print_evaluation_report(results: dict, baselines: dict | None = None, current_name: str = "V8",
                            comparison_title: str = "COMPARISON WITH PREVIOUS VERSIONS (test split)") -> None:
    """Version 4 notebook layout: normal test, best validation threshold, TTA test, locked-threshold test."""
    epoch = results.get("checkpoint_epoch")
    epoch_line = [("Checkpoint epoch", f"{epoch + 1} (0-indexed {epoch})")] if epoch is not None else []
    print_metric_block(
        "NORMAL TEST RESULTS (argmax 0.50, no TTA; Version 4 protocol)", results["test_raw"],
        header_lines=epoch_line + [("Test loss", f"{results['test_loss']:.6f}")], prefix="Test ",
    )
    validation = results["val_at_threshold"]
    print_metric_block(
        "BEST VALIDATION THRESHOLD (selected by validation flood IoU)", validation,
        header_lines=[("Threshold", f"{results['threshold']:.2f}"), ("TTA", str(results.get("tta", True)))],
    )
    print_metric_block("TTA TEST RESULTS (threshold 0.50)", results["test_tta"], prefix="Test ")
    print_metric_block(
        "LOCKED-THRESHOLD TEST RESULTS (TTA, validation threshold)", results["test_calibrated"],
        header_lines=[("Validation threshold", f"{results['threshold']:.2f}")], prefix="Test ",
    )
    if baselines:
        print_version_comparison(results["test_calibrated"], baselines, current_name, comparison_title)


# ============================================================
# PER-RANK RNG STATE (exact resume of augmentation streams)
# ============================================================

def get_rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def restore_rng_state(state) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(torch.as_tensor(state["torch"], dtype=torch.uint8, device="cpu"))
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state(torch.as_tensor(state["cuda"], dtype=torch.uint8, device="cpu"))


def collect_rng_states() -> list:
    local_state = get_rng_state()
    if not is_ddp():
        return [local_state]
    gathered = [None for _ in range(get_world_size())]
    dist.all_gather_object(gathered, local_state)
    return gathered


# ============================================================
# CHECKPOINTS
# ============================================================

def save_checkpoint(path, state: dict) -> None:
    """Atomic save: an interrupted Kaggle session can never leave a truncated file."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_inference_weights(model: nn.Module, checkpoint: dict) -> str:
    """Load the weights that were validated (EMA when available). Returns their source."""
    model = unwrap(model)
    if checkpoint.get("weights_source") in {"ema", "raw"} and "raw_model_state_dict" in checkpoint:
        # checkpoint_best.pth: "model_state_dict" already holds the validated weights.
        model.load_state_dict(checkpoint["model_state_dict"])
        return checkpoint["weights_source"]
    if checkpoint.get("ema_state_dict") is not None:
        model.load_state_dict(checkpoint["ema_state_dict"]["module"])
        return "ema"
    model.load_state_dict(checkpoint["model_state_dict"])
    return "raw"


def print_history_summary(history: dict) -> None:
    """Version 4 notebook summaries: best epoch for every metric, then the training / validation history."""
    directions = {
        "train_loss": "minimum", "val_loss": "minimum", "train_miou": "maximum",
        "train_accuracy": "maximum", "accuracy": "maximum", "precision": "maximum",
        "recall": "maximum", "f1": "maximum", "miou": "maximum",
        "flood_iou": "maximum", "bg_iou": "maximum", "lr": "minimum",
    }
    epochs = history.get("epoch", [])
    print(f"\nTraining history contains {len(epochs)} epochs.")
    print_banner("BEST EPOCH FOR EACH METRIC", 75)
    best = {}
    for metric, direction in directions.items():
        valid = [(epoch, value) for epoch, value in zip(epochs, history.get(metric, [])) if value is not None]
        if not valid:
            print(f"{metric:<16} | unavailable")
            continue
        chooser = min if direction == "minimum" else max
        best[metric] = chooser(valid, key=lambda item: item[1])
        epoch, value = best[metric]
        print(f"{metric:<16} | {direction:<7} | Epoch {epoch:>3} | Value = {value:.6f}")
    print("=" * 75)
    if not epochs:
        return

    print_banner("TRAINING / VALIDATION HISTORY SUMMARY", 75)
    for label, metric in (
        ("Best Validation Loss", "val_loss"), ("Best Validation mIoU", "miou"),
        ("Best Validation Flood IoU", "flood_iou"), ("Best Validation Acc.", "accuracy"),
        ("Best Precision", "precision"), ("Best Recall", "recall"), ("Best F1", "f1"),
    ):
        if metric in best:
            epoch, value = best[metric]
            print(f"{label:<27}: Epoch {epoch} \u2192 {value:.6f}")
    for label, metric, fmt in (
        ("Final Train Loss", "train_loss", ".6f"), ("Final Validation Loss", "val_loss", ".6f"),
        ("Final Train mIoU", "train_miou", ".6f"), ("Final Validation mIoU", "miou", ".6f"),
        ("Final Validation Flood IoU", "flood_iou", ".6f"), ("Final Learning Rate", "lr", ".2e"),
    ):
        values = history.get(metric, [])
        if values and values[-1] is not None:
            print(f"{label:<27}: {values[-1]:{fmt}}")
    print("=" * 75)


# ============================================================
# RESUMABLE DDP + AMP TRAINING
# ============================================================

def train_model(
    model,
    model_name,
    train_loader,
    val_loader,
    num_epochs,
    device,
    checkpoint_dir,
    criterion,
    optimizer_factory,
    scheduler_factory,
    scheduler_step_mode="iteration",
    use_amp=True,
    max_grad_norm=1.0,
    resume_training=True,
    checkpoint_every=0,
    use_ema=True,
    ema_decay=0.9995,
    extra_state=None,
):
    """Train with fp16 AMP, optional DDP, EMA, and resumable checkpointing.

    ``scheduler_factory(optimizer, steps_per_epoch)`` builds the scheduler.
    ``scheduler_step_mode`` is "iteration" (default), "epoch" or "val_loss".
    ``extra_state`` (for example preprocessing statistics) is stored in every checkpoint.

    Returns: (model, history, best_metrics). The model is DDP-wrapped under DDP.
    """
    if criterion is None or optimizer_factory is None or scheduler_factory is None:
        raise ValueError("criterion, optimizer_factory and scheduler_factory must be provided.")
    if scheduler_step_mode not in {"iteration", "epoch", "val_loss"}:
        raise ValueError("scheduler_step_mode must be 'iteration', 'epoch' or 'val_loss'.")

    rank = get_rank()
    main = is_main_process()
    amp_enabled = bool(use_amp) and device.type == "cuda"
    steps_per_epoch = len(train_loader)

    model = model.to(device)
    if is_ddp():
        # Must happen before the DDP wrap (and before the optimiser / EMA are built).
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    optimizer = optimizer_factory(model)
    scheduler = scheduler_factory(optimizer, steps_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    ema = ModelEMA(model, ema_decay) if use_ema else None
    raw_model = model
    if is_ddp():
        device_ids = [device.index] if device.type == "cuda" else None
        model = DDP(model, device_ids=device_ids, find_unused_parameters=False)

    directory = Path(checkpoint_dir) / model_name.replace(" ", "_").replace("+", "plus")
    if main:
        directory.mkdir(parents=True, exist_ok=True)
    latest_path = directory / "checkpoint_latest.pth"
    best_path = directory / "checkpoint_best.pth"

    start_epoch = 0
    best_flood_iou = -1.0
    best_metrics = {"loss": float("inf"), **metrics_from_counts(0, 0, 0, 0)}
    history = {key: [] for key in HISTORY_KEYS}

    if main:
        print("=" * 60)
        print(f"TRAINING: {model_name}")
        print(f"DDP: {is_ddp()} | world size: {get_world_size()} | device: {device}")
        print(f"AMP fp16: {amp_enabled} | EMA: {use_ema} | steps/epoch: {steps_per_epoch}")
        print("=" * 60)

    # -------------------- resume --------------------
    if resume_training and latest_path.exists():
        checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if amp_enabled and "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        if ema is not None and checkpoint.get("ema_state_dict") is not None:
            ema.load_state_dict(checkpoint["ema_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_flood_iou = checkpoint.get("best_flood_iou", -1.0)
        best_metrics = checkpoint.get("best_metrics", best_metrics)
        history = checkpoint.get("history", history)
        for key in HISTORY_KEYS:   # pad keys added after the checkpoint was written
            if key not in history:
                history[key] = [None] * len(history.get("epoch", []))
        rng_states = checkpoint.get("rng_states")
        if rng_states is not None and rank < len(rng_states):
            restore_rng_state(rng_states[rank])
        if main:
            print(f"Resuming from epoch {start_epoch + 1}/{num_epochs}; best val flood IoU {best_flood_iou:.6f}")
        del checkpoint
    elif main:
        print("No checkpoint found: starting from epoch 1.")
    if is_ddp():
        dist.barrier()

    eval_model = ema.module if ema is not None else raw_model

    def build_state(epoch, rng_states):
        state = {
            "epoch": epoch,
            "model_state_dict": raw_model.state_dict(),
            "ema_state_dict": ema.state_dict() if ema is not None else None,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_flood_iou": best_flood_iou,
            "best_miou": best_metrics.get("miou", 0.0),
            "best_metrics": best_metrics,
            "history": history,
            "amp_enabled": amp_enabled,
            "rng_states": rng_states,
        }
        state.update(extra_state or {})
        return state

    # -------------------- epoch loop --------------------
    for epoch in range(start_epoch, num_epochs):
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        model.train()
        train_counts = torch.zeros(4, dtype=torch.long, device=device)            # tp, tn, fp, fn
        loss_sums = torch.zeros(2, dtype=torch.float64, device=device)            # main, total
        samples = 0
        iterator = (
            tqdm(train_loader, desc=f"{model_name} {epoch + 1}/{num_epochs}", mininterval=10.0)
            if main else train_loader
        )
        for images, masks in iterator:
            images = images.to(device, non_blocking=True)                          # (B, 10, H, W)
            masks = masks.to(device, non_blocking=True)                            # (B, H, W)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, amp_enabled):
                output = model(images, return_aux=True)
            # The loss casts logits to float32 itself; it runs outside autocast.
            loss, components = criterion(output, masks, return_components=True)
            scaler.scale(loss).backward()
            if max_grad_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            if scheduler_step_mode == "iteration":
                scheduler.step()
            if ema is not None:
                ema.update()

            with torch.no_grad():
                batch = images.shape[0]
                train_counts += confusion_counts(output["main"].argmax(dim=1) == 1, masks)
                loss_sums[0] += components["main"].double() * batch
                loss_sums[1] += loss.detach().double() * batch
                samples += batch
            if main:
                iterator.set_postfix(loss=f"{loss.item():.4f}", refresh=False)

        # Global training statistics: raw sums across ranks, then ratios.
        train_stats = reduce_sum(torch.cat((
            train_counts.double(), loss_sums, torch.tensor([samples], dtype=torch.float64, device=device),
        )))
        train_metrics = metrics_from_counts(*(int(value) for value in train_stats[:4].tolist()))
        global_samples = max(train_stats[6].item(), 1.0)
        train_loss = train_stats[4].item() / global_samples          # same term as val_loss
        train_total_loss = train_stats[5].item() / global_samples    # including auxiliary heads

        val_metrics, val_loss = evaluate_model(eval_model, val_loader, criterion, device, amp_enabled)

        if scheduler_step_mode == "epoch":
            scheduler.step()
        elif scheduler_step_mode == "val_loss":
            scheduler.step(val_loss)
        current_lr = max(group["lr"] for group in optimizer.param_groups)

        rng_states = collect_rng_states()   # collective call: every rank participates

        if main:
            history["epoch"].append(epoch + 1)
            history["train_loss"].append(train_loss)
            history["train_accuracy"].append(train_metrics["accuracy"])
            history["train_miou"].append(train_metrics["miou"])
            history["val_loss"].append(val_loss)
            for key in ("accuracy", "precision", "recall", "f1", "miou") + CLASS_HISTORY_KEYS:
                history[key].append(val_metrics[key])
            history["lr"].append(current_lr)
            history["train_flood_iou"].append(train_metrics["flood_iou"])
            history["train_total_loss"].append(train_total_loss)

            print("\n" + "-" * 60)
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print(f"Train Loss       : {train_loss:.6f}  (total with aux: {train_total_loss:.6f})")
            print(f"Train Accuracy   : {train_metrics['accuracy']:.6f}")
            print(f"Train mIoU       : {train_metrics['miou']:.6f}")
            print(f"Train Flood IoU  : {train_metrics['flood_iou']:.6f}")
            print(f"Val Loss         : {val_loss:.6f}")
            print(f"Accuracy         : {val_metrics['accuracy']:.6f}")
            print(f"Precision        : {val_metrics['precision']:.6f}")
            print(f"Recall           : {val_metrics['recall']:.6f}")
            print(f"F1               : {val_metrics['f1']:.6f}")
            print(f"mIoU             : {val_metrics['miou']:.6f}")
            print(f"Flood IoU        : {val_metrics['flood_iou']:.6f}")
            print(f"Background IoU   : {val_metrics['bg_iou']:.6f}")
            print(f"TN {val_metrics['tn']:,} | FP {val_metrics['fp']:,} | FN {val_metrics['fn']:,} | TP {val_metrics['tp']:,}")
            print(f"Learning Rate    : {current_lr:.2e}")

            if val_metrics["flood_iou"] > best_flood_iou:
                best_flood_iou = val_metrics["flood_iou"]
                best_metrics = {"loss": val_loss, "epoch": epoch + 1, **val_metrics}
                best_state = build_state(epoch, rng_states)
                # In checkpoint_best.pth "model_state_dict" holds the weights that were
                # validated (EMA when enabled), so Version 4 notebook cells that call
                # model.load_state_dict(checkpoint["model_state_dict"]) get the best model.
                best_state["raw_model_state_dict"] = best_state["model_state_dict"]
                best_state["model_state_dict"] = eval_model.state_dict()
                best_state["weights_source"] = "ema" if ema is not None else "raw"
                save_checkpoint(best_path, best_state)
                del best_state
                print("\n*** NEW BEST MODEL SAVED (validation flood IoU) ***")
            save_checkpoint(latest_path, build_state(epoch, rng_states))
            if checkpoint_every and (epoch + 1) % checkpoint_every == 0:
                save_checkpoint(directory / f"checkpoint_epoch_{epoch + 1:03d}.pth", build_state(epoch, rng_states))
        if is_ddp():
            dist.barrier()

    if main:
        print_history_summary(history)
        if best_metrics:
            print_metric_block(
                f"{model_name} TRAINING COMPLETE", best_metrics,
                header_lines=[("Best Epoch", f"{best_metrics.get('epoch')} (selected by validation flood IoU)"),
                              ("Validation Loss", f"{best_metrics['loss']:.6f}")],
            )
        print(f"\nBest model saved at:\n{best_path}")
    return model, history, best_metrics
