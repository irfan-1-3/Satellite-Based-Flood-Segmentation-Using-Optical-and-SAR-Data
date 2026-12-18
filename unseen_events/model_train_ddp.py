"""Unseen-event training entry point (one held-out flood event, one model variant per run).

    HOLDOUT=harbin MODEL_VARIANT=dualseg_rb torchrun --nproc_per_node=2 model_train_ddp.py
    HOLDOUT=harbin MODEL_VARIANT=segformer  torchrun --nproc_per_node=2 model_train_ddp.py

HOLDOUT is one of harbin, nanchang, guilin_wuzhou. The held-out event is never used for training, validation,
statistics, model selection or threshold selection; it is evaluated once at the end.

Trains on 2x Tesla T4 with DDP + fp16 AMP, keeps ``checkpoint_best.pth`` by
validation flood IoU, then calibrates the decision threshold on validation
and evaluates the test split once (raw 0.50 and calibrated 4-flip TTA).
"""

from __future__ import annotations

import json
import math
import os
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.optim as optim

from config import (
    AUX_WEIGHT,
    BATCH_SIZE,
    BOUNDARY_KERNEL_SIZE,
    BOUNDARY_WEIGHT,
    CE_WEIGHT,
    CHECKPOINT_DIR,
    CHECKPOINT_EVERY,
    DECODER_DIM,
    EMA_DECAY,
    ENCODER_LR,
    FOCAL_TVERSKY_GAMMA,
    FOCAL_TVERSKY_WEIGHT,
    HEAD_LR,
    LOVASZ_WEIGHT,
    MAX_GRAD_NORM,
    MIN_LR_RATIO,
    MODEL_ID,
    MODEL_NAME,
    NUM_CLASSES,
    NUM_EPOCHS,
    NUM_WORKERS,
    SEED,
    TTA_ENABLED,
    TVERSKY_ALPHA,
    TVERSKY_BETA,
    USE_AMP,
    USE_EMA,
    HOLDOUT,
    MODEL_VARIANT,
    V7_BASELINE,
    WARMUP_EPOCHS,
    WEIGHT_DECAY,
)
from dataset import prepare_data
from losses import FloodCompositeLoss
from model import build_model
from training import (
    autocast,
    is_ddp,
    is_main_process,
    load_inference_weights,
    print_evaluation_report,
    run_calibrated_evaluation,
    setup_ddp,
    train_model,
    unwrap,
)


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def optimizer_factory(model):
    """AdamW with differential learning rates and decoupled weight decay.

    * pretrained MiT-B2 encoders -> ENCODER_LR
    * SAR stem, reliability gates, detail branch, decoder, heads -> HEAD_LR
    * weight decay is not applied to biases or normalisation parameters
    """
    groups = {
        ("encoder", True): [], ("encoder", False): [],
        ("head", True): [], ("head", False): [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        part = "encoder" if name.startswith(("optical_encoder.", "sar_encoder.", "encoder.")) else "head"
        groups[(part, parameter.ndim > 1)].append(parameter)
    learning_rates = {"encoder": ENCODER_LR, "head": HEAD_LR}
    parameter_groups = [
        {"params": parameters, "lr": learning_rates[part], "weight_decay": WEIGHT_DECAY if decay else 0.0}
        for (part, decay), parameters in groups.items() if parameters
    ]
    return optim.AdamW(parameter_groups, betas=(0.9, 0.999))


def scheduler_factory(optimizer, steps_per_epoch: int):
    """Linear warmup then cosine decay, stepped every iteration."""
    total_steps = max(NUM_EPOCHS * steps_per_epoch, 1)
    warmup_steps = min(WARMUP_EPOCHS * steps_per_epoch, max(total_steps - 1, 0))

    def scale(step: int) -> float:
        if step < warmup_steps:
            return 0.1 + 0.9 * step / max(warmup_steps, 1)
        progress = min((step - warmup_steps) / max(total_steps - warmup_steps, 1), 1.0)
        return MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return optim.lr_scheduler.LambdaLR(optimizer, scale)


def main():
    # DDP must be initialised before the data pipeline and the model are built.
    _, rank, world_size, device = setup_ddp()
    set_seed(SEED + rank)

    data = prepare_data(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, seed=SEED)
    train_loader, val_loader, test_loader = data["train_loader"], data["val_loader"], data["test_loader"]
    preprocessing = data["preprocessing"]
    if is_main_process():
        print("=" * 60)
        print(f"UNSEEN-EVENT RUN: model {MODEL_VARIANT} | held-out event {HOLDOUT} | {NUM_EPOCHS} epochs")
        print("=" * 60)
        print(f"World size {world_size} | device {device} | batch/GPU {BATCH_SIZE} | effective batch {BATCH_SIZE * world_size}")
        print(f"Train/val/test tiles: {len(data['train_dataset'])}/{len(data['val_dataset'])}/{len(data['test_dataset'])}")
        counts = data["train_class_counts"].tolist()
        print(f"Train pixels: background {counts[0]:,} | flood {counts[1]:,} ({counts[1] / max(sum(counts), 1):.2%})")
        print(f"GF-3 domain: {preprocessing['sar_domain']} | flood CE weight: {data['flood_weight']:.4f}")

    model = build_model(
        MODEL_VARIANT, model_id=MODEL_ID, decoder_dim=DECODER_DIM, num_classes=NUM_CLASSES, rank=rank, is_ddp=is_ddp(),
    ).to(device)
    criterion = FloodCompositeLoss(
        class_weights=data["class_weights"].to(device),
        ce_weight=CE_WEIGHT, focal_tversky_weight=FOCAL_TVERSKY_WEIGHT, lovasz_weight=LOVASZ_WEIGHT,
        tversky_alpha=TVERSKY_ALPHA, tversky_beta=TVERSKY_BETA, focal_tversky_gamma=FOCAL_TVERSKY_GAMMA,
        aux_weight=AUX_WEIGHT, boundary_weight=BOUNDARY_WEIGHT, boundary_kernel_size=BOUNDARY_KERNEL_SIZE,
    ).to(device)

    # Sanity check on rank 0 only, in eval mode so BatchNorm statistics stay identical on every rank.
    if is_main_process():
        images, masks = next(iter(val_loader))
        images, masks = images.to(device), masks.to(device)
        model.eval()
        with torch.no_grad(), autocast(device, USE_AMP):
            output = model(images, return_aux=True)
        loss = criterion(output, masks)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        print("-" * 60)
        print(f"Input {tuple(images.shape)} | logits {tuple(output['main'].shape)} | mask {tuple(masks.shape)}")
        print(f"Parameters: {parameters / 1e6:.1f} M | initial loss: {loss.item():.6f}")
        print("-" * 60)
        del images, masks, output, loss
    if is_ddp():
        dist.barrier()

    trained_model, history, best_metrics = train_model(
        model=model, model_name=MODEL_NAME, train_loader=train_loader, val_loader=val_loader,
        num_epochs=NUM_EPOCHS, device=device, checkpoint_dir=CHECKPOINT_DIR, criterion=criterion,
        optimizer_factory=optimizer_factory, scheduler_factory=scheduler_factory,
        scheduler_step_mode="iteration", use_amp=USE_AMP, max_grad_norm=MAX_GRAD_NORM,
        resume_training=True, checkpoint_every=CHECKPOINT_EVERY, use_ema=USE_EMA, ema_decay=EMA_DECAY,
        extra_state={"preprocessing": preprocessing, "model_id": MODEL_ID, "decoder_dim": DECODER_DIM,
                     "num_classes": NUM_CLASSES, "version": "unseen_event",
                     "model_variant": MODEL_VARIANT, "holdout": HOLDOUT},
    )

    # ---- final evaluation with the best (validation flood IoU) checkpoint ----
    checkpoint_directory = CHECKPOINT_DIR / MODEL_NAME
    best_path = checkpoint_directory / "checkpoint_best.pth"
    if is_ddp():
        dist.barrier()
    if not best_path.exists():
        raise FileNotFoundError(f"Best checkpoint was not found: {best_path}")
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    final_model = unwrap(trained_model)
    source = load_inference_weights(final_model, checkpoint)
    results = run_calibrated_evaluation(
        final_model, val_loader, test_loader, criterion, device, use_amp=USE_AMP, tta=TTA_ENABLED,
    )
    if is_main_process():
        results.update({"checkpoint_epoch": int(checkpoint["epoch"]), "weights_source": source,
                        "best_val_metrics": best_metrics, "model_variant": MODEL_VARIANT,
                        "holdout": HOLDOUT, "test_tiles": len(data["test_dataset"]),
                        "v7_random_split": V7_BASELINE})
        print(f"\nBest checkpoint loaded: {best_path} ({source} weights)")
        print_evaluation_report(
            results, {"V7 random": V7_BASELINE}, current_name=f"{HOLDOUT}",
            comparison_title=f"RANDOM SPLIT (V7, all events) vs UNSEEN EVENT ({HOLDOUT}, {MODEL_VARIANT})",
        )
        results_path = checkpoint_directory / "test_results.json"
        results_path.write_text(json.dumps(results, indent=2))
        print(f"Saved: {results_path}")
    if is_ddp():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
