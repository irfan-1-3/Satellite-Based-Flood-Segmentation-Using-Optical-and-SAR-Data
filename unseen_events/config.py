"""Unseen-event (held-out flood event) experiments on Sen2GF3Floods.

Version 7 pipeline (DualSeg-RB) and a single-stream SegFormer baseline, trained on all flood events except one
held-out event and tested only on that event. Choose the run with two environment variables:

    HOLDOUT=harbin MODEL_VARIANT=dualseg_rb torchrun --nproc_per_node=2 model_train_ddp.py
    HOLDOUT=harbin MODEL_VARIANT=segformer  torchrun --nproc_per_node=2 model_train_ddp.py

Target runtime: 2x NVIDIA Tesla T4 (15 GB each).

Class convention everywhere: 0 = Background, 1 = Flood.
"""

import os
from pathlib import Path


# ------------------------------------------------------------
# Reproducibility / data
# ------------------------------------------------------------
SEED = 42
KAGGLE_DATA_ROOT = Path(
    "/kaggle/input/datasets/sakshamshukla191/sen2gf3floods/Sen2GF3Floods"
)
# Random-split ratios of Versions 4 and 7 (kept for reference; the unseen-event split below replaces them).
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10

# ------------------------------------------------------------
# Unseen-event split
# ------------------------------------------------------------
# tile_regions.csv comes from the region-clustering notebook cell (columns tile_id, lon, lat, flood_px, region).
REGIONS_CSV = Path(os.environ.get("REGIONS_CSV", "/kaggle/working/tile_regions.csv"))
# Each held-out set is defined by tile-centre coordinates (lon_min, lon_max, lat_min, lat_max), so it does not
# depend on the cluster numbering. Event names follow Table 2 of the Sen2GF3Floods paper.
HOLDOUT_BOXES = {
    "harbin": [(124.0, 130.0, 43.0, 48.0)],             # Harbin 2023, riverine (~3,239 tiles)
    "nanchang": [(115.0, 118.0, 27.0, 30.0)],           # Nanchang / Poyang 2020, riverine (~1,466 tiles)
    "guilin_wuzhou": [(108.0, 113.0, 22.0, 27.0)],      # Guilin + Wuzhou 2024 (~858 tiles)
}
HOLDOUT = os.environ.get("HOLDOUT", "harbin").lower()
if HOLDOUT not in HOLDOUT_BOXES:
    raise ValueError(f"HOLDOUT must be one of {sorted(HOLDOUT_BOXES)}, got {HOLDOUT!r}")
HOLDOUT_VAL_FRACTION = 0.10       # validation tiles drawn at random from the training events only

# Model variant: "dualseg_rb" (Version 7) or "segformer" (single MiT-B2 on the same 10 stacked channels).
MODEL_VARIANT = os.environ.get("MODEL_VARIANT", "dualseg_rb").lower()
if MODEL_VARIANT not in {"dualseg_rb", "segformer"}:
    raise ValueError(f"MODEL_VARIANT must be 'dualseg_rb' or 'segformer', got {MODEL_VARIANT!r}")

# ------------------------------------------------------------
# Input features
# ------------------------------------------------------------
# The model input is a 10-channel tensor built deterministically in dataset.py:
#   optical stream (6): B4, B3, B2, B8, NDWI, NDVI
#   SAR stream     (4): HH_dB, HV_dB, SPAN_dB (3x3 speckle-reduced), HV/HH ratio_dB
# MNDWI needs a SWIR band (B11/B12). Sen2GF3Floods ships only B2/B3/B4/B8, so
# MNDWI cannot be computed; NDVI is used as the second deterministic index.
OPTICAL_CHANNELS = ("B4", "B3", "B2", "B8", "NDWI", "NDVI")
SAR_CHANNELS = ("HH_dB", "HV_dB", "SPAN_dB", "RATIO_dB")
NUM_OPTICAL_CHANNELS = len(OPTICAL_CHANNELS)
NUM_SAR_CHANNELS = len(SAR_CHANNELS)
NUM_INPUT_CHANNELS = NUM_OPTICAL_CHANNELS + NUM_SAR_CHANNELS

# GF-3 value domain. "auto" inspects a sample of training tiles: if the data
# contains negative values it is treated as already being in dB, otherwise as
# linear intensity/amplitude that is converted with 10*log10. Force "db" or
# "linear" here if you know the domain.
SAR_DOMAIN = "auto"
SAR_DOMAIN_PROBE_TILES = 256
SPECKLE_KERNEL_SIZE = 3

# Train-only photometric augmentation (on top of flips / 90-degree rotations).
AUG_PHOTOMETRIC = True
AUG_OPTICAL_GAIN = 0.10      # reflectance gain drawn from [1 - g, 1 + g]
AUG_SAR_OFFSET_DB = 0.50     # calibration offset in dB, drawn from N(0, sigma)

# ------------------------------------------------------------
# Training
# ------------------------------------------------------------
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", 40))   # same shortened schedule for every run
BATCH_SIZE = 4               # per GPU; effective batch size is 8 on 2 GPUs
NUM_WORKERS = 2              # per DDP process
USE_AMP = True               # torch.amp fp16 + GradScaler (T4 has no bfloat16)
CHECKPOINT_DIR = Path("/kaggle/working/flood_model_checkpoints")
MODEL_NAME = f"UnseenEvent_{MODEL_VARIANT}_{HOLDOUT}"
# Train-only statistics depend only on the held-out event, so both model variants share one cache.
STATS_DIR_NAME = f"UnseenEvent_stats_{HOLDOUT}"
# 0 disables periodic checkpoints. Each checkpoint is roughly 0.9 GB (weights,
# EMA weights, AdamW state), so periodic copies can fill /kaggle/working.
CHECKPOINT_EVERY = 0

# ------------------------------------------------------------
# Model
# ------------------------------------------------------------
MODEL_ID = "nvidia/mit-b2"
NUM_CLASSES = 2
DECODER_DIM = 256            # SegFormer MLP decoder width at 1/4 resolution
REFINE_DIM = 128             # boundary refinement width at 1/2 resolution
FULL_RES_DIM = 64            # final refinement width at full resolution
DETAIL_FULL_DIM = 32         # full-resolution detail features
DETAIL_HALF_DIM = 64         # 1/2-resolution detail skip features
SAR_STEM_DIM = 32            # depthwise-separable SAR stem width
SAR_STEM_BLOCKS = 2
FUSION_HEADS = (4, 4, 8, 8)
CROSS_ATTENTION_FROM_STAGE = 2   # 0-indexed: cross-attention at stages 3 and 4
DECODER_DROPOUT = 0.10
ENCODER_DROP_PATH = 0.15     # stochastic depth inside both MiT-B2 encoders
DECODER_DROP_PATH = 0.05     # stochastic depth inside residual refinement blocks

# ------------------------------------------------------------
# Loss: weighted CE + Focal-Tversky + Lovasz-Softmax (+ auxiliaries)
# ------------------------------------------------------------
FLOOD_WEIGHT_CAP = 2.0       # cap on sqrt(background/flood) CE weight (~3.7 uncapped)
CE_WEIGHT = 1.0
FOCAL_TVERSKY_WEIGHT = 0.5
TVERSKY_ALPHA = 0.5          # false-positive weight
TVERSKY_BETA = 0.5           # false-negative weight
FOCAL_TVERSKY_GAMMA = 0.75   # exponent on (1 - Tversky index)
LOVASZ_WEIGHT = 0.5
AUX_WEIGHT = 0.3             # deep supervision on the 1/4-resolution decoder
BOUNDARY_WEIGHT = 0.1        # auxiliary boundary head
BOUNDARY_KERNEL_SIZE = 3

# ------------------------------------------------------------
# Optimisation
# ------------------------------------------------------------
ENCODER_LR = 2e-5            # pretrained MiT-B2 backbones
HEAD_LR = 2e-4               # SAR stem, reliability gates, decoder, heads
WEIGHT_DECAY = 1e-2          # decoupled (AdamW); not applied to norms / biases
WARMUP_EPOCHS = 3            # linear warmup, stepped per iteration
MIN_LR_RATIO = 0.01          # cosine floor as a fraction of each group's LR
MAX_GRAD_NORM = 1.0
USE_EMA = True               # validate / checkpoint an EMA of the weights
EMA_DECAY = 0.9995

# ------------------------------------------------------------
# Calibrated inference
# ------------------------------------------------------------
THRESHOLD_MIN = 0.35
THRESHOLD_MAX = 0.65
THRESHOLD_STEP = 0.01
TTA_ENABLED = True           # orig, hflip, vflip, hvflip

# ------------------------------------------------------------
# Version 4 reference (test split, epoch 89, argmax at 0.50, no TTA)
# ------------------------------------------------------------
V4_BASELINE = {
    "tp": 8_551_592,
    "tn": 130_673_536,
    "fp": 855_513,
    "fn": 756_223,
    "accuracy": 0.988556,
    "precision": 0.909057,
    "recall": 0.918754,
    "f1": 0.913880,
    "miou": 0.914616,
    "flood_iou": 0.841416,
    "bg_iou": 0.987816,
}

# Version 7 test results on the random split (4-flip TTA, tau 0.475), for the random vs unseen comparison.
V7_BASELINE = {
    "tp": 8_454_017,
    "tn": 130_865_429,
    "fp": 663_620,
    "fn": 853_798,
    "accuracy": 0.989226,
    "precision": 0.927216,
    "recall": 0.908271,
    "f1": 0.917646,
    "miou": 0.918181,
    "flood_iou": 0.847824,
    "bg_iou": 0.988538,
}
