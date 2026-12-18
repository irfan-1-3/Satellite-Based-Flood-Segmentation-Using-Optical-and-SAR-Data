"""Sen2GF3Floods data pipeline for the unseen-event experiments (Version 7 features, event-level split).

Raw tile order (identical to Version 4 / Version 6):
    [B4, B3, B2, B8, HH, HV]            (6, 256, 256)

Model input built here, deterministically, before normalisation:
    optical stream: [B4, B3, B2, B8, NDWI, NDVI]              channels 0..5
    SAR stream:     [HH_dB, HV_dB, SPAN_dB, RATIO_dB]         channels 6..9

Split: every tile of the held-out flood event (config.HOLDOUT) is the test set; the remaining events are split
at random into training and validation tiles. No tile of the held-out event is used for training, validation,
statistics, class weights, model selection or threshold selection.

Normalisation statistics are computed on the training split only, once, on
rank 0, cached as JSON, and stored inside every checkpoint so evaluation
reuses exactly the statistics the model was trained with.

Class convention: 0 = Background, 1 = Flood.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from osgeo import gdal
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Sampler, Subset

from config import (
    AUG_OPTICAL_GAIN,
    AUG_PHOTOMETRIC,
    AUG_SAR_OFFSET_DB,
    BATCH_SIZE,
    CHECKPOINT_DIR,
    FLOOD_WEIGHT_CAP,
    HOLDOUT,
    HOLDOUT_BOXES,
    HOLDOUT_VAL_FRACTION,
    KAGGLE_DATA_ROOT,
    REGIONS_CSV,
    STATS_DIR_NAME,
    NUM_INPUT_CHANNELS,
    NUM_WORKERS,
    OPTICAL_CHANNELS,
    SAR_CHANNELS,
    SAR_DOMAIN,
    SAR_DOMAIN_PROBE_TILES,
    SEED,
    SPECKLE_KERNEL_SIZE,
)

gdal.UseExceptions()

INDEX_EPS = 1e-6
POWER_FLOOR = 1e-12
STATS_FILENAME = "preprocessing_stats.json"


# ============================================================
# RAW DATASET
# ============================================================

def get_sample_id(filename: str) -> int:
    match = re.search(r"_(\d+)\.tiff?$", filename, re.IGNORECASE)
    if match is None:
        raise ValueError(f"Could not determine sample ID from: {filename!r}")
    return int(match.group(1))


class Sen2GF3FloodsDataset(Dataset):
    """Returns the raw [B4, B3, B2, B8, HH, HV] tile and its binary mask."""

    def __init__(self, root=KAGGLE_DATA_ROOT, verbose: bool = True):
        self.root = str(root)
        s2_dir = os.path.join(self.root, "sentinel2")
        gf3_dir = os.path.join(self.root, "gaofen3")
        label_dir = os.path.join(self.root, "label")
        for name, path in (("sentinel2", s2_dir), ("gaofen3", gf3_dir), ("label", label_dir)):
            if not os.path.isdir(path):
                raise FileNotFoundError(f"Missing {name} directory: {path}")
        self.s2_files = self._index(s2_dir)
        self.hh_files = self._index(gf3_dir, contains="hh")
        self.hv_files = self._index(gf3_dir, contains="hv")
        self.label_files = self._index(label_dir)
        complete = set(self.s2_files) & set(self.hh_files) & set(self.hv_files) & set(self.label_files)
        every = set(self.s2_files) | set(self.hh_files) | set(self.hv_files) | set(self.label_files)
        # Sorted IDs + a seeded split reproduce the Version 4 train/val/test tiles.
        self.sample_ids = sorted(complete)
        if not self.sample_ids:
            raise RuntimeError("No complete Sentinel-2 / GF-3 / label samples were found.")
        if verbose:
            missing = sorted(every - complete)
            if missing:
                print(f"Warning: {len(missing)} sample IDs are missing one or more files. First: {missing[:10]}")
            print(f"Complete samples found: {len(self.sample_ids)}")

    @staticmethod
    def _index(directory: str, contains: str | None = None) -> dict[int, str]:
        result = {}
        for filename in os.listdir(directory):
            lowered = filename.lower()
            if lowered.endswith((".tif", ".tiff")) and (contains is None or contains in lowered):
                result[get_sample_id(filename)] = os.path.join(directory, filename)
        return result

    @staticmethod
    def _read(path: str) -> np.ndarray:
        source = gdal.Open(path)
        if source is None:
            raise FileNotFoundError(f"Could not open: {path}")
        return source.ReadAsArray().astype(np.float32)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int):
        sample_id = self.sample_ids[index]
        sentinel = self._read(self.s2_files[sample_id])
        if sentinel.shape != (4, 256, 256):
            raise ValueError(f"Sample {sample_id}: expected Sentinel-2 shape (4, 256, 256), got {sentinel.shape}")
        hh = self._read(self.hh_files[sample_id])
        hv = self._read(self.hv_files[sample_id])
        label = self._read(self.label_files[sample_id])
        for name, array in (("HH", hh), ("HV", hv), ("label", label)):
            if array.shape != (256, 256):
                raise ValueError(f"Sample {sample_id}: {name} has shape {array.shape}, expected (256, 256)")
        # Source TIFF band order is B2, B3, B4, B8 -> stored as B4, B3, B2, B8
        # (Red, Green, Blue, NIR), matching the RGB order of the pretrained stem.
        image = np.stack((sentinel[2], sentinel[1], sentinel[0], sentinel[3], hh, hv))  # (6, 256, 256)
        image = torch.nan_to_num(torch.from_numpy(image), nan=0.0, posinf=0.0, neginf=0.0)
        mask = torch.from_numpy((label == 1).astype(np.int64))  # (256, 256); 1 = flood
        return image, mask


def load_tile_regions(path=REGIONS_CSV) -> dict[int, dict]:
    """tile_id -> {"lon", "lat", "region"} from the region-clustering CSV."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Region file not found: {path}. Run the region-clustering cell first, or set REGIONS_CSV."
        )
    tiles = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            tiles[int(row["tile_id"])] = {
                "lon": float(row["lon"]), "lat": float(row["lat"]), "region": int(row.get("region", -1) or -1),
            }
    return tiles


def in_holdout(lon: float, lat: float, holdout: str = HOLDOUT) -> bool:
    return any(lon_min <= lon <= lon_max and lat_min <= lat <= lat_max
               for lon_min, lon_max, lat_min, lat_max in HOLDOUT_BOXES[holdout])


def create_dataset_splits(dataset: "Sen2GF3FloodsDataset", seed: int = SEED, holdout: str = HOLDOUT,
                          regions_path=REGIONS_CSV, verbose: bool = True):
    """Event-level split: held-out event -> test; other events -> random train / validation."""
    tiles = load_tile_regions(regions_path)
    missing = [sample_id for sample_id in dataset.sample_ids if sample_id not in tiles]
    if missing:
        raise RuntimeError(f"{len(missing)} tiles have no entry in {regions_path} (first: {missing[:5]}).")

    test_indices, other_indices = [], []
    for index, sample_id in enumerate(dataset.sample_ids):
        tile = tiles[sample_id]
        (test_indices if in_holdout(tile["lon"], tile["lat"], holdout) else other_indices).append(index)
    if not test_indices:
        raise RuntimeError(f"No tiles fall inside the held-out boxes of {holdout!r}.")

    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(other_indices), generator=generator).tolist()
    val_size = int(round(HOLDOUT_VAL_FRACTION * len(other_indices)))
    val_indices = sorted(other_indices[i] for i in order[:val_size])
    train_indices = sorted(other_indices[i] for i in order[val_size:])

    if verbose:
        def regions_of(indices):
            counts = {}
            for index in indices:
                region = tiles[dataset.sample_ids[index]]["region"]
                counts[region] = counts.get(region, 0) + 1
            return dict(sorted(counts.items()))
        print("\n" + "=" * 65)
        print(f"UNSEEN-EVENT SPLIT (held-out event: {holdout})")
        print("=" * 65)
        print(f"{'Train tiles':<20} : {len(train_indices):,}  regions {regions_of(train_indices)}")
        print(f"{'Validation tiles':<20} : {len(val_indices):,}  regions {regions_of(val_indices)}")
        print(f"{'Test tiles':<20} : {len(test_indices):,}  regions {regions_of(test_indices)}")
        print("=" * 65)
        test_regions = set(regions_of(test_indices))
        leaked = test_regions & set(regions_of(other_indices))
        if leaked:
            print(f"WARNING: regions {sorted(leaked)} have tiles on both sides of the split; "
                  "check HOLDOUT_BOXES in config.py.")
    return Subset(dataset, train_indices), Subset(dataset, val_indices), Subset(dataset, test_indices)


# ============================================================
# DETERMINISTIC MODALITY-AWARE FEATURES
# ============================================================

def sar_to_db(sar: torch.Tensor, sar_domain: str, sar_floor: float) -> torch.Tensor:
    """(2, H, W) GF-3 HH/HV -> dB. Linear data is floored before the logarithm."""
    if sar_domain == "db":
        return sar
    if sar_domain == "linear":
        return 10.0 * torch.log10(sar.clamp_min(sar_floor))
    raise ValueError(f"sar_domain must be 'db' or 'linear', got {sar_domain!r}")


def build_features(raw: torch.Tensor, sar_domain: str, sar_floor: float) -> torch.Tensor:
    """Raw (6, H, W) [B4, B3, B2, B8, HH, HV] -> model input (10, H, W).

    Optical: NDWI = (G - NIR) / (G + NIR), NDVI = (NIR - R) / (NIR + R).
    SAR: dB backscatter, plus the span HH + HV averaged in linear power over a
    small window (multilook-style speckle reduction, so the mean is unbiased)
    and the cross-polarisation ratio HV / HH of the same smoothed powers.
    """
    optical = raw[:4].clamp_min(0.0)                                   # (4, H, W)
    red, green, nir = optical[0], optical[1], optical[3]
    ndwi = (green - nir) / (green + nir + INDEX_EPS)                   # (H, W) in [-1, 1]
    ndvi = (nir - red) / (nir + red + INDEX_EPS)                       # (H, W) in [-1, 1]

    sar_db = sar_to_db(raw[4:6], sar_domain, sar_floor)                # (2, H, W)
    power = torch.pow(10.0, sar_db.clamp(-80.0, 80.0) / 10.0)          # (2, H, W) linear power
    pad = SPECKLE_KERNEL_SIZE // 2
    smoothed = F.avg_pool2d(
        F.pad(power.unsqueeze(0), (pad, pad, pad, pad), mode="reflect"),
        kernel_size=SPECKLE_KERNEL_SIZE, stride=1,
    ).squeeze(0).clamp_min(POWER_FLOOR)                                # (2, H, W)
    span_db = 10.0 * torch.log10(smoothed[0] + smoothed[1])            # (H, W)
    ratio_db = 10.0 * torch.log10(smoothed[1]) - 10.0 * torch.log10(smoothed[0])  # (H, W)

    return torch.cat(
        (optical, ndwi.unsqueeze(0), ndvi.unsqueeze(0), sar_db, span_db.unsqueeze(0), ratio_db.unsqueeze(0)),
        dim=0,
    )                                                                  # (10, H, W)


class _FeatureDataset(Dataset):
    """Un-normalised, un-augmented features; used only for the statistics pass."""

    def __init__(self, subset: Dataset, sar_domain: str, sar_floor: float):
        self.subset, self.sar_domain, self.sar_floor = subset, sar_domain, sar_floor

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        raw, mask = self.subset[index]
        return build_features(raw, self.sar_domain, self.sar_floor), mask


# ============================================================
# TRAIN-ONLY STATISTICS
# ============================================================

STATS_STRIDE = 4  # statistics use every 4th training tile (plenty for mean/std/class ratio)


def probe_sar_domain(train_subset: Dataset, requested: str = SAR_DOMAIN, tiles: int = SAR_DOMAIN_PROBE_TILES):
    """Decide whether GF-3 values are dB or linear, and pick the linear floor."""
    if requested not in {"auto", "db", "linear"}:
        raise ValueError(f"SAR_DOMAIN must be 'auto', 'db' or 'linear', got {requested!r}")
    count = min(tiles, len(train_subset))
    indices = np.linspace(0, len(train_subset) - 1, count).round().astype(int).tolist()
    values = torch.cat([train_subset[index][0][4:6, ::4, ::4].reshape(-1) for index in indices])
    negative_fraction = float((values < 0).float().mean())
    domain = requested if requested != "auto" else ("db" if negative_fraction > 0.01 else "linear")
    floor = 1.0
    if domain == "linear":
        positive = values[values > 0]
        floor = float(torch.quantile(positive, 0.001)) if positive.numel() else 1e-6
        floor = max(floor, 1e-10)
    return domain, floor, negative_fraction


@torch.no_grad()
def compute_statistics(train_subset: Dataset, sar_domain: str, sar_floor: float,
                       batch_size: int = BATCH_SIZE, num_workers: int = NUM_WORKERS):
    """Per-channel mean/std of the 10 input features and class pixel counts (train only)."""
    loader = DataLoader(_FeatureDataset(train_subset, sar_domain, sar_floor),
                        batch_size=max(batch_size, 16), shuffle=False, num_workers=num_workers)
    pixel_sum = torch.zeros(NUM_INPUT_CHANNELS, dtype=torch.float64)
    square_sum = torch.zeros(NUM_INPUT_CHANNELS, dtype=torch.float64)
    class_counts = torch.zeros(2, dtype=torch.long)
    pixels = 0
    for features, masks in loader:
        features = features.to(torch.float64)                          # (B, 10, H, W)
        pixel_sum += features.sum(dim=(0, 2, 3))
        square_sum += features.square().sum(dim=(0, 2, 3))
        pixels += features.shape[0] * features.shape[2] * features.shape[3]
        class_counts += torch.bincount(masks.reshape(-1), minlength=2)
    mean = pixel_sum / pixels
    std = (square_sum / pixels - mean.square()).clamp_min(1e-12).sqrt()
    return mean.float(), std.float(), class_counts


def compute_class_weights(class_counts: torch.Tensor, cap: float = FLOOD_WEIGHT_CAP):
    """Index 0 = background weight (1.0), index 1 = flood weight."""
    background, flood = class_counts.tolist()
    flood_weight = min(math.sqrt(background / max(flood, 1)), cap)
    return torch.tensor((1.0, flood_weight), dtype=torch.float32), flood_weight


def _stats_path() -> Path:
    return Path(CHECKPOINT_DIR) / STATS_DIR_NAME / STATS_FILENAME


def _load_cached_stats(path: Path, seed: int, total_samples: int):
    if not path.exists():
        return None
    try:
        cached = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    valid = (
        cached.get("seed") == seed
        and cached.get("holdout") == HOLDOUT
        and cached.get("stats_stride") == STATS_STRIDE
        and cached.get("total_samples") == total_samples
        and cached.get("channels") == list(OPTICAL_CHANNELS + SAR_CHANNELS)
        and cached.get("requested_sar_domain") == SAR_DOMAIN
        and cached.get("speckle_kernel_size") == SPECKLE_KERNEL_SIZE
    )
    return cached if valid else None


def get_preprocessing(train_subset: Dataset, seed: int, total_samples: int,
                      batch_size: int, num_workers: int) -> dict:
    """Compute (rank 0) or load (all ranks) the train-only preprocessing record."""
    ddp = dist.is_available() and dist.is_initialized()
    main = not ddp or dist.get_rank() == 0
    path = _stats_path()
    if main and _load_cached_stats(path, seed, total_samples) is None:
        domain, floor, negative_fraction = probe_sar_domain(train_subset)
        print(f"GF-3 domain: {domain} (negative fraction {negative_fraction:.4f}, linear floor {floor:.3e})")
        print("Computing train-only feature statistics (one pass over the training split)...")
        sampled = torch.utils.data.Subset(train_subset, range(0, len(train_subset), STATS_STRIDE))
        mean, std, class_counts = compute_statistics(sampled, domain, floor, batch_size, num_workers)
        record = {
            "seed": seed, "holdout": HOLDOUT, "train_tiles": len(train_subset),
            "total_samples": total_samples, "stats_stride": STATS_STRIDE,
            "channels": list(OPTICAL_CHANNELS + SAR_CHANNELS),
            "requested_sar_domain": SAR_DOMAIN, "speckle_kernel_size": SPECKLE_KERNEL_SIZE,
            "sar_domain": domain, "sar_floor": floor,
            "mean": mean.tolist(), "std": std.tolist(), "class_counts": class_counts.tolist(),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2))
        os.replace(temporary, path)
    if ddp:
        dist.barrier()  # other ranks wait here until rank 0 has written the cache
    record = _load_cached_stats(path, seed, total_samples)
    if record is None:
        raise RuntimeError(f"Preprocessing statistics are missing or stale: {path}")
    return record


# ============================================================
# TRANSFORM DATASET
# ============================================================

class FloodTransformDataset(Dataset):
    """Augment (train only) -> build 10-channel features -> normalise."""

    def __init__(self, subset: Dataset, preprocessing: dict, augment: bool = False):
        self.subset = subset
        self.sar_domain = preprocessing["sar_domain"]
        self.sar_floor = float(preprocessing["sar_floor"])
        self.mean = torch.as_tensor(preprocessing["mean"], dtype=torch.float32)[:, None, None]
        self.std = torch.as_tensor(preprocessing["std"], dtype=torch.float32)[:, None, None].clamp_min(1e-6)
        self.augment = augment

    def __len__(self):
        return len(self.subset)

    def _photometric(self, raw: torch.Tensor) -> torch.Tensor:
        raw = raw.clone()
        gain = 1.0 + (2.0 * torch.rand(()) - 1.0) * AUG_OPTICAL_GAIN
        raw[:4] = raw[:4] * gain                       # NDWI / NDVI are invariant to this gain
        offset_db = torch.randn(()) * AUG_SAR_OFFSET_DB
        if self.sar_domain == "db":
            raw[4:6] = raw[4:6] + offset_db            # shared offset keeps the HV/HH ratio
        else:
            raw[4:6] = raw[4:6] * torch.pow(10.0, offset_db / 10.0)
        return raw

    def __getitem__(self, index):
        raw, mask = self.subset[index]                 # (6, H, W), (H, W)
        if self.augment:
            if torch.rand(()) < 0.5:
                raw, mask = raw.flip(-1), mask.flip(-1)
            if torch.rand(()) < 0.5:
                raw, mask = raw.flip(-2), mask.flip(-2)
            turns = int(torch.randint(0, 4, ()).item())
            if turns:
                raw = torch.rot90(raw, turns, dims=(-2, -1))
                mask = torch.rot90(mask, turns, dims=(-2, -1))
            if AUG_PHOTOMETRIC:
                raw = self._photometric(raw)
        features = build_features(raw, self.sar_domain, self.sar_floor)   # (10, H, W)
        return ((features - self.mean) / self.std).contiguous(), mask.contiguous()


# ============================================================
# EXACT DISTRIBUTED EVALUATION SAMPLER
# ============================================================

class DistributedEvalSampler(Sampler):
    """Shards validation/test across ranks with no padding and no duplicates.

    ``DistributedSampler`` pads to a multiple of the world size, which would
    count some tiles twice and inflate the confusion matrix. Here every tile
    is evaluated exactly once across all ranks.
    """

    def __init__(self, dataset: Dataset, num_replicas: int | None = None, rank: int | None = None):
        if num_replicas is None:
            num_replicas = dist.get_world_size()
        if rank is None:
            rank = dist.get_rank()
        self.indices = list(range(rank, len(dataset), num_replicas))

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


# ============================================================
# COMPLETE DATA PREPARATION
# ============================================================

def prepare_data(batch_size: int = BATCH_SIZE, num_workers: int = NUM_WORKERS, seed: int = SEED,
                 flood_weight_cap: float = FLOOD_WEIGHT_CAP, preprocessing: dict | None = None):
    """Build splits, statistics, datasets, DDP-aware samplers and loaders.

    Call AFTER DDP initialisation. Pass ``preprocessing`` (for example
    ``checkpoint["preprocessing"]``) to reuse stored statistics instead of the
    cached / freshly computed ones.
    """
    ddp = dist.is_available() and dist.is_initialized()
    main = not ddp or dist.get_rank() == 0
    dataset = Sen2GF3FloodsDataset(verbose=main)
    train_raw, val_raw, test_raw = create_dataset_splits(dataset, seed, verbose=main)
    if preprocessing is None:
        preprocessing = get_preprocessing(train_raw, seed, len(dataset), batch_size, num_workers)
    class_counts = torch.as_tensor(preprocessing["class_counts"], dtype=torch.long)
    class_weights, flood_weight = compute_class_weights(class_counts, flood_weight_cap)

    train = FloodTransformDataset(train_raw, preprocessing, augment=True)
    validation = FloodTransformDataset(val_raw, preprocessing, augment=False)
    test = FloodTransformDataset(test_raw, preprocessing, augment=False)

    if ddp:
        world_size, rank = dist.get_world_size(), dist.get_rank()
        train_sampler = DistributedSampler(train, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
        val_sampler = DistributedEvalSampler(validation, world_size, rank)
        test_sampler = DistributedEvalSampler(test, world_size, rank)
    else:
        train_sampler = val_sampler = test_sampler = None

    loader_options = {"num_workers": num_workers, "pin_memory": torch.cuda.is_available()}
    if num_workers > 0:
        loader_options.update({"persistent_workers": True, "prefetch_factor": 2})
    train_loader = DataLoader(
        train, batch_size=batch_size, sampler=train_sampler, shuffle=train_sampler is None,
        drop_last=True, generator=torch.Generator().manual_seed(seed), **loader_options,
    )
    val_loader = DataLoader(validation, batch_size=batch_size, sampler=val_sampler, shuffle=False, **loader_options)
    test_loader = DataLoader(test, batch_size=batch_size, sampler=test_sampler, shuffle=False, **loader_options)

    return {
        "dataset": dataset,
        "train_dataset": train_raw, "val_dataset": val_raw, "test_dataset": test_raw,
        "transformer_train_dataset": train, "transformer_val_dataset": validation,
        "transformer_test_dataset": test,
        "train_loader": train_loader, "val_loader": val_loader, "test_loader": test_loader,
        "train_sampler": train_sampler, "val_sampler": val_sampler, "test_sampler": test_sampler,
        "preprocessing": preprocessing, "holdout": HOLDOUT,
        "channel_mean": torch.as_tensor(preprocessing["mean"], dtype=torch.float32),
        "channel_std": torch.as_tensor(preprocessing["std"], dtype=torch.float32),
        "train_class_counts": class_counts,
        "class_weights": class_weights, "flood_weight": flood_weight,
    }
