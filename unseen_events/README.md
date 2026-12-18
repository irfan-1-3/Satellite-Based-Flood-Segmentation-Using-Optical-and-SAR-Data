# Unseen-event evaluation

The main results use a random 80/10/10 tile split, as the dataset paper does, so test tiles come from the same flood
events as the training tiles. Here a whole flood event is held out instead. It is never used for training, validation,
normalisation statistics, class weights, checkpoint selection or threshold selection, and is tested once at the end.

Two models are trained with the same 10-channel input, loss, optimiser, schedule, threshold calibration and TTA:

| `MODEL_VARIANT` | Model | Parameters |
|---|---|---|
| `dualseg_rb` | DualSeg-RB, same as the main model | 56.9 M |
| `segformer` | One MiT-B2 encoder on the 10 stacked channels + standard SegFormer MLP decoder | 24.7 M |

## Results on the held-out event

4-flip TTA, threshold chosen on validation, 40 epochs.

| Held-out event (`HOLDOUT`) | Test tiles | Model | Precision | Recall | F1 | mIoU | Flood IoU |
|---|---|---|---|---|---|---|---|
| Harbin (`harbin`) | 3,239 | DualSeg-RB | 0.8461 | 0.8907 | 0.8678 | 0.8781 | 0.7665 |
| | | SegFormer | 0.8867 | 0.8617 | **0.8740** | **0.8834** | **0.7762** |
| Nanchang (`nanchang`) | 1,466 | DualSeg-RB | 0.9366 | 0.8770 | **0.9058** | **0.8809** | **0.8278** |
| | | SegFormer | 0.8656 | 0.9167 | 0.8904 | 0.8598 | 0.8024 |
| Guilin + Wuzhou (`guilin_wuzhou`) | 858 | DualSeg-RB | 0.7509 | 0.8181 | **0.7831** | **0.8110** | **0.6435** |
| | | SegFormer | 0.7899 | 0.7462 | 0.7674 | 0.8006 | 0.6226 |
| **Mean** | | DualSeg-RB | | | **0.8522** | **0.8567** | **0.7459** |
| | | SegFormer | | | 0.8439 | 0.8479 | 0.7337 |

Flood IoU on seen events (validation) against the unseen event (test):

| Held-out event | DualSeg-RB | SegFormer |
|---|---|---|
| Harbin | 0.8424 → 0.7665 | 0.8224 → 0.7762 |
| Nanchang | 0.8205 → 0.8278 | 0.7921 → 0.8024 |
| Guilin + Wuzhou | 0.8554 → 0.6435 | 0.8280 → 0.6226 |

- Random-split scores overstate performance on new floods, and by how much depends on the event.
- DualSeg-RB is better on two of three events (+1.2 points flood IoU on average), but its drop on unseen events is no
  smaller than SegFormer's.
- Guilin + Wuzhou is a failure case for both models.

**Caveats:** one run per setting with one seed, so gaps of about 1 point may be noise. These runs use 40 epochs against
100 for the main result. The two models also differ in size.

## Run

Each held-out event is defined by tile-centre coordinates in `HOLDOUT_BOXES` in `config.py`. `tile_regions.csv` lists
the centre coordinates, flood pixels and spatial cluster of every tile. From this folder:

```bash
REGIONS_CSV=tile_regions.csv HOLDOUT=harbin MODEL_VARIANT=dualseg_rb torchrun --nproc_per_node=2 model_train_ddp.py
REGIONS_CSV=tile_regions.csv HOLDOUT=harbin MODEL_VARIANT=segformer torchrun --nproc_per_node=2 model_train_ddp.py
```

Repeat with `HOLDOUT=nanchang` and `HOLDOUT=guilin_wuzhou`. Set the dataset path in `config.py` first. Runs resume from
`checkpoint_latest.pth`, and results are saved to `test_results.json` in the run's checkpoint folder.

The folder has its own copies of the modules because the split, config and model options differ from the main experiment.
