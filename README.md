# Satellite-Based Flood Segmentation Using Optical and SAR Data

Pixel-level flood mapping from **pre-flood Sentinel-2 optical** and **post-flood Gaofen-3 SAR** imagery, trained on the
[Sen2GF3Floods](https://doi.org/10.57760/sciencedb.25341) dataset.

The model, **DualSeg-RB** (dual-stream SegFormer with **R**eliability-gated fusion and **B**oundary refinement), gives
each sensor its own pretrained encoder and learns, per pixel, how much to trust each one. It reaches **0.9182 mIoU** and
**0.8478 flood IoU** on 2,149 test tiles.

## Results

Test split, 2,149 tiles. All rows are our own implementations.

| Model | F1 | mIoU | Flood IoU |
|---|---|---|---|
| U-Net | 0.8699 | 0.8759 | – |
| SegFormer | 0.8901 | 0.8933 | – |
| U-Net++ | 0.8918 | 0.8947 | – |
| DualSeg-HR (previous version) | 0.9139 | 0.9146 | 0.8414 |
| DualSeg-RB, no TTA, threshold 0.50 | 0.9168 | 0.9174 | 0.8463 |
| **DualSeg-RB, 4-flip TTA, threshold 0.475** | **0.9176** | **0.9182** | **0.8478** |

Precision is 0.9272 and recall 0.9083 for the last row. Metrics come from pixel counts summed over the whole test split,
and the threshold was chosen on validation data only.

The dataset paper reports 0.8727 mIoU for SegFormer and 0.9367 for U-Net++, its best model, which is higher than ours. It
does not say how its metrics were accumulated, so that comparison is only indicative.

### Floods the model has never seen

With a random tile split, the test tiles come from flood events that are also in training. Holding out whole events is a
harder and more realistic test:

| Held-out event | DualSeg-RB flood IoU | SegFormer flood IoU |
|---|---|---|
| Nanchang | **0.8278** | 0.8024 |
| Harbin | 0.7665 | **0.7762** |
| Guilin + Wuzhou | **0.6435** | 0.6226 |
| **Mean** | **0.7459** | 0.7337 |

Scores drop on most new events, and DualSeg-RB's lead is small. See [unseen_events](unseen_events/README.md) for the
method, full metrics and caveats.

### Where the errors are

![Error analysis by boundary distance, component size and confidence](assets/error_analysis.png)

On the validation split, about 75% of wrong pixels lie within 1 pixel of a flood boundary and 83% within 2 pixels. The
labels were made semi-automatically, so part of this is probably label noise.

![Optical, SAR, ground truth, prediction and errors for three hard validation tiles](assets/hard_examples.png)

*Three of the tiles with the most errors in the validation split, not typical results. Last column: red = false flood,
blue = missed flood, grey = correct flood.*

## Model

<img src="assets/architecture.png" alt="DualSeg-RB architecture" width="620">

- **Input, 10 channels.** Optical: B4, B3, B2, B8, NDWI, NDVI. SAR: HH and HV in dB, total power (SPAN) and HV/HH ratio.
- **Two MiT-B2 encoders** (`nvidia/mit-b2`) with separate weights. A small SAR stem turns the four SAR channels into a
  3-channel image so the pretrained first layer can be used unchanged.
- **Reliability-gated fusion** at all four scales: a channel gate, plus a per-pixel softmax over {optical, SAR}.
  Bidirectional cross-attention is added at the two deepest scales.
- **Boundary refinement.** A SegFormer MLP decoder works at 1/4 resolution, then residual blocks refine to 1/2 and full
  resolution using a detail branch that reads the raw bands.
- **56.9 M parameters.**

## Training

| | |
|---|---|
| Split | Random 80/10/10, seed 42: 17,186 / 2,148 / 2,149 tiles |
| Loss | Weighted CE + 0.5 Focal-Tversky + 0.5 Lovász-Softmax, plus auxiliary (0.3) and boundary (0.1) heads |
| Optimiser | AdamW, learning rate 2e-5 (encoders) and 2e-4 (the rest), weight decay 0.01 |
| Schedule | 100 epochs, 3 warm-up epochs, cosine decay |
| Regularisation | Stochastic depth, weight EMA (0.9995), flips, rotations, small radiometric changes |
| Hardware | 2 × Tesla T4 on Kaggle, PyTorch DDP, mixed precision, SyncBatchNorm, 4 tiles per GPU |
| Best checkpoint | Highest validation flood IoU (epoch 87) |

## Run it

Training needs an NVIDIA GPU.

1. Install the packages. GDAL must match your system version, so conda is the easiest route.

   ```bash
   conda install -c conda-forge gdal
   pip install torch transformers numpy scipy matplotlib tqdm
   ```

2. Download [Sen2GF3Floods](https://doi.org/10.57760/sciencedb.25341). It should contain `sentinel2/`, `gaofen3/` and
   `label/`.

3. In `config.py`, set `KAGGLE_DATA_ROOT` to the dataset folder and `CHECKPOINT_DIR` to where checkpoints should go.

4. Train on two GPUs, then evaluate:

   ```bash
   torchrun --nproc_per_node=2 model_train_ddp.py
   python evaluate.py
   python error_analysis.py
   ```

   For one GPU, use `python model_train_ddp.py`. Training resumes from `checkpoint_latest.pth` if it exists.

`evaluate.py` searches thresholds in steps of 0.01. The 0.475 above comes from a finer search; mIoU is 0.9182 either way.
Trained weights are not included in this repository.

## Files

| File | Purpose |
|---|---|
| `config.py` | Paths and all settings |
| `dataset.py` | Loading, 10-channel features, split, normalisation, augmentation |
| `model.py` | DualSeg-RB |
| `losses.py` | Focal-Tversky, Lovász-Softmax, boundary and combined loss |
| `training.py` | DDP training loop, EMA, metrics, TTA, threshold search |
| `model_train_ddp.py` | Training entry point |
| `evaluate.py` | Test evaluation and plots |
| `error_analysis.py` | Breakdown of the remaining errors |
| `unseen_events/` | Held-out flood event experiment |

In the code, DualSeg-RB is called "Version 7" and DualSeg-HR "Version 4".

## Limitations

- One training run with one seed. The gain over DualSeg-HR is 0.36 points of mIoU.
- Inputs, fusion, decoder, loss and training recipe changed together, without ablations, so the gain cannot be credited
  to one part.
- Performance on new flood events is lower than on the random split, especially for Guilin + Wuzhou.

## Team

MCA minor project at the National Institute of Technology Patna by Mohammed Irfan, Saksham Shukla and Kuldeep Lohani,
guided by Dr. Amrita Mohan.

## References

- Sen2GF3Floods: [dataset](https://doi.org/10.57760/sciencedb.25341) and
  [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13062051/)
- Xie et al., [SegFormer](https://arxiv.org/abs/2105.15203), NeurIPS 2021
- Berman et al., [The Lovász-Softmax loss](https://arxiv.org/abs/1705.08790), CVPR 2018
