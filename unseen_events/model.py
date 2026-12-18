"""Version 7: reliability-gated dual-stream SegFormer with a boundary-refined decoder.

Input  (B, 10, H, W) = optical [B4, B3, B2, B8, NDWI, NDVI] + SAR [HH, HV, SPAN, RATIO]

    optical (B, 6, H, W) --------------------------> MiT-B2 (6-channel stem) ---+
    SAR (B, 4, H, W) -> depthwise-separable stem ---> MiT-B2 (pretrained stem) -+-> reliability-gated
                              |                                                     fusion, stages 1-4
                              v                                                          |
    all 10 bands + stem features -> detail branch (full + 1/2 res)                       v
                              |                                   SegFormer MLP decoder @ 1/4
                              v                                                          |
    residual 3x3 Conv-BN-GELU refinement @ 1/2 -> @ 1/1 -> logits  <---------------------+

Output: (B, 2, H, W) logits at the input resolution; class 0 = background, 1 = flood.
"""

from __future__ import annotations

import copy

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerModel

from config import (
    CROSS_ATTENTION_FROM_STAGE,
    DECODER_DIM,
    DECODER_DROP_PATH,
    DECODER_DROPOUT,
    DETAIL_FULL_DIM,
    DETAIL_HALF_DIM,
    ENCODER_DROP_PATH,
    FULL_RES_DIM,
    FUSION_HEADS,
    MODEL_ID,
    NUM_CLASSES,
    NUM_OPTICAL_CHANNELS,
    NUM_SAR_CHANNELS,
    REFINE_DIM,
    SAR_STEM_BLOCKS,
    SAR_STEM_DIM,
)

# Architecture table used only when pretrained weights are not requested
# (offline smoke tests, or rebuilding a model whose weights come from a checkpoint).
MIT_VARIANTS = {
    "nvidia/mit-b0": {"depths": [2, 2, 2, 2], "hidden_sizes": [32, 64, 160, 256]},
    "nvidia/mit-b1": {"depths": [2, 2, 2, 2], "hidden_sizes": [64, 128, 320, 512]},
    "nvidia/mit-b2": {"depths": [3, 4, 6, 3], "hidden_sizes": [64, 128, 320, 512]},
    "nvidia/mit-b3": {"depths": [3, 4, 18, 3], "hidden_sizes": [64, 128, 320, 512]},
    "nvidia/mit-b4": {"depths": [3, 8, 27, 3], "hidden_sizes": [64, 128, 320, 512]},
    "nvidia/mit-b5": {"depths": [3, 6, 40, 3], "hidden_sizes": [64, 128, 320, 512]},
}


# ============================================================
# BUILDING BLOCKS
# ============================================================

class DropPath(nn.Module):
    """Stochastic depth: drops the whole residual branch per sample during training."""

    def __init__(self, probability: float = 0.0):
        super().__init__()
        self.probability = float(probability)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.probability == 0.0:
            return x
        keep = 1.0 - self.probability
        mask = torch.rand(x.shape[0], 1, 1, 1, device=x.device, dtype=x.dtype) < keep  # (B, 1, 1, 1)
        return x * mask / keep


class ConvBNGELU(nn.Sequential):
    """Conv -> BatchNorm -> GELU. BatchNorm becomes SyncBatchNorm under DDP."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )


class ResidualConvBlock(nn.Module):
    """Residual 3x3 Conv-BN-GELU refinement block; (B, C, H, W) -> (B, C, H, W)."""

    def __init__(self, channels: int, drop_path: float = 0.0):
        super().__init__()
        self.body = nn.Sequential(
            ConvBNGELU(channels, channels, 3),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        nn.init.zeros_(self.body[2].weight)   # zero-gamma: block starts as identity
        self.drop_path = DropPath(drop_path)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.drop_path(self.body(x)))


class DepthwiseSeparableBlock(nn.Module):
    """Residual depthwise 3x3 + pointwise 1x1 block; (B, C, H, W) -> (B, C, H, W)."""

    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.body(x))


# ============================================================
# PRETRAINED INPUT ADAPTATION
# ============================================================

def get_first_patch_embedding(model: SegformerModel):
    """Return SegFormer's first patch-embedding module across Transformers versions."""
    if hasattr(model, "stages"):
        return model.stages[0].patch_embeddings
    if hasattr(model, "encoder"):
        return model.encoder.patch_embeddings[0]
    raise AttributeError("Could not locate SegFormer's first patch embedding.")


def adapt_optical_projection(model: SegformerModel, in_channels: int) -> None:
    """Widen the pretrained RGB patch projection to [B4, B3, B2, B8, NDWI, NDVI].

    * channels 0-2 (Red, Green, Blue): exact copy of the pretrained RGB filters
    * channel 3 (NIR): mean of the RGB filters (Version 4 behaviour)
    * channels 4+ (indices): zero, so the pretrained response is unchanged at
      step 0; the filters still receive gradients and are learned from data.
    """
    patch_embedding = get_first_patch_embedding(model)
    old = patch_embedding.proj
    new = nn.Conv2d(in_channels, old.out_channels, old.kernel_size, old.stride, old.padding,
                    bias=old.bias is not None)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :3].copy_(old.weight)
        new.weight[:, 3:4].copy_(old.weight.mean(dim=1, keepdim=True))
        if old.bias is not None:
            new.bias.copy_(old.bias)
    patch_embedding.proj = new


class SARStem(nn.Module):
    """Lightweight residual depthwise-separable stem in front of the SAR MiT-B2.

    Maps (B, 4, H, W) [HH, HV, SPAN, RATIO] to a 3-channel pseudo-RGB image at
    full resolution, so the RGB-pretrained 7x7 patch embedding is used
    unmodified. At initialisation the output is exactly the false-colour
    composite (R, G, B) = (HH, HV, SPAN); the learned residual (zero-initialised)
    then adapts speckled backscatter towards what the pretrained filters expect.
    """

    def __init__(self, in_channels: int = NUM_SAR_CHANNELS, hidden: int = SAR_STEM_DIM,
                 blocks: int = SAR_STEM_BLOCKS):
        super().__init__()
        self.composite = nn.Conv2d(in_channels, 3, 1, bias=False)
        with torch.no_grad():
            self.composite.weight.zero_()
            for channel in range(min(3, in_channels)):
                self.composite.weight[channel, channel] = 1.0
        self.expand = ConvBNGELU(in_channels, hidden, 3)
        self.blocks = nn.Sequential(*[DepthwiseSeparableBlock(hidden) for _ in range(blocks)])
        self.project = nn.Conv2d(hidden, 3, 1)
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def forward(self, sar: torch.Tensor):
        features = self.blocks(self.expand(sar))                     # (B, S, H, W)
        pseudo_rgb = self.composite(sar) + self.project(features)    # (B, 3, H, W)
        return pseudo_rgb, features


# ============================================================
# RELIABILITY-GATED CROSS-MODAL FUSION
# ============================================================

class ReliabilityGatedFusion(nn.Module):
    """Fuse equal-scale optical and SAR features with learned per-pixel reliability.

    1. (deep stages) bidirectional cross-attention, as in Version 4.
    2. channel reliability: squeeze-excitation over both modalities -> a gain
       in (0, 2) for every channel of every modality.
    3. spatial reliability: a 2-way softmax over {optical, SAR} at every pixel,
       computed from both feature maps and their absolute difference.
    4. merge: 1x1 Conv-BN-GELU on the gated concatenation plus the gated mean
       as a residual path.

    Both gates are zero-initialised, so training starts from an even 50/50 mix.
    """

    def __init__(self, channels: int, heads: int, use_cross_attention: bool):
        super().__init__()
        self.channels = channels
        self.use_cross_attention = use_cross_attention
        if use_cross_attention:
            self.optical_norm = nn.LayerNorm(channels)
            self.sar_norm = nn.LayerNorm(channels)
            self.optical_to_sar = nn.MultiheadAttention(channels, heads, batch_first=True)
            self.sar_to_optical = nn.MultiheadAttention(channels, heads, batch_first=True)
        hidden = max(channels // 4, 16)
        self.channel_gate = nn.Sequential(
            nn.Linear(channels * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels * 2),
        )
        self.spatial_gate = nn.Sequential(
            ConvBNGELU(channels * 3, hidden, 3),
            nn.Conv2d(hidden, 2, 1),
        )
        for layer in (self.channel_gate[2], self.spatial_gate[1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.merge = ConvBNGELU(channels * 2, channels, 1)

    def forward(self, optical: torch.Tensor, sar: torch.Tensor, return_gate: bool = False):
        # optical, sar: (B, C, h, w) at this encoder stage's scale
        batch, channels, height, width = optical.shape
        if self.use_cross_attention:
            optical_tokens = optical.flatten(2).transpose(1, 2)      # (B, h*w, C)
            sar_tokens = sar.flatten(2).transpose(1, 2)              # (B, h*w, C)
            optical_normed = self.optical_norm(optical_tokens)
            sar_normed = self.sar_norm(sar_tokens)
            # Optical queries SAR (Q = optical, K = V = SAR), and the reverse.
            optical_update, _ = self.optical_to_sar(optical_normed, sar_normed, sar_normed, need_weights=False)
            sar_update, _ = self.sar_to_optical(sar_normed, optical_normed, optical_normed, need_weights=False)
            # Pre-norm residual on the un-normalised tokens, then back to maps.
            optical = (optical_tokens + optical_update).transpose(1, 2).reshape(batch, channels, height, width)
            sar = (sar_tokens + sar_update).transpose(1, 2).reshape(batch, channels, height, width)
            # optical, sar: (B, C, h, w)

        # Channel reliability: pooled (B, 2C) -> gains (B, 2C) in (0, 2), 1.0 at init.
        pooled = torch.cat((optical.mean(dim=(2, 3)), sar.mean(dim=(2, 3))), dim=1)
        channel_gain = 2.0 * torch.sigmoid(self.channel_gate(pooled))
        optical_gain = channel_gain[:, :channels, None, None]        # (B, C, 1, 1)
        sar_gain = channel_gain[:, channels:, None, None]            # (B, C, 1, 1)

        # Spatial reliability: (B, 3C, h, w) -> (B, 2, h, w), softmax over the modality axis.
        evidence = torch.cat((optical, sar, (optical - sar).abs()), dim=1)
        reliability = torch.softmax(self.spatial_gate(evidence), dim=1)
        optical_weight = 2.0 * reliability[:, 0:1]                   # (B, 1, h, w), 1.0 at init
        sar_weight = 2.0 * reliability[:, 1:2]                       # (B, 1, h, w), 1.0 at init

        optical_gated = optical * optical_gain * optical_weight      # (B, C, h, w)
        sar_gated = sar * sar_gain * sar_weight                      # (B, C, h, w)
        # Cross-modal fusion boundary: concat (B, 2C, h, w) -> 1x1 merge -> (B, C, h, w)
        fused = self.merge(torch.cat((optical_gated, sar_gated), dim=1)) + 0.5 * (optical_gated + sar_gated)
        if return_gate:
            return fused, reliability
        return fused


# ============================================================
# HIGH-RESOLUTION DETAIL BRANCH
# ============================================================

class DetailBranch(nn.Module):
    """Shallow convolutional features at full and 1/2 resolution.

    Reads all ten input bands plus the SAR stem features. These are the skip
    connections that carry shoreline / narrow-channel detail past the encoders'
    stride-4 patch embedding.
    """

    def __init__(self, in_channels: int, full_dim: int = DETAIL_FULL_DIM, half_dim: int = DETAIL_HALF_DIM):
        super().__init__()
        self.full_block = nn.Sequential(ConvBNGELU(in_channels, full_dim, 3), ResidualConvBlock(full_dim))
        self.half_block = nn.Sequential(ConvBNGELU(full_dim, half_dim, 3, stride=2), ResidualConvBlock(half_dim))

    def forward(self, x: torch.Tensor):
        full = self.full_block(x)                                     # (B, full_dim, H, W)
        half = self.half_block(full)                                  # (B, half_dim, H/2, W/2)
        return full, half


# ============================================================
# MODEL
# ============================================================

class DualStreamCrossModalSegFormer(nn.Module):
    """Version 7 flood segmenter.

    ``forward(images)`` returns (B, num_classes, H, W) logits.
    ``forward(images, return_aux=True)`` (training) returns a dictionary with
    ``main`` (B, 2, H, W), ``aux_logits`` (B, 2, H, W) and ``boundary_logits``
    (B, 1, H, W).
    """

    def __init__(
        self,
        model_id: str = MODEL_ID,
        decoder_dim: int = DECODER_DIM,
        num_classes: int = NUM_CLASSES,
        rank: int = 0,
        is_ddp: bool = False,
        pretrained: bool = True,
        encoder_drop_path: float = ENCODER_DROP_PATH,
    ):
        super().__init__()
        self.num_optical = NUM_OPTICAL_CHANNELS
        self.num_sar = NUM_SAR_CHANNELS

        # ---- two independent MiT encoders -------------------------------
        if pretrained:
            # Rank 0 downloads first; other ranks wait and then load from the local cache.
            if rank == 0:
                SegformerModel.from_pretrained(model_id)
            if is_ddp:
                dist.barrier()
            backbone = SegformerModel.from_pretrained(
                model_id, local_files_only=True, drop_path_rate=encoder_drop_path,
            )
        else:
            if model_id not in MIT_VARIANTS:
                raise ValueError(f"pretrained=False supports {sorted(MIT_VARIANTS)}; got {model_id!r}")
            backbone = SegformerModel(SegformerConfig(drop_path_rate=encoder_drop_path, **MIT_VARIANTS[model_id]))
        self.optical_encoder = copy.deepcopy(backbone)   # separate weights per modality
        self.sar_encoder = copy.deepcopy(backbone)
        del backbone
        adapt_optical_projection(self.optical_encoder, self.num_optical)
        self.sar_stem = SARStem(self.num_sar, SAR_STEM_DIM, SAR_STEM_BLOCKS)

        hidden_sizes = list(self.optical_encoder.config.hidden_sizes)   # [64, 128, 320, 512] for MiT-B2

        # ---- reliability-gated fusion at every encoder stage -------------
        self.fusion_stages = nn.ModuleList(
            ReliabilityGatedFusion(channels, heads, use_cross_attention=stage >= CROSS_ATTENTION_FROM_STAGE)
            for stage, (channels, heads) in enumerate(zip(hidden_sizes, FUSION_HEADS))
        )

        # ---- detail branch ----------------------------------------------
        self.detail_branch = DetailBranch(self.num_optical + self.num_sar + SAR_STEM_DIM)

        # ---- SegFormer MLP decoder at 1/4 resolution ---------------------
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Conv2d(channels, decoder_dim, 1, bias=False), nn.BatchNorm2d(decoder_dim))
            for channels in hidden_sizes
        )
        self.decoder_fuse = nn.Sequential(
            ConvBNGELU(decoder_dim * len(hidden_sizes), decoder_dim, 1),
            nn.Dropout2d(DECODER_DROPOUT),
        )
        self.aux_head = nn.Conv2d(decoder_dim, num_classes, 1)

        # ---- boundary refinement at 1/2 and full resolution --------------
        self.refine_half = nn.Sequential(
            ConvBNGELU(decoder_dim + DETAIL_HALF_DIM, REFINE_DIM, 3),
            ResidualConvBlock(REFINE_DIM, DECODER_DROP_PATH),
            ResidualConvBlock(REFINE_DIM, DECODER_DROP_PATH),
        )
        self.refine_full = nn.Sequential(
            ConvBNGELU(REFINE_DIM + DETAIL_FULL_DIM, FULL_RES_DIM, 3),
            ResidualConvBlock(FULL_RES_DIM, DECODER_DROP_PATH),
        )
        self.main_head = nn.Conv2d(FULL_RES_DIM, num_classes, 1)
        self.boundary_head = nn.Sequential(
            ConvBNGELU(FULL_RES_DIM, FULL_RES_DIM // 2, 3),
            nn.Conv2d(FULL_RES_DIM // 2, 1, 1),
        )

    @staticmethod
    def _resize(feature: torch.Tensor, size) -> torch.Tensor:
        # (B, C, h, w) -> bilinear -> (B, C, size[0], size[1]); align_corners=False as in Version 4
        return F.interpolate(feature, size=size, mode="bilinear", align_corners=False)

    def encode(self, images: torch.Tensor):
        """Run both encoders; returns per-stage optical / SAR features and the SAR stem features."""
        # images: (B, 10, H, W) -> optical (B, 6, H, W), sar (B, 4, H, W)
        optical = images[:, :self.num_optical]
        sar = images[:, self.num_optical:]
        sar_rgb, sar_stem_features = self.sar_stem(sar)   # (B, 3, H, W), (B, S, H, W)
        optical_features = self.optical_encoder(
            pixel_values=optical, output_hidden_states=True, return_dict=True,
        ).hidden_states                                    # 4 maps: (B, C_i, H/4 .. H/32, W/4 .. W/32)
        sar_features = self.sar_encoder(
            pixel_values=sar_rgb, output_hidden_states=True, return_dict=True,
        ).hidden_states                                    # same shapes as the optical maps
        return optical_features, sar_features, sar_stem_features

    def forward(self, images: torch.Tensor, return_aux: bool = False):
        height, width = images.shape[-2:]
        optical_features, sar_features, sar_stem_features = self.encode(images)

        # Stage-wise cross-modal fusion: each (B, C_i, h_i, w_i) pair -> (B, C_i, h_i, w_i)
        fused = [
            fusion(optical_feature, sar_feature)
            for fusion, optical_feature, sar_feature in zip(self.fusion_stages, optical_features, sar_features)
        ]

        # SegFormer MLP decoder: project every stage to D channels and upsample to 1/4.
        quarter = fused[0].shape[-2:]                      # (H/4, W/4)
        projected = [
            self._resize(projection(feature), quarter)     # (B, D, H/4, W/4)
            for projection, feature in zip(self.projections, fused)
        ]
        # Concatenation order is stage 1 -> stage 4: (B, 4D, H/4, W/4) -> (B, D, H/4, W/4)
        decoded = self.decoder_fuse(torch.cat(projected, dim=1))

        # Detail skips from the raw bands and the SAR stem.
        detail_full, detail_half = self.detail_branch(torch.cat((images, sar_stem_features), dim=1))
        # detail_full: (B, 32, H, W); detail_half: (B, 64, H/2, W/2)

        # 1/4 -> 1/2: upsample (B, D, H/2, W/2), concat skip (B, D + 64, H/2, W/2), refine (B, R, H/2, W/2)
        half = self._resize(decoded, detail_half.shape[-2:])
        half = self.refine_half(torch.cat((half, detail_half), dim=1))

        # 1/2 -> 1/1: upsample (B, R, H, W), concat skip (B, R + 32, H, W), refine (B, F, H, W)
        full = self._resize(half, (height, width))
        full = self.refine_full(torch.cat((full, detail_full), dim=1))

        main = self.main_head(full)                        # (B, num_classes, H, W); decided at full resolution
        if not return_aux:
            return main
        # Deep supervision: (B, num_classes, H/4, W/4) -> upsample -> (B, num_classes, H, W)
        aux_logits = self._resize(self.aux_head(decoded), (height, width))
        return {
            "main": main,
            "aux_logits": aux_logits,
            "boundary_logits": self.boundary_head(full),   # (B, 1, H, W)
        }

    @torch.no_grad()
    def reliability_maps(self, images: torch.Tensor):
        """Per-stage (B, 2, h_i, w_i) maps; channel 0 = optical weight, channel 1 = SAR weight."""
        optical_features, sar_features, _ = self.encode(images)
        return [
            fusion(optical_feature, sar_feature, return_gate=True)[1]
            for fusion, optical_feature, sar_feature in zip(self.fusion_stages, optical_features, sar_features)
        ]


# Descriptive alias; the Version 4 / Version 6 import name above stays canonical.
ReliabilityGatedSegFormer = DualStreamCrossModalSegFormer


# ============================================================
# SINGLE-STREAM SEGFORMER BASELINE (unseen-event comparison)
# ============================================================

def load_mit_backbone(model_id: str = MODEL_ID, rank: int = 0, is_ddp: bool = False, pretrained: bool = True,
                      encoder_drop_path: float = ENCODER_DROP_PATH) -> SegformerModel:
    """One MiT encoder, downloaded by rank 0 first and then loaded from the local cache on every rank."""
    if pretrained:
        if rank == 0:
            SegformerModel.from_pretrained(model_id)
        if is_ddp:
            dist.barrier()
        return SegformerModel.from_pretrained(model_id, local_files_only=True, drop_path_rate=encoder_drop_path)
    if model_id not in MIT_VARIANTS:
        raise ValueError(f"pretrained=False supports {sorted(MIT_VARIANTS)}; got {model_id!r}")
    return SegformerModel(SegformerConfig(drop_path_rate=encoder_drop_path, **MIT_VARIANTS[model_id]))


def adapt_stacked_projection(model: SegformerModel, in_channels: int) -> None:
    """Widen the pretrained RGB patch projection to the 10 stacked channels.

    Channels 0-2 (Red, Green, Blue) copy the pretrained RGB filters; NIR, HH_dB and HV_dB start as the RGB mean
    (the Version 4 rule for non-RGB bands); NDWI, NDVI, SPAN and ratio start at zero and are learned.
    """
    patch_embedding = get_first_patch_embedding(model)
    old = patch_embedding.proj
    new = nn.Conv2d(in_channels, old.out_channels, old.kernel_size, old.stride, old.padding,
                    bias=old.bias is not None)
    with torch.no_grad():
        mean_filter = old.weight.mean(dim=1, keepdim=True)
        new.weight.zero_()
        new.weight[:, :3].copy_(old.weight)
        for channel in (3, NUM_OPTICAL_CHANNELS, NUM_OPTICAL_CHANNELS + 1):   # NIR, HH_dB, HV_dB
            new.weight[:, channel:channel + 1].copy_(mean_filter)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    patch_embedding.proj = new


class SingleStreamSegFormer(nn.Module):
    """Baseline: one MiT-B2 on all 10 stacked channels (early fusion) + the standard SegFormer MLP decoder.

    It receives exactly the same input, loss, optimiser and schedule as DualSeg-RB, so the comparison isolates the
    architecture (separate encoders, reliability-gated fusion, boundary-refined decoder) from everything else.
    ``forward(images)`` returns (B, num_classes, H, W); ``return_aux=True`` returns ``{"main": logits}``.
    """

    def __init__(self, model_id: str = MODEL_ID, decoder_dim: int = DECODER_DIM, num_classes: int = NUM_CLASSES,
                 rank: int = 0, is_ddp: bool = False, pretrained: bool = True,
                 encoder_drop_path: float = ENCODER_DROP_PATH):
        super().__init__()
        self.encoder = load_mit_backbone(model_id, rank, is_ddp, pretrained, encoder_drop_path)
        adapt_stacked_projection(self.encoder, NUM_OPTICAL_CHANNELS + NUM_SAR_CHANNELS)
        hidden_sizes = list(self.encoder.config.hidden_sizes)              # [64, 128, 320, 512] for MiT-B2
        self.projections = nn.ModuleList(nn.Conv2d(channels, decoder_dim, 1) for channels in hidden_sizes)
        self.fuse = ConvBNGELU(decoder_dim * len(hidden_sizes), decoder_dim, 1)
        self.dropout = nn.Dropout2d(DECODER_DROPOUT)
        self.classifier = nn.Conv2d(decoder_dim, num_classes, 1)

    def forward(self, images: torch.Tensor, return_aux: bool = False):
        height, width = images.shape[-2:]
        features = self.encoder(pixel_values=images, output_hidden_states=True, return_dict=True).hidden_states
        # 4 maps (B, C_i, H/4 .. H/32, W/4 .. W/32) -> each (B, D, H/4, W/4)
        quarter = features[0].shape[-2:]
        projected = [
            F.interpolate(projection(feature), size=quarter, mode="bilinear", align_corners=False)
            for projection, feature in zip(self.projections, features)
        ]
        decoded = self.dropout(self.fuse(torch.cat(projected, dim=1)))    # (B, 4D, H/4, W/4) -> (B, D, H/4, W/4)
        logits = F.interpolate(self.classifier(decoded), size=(height, width),
                               mode="bilinear", align_corners=False)      # (B, num_classes, H, W)
        return {"main": logits} if return_aux else logits


def build_model(variant: str, **kwargs) -> nn.Module:
    """"dualseg_rb" -> DualStreamCrossModalSegFormer (Version 7); "segformer" -> SingleStreamSegFormer."""
    if variant == "dualseg_rb":
        return DualStreamCrossModalSegFormer(**kwargs)
    if variant == "segformer":
        return SingleStreamSegFormer(**kwargs)
    raise ValueError(f"Unknown model variant {variant!r}")
