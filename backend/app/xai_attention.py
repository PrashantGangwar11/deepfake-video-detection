from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np
import torch


def cls_attention_heatmap_from_last_layer(
    attentions: Tuple[torch.Tensor, ...],
    *,
    normalize: bool = True,
) -> np.ndarray:
    """
    Convert ViT self-attention tensors into a 2D heatmap.

    We use the last layer averaged across heads:
      heatmap = attention[CLS -> patches]
    """
    if not attentions:
        raise ValueError("No attention tensors were provided.")

    last_att = attentions[-1]  # (B, H, S, S)
    # Mean across heads => (B, S, S)
    att_mean = last_att.mean(dim=1)

    # Take CLS row, ignore CLS column => (B, S-1)
    cls_to_patches = att_mean[:, 0, 1:]

    # Batch size is handled by caller; this helper returns (side, side) for batch=1.
    if cls_to_patches.shape[0] != 1:
        raise ValueError("Heatmap helper expects batch size = 1.")

    token_values = cls_to_patches[0].detach().float().cpu().numpy()
    num_patches = token_values.shape[0]
    side = int(math.sqrt(num_patches))
    if side * side != num_patches:
        raise ValueError(f"Cannot reshape attention tokens ({num_patches}) into square grid.")

    heatmap = token_values.reshape(side, side)

    if normalize:
        vmin = float(heatmap.min())
        vmax = float(heatmap.max())
        denom = (vmax - vmin) + 1e-8
        heatmap = (heatmap - vmin) / denom

    return heatmap.astype(np.float32)


def resize_heatmap(heatmap_2d: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    resized = cv2.resize(heatmap_2d, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
    return resized


def overlay_heatmap_on_bgr(
    frame_bgr: np.ndarray,
    heatmap_2d: np.ndarray,
    *,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Blend a normalized heatmap into a BGR frame.
    Returns a new uint8 BGR image.
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Expected frame_bgr with shape (H, W, 3).")

    h, w = frame_bgr.shape[:2]
    heatmap_resized = heatmap_2d
    if heatmap_resized.shape[0] != h or heatmap_resized.shape[1] != w:
        heatmap_resized = resize_heatmap(heatmap_resized, w, h)

    heatmap_uint8 = np.clip(heatmap_resized * 255.0, 0, 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)

    blended = cv2.addWeighted(frame_bgr, 1.0 - alpha, heatmap_color, alpha, 0)
    return blended


def to_data_uri_png_b64(overlay_bgr: np.ndarray) -> str:
    import base64

    ok, buffer = cv2.imencode(".png", overlay_bgr)
    if not ok:
        raise RuntimeError("Failed to encode heatmap overlay image.")
    b64 = base64.b64encode(buffer.tobytes()).decode("utf-8")
    return f"data:image/png;base64,{b64}"

