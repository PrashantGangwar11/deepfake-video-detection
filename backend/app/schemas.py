from __future__ import annotations

from typing import Any, List, Optional

from pydantic import BaseModel, Field


class FramePrediction(BaseModel):
    fake_probability: float = Field(..., ge=0.0, le=1.0)
    authenticity_score: float = Field(..., ge=0.0, le=1.0)
    predicted_label: str

    # Base64-encoded PNG/JPEG overlay image (data-uri safe prefix included).
    heatmap_overlay_b64: Optional[str] = None

    # Face bbox in pixels on the original input image: [x, y, w, h]
    face_bbox_xywh: Optional[List[int]] = None

    # Optional debugging info
    meta: Optional[dict[str, Any]] = None


class VideoTimelinePoint(BaseModel):
    frame_index: int
    timestamp_sec: Optional[float] = None
    fake_probability: float = Field(..., ge=0.0, le=1.0)
    authenticity_score: float = Field(..., ge=0.0, le=1.0)


class VideoPredictionResponse(BaseModel):
    fake_probability: float = Field(..., ge=0.0, le=1.0)
    authenticity_score: float = Field(..., ge=0.0, le=1.0)
    predicted_label: str

    # Per-sampled-frame probabilities (used for the real-time Plotly chart).
    timeline: List[VideoTimelinePoint]

    # Heatmaps for a small number of selected frames (to keep responses light).
    heatmap_overlays: List[FramePrediction] = []

    aggregation_method: str

