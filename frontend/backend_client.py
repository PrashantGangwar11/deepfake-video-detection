from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import requests


@dataclass
class FrameResult:
    fake_probability: float
    authenticity_score: float
    predicted_label: str
    heatmap_overlay_b64: Optional[str]
    face_bbox_xywh: Optional[List[int]]


class BackendClient:
    def __init__(self, backend_url: str = "http://localhost:8000", *, timeout_s: float = 30.0):
        self.backend_url = backend_url.rstrip("/")
        self.timeout_s = timeout_s

    def health(self) -> Dict[str, Any]:
        r = requests.get(f"{self.backend_url}/api/health", timeout=self.timeout_s)
        r.raise_for_status()
        return r.json()

    def predict_frame_jpeg_bytes(
        self,
        jpeg_bytes: bytes,
        *,
        return_heatmap: bool,
        pad_ratio: float,
    ) -> FrameResult:
        files = {"image": ("frame.jpg", jpeg_bytes, "image/jpeg")}
        params = {"return_heatmap": str(return_heatmap).lower(), "pad_ratio": str(pad_ratio)}
        r = requests.post(
            f"{self.backend_url}/api/predict/frame",
            files=files,
            params=params,
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        data = r.json()

        return FrameResult(
            fake_probability=float(data["fake_probability"]),
            authenticity_score=float(data["authenticity_score"]),
            predicted_label=str(data["predicted_label"]),
            heatmap_overlay_b64=data.get("heatmap_overlay_b64"),
            face_bbox_xywh=data.get("face_bbox_xywh"),
        )

    def predict_video(
        self,
        video_bytes: bytes,
        filename: str,
        *,
        max_frames: int,
        aggregation_method: str,
        return_heatmap_frames: int,
        pad_ratio: float,
    ) -> Dict[str, Any]:
        files = {"video": (filename, video_bytes, "video/mp4")}
        params = {
            "max_frames": max_frames,
            "aggregation_method": aggregation_method,
            "return_heatmap_frames": return_heatmap_frames,
            "pad_ratio": pad_ratio,
        }
        r = requests.post(
            f"{self.backend_url}/api/predict/video",
            files=files,
            params=params,
            timeout=self.timeout_s,
        )
        r.raise_for_status()
        return r.json()


def encode_bgr_to_jpeg_bytes(frame_bgr: np.ndarray, *, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode frame to JPEG.")
    return buf.tobytes()

