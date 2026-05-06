from __future__ import annotations

import os
import tempfile
from typing import List, Optional, Tuple

import cv2
import numpy as np


def decode_image_bytes_to_bgr(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Failed to decode image bytes.")
    return img_bgr


def encode_bgr_to_png_bytes(image_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Failed to encode image.")
    return buf.tobytes()


class FaceExtractor:
    """
    Lightweight face ROI extractor using OpenCV Haar cascades.
    """

    def __init__(self, *, scale_factor: float = 1.1, min_neighbors: int = 5):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if not os.path.exists(cascade_path):
            raise FileNotFoundError(f"OpenCV Haar cascade not found: {cascade_path}")

        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors

    def detect_largest_face_xywh(
        self, frame_bgr: np.ndarray
    ) -> Tuple[int, int, int, int]:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        if faces is None or len(faces) == 0:
            h, w = frame_bgr.shape[:2]
            return (0, 0, w, h)

        # Choose the largest face by area
        x, y, w, h = max(faces, key=lambda f: int(f[2]) * int(f[3]))
        return int(x), int(y), int(w), int(h)

    def crop_face_with_padding(
        self,
        frame_bgr: np.ndarray,
        face_xywh: Tuple[int, int, int, int],
        *,
        pad_ratio: float = 0.25,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        x, y, w, h = face_xywh
        H, W = frame_bgr.shape[:2]

        pad_x = int(w * pad_ratio)
        pad_y = int(h * pad_ratio)

        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(W, x + w + pad_x)
        y1 = min(H, y + h + pad_y)

        crop = frame_bgr[y0:y1, x0:x1].copy()
        return crop, (x0, y0, x1 - x0, y1 - y0)


def sample_video_frames(
    video_path: str,
    *,
    max_frames: int = 24,
    stride: Optional[int] = None,
) -> List[Tuple[int, Optional[float], np.ndarray]]:
    """
    Uniformly samples frames while streaming through the video (no random seeks).
    Returns list of (frame_index, timestamp_sec, frame_bgr).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = None

    if stride is None:
        if total is None or total == 0:
            stride = 1
        else:
            stride = max(1, total // max(1, max_frames))

    out: List[Tuple[int, Optional[float], np.ndarray]] = []
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        if frame_idx % stride == 0:
            ts = None
            if fps and fps > 1e-6:
                ts = frame_idx / float(fps)
            out.append((frame_idx, ts, frame))
            if len(out) >= max_frames:
                break

        frame_idx += 1

    cap.release()
    return out


def bytes_to_temp_video_path(video_bytes: bytes, *, suffix: str = ".mp4") -> str:
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(video_bytes)
        return tmp_path
    except Exception:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
        raise

