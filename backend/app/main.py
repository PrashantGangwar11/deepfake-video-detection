from __future__ import annotations

import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from model_runner import ViTDeepfakeDetector
from schemas import FramePrediction, VideoPredictionResponse, VideoTimelinePoint
from video_utils import FaceExtractor, bytes_to_temp_video_path, decode_image_bytes_to_bgr, sample_video_frames


app = FastAPI(title="Real-time Deepfake Video Detection (ViT + XAI)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ModelState(BaseModel):
    model_name: str
    device: str
    fake_label: str
    real_label: str


_face_extractor: Optional[FaceExtractor] = None
_detector: Optional[ViTDeepfakeDetector] = None


@app.on_event("startup")
def _startup() -> None:
    global _face_extractor, _detector
    _face_extractor = FaceExtractor()
    _detector = ViTDeepfakeDetector()


@app.get("/api/health")
def health() -> dict:
    if _detector is None or _face_extractor is None:
        return {"status": "warming_up"}
    return {
        "status": "ok",
        "model": _detector.model_name,
        "device": _detector.device,
        "labels": {"fake": _detector.labels.fake_label, "real": _detector.labels.real_label},
    }


def _get_state_or_raise():
    if _face_extractor is None or _detector is None:
        raise HTTPException(status_code=503, detail="Model not ready yet.")


def _aggregate_fake_probability(fake_probs: np.ndarray, method: str) -> float:
    if fake_probs.size == 0:
        return 0.0
    m = method.lower().strip()
    if m == "mean":
        return float(np.mean(fake_probs))
    if m == "median":
        return float(np.median(fake_probs))
    if m == "max":
        return float(np.max(fake_probs))
    raise HTTPException(status_code=400, detail=f"Unknown aggregation_method: {method}")


@app.post("/api/predict/frame", response_model=FramePrediction)
async def predict_frame(
    image: UploadFile = File(...),
    return_heatmap: bool = Query(True, description="Return attention heatmap overlay."),
    pad_ratio: float = Query(0.25, ge=0.0, le=0.75),
):
    _get_state_or_raise()

    assert _face_extractor is not None
    assert _detector is not None

    try:
        image_bytes = await image.read()
        frame_bgr = decode_image_bytes_to_bgr(image_bytes)
        face_xywh = _face_extractor.detect_largest_face_xywh(frame_bgr)
        face_crop_bgr, face_bbox_xywh = _face_extractor.crop_face_with_padding(
            frame_bgr, face_xywh, pad_ratio=pad_ratio
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process input image: {e}")

    try:
        if return_heatmap:
            fake_prob, predicted_label, heatmap_overlay_b64, face_bbox_xywh = _detector.predict_frame_with_heatmap(
                frame_bgr,
                face_crop_bgr,
                face_bbox_xywh,
            )
            authenticity_score = float(1.0 - fake_prob)
            return FramePrediction(
                fake_probability=fake_prob,
                authenticity_score=authenticity_score,
                predicted_label=predicted_label,
                heatmap_overlay_b64=heatmap_overlay_b64,
                face_bbox_xywh=list(face_bbox_xywh),
            )

        fake_probs = _detector.predict_batch_probabilities([face_crop_bgr])
        fake_prob = float(fake_probs[0]) if fake_probs.size > 0 else 0.0
        authenticity_score = float(1.0 - fake_prob)
        predicted_label = _detector.labels.fake_label if fake_prob >= 0.5 else _detector.labels.real_label
        return FramePrediction(
            fake_probability=fake_prob,
            authenticity_score=authenticity_score,
            predicted_label=predicted_label,
            heatmap_overlay_b64=None,
            face_bbox_xywh=list(face_bbox_xywh),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")


@app.post("/api/predict/video", response_model=VideoPredictionResponse)
async def predict_video(
    video: UploadFile = File(...),
    max_frames: int = Query(24, ge=1, le=128),
    aggregation_method: str = Query("mean", description="Aggregation over sampled frames."),
    return_heatmap_frames: int = Query(5, ge=0, le=16, description="How many heatmaps to return."),
    pad_ratio: float = Query(0.25, ge=0.0, le=0.75),
):
    _get_state_or_raise()
    assert _face_extractor is not None
    assert _detector is not None

    temp_path: Optional[str] = None
    try:
        video_bytes = await video.read()
        _, ext = os.path.splitext(video.filename or "")
        ext = ext.lower().strip()
        suffix = ext if ext in {".mp4", ".mov", ".avi", ".mkv", ".webm"} else ".mp4"
        temp_path = bytes_to_temp_video_path(video_bytes, suffix=suffix)

        sampled = sample_video_frames(temp_path, max_frames=max_frames)
        if not sampled:
            raise HTTPException(status_code=400, detail="No frames found in the uploaded video.")

        frames_bgr: List[np.ndarray] = []
        bboxes_xywh: List[tuple[int, int, int, int]] = []
        face_crops_bgr: List[np.ndarray] = []
        timeline: List[VideoTimelinePoint] = []

        for frame_index, ts, frame_bgr in sampled:
            face_xywh = _face_extractor.detect_largest_face_xywh(frame_bgr)
            face_crop_bgr, face_bbox_xywh = _face_extractor.crop_face_with_padding(
                frame_bgr, face_xywh, pad_ratio=pad_ratio
            )
            frames_bgr.append(frame_bgr)
            bboxes_xywh.append(face_bbox_xywh)
            face_crops_bgr.append(face_crop_bgr)
            timeline.append(
                VideoTimelinePoint(
                    frame_index=frame_index,
                    timestamp_sec=ts,
                    fake_probability=0.0,
                    authenticity_score=0.0,
                )
            )

        fake_probs = _detector.predict_batch_probabilities(face_crops_bgr)

        for i, fake_prob in enumerate(fake_probs.tolist()):
            timeline[i].fake_probability = float(fake_prob)
            timeline[i].authenticity_score = float(1.0 - fake_prob)

        video_fake_probability = _aggregate_fake_probability(fake_probs, aggregation_method)
        authenticity_score = float(1.0 - video_fake_probability)
        predicted_label = _detector.labels.fake_label if video_fake_probability >= 0.5 else _detector.labels.real_label

        heatmap_overlays = []
        if return_heatmap_frames > 0:
            k = min(return_heatmap_frames, len(fake_probs))
            # Pick top-k frames with highest fake probability
            sorted_idx = np.argsort(fake_probs)[::-1][:k]
            for idx in sorted_idx:
                frame_bgr = frames_bgr[idx]
                face_crop_bgr = face_crops_bgr[idx]
                bbox = bboxes_xywh[idx]
                fake_prob_i, predicted_label_i, heatmap_overlay_b64, face_bbox_xywh = _detector.predict_frame_with_heatmap(
                    frame_bgr,
                    face_crop_bgr,
                    bbox,
                )
                heatmap_overlays.append(
                    {
                        "fake_probability": float(fake_prob_i),
                        "authenticity_score": float(1.0 - fake_prob_i),
                        "predicted_label": predicted_label_i,
                        "heatmap_overlay_b64": heatmap_overlay_b64,
                        "face_bbox_xywh": list(face_bbox_xywh),
                    }
                )

        return VideoPredictionResponse(
            fake_probability=float(video_fake_probability),
            authenticity_score=float(authenticity_score),
            predicted_label=predicted_label,
            timeline=timeline,
            heatmap_overlays=heatmap_overlays,
            aggregation_method=aggregation_method,
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except Exception:
                pass
    def __init__(self,model_name:str="google/vit-base-patch16-224"):
        self.processor=ViTImageProcessor.from_pretrained(model_name)
        self.model=ViTForImageClassification.from_pretrained(model_name)