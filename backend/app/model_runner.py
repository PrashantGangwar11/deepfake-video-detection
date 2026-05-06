from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

from xai_attention import (
    cls_attention_heatmap_from_last_layer,
    overlay_heatmap_on_bgr,
    resize_heatmap,
    to_data_uri_png_b64,
)


@dataclass(frozen=True)
class ModelLabels:
    fake_index: int
    real_index: int
    fake_label: str
    real_label: str


class ViTDeepfakeDetector:
    def __init__(
        self,
        *,
        model_name: str = "prithivMLmods/Deep-Fake-Detector-v2-Model",
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Processor handles resizing/normalization expected by the checkpoint.
        self.processor = AutoImageProcessor.from_pretrained(model_name)

        # We load base model; attentions will be requested during forward when needed.
        self.model = AutoModelForImageClassification.from_pretrained(model_name,output_attentions=True)
        self.model.to(self.device)
        self.model.eval()

        self.labels = self._infer_label_mapping()

    def _infer_label_mapping(self) -> ModelLabels:
        id2label = getattr(self.model.config, "id2label", None) or {}
        if not id2label:
            raise RuntimeError("Model config has no id2label mapping; cannot infer label indices.")

        # id2label often maps string indices -> label strings.
        normalized = {int(k): str(v).strip() for k, v in id2label.items()}

        fake_idx = None
        real_idx = None
        fake_label = None
        real_label = None

        for idx, lbl in normalized.items():
            l = lbl.lower()
            if "deepfake" in l or (l == "fake"):
                fake_idx = idx
                fake_label = lbl
            if "real" in l and "deepfake" not in l:
                real_idx = idx
                real_label = lbl

        # Fallbacks for unusual label names:
        if fake_idx is None:
            # assume class 0 or 1 with max probability will be handled; here pick index with "fake"
            for idx, lbl in normalized.items():
                if "fake" in lbl.lower():
                    fake_idx = idx
                    fake_label = lbl
                    break

        if real_idx is None:
            for idx, lbl in normalized.items():
                if "real" in lbl.lower():
                    real_idx = idx
                    real_label = lbl
                    break

        if fake_idx is None or real_idx is None:
            # Last-resort: assume binary ordering (0/1) and map by label strings if possible.
            keys = sorted(normalized.keys())
            if len(keys) != 2:
                raise RuntimeError(f"Expected 2-class model, got {len(keys)} classes.")
            # Try to treat one as deepfake
            # If still unclear, choose index 1 as fake (common in some cards).
            fake_idx = keys[1]
            real_idx = keys[0]
            fake_label = normalized[fake_idx]
            real_label = normalized[real_idx]

        return ModelLabels(
            fake_index=fake_idx,
            real_index=real_idx,
            fake_label=fake_label or f"class_{fake_idx}",
            real_label=real_label or f"class_{real_idx}",
        )

    def _to_pil_rgb(self, bgr_crop: np.ndarray) -> Image.Image:
        # bgr -> rgb
        rgb = bgr_crop[:, :, ::-1]
        return Image.fromarray(rgb)

    @torch.inference_mode()
    def predict_batch_probabilities(
        self,
        face_crops_bgr: List[np.ndarray],
    ) -> np.ndarray:
        """
        Returns fake probabilities array of shape (N,).
        This is fast because we do not request attentions.
        """
        if len(face_crops_bgr) == 0:
            return np.array([], dtype=np.float32)

        pil_images = [self._to_pil_rgb(c) for c in face_crops_bgr]
        inputs = self.processor(images=pil_images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model(**inputs)
        logits = outputs.logits  # (N, 2)
        probs = F.softmax(logits, dim=-1)  # (N, 2)
        fake_probs = probs[:, self.labels.fake_index].detach().float().cpu().numpy()
        return fake_probs.astype(np.float32)

    @torch.no_grad()
    def predict_frame_with_heatmap(
        self,
        frame_bgr: np.ndarray,
        face_crop_bgr: np.ndarray,
        face_bbox_xywh: Tuple[int, int, int, int],
        *,
        alpha: float = 0.45,
    ) -> Tuple[float, str, str, Tuple[int, int, int, int]]:
        """
        Computes fake probability and returns a base64 overlay PNG along with bbox.
        """
        pil = self._to_pil_rgb(face_crop_bgr)
        inputs = self.processor(images=pil, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Request attentions for XAI visualization.
        outputs = self.model(**inputs, output_attentions=True)
        logits = outputs.logits  # (1, 2)
        probs = F.softmax(logits, dim=-1).detach().float().cpu().numpy()[0]

        fake_prob = float(probs[self.labels.fake_index])
        real_prob = float(probs[self.labels.real_index])

        predicted_index = int(np.argmax(probs))
        predicted_label = self.labels.fake_label if predicted_index == self.labels.fake_index else self.labels.real_label

        # Compute heatmap (CLS -> patches) from last layer attentions.
        heatmap_small = cls_attention_heatmap_from_last_layer(outputs.attentions)  # (side, side)

        x, y, w, h = face_bbox_xywh
        heatmap_resized = resize_heatmap(heatmap_small, w, h)
        overlay_face = overlay_heatmap_on_bgr(face_crop_bgr, heatmap_resized, alpha=alpha)

        overlay_full = frame_bgr.copy()
        # Defensive bounds: keep overlay inside image.
        H, W = overlay_full.shape[:2]
        x0 = max(0, min(W, x))
        y0 = max(0, min(H, y))
        x1 = max(0, min(W, x + w))
        y1 = max(0, min(H, y + h))
        overlay_full[y0:y1, x0:x1] = overlay_face[0 : (y1 - y0), 0 : (x1 - x0)]

        authenticity_score = float(1.0 - fake_prob)
        heatmap_overlay_b64 = to_data_uri_png_b64(overlay_full)

        return fake_prob, predicted_label, heatmap_overlay_b64, (x, y, w, h)

