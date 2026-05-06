# Backend (FastAPI)

## Run

1. Install dependencies:
   - `pip install -r requirements.txt`
2. Start:
   - from `backend/` directory:
     - `uvicorn app.main:app --host 0.0.0.0 --port 8000`

## Endpoints

- `POST /api/predict/frame`
  - `image`: uploaded image (jpeg/png)
  - `return_heatmap` (default `true`): returns attention overlay
  - `pad_ratio` (default `0.25`): padding around detected face before ViT inference

- `POST /api/predict/video`
  - `video`: uploaded video (mp4 recommended)
  - `max_frames` (default `24`): number of frames sampled uniformly from the video
  - `aggregation_method`: `mean | median | max`
  - `return_heatmap_frames` (default `5`): number of top-suspicious frames for which attention overlays are returned

## Explainability (XAI)

The attention heatmap is derived from ViT self-attention:
- take the **last transformer layer**
- average across attention heads
- use **CLS token -> patch tokens** to form a patch grid
- resize to the detected face ROI and overlay with a colormap

