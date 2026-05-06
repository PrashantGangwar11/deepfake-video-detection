# Real-time Deepfake Video Detection (ViT + XAI)

Major Research Project (Final Year) demo system:

- **Backend (FastAPI)**: Processes video frames with a pretrained **Vision Transformer (ViT)** deepfake detector and returns a **Fake probability** score.
- **Explainability (XAI)**: Generates **attention heatmaps** over the detected face region (eyes/mouth-like regions) to visualize what the model focuses on.
- **Frontend (Streamlit)**: Dark themed UI with **webcam live feed**, **video upload**, and a **real-time Plotly graph** of **Authenticity Score**.

## Project layout

- `backend/` - FastAPI server (`/api/predict/frame`, `/api/predict/video`)
- `frontend/` - Streamlit app (webcam + upload + Plotly)

## Run locally (CPU)

1. **Backend**
   - Create venv and install dependencies (recommended).
   - Start server:
     - `uvicorn app.main:app --host 0.0.0.0 --port 8000`

2. **Frontend**
   - Start Streamlit:
     - `streamlit run streamlit_app.py`

3. In the Streamlit UI, set the Backend URL (default: `http://localhost:8000`).

## Model

Default model used in the backend:

- `prithivMLmods/Deep-Fake-Detector-v2-Model` (Hugging Face)

## Notes (important for research write-up)

- The pretrained ViT checkpoint is fundamentally an **image classifier**; the video endpoint applies it to **sampled frames** and aggregates probabilities to produce a video-level score.
- Attention heatmaps are derived from **self-attention weights** (CLS token to patch tokens). While useful for visualization, interpretability claims should be carefully phrased for a research presentation.

