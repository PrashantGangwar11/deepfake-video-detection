# Frontend (Streamlit)

## Run

1. Install dependencies:
   - `pip install -r requirements.txt`
2. Start (run from the `frontend/` folder):
   - `streamlit run streamlit_app.py`

## Backend connection

Set the `Backend URL` in the sidebar (default: `http://localhost:8000`).

## Real-time behavior

- Webcam: uses `streamlit-webrtc` and near-real-time Plotly updates via auto-refresh.
- Video upload: samples frames, then progressively extends the Plotly curve and shows top-k attention heatmaps.

