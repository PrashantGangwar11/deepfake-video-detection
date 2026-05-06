from __future__ import annotations

import base64
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit_webrtc import WebRtcMode, webrtc_streamer, VideoTransformerBase

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None

from backend_client import BackendClient, FrameResult, encode_bgr_to_jpeg_bytes


st.set_page_config(
    page_title="Real-time Deepfake Detection (ViT + XAI)",
    layout="wide",
)


def decode_data_uri_png_to_bgr(data_uri: str) -> np.ndarray:
    if not data_uri.startswith("data:image/"):
        raise ValueError("Expected a data-uri string for heatmap overlay.")
    _, b64 = data_uri.split(",", 1)
    raw = base64.b64decode(b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise RuntimeError("Failed to decode overlay image.")
    return img_bgr


def build_authenticity_plot(timeline: List[Dict[str, Any]]):
    fig = go.Figure()
    xs = []
    ys = []
    for p in timeline:
        xs.append(p.get("timestamp_sec") if p.get("timestamp_sec") is not None else p.get("frame_index"))
        ys.append(p["authenticity_score"])
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name="Authenticity Score"))
    fig.update_layout(
        template="plotly_dark",
        xaxis_title="Time (sec) / Frame Index",
        yaxis_title="Authenticity Score (1 - Fake Probability)",
        margin=dict(l=10, r=10, t=30, b=10),
        height=420,
        legend=dict(orientation="h"),
    )
    fig.update_yaxes(range=[0, 1])
    return fig


class WebcamTransformer(VideoTransformerBase):
    def __init__(
        self,
        backend_client: BackendClient,
        *,
        pad_ratio: float,
        rate_limit_s: float,
        return_heatmap: bool,
    ):
        self.backend_client = backend_client
        self.pad_ratio = pad_ratio
        self.rate_limit_s = rate_limit_s
        self.return_heatmap = return_heatmap

        self.last_call_ts = 0.0
        self.latest_result: Optional[FrameResult] = None

        # Used by Streamlit to detect "new" results.
        self.result_seq: int = 0

    def transform(self, frame) -> Any:
        img_bgr = frame.to_ndarray(format="bgr24")

        now = time.time()
        if now - self.last_call_ts >= self.rate_limit_s:
            self.last_call_ts = now
            try:
                jpeg_bytes = encode_bgr_to_jpeg_bytes(img_bgr)
                res = self.backend_client.predict_frame_jpeg_bytes(
                    jpeg_bytes,
                    return_heatmap=self.return_heatmap,
                    pad_ratio=self.pad_ratio,
                )
                self.latest_result = res
                self.result_seq += 1
            except Exception:
                # If backend is slow/unavailable, keep showing the last frame.
                pass

        if self.latest_result and self.latest_result.heatmap_overlay_b64:
            try:
                overlay_bgr = decode_data_uri_png_to_bgr(self.latest_result.heatmap_overlay_b64)
                return overlay_bgr
            except Exception:
                pass

        return img_bgr


st.title("Real-time Deepfake Video Detection using ViT (Vision Transformer)")
st.caption("FastAPI backend + Streamlit frontend with attention-based XAI heatmaps.")

with st.sidebar:
    st.header("Configuration")
    backend_url = st.text_input("Backend URL", value="http://localhost:8000")
    pad_ratio = st.slider("Face padding ratio", min_value=0.0, max_value=0.5, value=0.25, step=0.01)
    rate_limit_s = st.slider("Webcam inference interval (sec)", min_value=0.2, max_value=2.0, value=0.7, step=0.1)
    return_heatmap_webcam = st.toggle("Show attention heatmap overlay on webcam", value=True)

    aggregation_method = st.selectbox("Video aggregation method", options=["mean", "median", "max"], index=0)
    max_frames = st.slider("Video frames sampled", min_value=8, max_value=64, value=24, step=4)
    return_heatmap_frames = st.slider("Heatmaps returned (video)", min_value=0, max_value=12, value=5, step=1)

    st.divider()
    st.subheader("Model & XAI note")
    st.write(
        "The ViT checkpoint is an image classifier. Video-level scores are computed by sampling frames and aggregating probabilities."
    )
    st.write(
        "Attention heatmaps are for explainability visualization; interpretability should be discussed carefully in your research presentation."
    )


client = BackendClient(backend_url)

if "webcam_timeline" not in st.session_state:
    st.session_state.webcam_timeline = []
if "webcam_last_seq" not in st.session_state:
    st.session_state.webcam_last_seq = -1
if "webcam_started_at" not in st.session_state:
    st.session_state.webcam_started_at = None


tab_webcam, tab_video = st.tabs(["Webcam (Live)", "Video Upload"])


with tab_webcam:
    st.subheader("Live webcam feed + real-time authenticity graph")

    # Auto-refresh for near-real-time plotting during webcam streaming.
    if st_autorefresh is not None:
        st_autorefresh(interval=1000, limit=None, key="webcam_autorefresh")

    if st.button("Reset authenticity graph", type="secondary"):
        st.session_state.webcam_timeline = []
        st.session_state.webcam_last_seq = -1
        st.session_state.webcam_started_at = time.time()

    if st.session_state.webcam_started_at is None:
        st.session_state.webcam_started_at = time.time()

    ctx = webrtc_streamer(
        key="deepfake-webcam",
        mode=WebRtcMode.SENDRECV,
        video_transformer_factory=lambda: WebcamTransformer(
            client,
            pad_ratio=pad_ratio,
            rate_limit_s=rate_limit_s,
            return_heatmap=return_heatmap_webcam,
        ),
        media_stream_constraints={"video": True, "audio": False},
        async_transform=False,
    )

    if ctx.video_transformer:
        transformer: WebcamTransformer = ctx.video_transformer
        if transformer.latest_result is not None and transformer.result_seq != st.session_state.webcam_last_seq:
            st.session_state.webcam_last_seq = transformer.result_seq
            elapsed = time.time() - st.session_state.webcam_started_at
            st.session_state.webcam_timeline.append(
                {
                    "timestamp_sec": elapsed,
                    "authenticity_score": transformer.latest_result.authenticity_score,
                    "fake_probability": transformer.latest_result.fake_probability,
                    "predicted_label": transformer.latest_result.predicted_label,
                }
            )
            # Keep chart responsive.
            st.session_state.webcam_timeline = st.session_state.webcam_timeline[-60:]

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Authenticity score (live)")
        if len(st.session_state.webcam_timeline) >= 2:
            fig = build_authenticity_plot(
                [
                    {"timestamp_sec": p["timestamp_sec"], "frame_index": idx, "authenticity_score": p["authenticity_score"]}
                    for idx, p in enumerate(st.session_state.webcam_timeline)
                ]
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Start streaming to see the authenticity plot.")

    with right:
        st.subheader("Latest prediction")
        if st.session_state.webcam_timeline:
            last = st.session_state.webcam_timeline[-1]
            st.metric("Authenticity Score", f"{last['authenticity_score']:.3f}")
            st.metric("Fake Probability", f"{last['fake_probability']:.3f}")
            st.write(f"Predicted label: `{last['predicted_label']}`")


with tab_video:
    st.subheader("Analyze an uploaded video")

    uploaded = st.file_uploader("Upload video (mp4 recommended)", type=["mp4", "mov", "avi", "mkv"])
    if uploaded is not None:
        st.video(uploaded)

    if st.button("Run analysis", type="primary", disabled=uploaded is None):
        if uploaded is None:
            st.stop()

        with st.spinner("Extracting frames + running ViT inference..."):
            video_bytes = uploaded.read()
            filename = uploaded.name
            try:
                resp = client.predict_video(
                    video_bytes,
                    filename,
                    max_frames=max_frames,
                    aggregation_method=aggregation_method,
                    return_heatmap_frames=return_heatmap_frames,
                    pad_ratio=pad_ratio,
                )
            except Exception as e:
                st.error(f"Backend request failed: {e}")
                st.stop()

        fake_prob = float(resp["fake_probability"])
        authenticity = float(resp["authenticity_score"])
        predicted_label = str(resp["predicted_label"])
        timeline = resp.get("timeline", [])

        st.success("Video analysis complete.")
        a1, a2, a3 = st.columns(3)
        with a1:
            st.metric("Authenticity Score (video)", f"{authenticity:.3f}")
        with a2:
            st.metric("Fake Probability (video)", f"{fake_prob:.3f}")
        with a3:
            st.metric("Predicted label", predicted_label)

        # Real-time feel: incrementally extend the plot.
        chart_slot = st.empty()
        if timeline:
            plot_timeline = []
            for i, p in enumerate(timeline):
                plot_timeline.append(p)
                chart_slot.plotly_chart(build_authenticity_plot(plot_timeline), use_container_width=True)
                time.sleep(0.08)
        else:
            st.warning("No timeline points returned.")

        heatmaps = resp.get("heatmap_overlays", [])
        if heatmaps:
            st.subheader("Explainability heatmaps (top suspicious frames)")
            for i, hp in enumerate(heatmaps):
                overlay_b64 = hp.get("heatmap_overlay_b64")
                if not overlay_b64:
                    continue
                overlay_bgr = decode_data_uri_png_to_bgr(overlay_b64)
                authenticity_i = hp.get("authenticity_score", 0.0)
                st.image(
                    cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"Frame {i+1}: Auth={authenticity_i:.3f} | Pred={hp.get('predicted_label')}",
                    use_column_width=True,
                )
        else:
            st.info("No heatmaps returned for this video.")

