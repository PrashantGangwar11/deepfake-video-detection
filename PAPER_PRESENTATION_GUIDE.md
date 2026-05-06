# Research Paper / Presentation Guide (suggested content)

## 1. Problem Statement
Deepfake media generation has increased the need for real-time authenticity verification. This project proposes a ViT-based detector that estimates a **fake probability** and provides **explainability** via attention heatmaps focused on facial regions.

## 2. System Overview (architecture)
The system is split into:

- **Backend (FastAPI)**: frame extraction (OpenCV), ViT inference (Hugging Face), and XAI attention overlays.
- **Frontend (Streamlit)**: webcam live feed, video upload, and a Plotly graph of **Authenticity Score**.

### Backend inference flow
1. Extract frames from the uploaded video (uniform sampling).
2. Detect the largest face with OpenCV (Haar cascades).
3. Crop the face region (with configurable padding) and resize via the ViT image processor.
4. Run the pretrained ViT model to obtain logits -> softmax probabilities.
5. Aggregate per-frame fake probabilities to obtain a video-level score.
6. For selected frames, request self-attentions and convert them to a heatmap:
   - Use the **last transformer layer**
   - Average across heads
   - Compute **CLS token attention to patch tokens**
   - Upsample the patch grid to the face ROI and overlay

## 3. Explainability Method (XAI)
We visualize model attention as a proxy for “where the network looks”:

- ViT represents an image as patch tokens plus a CLS token.
- Self-attention weights define how much each token attends to others.
- We extract the attention from CLS to patch tokens in the last layer.
- The resulting patch-grid attention map is resized to the detected face crop and blended using a colormap.

**Presentation phrasing (important):**
Attention maps indicate **spatial correlation** with the model’s internal activations; they should not be interpreted as causal proof of manipulation.

## 4. Efficiency Considerations
To support real-time usage:

- **Frame sampling** reduces video throughput requirements.
- **Batch inference** is used for probabilities over multiple sampled frames.
- **Selective attention**: attention heatmaps are computed only for top-k suspicious frames (not for every sampled frame).

These choices keep latency manageable while still providing explainability artifacts.

## 5. Evaluation Suggestions
For a final-year presentation, consider including:

- Frame-level and video-level ROC/PR curves (if you have labeled data).
- Latency breakdown: frame extraction time vs inference time vs heatmap generation time.
- Qualitative examples: overlay heatmaps on real vs fake samples (eyes/mouth regions).

## 6. Limitations
- The checkpoint is an image classifier; video-level decisions rely on sampled-frame aggregation.
- Attention explanations can be misleading; discuss them as visualization rather than definitive forensic evidence.

