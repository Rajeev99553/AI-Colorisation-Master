import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # avoid Windows OMP Error #15 with torch

import io
import numpy as np
import streamlit as st
import torch
from PIL import Image

from colorizers import eccv16, siggraph17, preprocess_img, postprocess_tens

GPU_AVAILABLE = torch.cuda.is_available()

# ----------------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Photo Colorizer",
    page_icon="🎨",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Minimal custom styling
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.6rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #888;
        margin-bottom: 2rem;
    }
    div.stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Cache model loading so it only happens once per session
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_models(use_gpu: bool):
    colorizer_eccv16 = eccv16(pretrained=True).eval()
    colorizer_siggraph17 = siggraph17(pretrained=True).eval()
    if use_gpu:
        colorizer_eccv16 = colorizer_eccv16.cuda()
        colorizer_siggraph17 = colorizer_siggraph17.cuda()
    return colorizer_eccv16, colorizer_siggraph17


def colorize_image(pil_img: Image.Image, use_gpu: bool, models: dict):
    """Runs both colorizer models on a PIL image and returns numpy arrays (0-1 float)."""
    img_np = np.asarray(pil_img.convert("RGB"))

    tens_l_orig, tens_l_rs = preprocess_img(img_np, HW=(256, 256))
    if use_gpu:
        tens_l_rs = tens_l_rs.cuda()

    results = {}
    for name, model in models.items():
        out = model(tens_l_rs).cpu()
        results[name] = postprocess_tens(tens_l_orig, out)

    return results


def to_png_bytes(img_array: np.ndarray) -> bytes:
    """Convert a float [0,1] HxWx3 numpy array to PNG bytes for download."""
    img_uint8 = (np.clip(img_array, 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img_uint8).save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------
# Sidebar controls
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    if GPU_AVAILABLE:
        use_gpu = st.checkbox("Use GPU", value=True, help="A CUDA GPU was detected on this machine.")
    else:
        use_gpu = False
        st.caption("🖥️ Running on CPU (no GPU detected).")

    model_choice = st.radio(
        "Model(s) to run",
        options=["Both", "ECCV16", "SIGGRAPH17"],
        index=0,
    )
    st.markdown("---")
    st.caption(
        "Built by Rajeev K Singh"
        )

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown('<div class="main-title">🎨 AI Photo Colorizer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Upload a black &amp; white photo and bring it to life with deep learning</div>',
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "bmp", "tiff"],
)

# ----------------------------------------------------------------------------
# Main logic
# ----------------------------------------------------------------------------
if uploaded_file is not None:
    pil_img = Image.open(uploaded_file)

    run_button = st.button("✨ Colorize", type="primary", use_container_width=True)

    if run_button:
        with st.spinner("Loading models and colorizing... this can take a moment on first run."):
            eccv16_model, siggraph17_model = load_models(use_gpu)

            models_to_run = {}
            if model_choice in ("Both", "ECCV16"):
                models_to_run["ECCV16"] = eccv16_model
            if model_choice in ("Both", "SIGGRAPH17"):
                models_to_run["SIGGRAPH17"] = siggraph17_model

            results = colorize_image(pil_img, use_gpu, models_to_run)

        st.success("Done! Here's your colorized photo.")

        # Layout: original + each result
        cols = st.columns(1 + len(results))

        with cols[0]:
            st.image(pil_img, caption="Original", use_container_width=True)

        for i, (name, arr) in enumerate(results.items(), start=1):
            with cols[i]:
                st.image(arr, caption=f"Colorized ({name})", use_container_width=True)
                st.download_button(
                    label=f"⬇️ Download {name} result",
                    data=to_png_bytes(arr),
                    file_name=f"colorized_{name.lower()}.png",
                    mime="image/png",
                    use_container_width=True,
                )

        # Store in session state so a second interaction (e.g. re-download) doesn't require re-running
        st.session_state["last_results"] = results
else:
    st.info("👆 Upload a black-and-white (or color) image above, then click **Colorize**.")

st.markdown("---")
st.caption(" ")