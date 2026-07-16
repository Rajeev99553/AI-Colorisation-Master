# 🎨 AI Photo Colorizer
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ai-colorisation-master-rajeev-k-singh.streamlit.app/)

### 🔗 [**Try the live app →**](https://ai-colorisation-master-rajeev-k-singh.streamlit.app/)

A web app that brings black-and-white photos to life using deep learning. Upload an old or grayscale photo, and get a fully colorized version back — right in your browser, no code required.

Built on top of the deep colorization research by Zhang et al. (ECCV 2016 / SIGGRAPH 2017), wrapped in a clean, interactive **Streamlit** interface with instant previews and one-click downloads.

---

## ✨ Features

- 📤 **Drag-and-drop upload** for any black-and-white or color photo
- 🧠 Choice of two colorization models — **ECCV16** and **SIGGRAPH17** — or run both side by side
- ⚡ Automatic GPU detection (uses CUDA if available, falls back to CPU seamlessly)
- 🖼️ Instant before/after preview in the browser
- ⬇️ One-click PNG download of the colorized result
- ☁️ Ready to deploy on Streamlit Community Cloud out of the box

---

## 🚀 Try it locally

```bash
git clone https://github.com/Rajeev99553/AI-Colorisation-Master.git
cd colorization-master
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

> **Windows users:** if you hit an `OMP: Error #15` message on startup, run:
> ```powershell
> $env:KMP_DUPLICATE_LIB_OK = "TRUE"
> ```
> before launching Streamlit. This is a local Windows/PyTorch quirk and does not occur when deployed to Streamlit Cloud (Linux).

---

## 🧠 How it works

1. The uploaded image's luminance (L) channel is extracted and resized to 256×256.
2. One or both trained models predict the missing color (ab) channels.
3. The predicted color is upsampled and merged back onto the image's original resolution.
4. The result is converted back to RGB and shown/downloadable as a PNG.

---

## 🛠️ Tech stack

- [Streamlit](https://streamlit.io/) — UI
- [PyTorch](https://pytorch.org/) — model inference
- [scikit-image](https://scikit-image.org/) — color space conversion
- Pretrained colorization models (ECCV16 / SIGGRAPH17)

---

## 🙏 Credits & citation

The underlying colorization models are based on the following research. This project builds an application layer on top of their published, pretrained models:

> Zhang, R., Isola, P., & Efros, A. A. (2016). *Colorful Image Colorization.* ECCV.
> Zhang, R., Zhu, J-Y., Isola, P., Geng, X., Lin, A. S., Yu, T., & Efros, A. A. (2017). *Real-Time User-Guided Image Colorization with Learned Deep Priors.* ACM Transactions on Graphics (SIGGRAPH).

Original research repo: [richzhang/colorization](https://github.com/richzhang/colorization)

---

## 📄 License

This project is built on top of research code released by the original authors. Refer to the original repository for licensing terms on the underlying models. The application/UI layer in this repo is free to use and adapt.