"""SKIN-CALIB — How It Works Page"""
import streamlit as st

st.set_page_config(page_title="How It Works | SKIN-CALIB", page_icon="⚙️", layout="wide", initial_sidebar_state="collapsed")


def load_css():
    with open("static/css/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css()

st.markdown("""
<div class="app-header">
  <div class="header-left">
    <div class="logo-wordmark">SKIN<span class="logo-sub">-CALIB</span></div>
    <p class="app-subtitle">How It Works</p>
  </div>
</div>
<div class="model-bar">
  <a href="/" style="text-decoration:none;"><span class="model-pill">🏠 Home</span></a>
  <a href="/About" style="text-decoration:none;"><span class="model-pill">📖 About</span></a>
  <a href="/Results" style="text-decoration:none;"><span class="model-pill">📊 Results</span></a>
  <a href="/Disease_Guide" style="text-decoration:none;"><span class="model-pill">🩺 Disease Guide</span></a>
  <span class="model-pill" style="opacity:0.55;">⚙️ How It Works (current)</span>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="section-card">
  <h2 class="section-title">Full Inference Pipeline</h2>
  <p class="section-desc">
    Every uploaded image passes through six stages before a final answer is shown.
  </p>
</div>
""", unsafe_allow_html=True)

STAGES = [
    ("1", "Preprocessing", "Image is resized to 224×224 (ResNet-50, DenseNet-121) and 380×380 "
     "(EfficientNet-B4), then normalized with ImageNet mean/std [0.485,0.456,0.406] / [0.229,0.224,0.225]."),
    ("2", "Three Independent Backbones", "EfficientNet-B4, ResNet-50, and DenseNet-121 each "
     "independently produce a 4-class softmax probability vector for the image."),
    ("3", "Weighted-Average Ensemble Fusion", "The three probability vectors are combined using "
     "fixed weights (0.3357 / 0.3282 / 0.3361) derived from validation performance, "
     "producing one final ensemble probability distribution."),
    ("4", "Temperature-Scaled Calibration", "A learned temperature (T=1.4990) rescales the "
     "ensemble's confidence so that it better reflects true correctness likelihood — "
     "reducing overconfidence without changing which class is predicted."),
    ("5", "Reject-Option Gate", "If calibrated confidence falls below the operating threshold "
     "(τ=0.9975, tuned for ~90% target coverage), the case is flagged for referral to a human "
     "expert instead of being auto-reported."),
    ("6", "Grad-CAM Explainability", "Each backbone's Grad-CAM heatmap is computed and blended "
     "with the input image, plus a 3-model consensus map, so predictions are visually explainable."),
]

for num, title, desc in STAGES:
    st.markdown(f"""
    <div class="section-card" style="display:flex;gap:20px;align-items:flex-start;">
      <div style="font-family:'JetBrains Mono',monospace;font-weight:800;font-size:1.6rem;color:#14B8A6;min-width:36px;">{num}</div>
      <div>
        <h3 class="section-title" style="margin-bottom:4px;">{title}</h3>
        <p class="section-desc" style="margin:0;">{desc}</p>
      </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="section-card">
  <h3 class="section-title">Why Not Just Report the Raw Top-1 Class?</h3>
  <p class="section-desc">
    Raw softmax confidence from deep networks is well known to be poorly calibrated —
    models tend to be overconfident even when wrong. For a skin-disease tool where one
    class (SJS-TEN) represents a medical emergency, a wrong-but-confident answer is far
    more dangerous than an uncertain one. SKIN-CALIB's calibration + reject-option layers
    exist specifically so the deployed system can say "I'm not sure, please have this
    reviewed" instead of guessing.
  </p>
</div>

<div class="section-card">
  <h3 class="section-title">Known Limitation — Out-of-Distribution Detection</h3>
  <p class="section-desc">
    The OOD screen (MSP / Energy Score) was evaluated against synthetic corruptions
    (Gaussian noise, uniform color, shuffled patches) and achieved AUROC of 0.7954 (MSP)
    and 0.6586 (Energy) — useful signal, but FPR@95%TPR of 100% shows the model can still
    be confidently wrong on inputs unlike anything in training. This is reported
    transparently as a direction for future work rather than a solved problem.
  </p>
</div>
""", unsafe_allow_html=True)
