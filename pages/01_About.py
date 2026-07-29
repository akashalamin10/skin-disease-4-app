"""SKIN-CALIB — About Page"""
import streamlit as st

st.set_page_config(page_title="About | SKIN-CALIB", page_icon="📖", layout="wide", initial_sidebar_state="collapsed")


def load_css():
    with open("static/css/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css()

st.markdown("""
<div class="app-header">
  <div class="header-left">
    <div class="logo-wordmark">SKIN<span class="logo-sub">-CALIB</span></div>
    <p class="app-subtitle">About the Project</p>
  </div>
</div>
<div class="model-bar">
  <a href="/" style="text-decoration:none;"><span class="model-pill">🏠 Home</span></a>
  <span class="model-pill" style="opacity:0.55;">📖 About (current)</span>
  <a href="/Results" style="text-decoration:none;"><span class="model-pill">📊 Results</span></a>
  <a href="/Disease_Guide" style="text-decoration:none;"><span class="model-pill">🩺 Disease Guide</span></a>
  <a href="/How_It_Works" style="text-decoration:none;"><span class="model-pill">⚙️ How It Works</span></a>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="section-card">
  <h2 class="section-title">Project Overview</h2>
  <p class="section-desc" style="font-size:0.92rem;">
    <b>SKIN-CALIB</b> is an MSc thesis project focused on
    <b>trustworthy, calibrated skin disease classification</b> — going beyond raw
    accuracy to ask whether a deep learning model actually <i>knows what it
    doesn't know</i>. The system classifies dermatological images into four
    classes (Acne, Nail Psoriasis, SJS-TEN, Vitiligo) using an ensemble of
    three CNN backbones, then layers on calibration, selective prediction, and
    out-of-distribution screening — the same ingredients required for any
    diagnostic-support tool intended for real clinical workflows.
  </p>
</div>

<div class="section-card">
  <h3 class="section-title">Why Calibration Matters Here</h3>
  <p class="section-desc" style="font-size:0.88rem;">
    A model that is 99.85% accurate can still be dangerous if it is
    <i>confidently wrong</i> on the 0.15% of cases it misses — especially when
    one of those classes (SJS-TEN) is a medical emergency. SKIN-CALIB
    explicitly measures and corrects overconfidence (temperature scaling,
    MC-Dropout), then uses that calibrated confidence to decide which
    predictions are safe to auto-report and which should be referred to a
    human expert (reject-option / selective prediction).
  </p>
</div>

<div class="section-card">
  <h3 class="section-title">Dataset</h3>
  <p class="section-desc" style="font-size:0.88rem;">
    8,623 images across 4 classes, split 70/15/15 (train/val/test — 6,038 /
    1,294 / 1,291 images). Mild class imbalance (1.58:1 ratio between the
    largest class, SJS-TEN, and the smallest, Vitiligo), addressed via
    class-weighted loss. Zero corrupted images across the full dataset;
    ImageNet-standard normalization was used for transfer learning.
  </p>
</div>

<div class="section-card">
  <h3 class="section-title">Pipeline Summary</h3>
  <p class="section-desc" style="font-size:0.88rem;">
    01 · EfficientNet-B4 baseline &nbsp;·&nbsp;
    02 · ResNet-50 baseline &nbsp;·&nbsp;
    03 · DenseNet-121 baseline &nbsp;·&nbsp;
    04 · Calibration (Temp Scaling + MC-Dropout) &nbsp;·&nbsp;
    05 · Reject-Option (Risk-Coverage Analysis) &nbsp;·&nbsp;
    06 · OOD Detection (MSP + Energy Score) &nbsp;·&nbsp;
    07 · Comprehensive Evaluation &nbsp;·&nbsp;
    08 · Ablation Study &nbsp;·&nbsp;
    09 · Grad-CAM Explainability &nbsp;·&nbsp;
    10 · Weighted-Average Ensemble
  </p>
</div>

<div class="section-card">
  <h3 class="section-title">Author</h3>
  <p class="section-desc" style="font-size:0.88rem;">
    Md. Al Amin Akash &middot; MSc, Department of CSE &middot;
    Daffodil International University
  </p>
</div>
""", unsafe_allow_html=True)
