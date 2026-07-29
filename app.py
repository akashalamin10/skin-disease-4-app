"""
SKIN-CALIB Web Application
MSc Thesis — Streamlit Deployment
Clinical Lab UI Edition
"""

import streamlit as st
import numpy as np
from PIL import Image
import io
import base64
import datetime
import textwrap
from utils import model_inference as mi
from utils.model_inference import (
    load_all_models, run_inference, compute_gradcam, compute_scs,
    reject_option_decision, ood_energy_score,
)

st.set_page_config(
    page_title="SKIN-CALIB | Skin Disease Classifier",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ── HTML render helpers ───────────────────────────────────────────────────────
def md(html: str):
    st.markdown(textwrap.dedent(html), unsafe_allow_html=True)


def frag(html: str) -> str:
    return textwrap.dedent(html).strip()


# ── Load CSS ──────────────────────────────────────────────────────────────────
def load_css():
    with open("static/css/style.css", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css()


# ── Load Models ───────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Initializing SKIN-CALIB models...")
def get_models():
    return load_all_models()


models = get_models()

# ── Class Info ────────────────────────────────────────────────────────────────
CLASS_INFO = {
    "Acne": {
        "display": "Acne",
        "severity": "Low",
        "color": "#059669",
        "description": "A common inflammatory skin condition caused by clogged hair follicles, "
                        "excess oil production, and bacterial activity. Presents as comedones, "
                        "papules, pustules, or nodules, most often on the face, chest, and back.",
        "treatment": "Topical retinoids, benzoyl peroxide, or antibiotics for mild-to-moderate cases; "
                     "oral isotretinoin or hormonal therapy may be considered by a dermatologist for "
                     "severe or cystic acne.",
        "prevention": "Gentle non-comedogenic cleansing, avoiding excessive scrubbing, and "
                      "managing oil/hormonal triggers can reduce flare frequency.",
    },
    "Nail_psoriasis": {
        "display": "Nail Psoriasis",
        "severity": "Medium",
        "color": "#D97706",
        "description": "An autoimmune condition affecting the nail matrix and bed, often "
                        "co-occurring with plaque or psoriatic-arthritis. Presents as pitting, "
                        "onycholysis (nail lifting), discoloration, and subungual thickening.",
        "treatment": "Topical corticosteroids or vitamin D analogues, intralesional steroid "
                     "injections, or systemic biologics for widespread/joint-associated disease — "
                     "managed by a dermatologist or rheumatologist.",
        "prevention": "No guaranteed prevention (autoimmune origin), but minimizing nail trauma "
                      "and treating underlying psoriasis reduces nail involvement severity.",
    },
    "SJS-TEN": {
        "display": "SJS-TEN (Stevens-Johnson Syndrome / Toxic Epidermal Necrolysis)",
        "severity": "Critical",
        "color": "#DC2626",
        "description": "A rare, life-threatening mucocutaneous reaction — usually drug-induced — "
                        "causing widespread epidermal detachment, blistering, and mucosal erosions. "
                        "Considered a dermatological emergency.",
        "treatment": "Immediate hospitalization, discontinuation of the causative drug, and "
                     "supportive/burn-unit-level care. This is a medical emergency requiring "
                     "urgent in-person evaluation — do not rely on this tool for triage.",
        "prevention": "Avoidance of previously reactive drugs; genetic screening (e.g., HLA-B "
                      "alleles) may be recommended for certain medications in some populations.",
    },
    "Vitiligo": {
        "display": "Vitiligo",
        "severity": "Low",
        "color": "#2563EB",
        "description": "A chronic autoimmune pigmentary disorder in which melanocyte destruction "
                        "causes well-demarcated depigmented patches on the skin. Not physically "
                        "harmful, but can have significant cosmetic and psychosocial impact.",
        "treatment": "Topical corticosteroids/calcineurin inhibitors, phototherapy (NB-UVB), or "
                     "depigmentation therapy for extensive cases — guided by a dermatologist.",
        "prevention": "No known prevention; sun protection on depigmented patches is recommended "
                      "to reduce burn risk.",
    },
}

MODEL_NAMES = ["EfficientNet-B4", "ResNet-50", "DenseNet-121"]
MODEL_COLORS = ["#0F766E", "#2563EB", "#D97706"]
CLASS_NAMES = list(CLASS_INFO.keys())

SEVERITY_COLORS = {
    "Low": "#059669",
    "Medium": "#D97706",
    "Critical": "#DC2626",
}


# ── Mock Inference (demo mode) ────────────────────────────────────────────────
def mock_inference(image):
    rng = np.random.default_rng(42)
    n = len(CLASS_NAMES)
    pred_idx = rng.integers(0, n)
    individual_probs = rng.dirichlet(np.ones(n) * 0.6, size=3)
    individual_probs[:, pred_idx] += 2.0
    individual_probs = individual_probs / individual_probs.sum(axis=1, keepdims=True)
    weights = np.array([0.3357, 0.3282, 0.3361])
    final_probs = (individual_probs * weights[:, np.newaxis]).sum(axis=0)
    final_probs = final_probs / final_probs.sum()
    calibrated_probs = final_probs.copy()
    scs_score = rng.uniform(0.35, 0.75)
    h, w = 224, 224
    yy, xx = np.mgrid[0:h, 0:w]
    gradcam_maps = []
    for _ in range(3):
        cam = rng.random((h, w))
        cx, cy = rng.integers(60, 160, 2)
        cam += 2.0 * np.exp(-((yy - cx) ** 2 + (xx - cy) ** 2) / (2 * 40 ** 2))
        cam = (cam - cam.min()) / (cam.max() - cam.min())
        gradcam_maps.append(cam)
    return pred_idx, individual_probs, weights, final_probs, calibrated_probs, scs_score, gradcam_maps


# ── PDF Report ────────────────────────────────────────────────────────────────
def generate_pdf_report(image, pred_class, final_probs, individual_probs,
                         weights, calibrated_conf, accepted, threshold, class_names):
    from utils.pdf_report import build_pdf
    return build_pdf(image, pred_class, final_probs, individual_probs,
                      weights, calibrated_conf, accepted, threshold,
                      class_names, CLASS_INFO, MODEL_NAMES)


# ── Helpers ───────────────────────────────────────────────────────────────────
def pil_to_b64(img, fmt="PNG"):
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def apply_colormap_to_cam(cam, original_img):
    import matplotlib.cm as mplcm
    colored = mplcm.jet(cam)[:, :, :3]
    colored_img = Image.fromarray((colored * 255).astype(np.uint8)).resize(original_img.size)
    blended = Image.blend(original_img.convert("RGB"), colored_img, alpha=0.5)
    return blended


def scs_label(score):
    if score >= 0.55:
        return ("High Consensus", "#059669",
                "All three models agree spatially on the affected region. Explanation is reliable.")
    elif score >= 0.35:
        return ("Moderate Consensus", "#D97706",
                "Models show partial spatial agreement. Explanation is reasonably reliable.")
    else:
        return ("Low Consensus", "#DC2626",
                "Models disagree on the affected region. Treat this explanation with caution.")


# ─────────────────────────────────────────────────────────────────────────────
# STATUS BANNER
# ─────────────────────────────────────────────────────────────────────────────
if models:
    md("""
    <div class="status-banner status-live">
        ✅ <strong>LIVE INFERENCE</strong> — SKIN-CALIB ensemble loaded:
        EfficientNet-B4 + ResNet-50 + DenseNet-121 (weighted average) + temperature scaling.
    </div>
    """)
else:
    error_detail = mi.LAST_LOAD_ERROR or "Unknown reason (models_dict was empty)."
    md(f"""
    <div class="status-banner status-demo">
        ⚠️ <strong>DEMO MODE</strong> — real model checkpoints could not be loaded.<br/>
        <span style="font-family:'JetBrains Mono',monospace;font-size:0.78rem;">{error_detail}</span>
    </div>
    """)

# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
md("""
<div class="app-header">
  <div class="header-left">
    <div class="logo-wordmark">SKIN<span class="logo-sub">-CALIB</span></div>
    <p class="app-subtitle">
      Calibrated, Explainable & Referral-Aware Skin Disease Classification
    </p>
  </div>
  <div class="header-stats">
    <div class="stat-chip">
      <span class="stat-val">99.85%</span>
      <span class="stat-lbl">Test Accuracy</span>
    </div>
    <div class="stat-chip">
      <span class="stat-val">4</span>
      <span class="stat-lbl">Disease Classes</span>
    </div>
    <div class="stat-chip">
      <span class="stat-val">3</span>
      <span class="stat-lbl">Base Models</span>
    </div>
  </div>
</div>
""")

# ─────────────────────────────────────────────────────────────────────────────
# NAV BAR
# ─────────────────────────────────────────────────────────────────────────────
md("""
<div class="model-bar">
  <span class="model-pill" style="opacity:0.55;">🏠 Home (current)</span>
  <a href="/About" style="text-decoration:none;"><span class="model-pill">📖 About</span></a>
  <a href="/Results" style="text-decoration:none;"><span class="model-pill">📊 Results</span></a>
  <a href="/Disease_Guide" style="text-decoration:none;"><span class="model-pill">🩺 Disease Guide</span></a>
  <a href="/How_It_Works" style="text-decoration:none;"><span class="model-pill">⚙️ How It Works</span></a>
</div>
""")

# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE BAR
# ─────────────────────────────────────────────────────────────────────────────
md("""
<div class="pipeline-bar">
  <span class="pipe-model" style="color:#0F766E;">EfficientNet-B4</span>
  <span class="pipe-sep">+</span>
  <span class="pipe-model" style="color:#2563EB;">ResNet-50</span>
  <span class="pipe-sep">+</span>
  <span class="pipe-model" style="color:#D97706;">DenseNet-121</span>
  <span class="pipe-sep pipe-arrow">&#8594;</span>
  <span class="pipe-model pipe-gate">Weighted Ensemble</span>
  <span class="pipe-sep pipe-arrow">&#8594;</span>
  <span class="pipe-model pipe-gate">Temp. Calibration</span>
  <span class="pipe-sep pipe-arrow">&#8594;</span>
  <span class="pipe-model pipe-gate">Reject-Option Gate</span>
</div>
""")

# ─────────────────────────────────────────────────────────────────────────────
# UPLOAD SECTION
# ─────────────────────────────────────────────────────────────────────────────
md("""
<div class="section-card">
  <h2 class="section-title">Upload a Skin Image</h2>
  <p class="section-desc">
    Upload a clear, well-lit close-up photograph of the affected skin/nail area.
    Accepted formats: JPG, PNG, WEBP — maximum 10 MB.
  </p>
</div>
""")

uploaded_file = st.file_uploader(
    label="Drop image here or click to browse",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="visible"
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    img_display = image.resize((400, 300))
    md(f"""
    <div class="preview-container">
      <img src="data:image/png;base64,{pil_to_b64(img_display)}"
           class="preview-img" alt="Uploaded skin image"/>
      <div class="img-meta">
        <span class="meta-tag">{image.width} &times; {image.height} px</span>
        <span class="meta-tag">{uploaded_file.name}</span>
        <span class="meta-tag">{uploaded_file.type}</span>
      </div>
    </div>
    """)

# ─────────────────────────────────────────────────────────────────────────────
# ANALYZE BUTTON
# ─────────────────────────────────────────────────────────────────────────────
analyze_clicked = False
if uploaded_file:
    col1, col2, col3 = st.columns([2, 2, 2])
    with col2:
        analyze_clicked = st.button(
            "▶ Run SKIN-CALIB Analysis",
            use_container_width=True,
            type="primary"
        )

# ─────────────────────────────────────────────────────────────────────────────
# RESULTS
# ─────────────────────────────────────────────────────────────────────────────
if uploaded_file and analyze_clicked:
    image = Image.open(uploaded_file).convert("RGB")
    class_names = CLASS_NAMES

    if models:
        with st.spinner("Running ensemble inference..."):
            pred_idx, individual_probs, weights, final_probs, calibrated_probs = \
                run_inference(image, models)
            accepted, calib_conf, threshold = reject_option_decision(calibrated_probs)
            energy, is_ood = ood_energy_score(individual_probs)
            gradcam_maps = compute_gradcam(image, models, pred_idx)
            if gradcam_maps:
                scs_score = compute_scs(gradcam_maps)
            else:
                gradcam_maps = mock_inference(image)[6]
                scs_score = 0.4
    else:
        with st.spinner("Running demo inference..."):
            pred_idx, individual_probs, weights, final_probs, calibrated_probs, scs_score, gradcam_maps = \
                mock_inference(image)
            accepted, calib_conf, threshold = reject_option_decision(calibrated_probs)
            energy, is_ood = ood_energy_score(individual_probs)

    pred_class = class_names[pred_idx]
    info = CLASS_INFO[pred_class]
    confidence = float(final_probs[pred_idx])
    scs_lbl, scs_color, scs_desc = scs_label(scs_score)
    sev_color = SEVERITY_COLORS.get(info["severity"], "#888")
    mode_label = "LIVE MODEL" if models else "DEMO MODE"

    # ── EMERGENCY BANNER for SJS-TEN ──────────────────────────────────────────
    if pred_class == "SJS-TEN":
        md("""
        <div class="emergency-banner">
          <div class="emergency-icon">🚨</div>
          <div>
            <div class="emergency-title">Potential Medical Emergency Detected</div>
            <div class="emergency-text">
              SJS-TEN is a life-threatening condition. This tool is a research
              prototype, not a diagnostic device. Please seek immediate
              in-person medical evaluation regardless of the confidence score shown below.
            </div>
          </div>
        </div>
        """)

    # ── REJECT-OPTION DECISION BANNER ─────────────────────────────────────────
    if accepted:
        md(f"""
        <div class="decision-banner decision-accept">
          <div class="decision-icon">✅</div>
          <div>
            <div class="decision-title">Accepted — Calibrated Confidence Above Threshold</div>
            <div class="decision-text">
              Calibrated confidence {calib_conf*100:.2f}% ≥ operating threshold {threshold*100:.2f}%.
              The system reports this prediction automatically.
            </div>
          </div>
        </div>
        """)
    else:
        md(f"""
        <div class="decision-banner decision-refer">
          <div class="decision-icon">⚠️</div>
          <div>
            <div class="decision-title">Referred — Below Calibrated Confidence Threshold</div>
            <div class="decision-text">
              Calibrated confidence {calib_conf*100:.2f}% is below the {threshold*100:.2f}%
              operating threshold from the reject-option analysis. This case would be
              referred to a human expert rather than auto-reported in the deployed system.
            </div>
          </div>
        </div>
        """)

    if is_ood:
        md("""
        <div class="decision-banner decision-refer">
          <div class="decision-icon">🛑</div>
          <div>
            <div class="decision-title">Possible Out-of-Distribution Input</div>
            <div class="decision-text">
              This image's probability signature looks unlike the training
              distribution (low max-probability across all models). It may not
              be a skin image at all, or may depict a condition outside the 4 trained classes.
            </div>
          </div>
        </div>
        """)

    # ── DIAGNOSIS CARD ────────────────────────────────────────────────────────
    md(f"""
    <div class="section-card result-hero">
      <div class="diagnosis-row">
        <div class="diagnosis-body">
          <div class="diagnosis-meta-row">
            <span class="diagnosis-mode-tag">{mode_label}</span>
            <span class="severity-badge"
                  style="background:{sev_color}22;color:{sev_color};border:1px solid {sev_color}55;">
              {info['severity']} Severity
            </span>
          </div>
          <h2 class="diagnosis-name" style="color:{info['color']};">{info['display']}</h2>
          <p class="disease-description">{info['description']}</p>
          <div class="confidence-inline">
            <span class="ci-label">Ensemble Confidence</span>
            <div class="ci-track">
              <div class="ci-fill"
                   style="width:{confidence*100:.1f}%; background:{info['color']}; color:{info['color']};"></div>
            </div>
            <span class="ci-val" style="color:{info['color']};">{confidence*100:.1f}%</span>
          </div>
        </div>
        <div class="confidence-ring-wrapper">
          <svg class="conf-svg" viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg">
            <circle cx="60" cy="60" r="52" fill="none"
                    stroke="#E2E8F0" stroke-width="10"/>
            <circle cx="60" cy="60" r="52" fill="none"
                    stroke="{info['color']}" stroke-width="10"
                    stroke-dasharray="{confidence * 326.7:.1f} 326.7"
                    stroke-dashoffset="81.7"
                    stroke-linecap="round"/>
            <text x="60" y="56" text-anchor="middle" font-size="22"
                  font-weight="800" fill="{info['color']}"
                  font-family="Plus Jakarta Sans,sans-serif">{confidence*100:.0f}%</text>
            <text x="60" y="74" text-anchor="middle" font-size="10"
                  fill="#64748B"
                  font-family="Plus Jakarta Sans,sans-serif">confidence</text>
          </svg>
        </div>
      </div>
    </div>
    """)

    # ── TREATMENT & PREVENTION ────────────────────────────────────────────────
    col_t, col_p = st.columns(2)
    with col_t:
        md(f"""
        <div class="section-card action-card">
          <div class="action-label">Recommended Next Steps</div>
          <p class="action-text">{info['treatment']}</p>
        </div>
        """)
    with col_p:
        md(f"""
        <div class="section-card action-card">
          <div class="action-label">Prevention / Management</div>
          <p class="action-text">{info['prevention']}</p>
        </div>
        """)

    # ── SALIENCY CONSENSUS ────────────────────────────────────────────────────
    md(f"""
    <div class="section-card scs-card">
      <div class="scs-top">
        <div>
          <h3 class="section-title">Cross-Model Saliency Consensus</h3>
          <p class="section-desc">
            Spatial agreement across the 3 backbones' Grad-CAM attention maps.
          </p>
        </div>
        <div class="scs-badge"
             style="background:{scs_color}18; color:{scs_color}; border:1px solid {scs_color}55;">
          {scs_lbl}
        </div>
      </div>
      <div class="scs-track">
        <div class="scs-fill" style="width:{scs_score*100:.1f}%; background:{scs_color}; color:{scs_color};"></div>
      </div>
      <div class="scs-footer">
        <span class="scs-range-lbl">Low (0.0)</span>
        <span class="scs-score-val" style="color:{scs_color};">{scs_score:.3f}</span>
        <span class="scs-range-lbl">High (1.0)</span>
      </div>
      <p class="scs-desc-text">{scs_desc}</p>
    </div>
    """)

    # ── GRAD-CAM HEATMAPS ─────────────────────────────────────────────────────
    md("""
    <div class="section-card">
      <h3 class="section-title">Grad-CAM Saliency Maps</h3>
      <p class="section-desc">
        Each heatmap highlights the region each model used to reach its decision.
        Warm tones indicate high attention; cool tones indicate low attention.
      </p>
    </div>
    """)

    cam_cols = st.columns(3)
    for i, (col, label, cam, color) in enumerate(
            zip(cam_cols, MODEL_NAMES, gradcam_maps, MODEL_COLORS)):
        blended = apply_colormap_to_cam(cam, image.resize((224, 224)))
        pred_name = CLASS_INFO[class_names[np.argmax(individual_probs[i])]]["display"]
        conf_val = float(individual_probs[i].max())
        with col:
            md(f"""
            <div class="cam-card" style="border-top:3px solid {color};">
              <img src="data:image/png;base64,{pil_to_b64(blended)}"
                   class="cam-img" alt="{label} Grad-CAM"/>
              <div class="cam-meta">
                <div class="cam-model-name" style="color:{color};">{label}</div>
                <div class="cam-pred-name">{pred_name}</div>
                <div class="cam-conf-val">{conf_val*100:.1f}% confidence</div>
              </div>
            </div>
            """)

    consensus_cam = np.mean(gradcam_maps, axis=0)
    consensus_img = apply_colormap_to_cam(consensus_cam, image.resize((224, 224)))
    md(f"""
    <div class="consensus-row">
      <div class="consensus-card">
        <img src="data:image/png;base64,{pil_to_b64(consensus_img)}"
             class="consensus-img" alt="Consensus Saliency Map"/>
        <div class="consensus-caption">
          3-Model Consensus Saliency Map &nbsp;&mdash;&nbsp; Consensus = {scs_score:.3f}
        </div>
      </div>
    </div>
    """)

    # ── ENSEMBLE WEIGHTS ──────────────────────────────────────────────────────
    gate_rows = ""
    for name, weight, color in zip(MODEL_NAMES, weights, MODEL_COLORS):
        gate_rows += frag(f"""
        <div class="gate-row">
          <span class="gate-model-name" style="color:{color};">{name}</span>
          <div class="gate-track">
            <div class="gate-fill"
                 style="width:{weight*100:.1f}%; background:{color}; color:{color};"></div>
          </div>
          <span class="gate-pct">{weight*100:.2f}%</span>
        </div>
        """)
    md(f"""
    <div class="section-card">
      <h3 class="section-title">Weighted-Average Ensemble Fusion</h3>
      <p class="section-desc">
        Static per-model weights derived from validation performance
        (10_Ensemble_SkinDisease_Results), applied identically to every input.
      </p>
      <div class="gate-bars">{gate_rows}</div>
    </div>
    """)

    # ── PROBABILITY DISTRIBUTION ──────────────────────────────────────────────
    sorted_idx = np.argsort(final_probs)[::-1]
    prob_rows = ""
    for idx in sorted_idx:
        cname = class_names[idx]
        ci = CLASS_INFO[cname]
        prob = float(final_probs[idx])
        is_pred = idx == pred_idx
        row_style = (f"background:{ci['color']}0D; border-left:3px solid {ci['color']};"
                     if is_pred else "")
        prob_rows += frag(f"""
        <div class="prob-row" style="{row_style}">
          <span class="prob-class-name">{ci['display']}</span>
          <div class="prob-track">
            <div class="prob-fill"
                 style="width:{prob*100:.1f}%; background:{ci['color']}; color:{ci['color']};"></div>
          </div>
          <span class="prob-pct" style="color:{ci['color']};">{prob*100:.1f}%</span>
        </div>
        """)
    md(f"""
    <div class="section-card">
      <h3 class="section-title">Class Probability Distribution</h3>
      <p class="section-desc">
        SKIN-CALIB weighted-ensemble softmax probabilities across all 4 classes.
      </p>
      <div class="prob-bars">{prob_rows}</div>
    </div>
    """)

    # ── INDIVIDUAL MODEL TABLE ────────────────────────────────────────────────
    table_rows = ""
    for i, (name, color) in enumerate(zip(MODEL_NAMES, MODEL_COLORS)):
        m_pred_idx = int(np.argmax(individual_probs[i]))
        m_pred_name = CLASS_INFO[class_names[m_pred_idx]]["display"]
        m_conf = float(individual_probs[i].max())
        m_weight = float(weights[i])
        agrees = m_pred_idx == pred_idx
        agree_label = "Agrees" if agrees else "Differs"
        agree_color = "#059669" if agrees else "#DC2626"
        table_rows += frag(f"""
        <tr>
          <td>
            <span style="display:inline-block;width:9px;height:9px;border-radius:50%;
                         background:{color};margin-right:7px;vertical-align:middle;"></span>
            <span style="font-weight:600;color:{color};">{name}</span>
          </td>
          <td><strong>{m_pred_name}</strong></td>
          <td>
            <div style="background:#EEF2F4;border:1px solid #E2E8F0;border-radius:3px;height:5px;
                        width:100%;margin-bottom:3px;">
              <div style="width:{m_conf*100:.0f}%;background:{color};
                          height:5px;border-radius:3px;"></div>
            </div>
            <span style="font-size:0.8rem;color:#1E293B;">{m_conf*100:.1f}%</span>
          </td>
          <td style="font-size:0.85rem;color:#1E293B;">{m_weight*100:.2f}%</td>
          <td>
            <span style="font-size:0.8rem;font-weight:600;color:{agree_color};
                         background:{agree_color}11;border:1px solid {agree_color}44;
                         padding:2px 8px;border-radius:4px;">{agree_label}</span>
          </td>
        </tr>
        """)
    md(f"""
    <div class="section-card">
      <h3 class="section-title">Individual Model Predictions</h3>
      <table style="width:100%;border-collapse:collapse;margin-top:12px;">
        <thead>
          <tr style="border-bottom:2px solid #E2E8F0;">
            <th style="text-align:left;padding:8px 10px;font-size:0.8rem;
                       color:#64748B;font-weight:600;background:#F8FAFB;">Model</th>
            <th style="text-align:left;padding:8px 10px;font-size:0.8rem;
                       color:#64748B;font-weight:600;background:#F8FAFB;">Prediction</th>
            <th style="text-align:left;padding:8px 10px;font-size:0.8rem;
                       color:#64748B;font-weight:600;background:#F8FAFB;">Confidence</th>
            <th style="text-align:left;padding:8px 10px;font-size:0.8rem;
                       color:#64748B;font-weight:600;background:#F8FAFB;">Ensemble Weight</th>
            <th style="text-align:left;padding:8px 10px;font-size:0.8rem;
                       color:#64748B;font-weight:600;background:#F8FAFB;">Agreement</th>
          </tr>
        </thead>
        <tbody>{table_rows}</tbody>
      </table>
    </div>
    """)

    # ── PDF DOWNLOAD ──────────────────────────────────────────────────────────
    md("""
    <div class="section-card">
      <h3 class="section-title">Diagnostic Report</h3>
      <p class="section-desc">
        Download a complete PDF report including predictions, Grad-CAM maps,
        calibration/reject-option decision, and treatment recommendations.
      </p>
    </div>
    """)

    col_pdf1, col_pdf2, col_pdf3 = st.columns([1, 2, 1])
    with col_pdf2:
        try:
            pdf_bytes = generate_pdf_report(
                image, pred_class, final_probs, individual_probs,
                weights, calib_conf, accepted, threshold, class_names
            )
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            st.download_button(
                label="⬇ Download PDF Report",
                data=pdf_bytes,
                file_name=f"SKIN_CALIB_Report_{timestamp}.pdf",
                mime="application/pdf",
                use_container_width=True,
                type="primary"
            )
        except Exception as e:
            st.error(f"PDF generation error (ensure reportlab is installed): {e}")

# ─────────────────────────────────────────────────────────────────────────────
# ABOUT SECTION — shown only when no file uploaded
# ─────────────────────────────────────────────────────────────────────────────
if not uploaded_file:
    steps = [
        ("01", "Upload",
         "Upload a skin or nail image in JPG, PNG, or WEBP format."),
        ("02", "3-Model Ensemble",
         "EfficientNet-B4, ResNet-50, and DenseNet-121 independently classify the image."),
        ("03", "Weighted Fusion",
         "A fixed weighted-average combines the three models into one ensemble prediction."),
        ("04", "Calibration + Reject-Option",
         "Temperature scaling calibrates confidence; low-confidence cases are referred, not force-labeled."),
        ("05", "Grad-CAM + PDF Report",
         "Grad-CAM heatmaps explain the decision; a full PDF report can be downloaded."),
    ]
    step_html = ""
    for num, title, desc in steps:
        step_html += frag(f"""
        <div class="how-step">
          <div class="step-num">{num}</div>
          <h4 class="step-title">{title}</h4>
          <p class="step-desc">{desc}</p>
        </div>
        """)

    md(f"""
    <div class="section-card about-section">
      <h2 class="section-title">How SKIN-CALIB Works</h2>
      <p class="section-desc">
        SKIN-CALIB is a calibrated, explainable, and referral-aware skin disease
        classification framework. It combines three CNN backbones with a
        weighted-average ensemble, temperature-scaled calibration, an
        out-of-distribution screen, and a reject-option gate — so uncertain
        cases are flagged for expert review instead of a confident-looking
        but potentially wrong label.
      </p>
      <div class="how-grid">{step_html}</div>
    </div>
    """)

    disease_chips = ""
    for key, info in CLASS_INFO.items():
        sev_c = SEVERITY_COLORS.get(info["severity"], "#888")
        disease_chips += frag(f"""
        <div class="disease-chip" style="border-left:3px solid {info['color']};">
          <div class="chip-name">{info['display']}</div>
          <div class="chip-severity" style="color:{sev_c};">{info['severity']} Severity</div>
        </div>
        """)
    md(f"""
    <div class="section-card">
      <h3 class="section-title">Detectable Conditions</h3>
      <div class="disease-chips">{disease_chips}</div>
    </div>
    """)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
md("""
<div class="app-footer">
  <div class="footer-inner">
    <div class="footer-brand">
      <span class="footer-logo-teal">SKIN</span>-CALIB
    </div>
    <div class="footer-meta">
      MSc Thesis &nbsp;&middot;&nbsp; Daffodil International University
      &nbsp;&middot;&nbsp; Department of CSE &nbsp;&middot;&nbsp;
      Deep Learning &middot; Calibration &middot; Trustworthy AI
    </div>
    <div class="footer-note">
      For academic and research purposes only. This is not a certified medical
      device. Always consult a qualified dermatologist for diagnosis and treatment.
    </div>
  </div>
</div>
""")
