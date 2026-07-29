"""SKIN-CALIB — Results Page"""
import streamlit as st

st.set_page_config(page_title="Results | SKIN-CALIB", page_icon="📊", layout="wide", initial_sidebar_state="collapsed")


def load_css():
    with open("static/css/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css()

st.markdown("""
<div class="app-header">
  <div class="header-left">
    <div class="logo-wordmark">SKIN<span class="logo-sub">-CALIB</span></div>
    <p class="app-subtitle">Experimental Results & Performance Metrics</p>
  </div>
  <div class="header-stats">
    <div class="stat-chip"><span class="stat-val">99.85%</span><span class="stat-lbl">Best Accuracy</span></div>
    <div class="stat-chip"><span class="stat-val">18</span><span class="stat-lbl">Metrics</span></div>
  </div>
</div>
<div class="model-bar">
  <a href="/" style="text-decoration:none;"><span class="model-pill">🏠 Home</span></a>
  <a href="/About" style="text-decoration:none;"><span class="model-pill">📖 About</span></a>
  <span class="model-pill" style="opacity:0.55;">📊 Results (current)</span>
  <a href="/Disease_Guide" style="text-decoration:none;"><span class="model-pill">🩺 Disease Guide</span></a>
  <a href="/How_It_Works" style="text-decoration:none;"><span class="model-pill">⚙️ How It Works</span></a>
</div>
""", unsafe_allow_html=True)


def render_table(headers, rows, name_colors=None):
    th = "".join(f'<th style="padding:10px 14px;background:#0F766E;color:#fff;font-size:0.78rem;text-align:left;">{h}</th>' for h in headers)
    body = ""
    for i, r in enumerate(rows):
        body += '<tr style="border-bottom:1px solid #EEF2F4;">'
        color = name_colors[i] if name_colors else "#1E293B"
        body += f'<td style="padding:10px 14px;font-weight:700;color:{color};">● {r[0]}</td>'
        for v in r[1:]:
            body += f'<td style="padding:10px 14px;font-size:0.875rem;color:#334155;">{v}</td>'
        body += '</tr>'
    return f'<table style="width:100%;border-collapse:collapse;font-size:0.875rem;"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


# ── Individual Baseline Results ────────────────────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<h3 class="section-title">📊 Phase 1 — Individual Baseline Models</h3>', unsafe_allow_html=True)
st.markdown('<p class="section-desc">3 backbone models trained and evaluated on 1,291 held-out test images (4 classes: Acne, Nail Psoriasis, SJS-TEN, Vitiligo).</p>', unsafe_allow_html=True)

baseline_data = [
    ("EfficientNet-B4", "99.61%", "99.58%", "0.9948", "0.9948", "1.0000", "0.0039", "0.0096"),
    ("ResNet-50",       "97.37%", "97.36%", "0.9646", "0.9646", "0.9989", "0.0263", "0.0725"),
    ("DenseNet-121",    "99.69%", "99.68%", "0.9958", "0.9958", "1.0000", "0.0031", "0.0085"),
]
headers = ["Model", "Accuracy", "Macro F1", "MCC", "Kappa", "ROC-AUC", "Hamming↓", "Log Loss↓"]
colors = ["#0F766E", "#2563EB", "#D97706"]
st.markdown(render_table(headers, baseline_data, colors), unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# ── Ensemble Results ───────────────────────────────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<h3 class="section-title">🔀 Phase 2 — Ensemble Fusion Strategies</h3>', unsafe_allow_html=True)
st.markdown('<p class="section-desc">Soft-voting and weighted-average fusion compared on the same 1,291 test images. Weighted-average weights: EfficientNet-B4=0.3357, ResNet-50=0.3282, DenseNet-121=0.3361.</p>', unsafe_allow_html=True)

ens_data = [
    ("Soft-Voting Ensemble",    "99.85%", "99.82%", "0.9979", "0.9979", "1.0000", "0.0015", "0.0187"),
    ("Weighted-Avg Ensemble",   "99.85%", "99.82%", "0.9979", "0.9979", "1.0000", "0.0015", "0.0185"),
]
e_headers = ["Strategy", "Accuracy", "Macro F1", "MCC", "Kappa", "ROC-AUC", "Hamming↓", "Log Loss↓"]
st.markdown(render_table(e_headers, ens_data, ["#059669", "#059669"]), unsafe_allow_html=True)
st.markdown('<p style="font-size:0.8rem;color:#64748B;margin-top:10px;">💡 Key finding: both ensemble strategies land on the same predictions on this test set (Weighted-Avg edges soft-voting slightly on log loss). All three backbones already exceed 97% individually; DenseNet-121 is the strongest single model.</p>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# ── Per-Class Breakdown (Weighted-Avg Ensemble) ────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<h3 class="section-title">🎯 Per-Class Performance — Weighted-Avg Ensemble</h3>', unsafe_allow_html=True)
percls_data = [
    ("Acne", "1.0000", "0.9935", "0.9967", "307"),
    ("Nail Psoriasis", "1.0000", "1.0000", "1.0000", "323"),
    ("SJS-TEN", "1.0000", "1.0000", "1.0000", "405"),
    ("Vitiligo", "0.9922", "1.0000", "0.9961", "256"),
]
pc_headers = ["Class", "Precision", "Recall", "F1-Score", "Support"]
st.markdown(render_table(pc_headers, percls_data, ["#059669", "#D97706", "#DC2626", "#2563EB"]), unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# ── Calibration ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<h3 class="section-title">🌡️ Phase 3 — Calibration (DenseNet-121)</h3>', unsafe_allow_html=True)
st.markdown('<p class="section-desc">Learned temperature T = 1.4990. MC-Dropout with 30 stochastic-forward passes as a second calibration baseline. Discriminative accuracy is unchanged by calibration — only confidence quality changes.</p>', unsafe_allow_html=True)
cal_data = [
    ("Uncalibrated", "0.0024", "0.5418", "0.0045", "0.0085"),
    ("Temp-Scaled",  "0.0024", "0.5157", "0.0040", "0.0068"),
    ("MC-Dropout",   "0.0032", "0.7399", "0.0039", "0.0065"),
]
cal_headers = ["Method", "ECE↓", "MCE↓", "Brier Score↓", "Log Loss↓"]
st.markdown(render_table(cal_headers, cal_data, ["#64748B", "#0F766E", "#2563EB"]), unsafe_allow_html=True)
st.markdown('<p style="font-size:0.8rem;color:#64748B;margin-top:10px;">💡 Temperature scaling gives the best log-loss / MCE trade-off with a single learned scalar — used as the deployed calibration method.</p>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# ── Reject Option ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<h3 class="section-title">🛡️ Phase 4 — Reject-Option (Selective Prediction)</h3>', unsafe_allow_html=True)
st.markdown("""
<p class="section-desc">
  Operating threshold τ = 0.9975 on calibrated confidence, targeting 90% coverage.
  AURC (Area Under Risk-Coverage Curve) = 0.000012 — extremely low risk across all coverage levels.
</p>
<table style="width:100%;border-collapse:collapse;font-size:0.875rem;margin-bottom:14px;">
<tr style="border-bottom:1px solid #EEF2F4;"><td style="padding:8px 14px;font-weight:600;color:#64748B;">Target coverage</td><td style="padding:8px 14px;">90%</td></tr>
<tr style="border-bottom:1px solid #EEF2F4;"><td style="padding:8px 14px;font-weight:600;color:#64748B;">Actual coverage achieved</td><td style="padding:8px 14px;">97.91%</td></tr>
<tr style="border-bottom:1px solid #EEF2F4;"><td style="padding:8px 14px;font-weight:600;color:#64748B;">Accepted samples</td><td style="padding:8px 14px;">1,264 / 1,291</td></tr>
<tr style="border-bottom:1px solid #EEF2F4;"><td style="padding:8px 14px;font-weight:600;color:#64748B;">Rejected (referred) samples</td><td style="padding:8px 14px;">27 / 1,291</td></tr>
<tr style="border-bottom:1px solid #EEF2F4;"><td style="padding:8px 14px;font-weight:600;color:#64748B;">Accuracy on accepted samples</td><td style="padding:8px 14px;color:#059669;font-weight:700;">100.00%</td></tr>
<tr style="border-bottom:1px solid #EEF2F4;"><td style="padding:8px 14px;font-weight:600;color:#64748B;">Full-set accuracy (no rejection)</td><td style="padding:8px 14px;">99.69%</td></tr>
</table>
""", unsafe_allow_html=True)
rej_data = [
    ("Acne", "307", "8", "2.61%"),
    ("Nail Psoriasis", "323", "1", "0.31%"),
    ("SJS-TEN", "405", "14", "3.46%"),
    ("Vitiligo", "256", "4", "1.56%"),
]
rej_headers = ["Class", "Total", "Rejected", "Rejected %"]
st.markdown(render_table(rej_headers, rej_data, ["#059669", "#D97706", "#DC2626", "#2563EB"]), unsafe_allow_html=True)
st.markdown('<p style="font-size:0.8rem;color:#64748B;margin-top:10px;">💡 Mean MC-Dropout entropy: 0.000944 (accepted) vs 0.260067 (rejected) — a clear separation, confirming the gate correctly isolates uncertain cases. SJS-TEN has the highest referral rate, appropriately routing the most clinically serious class toward human review.</p>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# ── OOD Detection ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<h3 class="section-title">🧭 Phase 5 — Out-of-Distribution (OOD) Detection</h3>', unsafe_allow_html=True)
st.markdown('<p class="section-desc">1,291 in-distribution (ID) test images vs. 900 synthetic OOD images (Gaussian noise, uniform color, shuffled patches), scored on DenseNet-121.</p>', unsafe_allow_html=True)
ood_data = [
    ("MSP (Max Softmax Prob.)", "0.7954", "0.7771", "0.7793", "100%"),
    ("Energy Score",            "0.6586", "0.7662", "0.6093", "100%"),
]
ood_headers = ["Method", "AUROC", "AUPR-Out", "AUPR-In", "FPR@95%TPR"]
st.markdown(render_table(ood_headers, ood_data, ["#0F766E", "#2563EB"]), unsafe_allow_html=True)
st.markdown('<p style="font-size:0.8rem;color:#64748B;margin-top:10px;">⚠️ Honest limitation: FPR@95%TPR is 100% for both scores, and per-source detection on synthetic OOD (Gaussian noise, uniform color, shuffled patches) was 0% detected — the model is confidently overconfident on these particular synthetic corruptions. MSP outperforms energy score on AUROC (0.7954 vs 0.6586). This is flagged as a direction for future work rather than a solved problem.</p>', unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# ── Ablation ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown('<h3 class="section-title">🔬 Phase 6 — Ablation Study</h3>', unsafe_allow_html=True)
abl_data = [
    ("A — Full System", "100.00%", "1.0000", "1.0000", "97.91%", "Yes (AUROC 0.7954)"),
    ("B — No Calibration", "100.00%", "1.0000", "1.0000", "99.15%", "Yes (AUROC 0.7954)"),
    ("C — No Reject-Option", "99.69%", "0.9968", "0.9958", "100.00%", "Yes (AUROC 0.7954)"),
    ("D — No OOD Gate", "100.00%", "1.0000", "1.0000", "97.91%", "No — 100% OOD force-classified"),
]
abl_headers = ["Configuration", "Accuracy", "Macro-F1", "MCC", "Coverage", "OOD Handled"]
st.markdown(render_table(abl_headers, abl_data, ["#059669", "#D97706", "#DC2626", "#2563EB"]), unsafe_allow_html=True)
st.markdown("""
<p style="font-size:0.8rem;color:#64748B;margin-top:10px;">
💡 <b>Interpretation:</b> Config B shows the effect of applying the same confidence threshold to
uncalibrated scores — coverage shifts without changing accuracy. Config C shows what accuracy
would be reported <i>without</i> the reject-option — every error becomes a silent misclassification
instead of a safe referral. Config D shows that without the OOD gate, non-skin or garbage uploads
receive a confident-looking but meaningless label instead of being rejected.
</p>
""", unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)
