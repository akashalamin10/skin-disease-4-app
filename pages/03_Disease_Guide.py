"""SKIN-CALIB — Disease Guide Page"""
import streamlit as st

st.set_page_config(page_title="Disease Guide | SKIN-CALIB", page_icon="🩺", layout="wide", initial_sidebar_state="collapsed")


def load_css():
    with open("static/css/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_css()

st.markdown("""
<div class="app-header">
  <div class="header-left">
    <div class="logo-wordmark">SKIN<span class="logo-sub">-CALIB</span></div>
    <p class="app-subtitle">Disease Guide</p>
  </div>
</div>
<div class="model-bar">
  <a href="/" style="text-decoration:none;"><span class="model-pill">🏠 Home</span></a>
  <a href="/About" style="text-decoration:none;"><span class="model-pill">📖 About</span></a>
  <a href="/Results" style="text-decoration:none;"><span class="model-pill">📊 Results</span></a>
  <span class="model-pill" style="opacity:0.55;">🩺 Disease Guide (current)</span>
  <a href="/How_It_Works" style="text-decoration:none;"><span class="model-pill">⚙️ How It Works</span></a>
</div>
""", unsafe_allow_html=True)

DISEASES = [
    {
        "name": "Acne", "severity": "Low", "color": "#059669",
        "description": "A common inflammatory skin condition caused by clogged hair follicles, "
                        "excess oil production, and bacterial activity. Presents as comedones, "
                        "papules, pustules, or nodules, most often on the face, chest, and back.",
        "symptoms": ["Blackheads and whiteheads", "Red inflamed papules/pustules", "Occasional cystic nodules", "Most common on face, chest, back"],
        "treatment": "Topical retinoids, benzoyl peroxide, or antibiotics for mild-to-moderate cases; oral isotretinoin or hormonal therapy for severe/cystic acne, under dermatologist supervision.",
        "prevention": "Gentle non-comedogenic cleansing, avoiding excessive scrubbing, and managing oil/hormonal triggers.",
    },
    {
        "name": "Nail Psoriasis", "severity": "Medium", "color": "#D97706",
        "description": "An autoimmune condition affecting the nail matrix and bed, often co-occurring "
                        "with plaque or psoriatic-arthritis. Presents as pitting, onycholysis (nail "
                        "lifting), discoloration, and subungual thickening.",
        "symptoms": ["Pitting of the nail plate", "Onycholysis (nail separating from bed)", "Yellow-brown discoloration ('oil-drop' sign)", "Subungual hyperkeratosis"],
        "treatment": "Topical corticosteroids/vitamin D analogues, intralesional steroid injections, or systemic biologics for widespread/joint-associated disease.",
        "prevention": "No guaranteed prevention (autoimmune origin); minimizing nail trauma and treating underlying psoriasis reduces severity.",
    },
    {
        "name": "SJS-TEN", "severity": "Critical", "color": "#DC2626",
        "description": "A rare, life-threatening mucocutaneous reaction — usually drug-induced — "
                        "causing widespread epidermal detachment, blistering, and mucosal erosions. "
                        "Considered a dermatological emergency.",
        "symptoms": ["Widespread blistering and skin detachment", "Painful mucosal erosions (mouth, eyes, genitals)", "Fever and flu-like prodrome", "Rapid progression over days"],
        "treatment": "Immediate hospitalization, discontinuation of the causative drug, burn-unit-level supportive care. THIS IS A MEDICAL EMERGENCY — seek in-person care immediately.",
        "prevention": "Avoidance of previously reactive drugs; genetic screening (e.g. HLA-B alleles) may be recommended for certain medications in some populations.",
    },
    {
        "name": "Vitiligo", "severity": "Low", "color": "#2563EB",
        "description": "A chronic autoimmune pigmentary disorder in which melanocyte destruction "
                        "causes well-demarcated depigmented patches on the skin. Not physically "
                        "harmful, but can have significant cosmetic and psychosocial impact.",
        "symptoms": ["Well-demarcated depigmented (white) patches", "Symmetrical distribution common", "Can affect hair color in affected areas", "Gradual onset and progression"],
        "treatment": "Topical corticosteroids/calcineurin inhibitors, phototherapy (NB-UVB), or depigmentation therapy for extensive cases.",
        "prevention": "No known prevention; sun protection on depigmented patches reduces burn risk.",
    },
]

for d in DISEASES:
    symptoms_html = "".join(f'<li style="margin-bottom:4px;">{s}</li>' for s in d["symptoms"])
    emergency = ""
    if d["name"] == "SJS-TEN":
        emergency = """
        <div class="emergency-banner" style="margin-top:12px;">
          <div class="emergency-icon">🚨</div>
          <div>
            <div class="emergency-title">Medical Emergency</div>
            <div class="emergency-text">If SJS-TEN is suspected, seek immediate in-person medical care. Do not wait for or rely on this tool.</div>
          </div>
        </div>
        """
    st.markdown(f"""
    <div class="section-card" style="border-left:4px solid {d['color']};">
      <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:10px;">
        <h2 class="section-title" style="color:{d['color']};margin:0;">{d['name']}</h2>
        <span class="severity-badge" style="background:{d['color']}22;color:{d['color']};border:1px solid {d['color']}55;">{d['severity']} Severity</span>
      </div>
      <p class="section-desc" style="margin-top:10px;">{d['description']}</p>
      <div style="display:flex;gap:24px;flex-wrap:wrap;margin-top:10px;">
        <div style="flex:1;min-width:220px;">
          <div class="action-label">Common Signs</div>
          <ul style="font-size:0.85rem;color:#1E293B;padding-left:18px;margin:6px 0;">{symptoms_html}</ul>
        </div>
        <div style="flex:1;min-width:220px;">
          <div class="action-label">Treatment</div>
          <p class="action-text">{d['treatment']}</p>
        </div>
        <div style="flex:1;min-width:220px;">
          <div class="action-label">Prevention</div>
          <p class="action-text">{d['prevention']}</p>
        </div>
      </div>
      {emergency}
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="app-footer">
  <div class="footer-note">
    Educational content only — not a substitute for professional dermatological diagnosis.
  </div>
</div>
""", unsafe_allow_html=True)
