---
title: SKIN-CALIB
emoji: 🧬
colorFrom: teal
colorTo: blue
sdk: streamlit
sdk_version: 1.38.0
app_file: app.py
pinned: false
---

# SKIN-CALIB Web Application

**Calibrated, Explainable & Referral-Aware Skin Disease Classification**
MSc Thesis — Daffodil International University

---

## Project Structure

```
skin_calib_app/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── .streamlit/
│   └── config.toml                 # Streamlit theme & server config
├── static/
│   └── css/
│       └── style.css               # Clinical-lab design system stylesheet
├── pages/
│   ├── 01_About.py
│   ├── 02_Results.py                # Full experimental metrics
│   ├── 03_Disease_Guide.py
│   └── 04_How_It_Works.py
└── utils/
    ├── __init__.py
    ├── pdf_report.py                # PDF diagnostic report generator
    └── model_inference.py           # Model loading & inference module
```

---

## Local Development

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

App opens at: http://localhost:8501

By default `USING_REAL_MODELS = True` in `utils/model_inference.py`, but if
your Hugging Face repo/checkpoints aren't reachable it will automatically
fall back to **DEMO MODE** (mocked predictions) so the UI still works.

---

## Connecting Real Models (Hugging Face Hub)

### Step 1 — Upload checkpoints to Hugging Face Hub

```bash
pip install huggingface_hub
huggingface-cli login

# Upload each .pth file
huggingface-cli upload YOUR_USERNAME/skin-calib-models \
    best_efficientnetb4.pth
huggingface-cli upload YOUR_USERNAME/skin-calib-models \
    best_resnet50.pth
huggingface-cli upload YOUR_USERNAME/skin-calib-models \
    best_densenet121.pth
```

### Step 2 — Point the app at your repo

In `utils/model_inference.py`:

```python
HF_REPO_ID = "YOUR_USERNAME/skin-calib-models"
USING_REAL_MODELS = True
```

### Step 3 — Verify architecture match

The classifier head definitions in `model_inference.py`
(`EffNetB4Classifier`, `ResNet50Classifier`, `DenseNet121Classifier`) use a
placeholder `Dropout → Linear(512) → GELU → Dropout → Linear(4)` head.
**Before deploying, confirm this matches your actual training script
exactly** — layer names and shapes must line up with your saved
`state_dict`, or loading will fail or silently mismatch.

---

## Deploying to Hugging Face Spaces

1. Create a new Space → SDK: **Streamlit**.
2. Push this whole folder's contents to the Space repo (the `README.md`
   YAML header above is already Spaces-compatible).
3. Upload your `.pth` checkpoints to a separate Hugging Face **model repo**
   (not the Space itself) and reference it via `HF_REPO_ID`.
4. Spaces installs from `requirements.txt` automatically — no `Procfile`
   needed there (that file is for Heroku/Render-style deployment instead).

---

## Deploying to Streamlit Community Cloud / Render / Heroku

- **Streamlit Cloud**: point it at `app.py`, it reads `requirements.txt`
  and `.streamlit/config.toml` automatically.
- **Render/Heroku**: `Procfile` and `setup.sh` are included for that
  workflow.

---

## Key Numbers Baked Into the App (from the thesis reports)

- Weighted-ensemble weights: EfficientNet-B4 = 0.3357, ResNet-50 = 0.3282,
  DenseNet-121 = 0.3361
- Calibration temperature (DenseNet-121): T = 1.4990
- Reject-option threshold: τ = 0.9975 (≈90% target coverage, 97.91% actual)
- OOD AUROC: MSP = 0.7954, Energy = 0.6586

If you retrain or re-run any of the `04_Calibration` / `05_RejectOption` /
`10_Ensemble` phases, update `ENSEMBLE_WEIGHTS`, `LEARNED_TEMPERATURE`, and
`REJECT_THRESHOLD` at the top of `utils/model_inference.py`, and the
corresponding tables in `pages/02_Results.py`.

---

## Disclaimer

This is an academic research prototype, **not a certified medical device**.
It must not be used as a substitute for professional dermatological
diagnosis. SJS-TEN in particular is a medical emergency — the app flags
this, but users should always seek immediate in-person care regardless of
what the tool reports.
