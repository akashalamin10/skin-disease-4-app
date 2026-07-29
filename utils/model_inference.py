"""
SKIN-CALIB Model Inference Module
Handles loading of the 3 backbone models (EfficientNet-B4, ResNet-50,
DenseNet-121), weighted-average ensemble fusion, temperature-scaled
calibration, reject-option gating, and OOD (energy-score) screening.

To use real models:
  1. Upload your .pth checkpoints to Hugging Face Hub
  2. Set HF_REPO_ID below
  3. pip install huggingface_hub
  4. Set USING_REAL_MODELS = True

NOTE ON ARCHITECTURE: the classifier heads below (Dropout->Linear->GELU->
Dropout->Linear) are a placeholder pattern. Before deploying, make sure
each class definition matches your actual training script EXACTLY
(layer names, dropout rates, hidden dims) or `load_state_dict` will fail
or silently load wrong shapes.
"""

import numpy as np
import torch
import torch.nn as nn
import os

USING_REAL_MODELS = True  # Set True when real checkpoints are available

HF_REPO_ID = "akash4529/skin-4"  # Update this to your HF repo

NUM_CLASSES = 4
CLASS_NAMES = ["Acne", "Nail_psoriasis", "SJS-TEN", "Vitiligo"]

# Static weighted-average ensemble weights, taken directly from
# 10_Ensemble_SkinDisease_Results/00_ensemble_comparison_report.txt
ENSEMBLE_WEIGHTS = {
    "effnet": 0.3357,
    "resnet": 0.3282,
    "densenet": 0.3361,
}

# Calibration + reject-option constants, from
# 04_Calibration_SkinDisease_Results and 05_RejectOption_SkinDisease_Results
LEARNED_TEMPERATURE = 1.4990
REJECT_THRESHOLD = 0.9975  # tau — calibrated-confidence operating point (90% target coverage)

DEVICE = torch.device("cpu")  # CPU for Streamlit Cloud / HF Spaces deployment

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False

# Populated by load_all_models()/load_models_from_hf() on failure so the UI
# can show the real reason instead of a silent fallback to demo mode.
LAST_LOAD_ERROR = None


# ── Model Definitions (must match training scripts exactly) ───────────────────

class EffNetB4Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b4", pretrained=False, num_classes=0)
        self.head = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(self.backbone.num_features, 512),
            nn.GELU(), nn.Dropout(0.3), nn.Linear(512, NUM_CLASSES))
    def forward(self, x): return self.head(self.backbone(x))


class ResNet50Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("resnet50", pretrained=False, num_classes=0)
        self.head = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(self.backbone.num_features, 512),
            nn.GELU(), nn.Dropout(0.3), nn.Linear(512, NUM_CLASSES))
    def forward(self, x): return self.head(self.backbone(x))


class DenseNet121Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("densenet121", pretrained=False, num_classes=0)
        self.head = nn.Sequential(
            nn.Dropout(0.4), nn.Linear(self.backbone.num_features, 512),
            nn.GELU(), nn.Dropout(0.3), nn.Linear(512, NUM_CLASSES))
    def forward(self, x): return self.head(self.backbone(x))


# ── Transforms ────────────────────────────────────────────────────────────────
try:
    from torchvision import transforms
    TRANSFORM_224 = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    TRANSFORM_380 = transforms.Compose([
        transforms.Resize((380, 380)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
except Exception:
    TRANSFORM_224 = None
    TRANSFORM_380 = None


def load_models_from_hf():
    """Download and load all checkpoints from Hugging Face Hub."""
    global LAST_LOAD_ERROR
    try:
        from huggingface_hub import hf_hub_download
        ckpts = {}
        for fname in ["best_efficientnetb4.pth", "best_resnet50.pth", "best_densenet121.pth"]:
            path = hf_hub_download(repo_id=HF_REPO_ID, filename=fname)
            ckpts[fname] = path
        return ckpts
    except Exception as e:
        LAST_LOAD_ERROR = f"HF Hub download failed (repo='{HF_REPO_ID}'): {type(e).__name__}: {e}"
        print(LAST_LOAD_ERROR)
        return None


def load_all_models():
    """Load all 3 backbone models. Returns None if not available (demo mode).
    On any failure, the reason is stored in LAST_LOAD_ERROR for display in the UI."""
    global LAST_LOAD_ERROR
    LAST_LOAD_ERROR = None

    if not USING_REAL_MODELS:
        LAST_LOAD_ERROR = "USING_REAL_MODELS is set to False in model_inference.py."
        return None
    if not TIMM_AVAILABLE:
        LAST_LOAD_ERROR = "`timm` is not installed in this environment (pip install timm)."
        return None

    ckpts = load_models_from_hf()
    if not ckpts:
        # LAST_LOAD_ERROR already set inside load_models_from_hf()
        return None

    try:
        m_b4 = EffNetB4Classifier().to(DEVICE)
        m_b4.load_state_dict(torch.load(ckpts["best_efficientnetb4.pth"], map_location=DEVICE))
        m_b4.eval()

        m_rn = ResNet50Classifier().to(DEVICE)
        m_rn.load_state_dict(torch.load(ckpts["best_resnet50.pth"], map_location=DEVICE))
        m_rn.eval()

        m_dn = DenseNet121Classifier().to(DEVICE)
        m_dn.load_state_dict(torch.load(ckpts["best_densenet121.pth"], map_location=DEVICE))
        m_dn.eval()

        return {"b4": m_b4, "rn": m_rn, "dn": m_dn}
    except Exception as e:
        LAST_LOAD_ERROR = (f"Checkpoint loaded but load_state_dict failed: {type(e).__name__}: {e} "
                           "— this almost always means the head architecture in EffNetB4Classifier/"
                           "ResNet50Classifier/DenseNet121Classifier doesn't match your training script.")
        print(LAST_LOAD_ERROR)
        return None


def run_inference(image_pil, models_dict):
    """
    Run real inference with all 3 models + weighted-average ensemble fusion,
    then apply temperature scaling for a calibrated confidence.

    Returns (pred_idx, individual_probs[3,4], weights[3], final_probs[4],
             calibrated_probs[4]).
    """
    x224 = TRANSFORM_224(image_pil).unsqueeze(0).to(DEVICE)
    x380 = TRANSFORM_380(image_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits_b4 = models_dict["b4"](x380)
        logits_rn = models_dict["rn"](x224)
        logits_dn = models_dict["dn"](x224)

        p_b4 = torch.softmax(logits_b4, dim=1)
        p_rn = torch.softmax(logits_rn, dim=1)
        p_dn = torch.softmax(logits_dn, dim=1)

        w = ENSEMBLE_WEIGHTS
        final_probs = (w["effnet"] * p_b4 + w["resnet"] * p_rn + w["densenet"] * p_dn)
        final_probs = final_probs / final_probs.sum(dim=1, keepdim=True)

        # Calibration: temperature scaling applied to the ensemble logit-space
        # approximation. We reconstruct a pseudo-logit via log(prob) since the
        # ensemble is a probability mixture, then rescale by the learned T
        # from 04_Calibration_SkinDisease_Results (T=1.4990, fit on DenseNet-121
        # and reused here for the deployed ensemble output).
        pseudo_logits = torch.log(final_probs.clamp_min(1e-8))
        calibrated_probs = torch.softmax(pseudo_logits / LEARNED_TEMPERATURE, dim=1)

    individual = np.array([
        p_b4.cpu().numpy()[0],
        p_rn.cpu().numpy()[0],
        p_dn.cpu().numpy()[0],
    ])
    weights = np.array([w["effnet"], w["resnet"], w["densenet"]])
    final = final_probs.cpu().numpy()[0]
    calibrated = calibrated_probs.cpu().numpy()[0]
    pred_idx = int(np.argmax(final))

    return pred_idx, individual, weights, final, calibrated


def reject_option_decision(calibrated_probs):
    """
    Apply the reject-option gate from 05_RejectOption_SkinDisease_Results.
    Returns (accepted: bool, confidence: float, threshold: float).
    """
    conf = float(np.max(calibrated_probs))
    return conf >= REJECT_THRESHOLD, conf, REJECT_THRESHOLD


def ood_energy_score(individual_probs, temperature=1.0):
    """
    Rough energy-score OOD screen, mirroring
    06_OODDetection_SkinDisease_Results (computed on DenseNet-121 logits
    in the thesis; approximated here from the ensemble's mean probability
    vector since raw logits aren't retained post-softmax in this demo path).
    Lower (more negative) energy = more in-distribution.
    Returns (energy_score: float, is_likely_ood: bool).
    """
    mean_probs = individual_probs.mean(axis=0)
    logits_approx = np.log(np.clip(mean_probs, 1e-8, 1.0))
    energy = -temperature * np.log(np.sum(np.exp(logits_approx / temperature)))
    # Using the reported threshold@95%TPR (~ -679.79) is calibrated for true
    # logit magnitudes, not this softmax-reconstructed approximation, so we
    # instead flag OOD via a max-probability floor consistent with the report's
    # low AUROC (0.66) — treat this as a soft, low-confidence-only signal.
    is_likely_ood = float(np.max(mean_probs)) < 0.5
    return float(energy), is_likely_ood


def compute_gradcam(image_pil, models_dict, pred_class_idx):
    """
    Compute Grad-CAM maps for all 3 CNN backbones.
    Returns list of 3 numpy arrays (224x224, normalized 0-1), or None on failure.
    """
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        import cv2

        x224 = TRANSFORM_224(image_pil).unsqueeze(0).to(DEVICE)
        x380 = TRANSFORM_380(image_pil).unsqueeze(0).to(DEVICE)

        cams_setup = [
            (models_dict["b4"], [models_dict["b4"].backbone.conv_head], x380),
            (models_dict["rn"], [models_dict["rn"].backbone.layer4[-1]], x224),
            (models_dict["dn"], [models_dict["dn"].backbone.features.norm5], x224),
        ]

        targets = [ClassifierOutputTarget(pred_class_idx)]
        cam_maps = []
        for model, layers, x_inp in cams_setup:
            gc = GradCAM(model=model, target_layers=layers)
            cam = gc(input_tensor=x_inp, targets=targets)[0]
            cam = cam.astype(np.float32)
            cam = cv2.resize(cam, (224, 224))
            if cam.max() > cam.min():
                cam = (cam - cam.min()) / (cam.max() - cam.min())
            cam_maps.append(cam)

        return cam_maps

    except Exception as e:
        print(f"Grad-CAM failed: {e}")
        return None


def compute_scs(cam_maps, thresh_pctile=80):
    """
    Cross-model saliency consensus — mean pairwise IoU of binarized
    attention masks across the 3 backbones. Used as a lightweight
    explainability-agreement indicator (not a reported thesis metric).
    """
    def binarize(m):
        t = np.percentile(m, thresh_pctile)
        return (m >= t).astype(np.uint8)

    def iou(a, b):
        inter = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()
        return inter / union if union > 0 else 0.0

    bins = [binarize(m) for m in cam_maps]
    pairs = [(bins[i], bins[j]) for i in range(len(bins)) for j in range(i + 1, len(bins))]
    return float(np.mean([iou(a, b) for a, b in pairs])) if pairs else 0.0
