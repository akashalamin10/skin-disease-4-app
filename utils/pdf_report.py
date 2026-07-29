"""
SKIN-CALIB PDF Diagnostic Report Generator
Builds a single-page (multi-section) PDF summarizing the ensemble
prediction, per-model breakdown, calibration/reject-option decision,
and treatment/prevention notes for the predicted class.
"""

import io
import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER


def build_pdf(image, pred_class, final_probs, individual_probs, weights,
              calibrated_conf, accepted, threshold, class_names, class_info,
              model_names):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                             topMargin=18 * mm, bottomMargin=16 * mm,
                             leftMargin=18 * mm, rightMargin=18 * mm)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleTeal", parent=styles["Title"],
                                  textColor=colors.HexColor("#0F766E"), fontSize=20,
                                  alignment=TA_LEFT, spaceAfter=2)
    sub_style = ParagraphStyle("Sub", parent=styles["Normal"],
                                textColor=colors.HexColor("#64748B"), fontSize=9,
                                spaceAfter=10)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"],
                         textColor=colors.HexColor("#1E293B"), fontSize=13,
                         spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.5, leading=14)
    disclaimer = ParagraphStyle("Disc", parent=styles["Normal"], fontSize=8,
                                 textColor=colors.HexColor("#94A3B8"), leading=11)

    info = class_info[pred_class]
    conf = float(final_probs[list(class_names).index(pred_class)])
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    elements = []
    elements.append(Paragraph("SKIN-CALIB Diagnostic Report", title_style))
    elements.append(Paragraph(
        f"Generated {timestamp} &middot; MSc Thesis, Daffodil International University",
        sub_style))

    # Uploaded image thumbnail
    img_buf = io.BytesIO()
    img_copy = image.copy()
    img_copy.thumbnail((260, 260))
    img_copy.save(img_buf, format="PNG")
    img_buf.seek(0)
    elements.append(RLImage(img_buf, width=70 * mm, height=70 * mm * img_copy.height / img_copy.width))
    elements.append(Spacer(1, 8))

    # Diagnosis summary
    elements.append(Paragraph("Ensemble Prediction", h2))
    diag_table = Table([
        ["Predicted Class", info["display"]],
        ["Severity", info["severity"]],
        ["Ensemble Confidence", f"{conf*100:.2f}%"],
        ["Calibrated Confidence", f"{calibrated_conf*100:.2f}%"],
        ["Reject-Option Decision", "Accepted (auto-report)" if accepted else
                                    "Referred for expert review (low calibrated confidence)"],
    ], colWidths=[55 * mm, 100 * mm])
    diag_table.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#64748B")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
    ]))
    elements.append(diag_table)
    elements.append(Spacer(1, 6))

    elements.append(Paragraph(info["description"], body))
    elements.append(Spacer(1, 6))

    # Treatment / prevention
    elements.append(Paragraph("Recommended Next Steps", h2))
    elements.append(Paragraph(f"<b>Treatment guidance:</b> {info['treatment']}", body))
    elements.append(Paragraph(f"<b>Prevention:</b> {info['prevention']}", body))
    elements.append(Spacer(1, 6))

    # Per-model breakdown
    elements.append(Paragraph("Per-Model Breakdown (Weighted-Average Ensemble)", h2))
    rows = [["Model", "Prediction", "Confidence", "Ensemble Weight"]]
    for i, name in enumerate(model_names):
        m_idx = int(individual_probs[i].argmax())
        m_name = class_info[class_names[m_idx]]["display"]
        m_conf = float(individual_probs[i].max())
        rows.append([name, m_name, f"{m_conf*100:.2f}%", f"{weights[i]*100:.2f}%"])
    model_table = Table(rows, colWidths=[38 * mm, 42 * mm, 35 * mm, 40 * mm])
    model_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFB")]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(model_table)
    elements.append(Spacer(1, 6))

    # Class probability distribution
    elements.append(Paragraph("Full Class Probability Distribution", h2))
    prob_rows = [["Class", "Ensemble Probability"]]
    sorted_idx = sorted(range(len(final_probs)), key=lambda i: -final_probs[i])
    for idx in sorted_idx:
        prob_rows.append([class_info[class_names[idx]]["display"], f"{final_probs[idx]*100:.2f}%"])
    prob_table = Table(prob_rows, colWidths=[70 * mm, 60 * mm])
    prob_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFB")]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(prob_table)
    elements.append(Spacer(1, 10))

    elements.append(Paragraph(
        "Disclaimer: This report is generated by an academic research prototype "
        "(MSc thesis project, SKIN-CALIB) and is NOT a certified medical device. "
        "It must not be used as a substitute for professional dermatological "
        "diagnosis. If the predicted class is SJS-TEN or the reject-option gate "
        "referred this case, seek immediate in-person medical evaluation.",
        disclaimer))

    doc.build(elements)
    buf.seek(0)
    return buf.getvalue()
