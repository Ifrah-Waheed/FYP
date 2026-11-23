from io import BytesIO
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer


def create_pdf(result: dict, heatmap: bytes | None = None, model_label: str | None = None) -> bytes:
    stream = BytesIO()
    styles = getSampleStyleSheet()
    styles["Title"].textColor = colors.HexColor("#122F43")
    story = [Paragraph("RetinaCare Screening Summary", styles["Title"])]
    if result["demo"]:
        story.append(Paragraph("DEMO — NOT A CLINICAL REPORT", styles["Heading2"]))
    if model_label:
        story.append(Paragraph(escape(model_label), styles["Heading2"]))
    dr = result["prediction"]["dr"]
    quality = result["quality"]
    fields = [
        ("Screening ID", result["id"]),
        ("Date", result["created_at"]),
        ("Eye", result["eye"].title()),
        ("Processing status", result["processing_status"].replace("_", " ").title()),
        ("Quality", quality["status"].replace("_", " ").title()),
        ("Quality issues", " ".join(quality["issues"]) or "None reported."),
        ("Quality method", quality["method"]),
        ("Diseases assessed", "None. Illustrative DR fixture only." if result["demo"] else
         "Diabetic retinopathy" if dr["state"] == "assessed" else "None. No disease assessment was performed."),
        ("Diabetic retinopathy", f"Grade {dr['grade']} - {dr['label']}" if dr["grade"] is not None else dr["label"]),
        ("Glaucoma / AMD", "Not assessed"),
    ]
    if dr["score"] is not None:
        fields.append(("Illustrative score" if result["demo"] else "Model score", f"{dr['score']:.0%}"))
    fields += [("Explanation", result["prediction"]["explanation"]),
               ("Limitations", result["limitations"]), ("Guidance", result["guidance"])]
    for label, value in fields:
        story += [Paragraph(f"<b>{escape(label)}</b>  {escape(value)}", styles["BodyText"]), Spacer(1, 9)]
    if heatmap:
        visualization = Image(BytesIO(heatmap))
        scale = 160 / max(visualization.imageWidth, visualization.imageHeight)
        visualization.drawWidth = visualization.imageWidth * scale
        visualization.drawHeight = visualization.imageHeight * scale
        story.extend([
            Paragraph("Grad-CAM", styles["Heading2"]), visualization,
            Paragraph("Highlighted areas influenced the CNN score. Lesion boundaries require separate evidence.",
                      styles["BodyText"]),
        ])
    SimpleDocTemplate(stream, title="RetinaCare screening summary").build(story)
    return stream.getvalue()
