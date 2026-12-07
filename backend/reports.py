from io import BytesIO
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table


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
    ]
    if quality["status"] == "unsuitable":
        fields.append(("Screening outcome", "Image not suitable. Upload another fundus photograph."))
    else:
        fields.extend([
            ("Diabetic retinopathy", f"Grade {dr['grade']} - {dr['label']}" if dr["grade"] is not None else dr["label"]),
            ("Glaucoma / AMD", "Not assessed"),
        ])
    if dr["score"] is not None:
        fields.append(("Illustrative score" if result["demo"] else "Model score", f"{dr['score']:.0%}"))
    repair = quality.get("enhancement")
    if repair:
        before_quality, after_quality = repair["before"], repair["after"]
        fields.append(("Enhancement", quality["decision"].replace("_", " ").title()))
        fields.append(("Original resolution", f"{before_quality['width']} × {before_quality['height']} px"))
        fields.append(("Enhanced resolution", f"{after_quality['width']} × {after_quality['height']} px"))
        fields.append(("Detected quality issues", " ".join(before_quality["issues"]) or "None recorded."))
        fields.append(("Techniques", "; ".join(step["name"] for step in repair["steps"])))
        fields.append(("Enhancement pipeline", quality.get("pipeline_version", "Unrecorded")))
    if result["prediction"].get("model_version"):
        fields.append(("Model version", result["prediction"]["model_version"]))
    if quality.get("inference_input"):
        fields.append(("Model input", quality["inference_input"].title()))
    if quality.get("resolution_warning"):
        fields.append(("Resolution warning", quality["resolution_warning"]))
    fields.append(("Explanation", result["prediction"]["explanation"]))
    if not heatmap:
        if result["demo"]:
            reason = "The illustrative case has no generated heatmap."
        elif model_label and model_label.startswith("DINOv2"):
            reason = "No Grad-CAM artifact was saved for this DINOv2 prediction."
        else:
            reason = "This screening has no saved heatmap for the selected model."
        fields.append(("Grad-CAM unavailable", reason))
    for label, value in fields:
        story += [Paragraph(f"<b>{escape(label)}</b>  {escape(value)}", styles["BodyText"]), Spacer(1, 9)]
    if repair:
        before, after = (repair[key]["metrics"] for key in ("before", "after"))
        rows = [["Metric", "Before", "After"]]
        for name in dict.fromkeys([*before, *after]):
            rows.append([name.replace("_", " ").capitalize(),
                         f"{before[name]:.5g}" if name in before else "Unavailable",
                         f"{after[name]:.5g}" if name in after else "Unavailable"])
        story.extend([Paragraph("Image Enhancement Summary", styles["Heading2"]),
                      Paragraph("Enhancement can improve visibility. Missing clinical information cannot be recovered.", styles["BodyText"]),
                      Paragraph("Before and after quality metrics", styles["Heading3"]),
                      Table(rows, hAlign="LEFT", repeatRows=1), Spacer(1, 9)])
    if heatmap:
        visualization = Image(BytesIO(heatmap))
        scale = 240 / max(visualization.imageWidth, visualization.imageHeight)
        visualization.drawWidth = visualization.imageWidth * scale
        visualization.drawHeight = visualization.imageHeight * scale
        story.append(KeepTogether([
            Paragraph(f"{escape(model_label or 'CNN')} Grad-CAM heatmap", styles["Heading2"]), visualization, Spacer(1, 8),
            Paragraph("Highlighted areas show model attribution. Lesion boundaries require separate clinical evidence.",
                      styles["BodyText"]),
        ]))
    for label, value in (("Limitations", result["limitations"]), ("Guidance", result["guidance"])):
        story += [Spacer(1, 9), Paragraph(f"<b>{label}</b>  {escape(value)}", styles["BodyText"])]
    SimpleDocTemplate(stream, title="RetinaCare screening summary").build(story)
    return stream.getvalue()
