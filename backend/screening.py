from io import BytesIO
from typing import Protocol
from PIL import Image, ImageFilter, ImageStat
from .config import MAX_PIXELS, MIN_EDGE

GRADES = ("No DR detected", "Mild non-proliferative DR", "Moderate non-proliferative DR",
          "Severe non-proliferative DR", "Proliferative DR")
MEDIA = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}
GUIDANCE = "Discuss eye health and any screening results with a qualified eye care professional."


class InvalidImage(ValueError):
    pass


def decode(data: bytes) -> tuple[Image.Image, str]:
    try:
        with Image.open(BytesIO(data), formats=list(MEDIA)) as image:
            media = MEDIA[image.format]
            if min(image.size) < MIN_EDGE:
                raise InvalidImage(f"Image dimensions must be at least {MIN_EDGE} pixels on both sides.")
            if image.width * image.height > MAX_PIXELS:
                raise InvalidImage(f"Image exceeds the {MAX_PIXELS:,}-pixel limit.")
            if getattr(image, "is_animated", False):
                raise InvalidImage("Choose a single-frame photograph.")
            image.verify()
        with Image.open(BytesIO(data), formats=list(MEDIA)) as image:
            return image.convert("RGB"), media
    except InvalidImage:
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Choose a valid JPEG, PNG, or WebP image.") from exc


def quality_check(image: Image.Image) -> dict:
    gray = image.convert("L")
    gray.thumbnail((512, 512))
    w, h = gray.size
    center = gray.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4))
    stats = ImageStat.Stat(center)
    light, contrast = stats.mean[0], stats.stddev[0]
    edges = center.filter(ImageFilter.FIND_EDGES)
    detail = ImageStat.Stat(edges.crop((1, 1, center.width - 1, center.height - 1))).stddev[0]
    severe, warnings = [], []
    if light < 20 or light > 239:
        severe.append("Poor illumination in the central image.")
    if contrast < 5:
        severe.append("Very low contrast in the central image.")
    if detail < 4:
        warnings.append("Low edge detail suggests possible blur.")
    if light < 42 or light > 215:
        warnings.append("Exposure may limit visibility.")
    if contrast < 15:
        warnings.append("Fine details may be difficult to distinguish.")
    return {
        "status": "unsuitable" if severe else "needs_attention" if warnings else "suitable",
        "issues": severe or warnings,
        "method": "Basic image checks for illumination, contrast and edge detail. Retinal field and artifacts are not verified.",
        "width": image.width, "height": image.height,
    }


def prediction(state, detail, probabilities=None):
    grade = max(range(len(probabilities)), key=probabilities.__getitem__) if probabilities else None
    return {
        "dr": {"state": state, "grade": grade, "label": GRADES[grade] if grade is not None else "Not assessed",
               "score": probabilities[grade] if grade is not None else None, "probabilities": probabilities},
        "glaucoma": {"state": "not_assessed"}, "amd": {"state": "not_assessed"},
        "heatmap": None, "lesions": None, "explanation": detail,
    }


class InferenceService(Protocol):
    def run(self, image: Image.Image) -> dict: ...


class UnavailableInference:
    def run(self, image: Image.Image) -> dict:
        return prediction("unavailable", "No trained disease model is configured. Image quality checks were performed.")


def sample_prediction():
    return prediction("illustrative",
                      "Fixed sample output for demonstration. These scores are unrelated to any uploaded image.",
                      [0.04, 0.08, 0.79, 0.07, 0.02])
