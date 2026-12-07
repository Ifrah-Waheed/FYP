from io import BytesIO
from typing import Protocol
from PIL import Image
from .config import MAX_PIXELS, MIN_IMAGE_SIDE_PX

GRADES = ("No DR detected", "Mild non-proliferative DR", "Moderate non-proliferative DR",
          "Severe non-proliferative DR", "Proliferative DR")
MEDIA = {"JPEG": "image/jpeg", "PNG": "image/png"}
GUIDANCE = "Discuss eye health and any screening results with a qualified eye care professional."


class InvalidImage(ValueError):
    def __init__(self, reason: str, size: tuple[int, int] | None = None):
        super().__init__(reason)
        self.size = size


def decode(data: bytes, *, allow_saved_webp: bool = False) -> tuple[Image.Image, str]:
    """Validate file bytes and decode the original RGB image."""
    formats = {**MEDIA, "WEBP": "image/webp"} if allow_saved_webp else MEDIA
    if not data:
        raise InvalidImage("The image file is empty.")
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in formats:
                raise InvalidImage("Choose a JPEG or PNG image. The file format is unsupported.")
            media = formats[image.format]
            if image.width * image.height > MAX_PIXELS:
                raise InvalidImage(f"Image exceeds the {MAX_PIXELS:,}-pixel limit.")
            if getattr(image, "is_animated", False):
                raise InvalidImage("Choose a single-frame photograph.")
            image.verify()
        with Image.open(BytesIO(data), formats=list(formats)) as image:
            rgb = image.convert("RGB")
        if min(rgb.size) < MIN_IMAGE_SIDE_PX:
            raise InvalidImage(
                f"Image is {rgb.width} × {rgb.height} px. Each side must be at least {MIN_IMAGE_SIDE_PX} px.",
                rgb.size,
            )
        return rgb, media
    except InvalidImage:
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Choose a valid JPEG or PNG image. The file is corrupt or unreadable.") from exc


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
