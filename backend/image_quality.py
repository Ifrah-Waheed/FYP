"""Extract circular-field evidence and image quality measurements."""

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import config


def variance_of_laplacian(gray: np.ndarray, region: np.ndarray) -> float:
    """Return the variance of the Laplacian within a nonempty region."""
    # Select region pixels after the Laplacian so the mask creates no artificial edge.
    return float(cv2.Laplacian(gray, cv2.CV_64F)[region].var())


def measure(image: Image.Image) -> tuple[dict[str, float], dict[str, float]]:
    """Measure field shape and image quality without altering the model input."""
    rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    height, width = rgb.shape[:2]
    scale = config.METRIC_IMAGE_EDGE / max(width, height)
    rgb = cv2.resize(rgb, (max(1, round(width * scale)), max(1, round(height * scale))),
                     interpolation=cv2.INTER_AREA if scale <= 1 else cv2.INTER_LINEAR)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    contour, mask = field_mask(rgb)
    if contour is None:
        return {}, {}
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    _, _, width, height = cv2.boundingRect(contour)
    field = {
        "field_coverage": area / gray.size,
        "field_circularity": 4 * np.pi * area / perimeter**2 if perimeter else 0.0,
        "field_box_fill": area / (width * height),
        "field_aspect": min(width, height) / max(width, height),
    }
    interior = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    region = interior > config.FIELD_RIM_PX
    if not region.any():
        return field, {}

    values = gray[region]
    # Normalize smoothing by local mask weights so dark background does not bias the field.
    weights = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), config.ILLUMINATION_SIGMA)[region]
    illumination = cv2.GaussianBlur(gray.astype(np.float32) * mask, (0, 0), config.ILLUMINATION_SIGMA)[region] / weights
    residual = gray.astype(np.int16) - cv2.medianBlur(gray, config.NOISE_MEDIAN_WINDOW)
    metrics = {
        "sharpness": variance_of_laplacian(gray, region),
        "mean_brightness": float(values.mean()),
        "contrast": float(values.std()),
        "dark_fraction": float((values <= config.DARK_PIXEL_MAX).mean()),
        "bright_fraction": float((values >= config.BRIGHT_PIXEL_MIN).mean()),
        "illumination_variation": float(illumination.std()),
        "noise_residual": float(np.median(np.abs(residual[region]))),
    }
    return field, metrics


def field_mask(rgb: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    """Find and fill the dominant illuminated contour."""
    foreground = (rgb.max(axis=2) > config.FIELD_BACKGROUND_MAX).astype(np.uint8)
    contours, _ = cv2.findContours(foreground, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros(foreground.shape, np.uint8)
    if not contours:
        return None, mask
    contour = max(contours, key=cv2.contourArea)
    cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
    return contour, mask


METHOD = "OpenCV field geometry and retinal-region measurements. Screening limits are provisional."


def check(passed: bool | None, reason: str) -> dict:
    return {"passed": passed, "reason": reason}


def file_failure(reason: str, size: tuple[int, int] | None = None) -> dict:
    """Report the first failure and mark the remaining checks as skipped."""
    width, height = size or (None, None)
    return {
        "status": "unsuitable", "issues": [reason], "method": METHOD, "width": width, "height": height,
        "checks": {
            "file_validation": check(False, reason),
            "fundus_check": check(None, "Skipped because file validation failed."),
            "quality_metrics": check(None, "Skipped because file validation failed."),
        },
        "metrics": {},
    }


def field_problem(field: dict[str, float], *, ignore_small: bool = False) -> str | None:
    """Return the specific reason a field fails the preliminary shape check."""
    if not field:
        return "No illuminated retinal field was found. The image may be too dark or the field may be missing."
    coverage_min, coverage_max = config.FIELD_COVERAGE_RANGE
    fill_min, fill_max = config.FIELD_BOX_FILL_RANGE
    if not ignore_small and field["field_coverage"] < coverage_min:
        return "The illuminated field is too small or dark to verify. Upload a clearer fundus photo with more of the retina visible."
    if field["field_coverage"] > coverage_max or field["field_box_fill"] > fill_max:
        return "The illuminated field fills too much of the frame. Use a fundus photo with the retinal field visible."
    if (field["field_box_fill"] < fill_min or field["field_circularity"] < config.FIELD_CIRCULARITY_MIN
            or field["field_aspect"] < config.FIELD_ASPECT_MIN):
        return "The visible field is too irregular or elongated for the preliminary circular fundus check."
    return None


def quality_check(image: Image.Image) -> dict:
    """Report independent file, fundus field, and quality decisions."""
    field, metrics = measure(image)
    problem = field_problem(field)
    issues, warnings = [], []
    if problem:
        issues.append(problem)
        quality = check(None, "Skipped because the preliminary fundus check failed.")
    elif not metrics:
        issues.append("Too little retinal area remains after excluding the field edge.")
        quality = check(False, issues[0])
    else:
        low, high = config.BRIGHTNESS_RANGE
        if metrics["mean_brightness"] < low or metrics["dark_fraction"] > config.DARK_FRACTION_MAX:
            issues.append("The visible retinal field is underexposed.")
        if metrics["mean_brightness"] > high or metrics["bright_fraction"] > config.BRIGHT_FRACTION_MAX:
            issues.append("The visible retinal field is overexposed.")
        if metrics["contrast"] < config.CONTRAST_MIN:
            issues.append("Contrast inside the retinal field is too low.")
        if metrics["sharpness"] < config.SHARPNESS_MIN:
            issues.append("The retinal field has too little sharp detail and may be blurred.")
        if metrics["illumination_variation"] > config.ILLUMINATION_VARIATION_WARN:
            warnings.append("Illumination varies across the retinal field.")
        if metrics["noise_residual"] > config.NOISE_RESIDUAL_WARN:
            warnings.append("Fine-scale variation is elevated, which may indicate noise or compression.")
        quality = check(not issues, " ".join(issues or warnings) or "The measured quality metrics meet the provisional screening limits.")
    resolution_warning = None
    if min(image.size) < config.LOW_RESOLUTION_WARN_SIDE_PX:
        resolution_warning = "Low resolution, results may be less reliable."
    return {
        "status": "unsuitable" if issues else "needs_attention" if warnings else "suitable",
        "issues": issues or warnings, "method": METHOD, "width": image.width, "height": image.height,
        "checks": {
            "file_validation": check(True, "The file decoded successfully and met the format and size requirements."),
            "fundus_check": check(problem is None, problem or "The visible field meets the preliminary circular-field limits."),
            "quality_metrics": quality,
        },
        "metrics": {**field, **(metrics if field_problem(field, ignore_small=True) is None else {})},
        "resolution_warning": resolution_warning,
    }
