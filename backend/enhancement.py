"""Conservative, metric-directed fundus enhancement and its quality gate."""

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import config
from .image_quality import field_mask, field_problem, quality_check

PIPELINE_VERSION = "adaptive-fundus-v2"


def gamma_correct(luminance: np.ndarray, gamma: float) -> np.ndarray:
    """Apply a bounded 8-bit gamma transform to luminance."""
    # TODO (student): Reimplement the lookup table using normalized pixel values.
    # Hint: x ** gamma raises midtones when gamma < 1 and lowers them when gamma > 1.
    # Keep endpoints at 0 and 255, round, then convert to uint8 before applying.
    lut = np.rint(255 * (np.arange(256, dtype=float) / 255) ** gamma).astype(np.uint8)
    return cv2.LUT(luminance, lut)


@dataclass
class QualityDecision:
    report: dict
    enhanced: Image.Image | None = None


def repair_plan(before: dict, *, crop_available: bool = False) -> tuple[list[dict[str, str]], str | None]:
    """Choose techniques from measured problems and identify severe failures."""
    if before["checks"]["fundus_check"]["passed"] is not True and not crop_available:
        return [], before["checks"]["fundus_check"]["reason"]
    metrics = before["metrics"]
    if not before["checks"]["quality_metrics"]["passed"] and "sharpness" not in metrics:
        return [], before["checks"]["quality_metrics"]["reason"]
    if before["status"] == "suitable":
        return [], None

    brightness, contrast, sharpness = (metrics[key] for key in ("mean_brightness", "contrast", "sharpness"))
    low, high = config.REPAIR_BRIGHTNESS_RANGE
    if brightness < low or metrics["dark_fraction"] > config.REPAIR_DARK_FRACTION_MAX:
        return [], "The retinal field is severely underexposed."
    if brightness > high or metrics["bright_fraction"] > config.REPAIR_BRIGHT_FRACTION_MAX:
        return [], "The retinal field is severely overexposed."
    if contrast < config.REPAIR_CONTRAST_MIN:
        return [], "Too little contrast remains to restore usable retinal detail."
    severe_blur = (sharpness / contrast**2 < config.REPAIR_RELATIVE_SHARPNESS_MIN or
                   (contrast >= config.CONTRAST_MIN and sharpness < config.REPAIR_ABSOLUTE_SHARPNESS_MIN))
    if sharpness < config.SHARPNESS_MIN and severe_blur:
        return [], "The retinal field is severely blurred."

    steps = []
    low, high = config.BRIGHTNESS_RANGE
    if (brightness < low or metrics["dark_fraction"] > config.DARK_FRACTION_MAX) and (
        brightness > high or metrics["bright_fraction"] > config.BRIGHT_FRACTION_MAX
    ):
        return [], "The retinal field contains both deep shadows and clipped highlights."
    if brightness < low or metrics["dark_fraction"] > config.DARK_FRACTION_MAX:
        steps.append({"name": "Brightening gamma", "reason": "Raise dark midtones in the retinal field."})
    elif brightness > high or metrics["bright_fraction"] > config.BRIGHT_FRACTION_MAX:
        steps.append({"name": "Darkening gamma", "reason": "Reduce excessive brightness in the retinal field."})
    noisy = metrics["noise_residual"] > config.NOISE_RESIDUAL_WARN
    if noisy:
        steps.append({"name": "Mild denoising", "reason": "Reduce elevated fine-scale variation."})
    if metrics["illumination_variation"] > config.ILLUMINATION_VARIATION_WARN:
        steps.append({"name": "Illumination correction", "reason": "Reduce broad lighting variation across the retinal field."})
    if contrast < config.CONTRAST_MIN:
        steps.append({"name": "CLAHE", "reason": "Increase local luminance contrast."})
    if sharpness < config.SHARPNESS_MIN and not noisy:
        steps.append({"name": "Limited unsharp masking", "reason": "Increase edge definition in mildly soft areas."})
    return steps, None if steps or crop_available else before["checks"]["quality_metrics"]["reason"]


def correct_illumination(light: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Estimate the smooth background on a small field and subtract it gently."""
    height, width = light.shape
    scale = min(1, config.METRIC_IMAGE_EDGE / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    weights = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    values = cv2.resize(light.astype(np.float32) * mask, size, interpolation=cv2.INTER_AREA)
    sigma = config.ILLUMINATION_SIGMA * max(size) / config.METRIC_IMAGE_EDGE
    sums = cv2.GaussianBlur(values, (0, 0), sigma)
    support = cv2.GaussianBlur(weights, (0, 0), sigma)
    background = np.divide(sums, support, out=np.zeros_like(sums), where=support > 0)
    delta = (np.median(light[mask]) - background) * config.REPAIR_ILLUMINATION_STRENGTH
    limit = config.REPAIR_ILLUMINATION_MAX_SHIFT
    return light + cv2.resize(np.clip(delta, -limit, limit), (width, height), interpolation=cv2.INTER_LINEAR)


def crop_black_border(image: Image.Image, before: dict) -> Image.Image | None:
    """Crop only a complete, isolated field with enough native pixels."""
    field = before["metrics"]
    coverage = field.get("field_coverage", 0)
    if not config.REPAIR_BORDER_MIN_COVERAGE <= coverage < config.FIELD_COVERAGE_RANGE[0]:
        return None
    if field_problem(field, ignore_small=True) is not None:
        return None
    oriented = ImageOps.exif_transpose(image).convert("RGB")
    rgb = np.asarray(oriented)
    contour, _ = field_mask(rgb)
    if contour is None:
        return None
    x, y, width, height = cv2.boundingRect(contour)
    diameter = min(width, height)
    if diameter < config.MIN_IMAGE_SIDE_PX:
        return None
    margin = max(1, round(diameter * config.REPAIR_BORDER_PADDING_RATIO))
    right, bottom = x + width + margin, y + height + margin
    if min(x, y) < margin or right > oriented.width or bottom > oriented.height:
        return None
    left, top = x - margin, y - margin
    lit = rgb.max(axis=2) > config.FIELD_BACKGROUND_MAX
    lit[top:bottom, left:right] = False
    excluded_pixels = lit.size - (right - left) * (bottom - top)
    if np.count_nonzero(lit) > config.REPAIR_BORDER_MAX_NONBLACK_FRACTION * excluded_pixels:
        return None
    return oriented.crop((left, top, right, bottom))


def adjust_exposure(light: np.ndarray, region: np.ndarray, brighten: bool) -> np.ndarray:
    """Adapt gamma and cap any remaining luminance offset."""
    observed = max(1, min(254, float(np.median(light[region])))) / 255
    target = config.REPAIR_EXPOSURE_TARGETS[0 if brighten else 1]
    target_fraction = min(1 - 1 / 255, target / 255)
    gamma = np.log(target_fraction) / np.log(observed)
    lower, upper = (config.REPAIR_GAMMA_DARK, 1.0) if brighten else (1.0, config.REPAIR_GAMMA_BRIGHT)
    corrected = gamma_correct(light, float(np.clip(gamma, lower, upper)))
    residual = target - float(np.median(corrected[region]))
    limit = config.REPAIR_EXPOSURE_MAX_SHIFT
    shift = np.clip(residual, 0, limit) if brighten else np.clip(residual, -limit, 0)
    return corrected.astype(np.float32) + shift


def enhance(image: Image.Image, steps: list[dict[str, str]]) -> Image.Image:
    """Adjust luminance while retaining source geometry and unlit background."""
    rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    _, mask = field_mask(rgb)
    region = mask.astype(bool)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    light = lab[:, :, 0].copy()
    scale = max(light.shape) / config.METRIC_IMAGE_EDGE
    for step in steps:
        name = step["name"]
        if name == "Brightening gamma":
            adjusted = adjust_exposure(light, region, True)
        elif name == "Darkening gamma":
            adjusted = adjust_exposure(light, region, False)
        elif name == "Mild denoising":
            adjusted = cv2.bilateralFilter(light, config.REPAIR_DENOISE_DIAMETER,
                                           config.REPAIR_DENOISE_COLOR_SIGMA, config.REPAIR_DENOISE_SPACE_SIGMA * scale)
        elif name == "Illumination correction":
            adjusted = correct_illumination(light, region)
        elif name == "CLAHE":
            adjusted = cv2.createCLAHE(config.REPAIR_CLAHE_CLIP_LIMIT, config.REPAIR_CLAHE_TILES).apply(light)
        else:
            blurred = cv2.GaussianBlur(light, (0, 0), config.REPAIR_UNSHARP_SIGMA * scale)
            delta = (light.astype(np.float32) - blurred) * config.REPAIR_UNSHARP_STRENGTH
            limit = config.REPAIR_UNSHARP_MAX_SHIFT
            adjusted = light + np.clip(delta, -limit, limit)
        light[region] = np.rint(np.clip(adjusted[region], 0, 255)).astype(np.uint8)
    lab[:, :, 0] = light
    output = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    # Fade the correction near the retinal rim, where sharpening can create a halo.
    alpha = np.clip(distance[region] / (config.REPAIR_EDGE_FEATHER_PX * scale), 0, 1)[:, None]
    output[region] = np.rint(rgb[region] + (output[region].astype(np.float32) - rgb[region]) * alpha).astype(np.uint8)
    output[~region] = rgb[~region]
    return Image.fromarray(output)


def assess_with_enhancement(image: Image.Image) -> QualityDecision:
    """Run one targeted attempt, then repeat the same checks."""
    started = perf_counter()
    before = quality_check(image)
    candidate = crop_black_border(image, before)
    steps, problem = repair_plan(before, crop_available=candidate is not None)
    if problem:
        return QualityDecision({**before, "status": "unsuitable", "issues": [problem], "decision": "unsuitable",
                                **processing_metadata(started)})
    if candidate is None and not steps:
        return QualityDecision({**before, "decision": "good", **processing_metadata(started)})

    enhanced = enhance(candidate if candidate is not None else image, steps) if steps else candidate
    if candidate is not None:
        steps.insert(0, {"name": "Black-border crop", "reason": "Remove surrounding black space while retaining the complete detected field."})
    after = quality_check(enhanced)
    accepted = after["status"] == "suitable"
    reason = None if accepted else (
        "We tried to enhance this image, but it is still unsuitable. "
        + " ".join(after["issues"]) + " Please upload a clearer fundus image."
    )
    return QualityDecision({
        **after, "status": "suitable" if accepted else "unsuitable",
        "issues": [] if accepted else [reason],
        "decision": "enhanced_accepted" if accepted else "rejected_after_enhancement",
        "enhancement": {"before": before, "after": after, "steps": steps},
        **processing_metadata(started),
    }, enhanced)


def processing_metadata(started: float) -> dict:
    return {"pipeline_version": PIPELINE_VERSION, "quality_duration_ms": round((perf_counter() - started) * 1000, 1)}
