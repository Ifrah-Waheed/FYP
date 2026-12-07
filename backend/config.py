import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def enabled(name, default=False):
    return os.getenv(name, str(default)).lower() == "true"


DATA = Path(os.getenv("RETINACARE_DATA_DIR", str(ROOT / "data"))).resolve()
if DATA.is_relative_to(ROOT) and not DATA.is_relative_to(ROOT / "data"):
    raise ValueError("Private data must be under the project's data directory or outside the project.")
DEMO = enabled("RETINACARE_DEMO", True)
ADMIN_EMAIL = os.getenv("RETINACARE_ADMIN_EMAIL", "").strip().lower()
CNN_CHECKPOINT = os.getenv("RETINACARE_CNN_CHECKPOINT")
DINO_CHECKPOINT = os.getenv("RETINACARE_DINO_CHECKPOINT")
EFFICIENTNET_CHECKPOINT = os.getenv("RETINACARE_EFFICIENTNET_CHECKPOINT")
EFFICIENTNET_MIN_SCORE = float(os.getenv("RETINACARE_EFFICIENTNET_MIN_SCORE", "0.50"))
if not 0 <= EFFICIENTNET_MIN_SCORE <= 1:
    raise ValueError("RETINACARE_EFFICIENTNET_MIN_SCORE must be between 0 and 1.")
DINO_MIN_SCORE = float(os.getenv("RETINACARE_DINO_MIN_SCORE", "0.50"))
if not 0 <= DINO_MIN_SCORE <= 1:
    raise ValueError("RETINACARE_DINO_MIN_SCORE must be between 0 and 1.")
CNN_MIN_SCORE = float(os.getenv("RETINACARE_CNN_MIN_SCORE", "0.50"))
if not 0 <= CNN_MIN_SCORE <= 1:
    raise ValueError("RETINACARE_CNN_MIN_SCORE must be between 0 and 1.")
DEV_RESET = enabled("RETINACARE_DEV_RESET")
SECURE_COOKIE = enabled("RETINACARE_SECURE_COOKIE")
FRONTEND_ORIGIN = os.getenv("RETINACARE_FRONTEND_ORIGIN", "http://127.0.0.1:5173")
# Upload limits retain their environment overrides.
MAX_BYTES = int(os.getenv("RETINACARE_MAX_BYTES", str(10 * 1024 * 1024)))
# Reject below the CNN's nominal input edge. Warn below DINOv2's input
# edge because native detail in this range was not validated separately.
MIN_IMAGE_SIDE_PX = int(os.getenv("RETINACARE_MIN_IMAGE_SIDE_PX", os.getenv("RETINACARE_MIN_EDGE", "160")))
LOW_RESOLUTION_WARN_SIDE_PX = int(os.getenv("RETINACARE_LOW_RESOLUTION_WARN_SIDE_PX", str(max(224, MIN_IMAGE_SIDE_PX))))
if not 0 < MIN_IMAGE_SIDE_PX <= LOW_RESOLUTION_WARN_SIDE_PX:
    raise ValueError("Image resolution thresholds require 0 < minimum <= warning threshold.")
MAX_PIXELS = int(os.getenv("RETINACARE_MAX_PIXELS", "16000000"))
COOKIE = "retinacare_session"
SESSION_SECONDS = 12 * 3600

# Fundus quality measurements and provisional limits.
# Measure on a common long edge so pixel-based metrics can be compared.
METRIC_IMAGE_EDGE = 512
# Segment the illuminated field using the brightest RGB channel (0–255).
FIELD_BACKGROUND_MAX = 20
# Smooth illumination on a scale larger than fine retinal structures.
ILLUMINATION_SIGMA = 24
# Exclude the field rim from retinal metrics, especially sharpness.
FIELD_RIM_PX = 8
# Report exposure tails as a fraction of field pixels.
DARK_PIXEL_MAX = 20
BRIGHT_PIXEL_MIN = 239
# Median filter window for the noise proxy.
NOISE_MEDIAN_WINDOW = 3

# Provisional field bounds, rounded outward from the 339-image validation
# split. These are shape checks and need a labelled non-fundus challenge set.
FIELD_COVERAGE_RANGE = (0.40, 0.78)
FIELD_CIRCULARITY_MIN = 0.65
FIELD_BOX_FILL_RANGE = (0.75, 0.90)
FIELD_ASPECT_MIN = 0.75

# Provisional hard quality gates, rounded outward from the validation split
# extrema. This split carries DR grades rather than image-quality labels.
SHARPNESS_MIN = 7.2
BRIGHTNESS_RANGE = (40.0, 189.0)
CONTRAST_MIN = 5.4
DARK_FRACTION_MAX = 0.014
BRIGHT_FRACTION_MAX = 0.028

# Flag elevated variation for review. These proxies also respond to anatomy
# and compression, so neither is a standalone reason to reject an image.
ILLUMINATION_VARIATION_WARN = 24.5  # Just above validation P99.
NOISE_RESIDUAL_WARN = 1.0  # The largest validation median residual.

# Experimental repair limits. Severe cases bypass enhancement entirely.
USE_ENHANCED_FOR_INFERENCE = enabled("RETINACARE_USE_ENHANCED_FOR_INFERENCE", False)
REPAIR_BRIGHTNESS_RANGE = (24.0, 224.0)
REPAIR_DARK_FRACTION_MAX = 0.25
REPAIR_BRIGHT_FRACTION_MAX = 0.20
REPAIR_CONTRAST_MIN = 1.0
REPAIR_RELATIVE_SHARPNESS_MIN = 0.015  # Laplacian variance / contrast squared.
REPAIR_ABSOLUTE_SHARPNESS_MIN = 2.0  # Severe blur floor where contrast is adequate.

# Conservative starting parameters. Scale Gaussian sigmas from the metric
# resolution so a high-resolution upload receives the same relative treatment.
REPAIR_CLAHE_CLIP_LIMIT = 2.0
REPAIR_CLAHE_TILES = (8, 8)
REPAIR_GAMMA_DARK = 0.80
REPAIR_GAMMA_BRIGHT = 1.20
REPAIR_EXPOSURE_TARGETS = (64.0, 170.0)
REPAIR_EXPOSURE_MAX_SHIFT = 8.0
REPAIR_BORDER_MIN_COVERAGE = 0.20
REPAIR_BORDER_PADDING_RATIO = 0.08
REPAIR_BORDER_MAX_NONBLACK_FRACTION = 0.005
REPAIR_ILLUMINATION_STRENGTH = 0.65
REPAIR_ILLUMINATION_MAX_SHIFT = 24.0
REPAIR_DENOISE_DIAMETER = 5
REPAIR_DENOISE_COLOR_SIGMA = 8.0
REPAIR_DENOISE_SPACE_SIGMA = 1.5
REPAIR_UNSHARP_SIGMA = 1.0
REPAIR_UNSHARP_STRENGTH = 0.40
REPAIR_UNSHARP_MAX_SHIFT = 8.0
REPAIR_EDGE_FEATHER_PX = 8
REPAIR_PREVIEW_EDGE = 640
REPAIR_PREVIEW_JPEG_QUALITY = 90
