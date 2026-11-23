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
CNN_CHECKPOINT = os.getenv("RETINACARE_CNN_CHECKPOINT")
DINO_CHECKPOINT = os.getenv("RETINACARE_DINO_CHECKPOINT")
DINO_MIN_SCORE = float(os.getenv("RETINACARE_DINO_MIN_SCORE", "0.50"))
if not 0 <= DINO_MIN_SCORE <= 1:
    raise ValueError("RETINACARE_DINO_MIN_SCORE must be between 0 and 1.")
CNN_MIN_SCORE = float(os.getenv("RETINACARE_CNN_MIN_SCORE", "0.50"))
if not 0 <= CNN_MIN_SCORE <= 1:
    raise ValueError("RETINACARE_CNN_MIN_SCORE must be between 0 and 1.")
DEV_RESET = enabled("RETINACARE_DEV_RESET")
SECURE_COOKIE = enabled("RETINACARE_SECURE_COOKIE")
FRONTEND_ORIGIN = os.getenv("RETINACARE_FRONTEND_ORIGIN", "http://127.0.0.1:5173")
MAX_BYTES = int(os.getenv("RETINACARE_MAX_BYTES", str(10 * 1024 * 1024)))
MIN_EDGE = int(os.getenv("RETINACARE_MIN_EDGE", "256"))
MAX_PIXELS = int(os.getenv("RETINACARE_MAX_PIXELS", "16000000"))
COOKIE = "retinacare_session"
SESSION_SECONDS = 12 * 3600
