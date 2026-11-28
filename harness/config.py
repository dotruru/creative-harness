"""Constants from the plan's Global Constraints, plus environment settings."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:  # dotenv is optional; env vars still work
    pass

# Taste
K = 5
BAND_TYPICAL_PCT = 75
BAND_FAR_PCT = 25

# Selection
W_BAND = 0.5
W_BT = 0.5

# Revision and reference sets
MAX_REVISIONS = 2
MIN_REFS = 30

# Environment
FAKE: bool = os.environ.get("HARNESS_FAKE") == "1"
FAL_KEY: str | None = os.environ.get("FAL_KEY")


def _tool(name: str) -> str:
    import shutil

    return os.environ.get(name.upper()) or shutil.which(name) or f"/opt/homebrew/bin/{name}"


FFMPEG = _tool("ffmpeg")
FFPROBE = _tool("ffprobe")
