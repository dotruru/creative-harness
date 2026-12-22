"""Constants for the taste scores, plus environment settings."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:  # dotenv is optional; env vars still work
    pass

# Taste
K = 5
RECENT_K = 5  # videos in the same session that recent similarity averages over
BAND_TYPICAL_PCT = 75
BAND_FAR_PCT = 25

# Environment
FAKE: bool = os.environ.get("HARNESS_FAKE") == "1"
