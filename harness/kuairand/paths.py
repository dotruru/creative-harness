"""Where the KuaiRand files live. Everything is under data/kuairand/, which is gitignored."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
ROOT = Path(os.environ.get("HARNESS_KUAIRAND_DIR", REPO / "data" / "kuairand"))
RAW = ROOT / "raw"
DATA_1K = RAW / "KuaiRand-1K"
CAPTIONS = RAW / "captions" / "kuairand_video_captions.csv"
CACHE = ROOT / "cache"
RESULTS = REPO / "docs" / "results"

LOG_FILES = ["log_standard_4_08_to_4_21_1k.csv", "log_standard_4_22_to_5_08_1k.csv",
             "log_random_4_22_to_5_08_1k.csv"]
VIDEO_BASIC = "video_features_basic_1k.csv"
