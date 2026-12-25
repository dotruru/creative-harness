"""Where the SegMM files live. Everything is under data/segmm/, which is gitignored."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
ROOT = Path(os.environ.get("HARNESS_SEGMM_DIR", REPO / "data" / "segmm"))
RAW = ROOT / "raw"
LOG = RAW / "inter" / "SegMM_inter.csv"
FEAT_DIR = RAW / "feat"
FEAT_PARTS = [f"SegMM_feat_memmap_part{i}" for i in range(1, 6)]
INDEX = RAW / "index" / "SegMM_photoidframeid2lineid.json"
CACHE = ROOT / "cache"
RESULTS = REPO / "docs" / "results"
