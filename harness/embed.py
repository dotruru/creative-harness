"""Image embedders for the taste scorer: DreamSim (look), CLIP (meaning), DINOv2. Runs locally.

Why these three (docs/research.md, "The stack"):
- DreamSim: 96.2% agreement with human similarity judgments on NIGHTS, above OpenCLIP,
  DINO and CLIP alone (https://github.com/ssnl/dreamsim). Answers "does it look like their feed?"
- CLIP ViT-L/14: text-image embedding, places images with similar style and subject close
  together (https://arxiv.org/pdf/2504.08446). Answers "does it mean the same thing?"
- DINOv2 ViT-L/14: richest encoder for comparing whole image sets across 17 metrics
  (Stein et al., NeurIPS 2023).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # ops mps lacks fall back to CPU

Kind = Literal["dreamsim", "clip", "dinov2"]
CLIP_ARCH, CLIP_PRETRAINED = "ViT-L-14-quickgelu", "openai"  # openai weights use QuickGELU
DINO_ID = "facebook/dinov2-large"
CACHE_DIR = Path(os.environ.get("HARNESS_MODEL_CACHE", Path.home() / ".cache" / "creative-harness"))
BATCH = 16


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=None)
def _load(kind: str):
    """Returns (embed_batch(list[PIL.Image]) -> torch.Tensor). Cached per process."""
    import torch

    dev = device()
    if kind == "dreamsim":
        from dreamsim import dreamsim

        (CACHE_DIR / "dreamsim").parent.mkdir(parents=True, exist_ok=True)  # dreamsim uses os.mkdir
        model, preprocess = dreamsim(pretrained=True, device=dev, cache_dir=str(CACHE_DIR / "dreamsim"))
        model.eval()
        return lambda imgs: model.embed(torch.cat([preprocess(i) for i in imgs]).to(dev))
    if kind == "clip":
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(CLIP_ARCH, pretrained=CLIP_PRETRAINED, device=dev)
        model.eval()
        return lambda imgs: model.encode_image(torch.stack([preprocess(i) for i in imgs]).to(dev))
    if kind == "dinov2":
        from transformers import AutoImageProcessor, AutoModel

        proc = AutoImageProcessor.from_pretrained(DINO_ID)
        model = AutoModel.from_pretrained(DINO_ID).to(dev).eval()
        return lambda imgs: model(**proc(images=imgs, return_tensors="pt").to(dev)).last_hidden_state[:, 0]
    raise ValueError(f"unknown embedding kind {kind!r}")


def embed_images(paths: list[Path], kind: Kind) -> np.ndarray:
    """One L2-normalised row per image."""
    import torch
    from PIL import Image

    fn = _load(kind)
    rows = []
    with torch.no_grad():
        for i in range(0, len(paths), BATCH):
            imgs = [Image.open(p).convert("RGB") for p in paths[i:i + BATCH]]
            rows.append(fn(imgs).float().cpu().numpy())
    E = np.concatenate(rows) if rows else np.zeros((0, 0))
    n = np.linalg.norm(E, axis=1, keepdims=True)
    return np.divide(E, n, out=np.zeros_like(E), where=n > 1e-12)
