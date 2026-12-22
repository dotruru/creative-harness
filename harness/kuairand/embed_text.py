"""Caption text -> unit vectors from one frozen multilingual sentence model, cached on disk.

docs/framework.md names two candidates, BGE-M3 and multilingual-E5-large. The choice between them
is made in probe.py by held-out AUC of the content-only probe, never by the taste scores.

No LLM writes a score here: these are encoder embeddings, and the scores are computed from them
in harness/taste.py. With HARNESS_FAKE=1 no model is loaded; `fake_embed` gives repeatable
word-hash vectors so the unit tests run offline.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from harness import config

# Pooling and prefix follow each model's card. BGE-M3 dense vectors are the normalised [CLS]
# state (https://huggingface.co/BAAI/bge-m3). E5 uses mean pooling and asks for the "query: "
# prefix when embeddings are compared symmetrically or used as features
# (https://huggingface.co/intfloat/multilingual-e5-large).
MODELS = {
    "bge-m3": {"repo": "BAAI/bge-m3", "pooling": "cls", "prefix": ""},
    "e5-large": {"repo": "intfloat/multilingual-e5-large", "pooling": "mean", "prefix": "query: "},
}
MAX_TOKENS = 128   # captions are short; the share cut at this length is recorded in the store
BATCH = 256
# Batches are padded to one of a few fixed lengths: on mps, memory grows when tensor shapes keep
# changing (https://github.com/pytorch/pytorch/issues/181213, as reported by the scout run).
PAD_LENGTHS = (16, 24, 32, 40, 48, 64, 96)
CHUNK = 20_000     # texts per resumable step when building a store
FAKE_DIM = 32


def make_text(caption, cover) -> str:
    """Caption, then cover text on a new line. Missing or blank parts are left out."""
    parts = [str(p).strip() for p in (caption, cover) if isinstance(p, str) and p.strip()]
    return "\n".join(parts)


def _is_number(values: pd.Series) -> np.ndarray:
    return pd.to_numeric(values, errors="coerce").notna().to_numpy()


def load_captions(path: Path, video_ids, chunksize: int = 1_000_000) -> pd.DataFrame:
    """Rows of the captions file for the wanted videos: video_id, text, duration. The file
    covers every video in KuaiRand-27K, so it is read in chunks and filtered.

    About 0.4% of rows in the published file are broken: a caption that held a comma was split,
    leaving `id, first part, duration, second part`. Such a row is recognised by text in the
    duration field and is repaired by joining the two parts; it then has no cover text. The
    number of repaired rows among the wanted videos is in `.attrs["repaired_rows"]`.
    """
    wanted = np.unique(np.asarray(list(video_ids), dtype=np.int64))
    keep, repaired = [], 0
    cols = ["final_video_id", "caption", "show_cover_text", "duration"]
    for chunk in pd.read_csv(path, usecols=cols, dtype={c: "string" for c in cols}, chunksize=chunksize,
                             on_bad_lines="skip"):
        ids = pd.to_numeric(chunk["final_video_id"], errors="coerce")
        chunk = chunk[ids.notna().to_numpy()].assign(final_video_id=ids.dropna().astype(np.int64))
        chunk = chunk[np.isin(chunk["final_video_id"].to_numpy(), wanted)]
        if not len(chunk):
            continue
        cap, cover, dur = (chunk[c].astype(object).where(chunk[c].notna(), None) for c in cols[1:])
        broken = chunk["duration"].notna().to_numpy() & ~_is_number(chunk["duration"])
        repaired += int(broken.sum())
        text = [make_text(f"{(c or '').strip()} {d.strip()}".strip(), None) if b else make_text(c, t)
                for c, t, d, b in zip(cap, cover, dur, broken)]
        duration = np.where(broken, pd.to_numeric(chunk["show_cover_text"], errors="coerce"),
                            pd.to_numeric(chunk["duration"], errors="coerce")).astype(float)
        keep.append(pd.DataFrame({"video_id": chunk["final_video_id"].to_numpy(np.int64), "text": text,
                                  "duration": duration}))
    if not keep:
        out = pd.DataFrame({"video_id": np.zeros(0, np.int64), "text": [], "duration": np.zeros(0)})
    else:
        out = pd.concat(keep, ignore_index=True).drop_duplicates("video_id", keep="first")
        out = out.sort_values("video_id").reset_index(drop=True)
    out.attrs["repaired_rows"] = repaired
    return out


def fake_embed(texts, dim: int = FAKE_DIM) -> np.ndarray:
    """Repeatable stand-in vectors: each word maps to a fixed random direction and a text is the
    normalised sum of its words, so texts that share words are close."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        words = t.split() or [""]
        for w in words:
            out[i] += np.random.default_rng(zlib.crc32(w.encode("utf-8"))).standard_normal(dim)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms > 0, norms, 1.0)


class Paused(RuntimeError):
    """Raised when a store build stops early on purpose. The work so far is kept."""


def use_fp16() -> bool:
    """Half precision on a GPU unless HARNESS_EMBED_FP16=0. On 4,096 real captions (22 December
    2026, mps) the half-precision vectors had cosine >= 0.99997 to the full-precision ones for
    both models and ran about three times faster. Vectors are stored as float16 either way."""
    return os.environ.get("HARNESS_EMBED_FP16", "1") != "0" and device() != "cpu"


def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


@lru_cache(maxsize=1)
def _load(key: str, fp16: bool):
    import torch
    from transformers import AutoModel, AutoTokenizer

    repo = MODELS[key]["repo"]
    # One weight file, named: without this the loader may take a converted file from another
    # snapshot when it is online and the snapshot's own file when it is not (framework, change 12).
    rev, weights = model_revision(key), pick_weights(snapshot_dir(key))
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    model = AutoModel.from_pretrained(repo, revision=rev, use_safetensors=weights.suffix == ".safetensors",
                                      dtype=torch.float16 if fp16 else torch.float32)
    return tok, model.to(device()).eval()


def snapshot_dir(key: str) -> Path:
    """The local snapshot folder of the model: the one that holds config.json."""
    from huggingface_hub import try_to_load_from_cache

    # fetch.py downloads only the files the model needs, so the snapshot is partial on purpose.
    found = try_to_load_from_cache(MODELS[key]["repo"], "config.json")
    if not isinstance(found, str):
        raise FileNotFoundError(f"{MODELS[key]['repo']} is not in the local Hugging Face cache")
    return Path(found).parent


def model_revision(key: str) -> str:
    """The Hugging Face commit of the local snapshot, so the checkpoint can be frozen by hash."""
    return snapshot_dir(key).name


WEIGHT_NAMES = ("model.safetensors", "pytorch_model.bin")   # in the loader's own order of preference


def pick_weights(snapshot: Path) -> Path:
    """The weight file the loader is told to use: the first of WEIGHT_NAMES in the snapshot."""
    for name in WEIGHT_NAMES:
        if (Path(snapshot) / name).exists():
            return Path(snapshot) / name
    raise FileNotFoundError(f"no weight file in {snapshot}")


def describe_weights(path: Path) -> dict:
    """What the freeze pins: the snapshot commit, the file name, its size and its SHA-256."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return {"revision": Path(path).parent.name, "file": Path(path).name, "bytes": int(Path(path).stat().st_size),
            "sha256": h.hexdigest()}


def weights_file(key: str) -> dict:
    return describe_weights(pick_weights(snapshot_dir(key)))


def other_weight_files(key: str) -> list[dict]:
    """Weight files of the same model in other local snapshots, each with whether it holds
    exactly the same tensors as the pinned file. The loader does not use them; they are listed
    so that a stray file cannot pass for the pinned one unnoticed."""
    import torch
    from safetensors.torch import load_file

    def tensors(p: Path):
        return load_file(str(p)) if p.suffix == ".safetensors" else torch.load(p, map_location="cpu", weights_only=True)

    pinned = pick_weights(snapshot_dir(key))
    others = [d / n for d in sorted(pinned.parent.parent.iterdir()) if d.is_dir() and d != pinned.parent
              for n in WEIGHT_NAMES if (d / n).exists()]
    if not others:
        return []
    ref, out = tensors(pinned), []
    for f in others:
        t = tensors(f)
        same = set(t) == set(ref) and all(t[k].shape == ref[k].shape and torch.equal(t[k], ref[k].to(t[k].dtype)) for k in t)
        out.append(dict(describe_weights(f), same_tensors=bool(same)))
    return out


def _embed_real(texts, key: str, batch_size: int = BATCH, max_tokens: int = MAX_TOKENS,
                fp16: bool | None = None) -> np.ndarray:
    import torch

    tok, model = _load(key, use_fp16() if fp16 is None else fp16)
    spec, dev = MODELS[key], device()
    order = np.argsort([len(t) for t in texts], kind="stable")[::-1]   # similar lengths share a batch
    out = None
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            enc = tok([spec["prefix"] + texts[i] for i in idx], truncation=True, max_length=max_tokens)
            longest = max(len(ids) for ids in enc["input_ids"])
            width = next(b for b in PAD_LENGTHS + (max_tokens,) if b >= min(longest, max_tokens))
            enc = tok.pad(enc, padding="max_length", max_length=width, return_tensors="pt").to(dev)
            hidden = model(**enc).last_hidden_state.float()
            if spec["pooling"] == "cls":
                vec = hidden[:, 0]
            else:
                mask = enc["attention_mask"].unsqueeze(-1).float()
                vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            vec = torch.nn.functional.normalize(vec, dim=-1).cpu().numpy()
            if out is None:
                out = np.zeros((len(texts), vec.shape[1]), dtype=np.float32)
            out[idx] = vec
    if out is None:
        return np.zeros((0, 0), dtype=np.float32)
    if not np.isfinite(out).all():
        raise FloatingPointError(f"{key}: non-finite values in the embeddings")
    return out


def embed(texts, key: str, **kw) -> np.ndarray:
    """Unit vectors, one per text. Fake mode never loads a model."""
    if key not in MODELS:
        raise KeyError(f"unknown embedding model {key!r}; the candidates are {sorted(MODELS)}")
    if config.FAKE:
        return fake_embed(list(texts))
    return _embed_real(list(texts), key, **kw)


def count_truncated(texts, key: str, max_tokens: int = MAX_TOKENS, sample: int = 20_000, seed: int = 0) -> float:
    """Share of a random sample of texts that the tokenizer cuts at `max_tokens`."""
    if config.FAKE or not len(texts):
        return 0.0
    tok, _ = _load(key, use_fp16())
    pick = np.random.default_rng(seed).choice(len(texts), size=min(sample, len(texts)), replace=False)
    lens = [len(x) for x in tok([MODELS[key]["prefix"] + texts[i] for i in pick], truncation=False)["input_ids"]]
    return float(np.mean(np.asarray(lens) > max_tokens))


class Store:
    """Embeddings on disk. One row per distinct text; `rows_for` maps video ids to rows."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.video_ids = np.load(self.path / "video_ids.npy")
        self.text_row = np.load(self.path / "text_row.npy")
        self.dim = int(self.meta["dim"])

    def __len__(self) -> int:
        return len(self.video_ids)

    def matrix(self) -> np.memmap:
        return np.memmap(self.path / "emb.f16", dtype=np.float16, mode="r",
                         shape=(int(self.meta["texts"]), self.dim))

    def rows_for(self, video_ids, shuffle_seed: int | None = None) -> np.ndarray:
        """Row of each video's vector, or -1 where the video has no text. With `shuffle_seed`
        the vectors are dealt out again across the embedded videos (the Gate 3 placebo)."""
        text_row = self.text_row
        if shuffle_seed is not None:
            text_row = text_row[np.random.default_rng(shuffle_seed).permutation(len(text_row))]
        video_ids = np.asarray(video_ids, dtype=np.int64)
        pos = np.searchsorted(self.video_ids, video_ids)
        pos_c = np.minimum(pos, max(len(self.video_ids) - 1, 0))
        found = (self.video_ids[pos_c] == video_ids) if len(self.video_ids) else np.zeros(len(video_ids), bool)
        return np.where(found, text_row[pos_c], -1).astype(np.int64)

    def size_bytes(self) -> int:
        return sum(f.stat().st_size for f in self.path.iterdir() if f.is_file())


def _fingerprint(video_ids: np.ndarray, texts: list[str], key: str) -> str:
    h = hashlib.sha1()
    h.update(key.encode())
    h.update(np.ascontiguousarray(video_ids).tobytes())
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def build_store(path: Path, captions: pd.DataFrame, key: str, chunk: int = CHUNK, log=print,
                should_pause=None) -> Store:
    """Embed every video in `captions` (columns video_id, text) that has text, and cache the
    result under `path`. A finished cache is reused; a half-built one resumes. A cache built for
    other videos, texts or another model raises ValueError rather than being mixed in."""
    path = Path(path)
    has_text = captions["text"].str.len().to_numpy() > 0
    sub = captions[has_text].sort_values("video_id")
    video_ids = sub["video_id"].to_numpy(np.int64)
    uniq, text_row = np.unique(sub["text"].to_numpy(dtype=object), return_inverse=True)
    uniq = [str(t) for t in uniq]
    fp = _fingerprint(video_ids, uniq, key)
    meta_file, progress_file = path / "meta.json", path / "progress.json"
    if meta_file.exists():
        if json.loads(meta_file.read_text()).get("fingerprint") != fp:
            raise ValueError(f"{path} holds embeddings for different videos, texts or model; "
                             f"delete it or use another folder")
        return Store(path)
    path.mkdir(parents=True, exist_ok=True)
    done, dim = 0, None
    if progress_file.exists():
        prog = json.loads(progress_file.read_text())
        if prog.get("fingerprint") != fp:
            raise ValueError(f"{path} holds a half-built cache for different videos, texts or model")
        done, dim = int(prog["done"]), int(prog["dim"])
    seconds = float(json.loads(progress_file.read_text()).get("seconds", 0.0)) if progress_file.exists() else 0.0
    order = np.argsort([len(t) for t in uniq], kind="stable")[::-1] if uniq else np.zeros(0, int)
    mm = None
    while done < len(uniq):
        t0 = time.time()
        idx = order[done:done + chunk]
        vec = embed([uniq[i] for i in idx], key)
        if mm is None:
            dim = dim or vec.shape[1]
            mode = "r+" if (path / "emb.f16").exists() else "w+"
            mm = np.memmap(path / "emb.f16", dtype=np.float16, mode=mode, shape=(len(uniq), dim))
        mm[idx] = vec.astype(np.float16)
        mm.flush()
        done += len(idx)
        seconds += time.time() - t0
        progress_file.write_text(json.dumps({"fingerprint": fp, "done": done, "dim": dim, "seconds": seconds}))
        log(f"  embedded {done:,} of {len(uniq):,} texts with {key} ({seconds / 60:.1f} min)")
        reason = should_pause() if should_pause and done < len(uniq) else None
        if reason:
            raise Paused(f"embedding paused at {done:,} of {len(uniq):,} texts: {reason}. Run again to resume.")
    if mm is None:  # nothing to embed, or everything was done before an interrupted finish
        dim = dim or FAKE_DIM
        np.memmap(path / "emb.f16", dtype=np.float16, mode="r+" if (path / "emb.f16").exists() else "w+",
                  shape=(max(len(uniq), 1), dim)).flush()
    np.save(path / "video_ids.npy", video_ids)
    np.save(path / "text_row.npy", text_row.astype(np.int32))
    meta = {"model": key, "repo": MODELS[key]["repo"], "fake": bool(config.FAKE), "dim": int(dim),
            "videos": int(len(video_ids)), "texts": int(len(uniq)),
            "videos_without_text": int((~has_text).sum()), "max_tokens": MAX_TOKENS,
            "truncated_share_sample": count_truncated(uniq, key), "embed_seconds": seconds,
            "fp16": bool(not config.FAKE and use_fp16()), "device": "none" if config.FAKE else device(),
            "revision": None if config.FAKE else model_revision(key), "fingerprint": fp}
    meta_file.write_text(json.dumps(meta, indent=1))
    progress_file.unlink(missing_ok=True)
    return Store(path)
