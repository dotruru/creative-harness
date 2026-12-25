"""One vector per video, keyed by photo id, in the on-disk layout that
`harness.kuairand.embed_text.Store` reads. The shared scoring code (`harness.kuairand.scores`)
therefore takes a SegMM store as it is.

SegMM ships one CLIP vector per segment (one frame every 5 seconds; see the SegMM section of
docs/framework.md), 1024 float64 numbers each, in five files that together are one flat matrix,
plus a json index from "photo_id-segment" to a line of that matrix. `pool_segments` turns those
into one vector per video: the mean of the video's segment vectors, then L2-normalised, stored
as float16. It reads the parts one after another by line offset and never joins them.

The files are untrusted data: they are read as raw numbers and as json, nothing is executed.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from harness.kuairand.embed_text import Store

FEATURE_DIM = 1024
FEATURE_DTYPE = np.float64
CHUNK_ROWS = 50_000          # 50,000 lines of 1024 float64 numbers are 410 MB
POOLING = "mean of the video's segment vectors, then L2-normalised"
CENTRING = "; then the mean over all pooled videos subtracted, and L2-normalised again"


def _sha256(path: Path, block: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def build_photo_store(path: Path, photo_ids, vectors, meta: dict | None = None) -> Store:
    """Write `vectors` (one row per photo id) under `path`, L2-normalised, as float16, sorted by
    photo id. Returns the store. `meta` is kept beside it."""
    path = Path(path)
    photo_ids = np.asarray(photo_ids, dtype=np.int64)
    vectors = np.asarray(vectors)
    if len(photo_ids) != len(vectors):
        raise ValueError(f"{len(photo_ids)} photo ids for {len(vectors)} vectors")
    if len(np.unique(photo_ids)) != len(photo_ids):
        raise ValueError("a photo id appears twice; a store holds one vector per video")
    order = np.argsort(photo_ids, kind="stable")
    path.mkdir(parents=True, exist_ok=True)
    dim = int(vectors.shape[1]) if vectors.ndim == 2 else FEATURE_DIM
    mm = np.memmap(path / "emb.f16", dtype=np.float16, mode="w+", shape=(max(len(photo_ids), 1), dim))
    for at in range(0, len(order), CHUNK_ROWS):
        block = np.asarray(vectors[order[at:at + CHUNK_ROWS]], dtype=np.float64)
        norm = np.linalg.norm(block, axis=1, keepdims=True)
        mm[at:at + len(block)] = (block / np.where(norm > 0, norm, 1.0)).astype(np.float16)
    mm.flush()
    del mm
    np.save(path / "video_ids.npy", photo_ids[order])
    np.save(path / "text_row.npy", np.arange(len(photo_ids), dtype=np.int32))
    out = dict(meta or {})
    # "texts" is the number of rows of the matrix: the name the shared Store class reads
    out.update(dim=dim, videos=int(len(photo_ids)), texts=int(len(photo_ids)), key="photo_id", dtype="float16")
    (path / "meta.json").write_text(json.dumps(out, indent=1))
    return Store(path)


def read_index(path: Path) -> pd.DataFrame:
    """The index file as a table: photo_id, segment, line. Keys look like "305062-1"."""
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path} is not a json object from 'photo_id-segment' to a line")
    keys = pd.Series(list(raw.keys()), dtype="string")
    parts = keys.str.rsplit("-", n=1, expand=True)
    try:
        out = pd.DataFrame({"photo_id": parts[0].astype(np.int64), "segment": parts[1].astype(np.int64),
                            "line": np.fromiter(raw.values(), dtype=np.int64, count=len(raw))})
    except (ValueError, TypeError, KeyError) as e:
        raise ValueError(f"{path} has a key that is not 'photo_id-segment' or a line that is not a whole number: {e}") from e
    if out["line"].duplicated().any():
        raise ValueError(f"{path} names the same line for two segments")
    return out


def pool_segments(parts: list[Path], index_path: Path, out_path: Path, *, dim: int = FEATURE_DIM,
                  photo_ids=None, centre: bool = False, chunk_rows: int = CHUNK_ROWS, log=print) -> Store:
    """One L2-normalised mean vector per video, from the segment vectors in `parts`.

    With `centre`, the mean of those unit vectors over all pooled videos is then subtracted from
    each and the result is L2-normalised again. The raw vectors share one large direction (two
    random segments have a cosine of about 0.93); centring takes it out. It uses the vectors of
    the pooled videos and nothing else.

    `parts` are the feature files in order; line i of the matrix is line i of part 1, then of
    part 2, and so on. `photo_ids` keeps only those videos (default: every video in the index).
    A finished store at `out_path` is reused; one built from other files or for other videos
    raises ValueError. The SHA-256 of every part and of the index is recorded."""
    parts, index_path, out_path = [Path(p) for p in parts], Path(index_path), Path(out_path)
    row_bytes = dim * np.dtype(FEATURE_DTYPE).itemsize
    sizes = [p.stat().st_size for p in parts]
    for p, size in zip(parts, sizes):
        if size == 0 or size % row_bytes:
            raise ValueError(f"{p.name} holds {size:,} bytes, which is not a whole number of lines of {dim} numbers; "
                             f"the file is incomplete or the width is wrong")
    part_rows = [size // row_bytes for size in sizes]
    total = int(sum(part_rows))
    index_hash = _sha256(index_path)
    asked = None if photo_ids is None else np.unique(np.asarray(list(photo_ids), dtype=np.int64))
    fp = hashlib.sha1(json.dumps([[p.name, s] for p, s in zip(parts, sizes)] + [index_hash, dim, POOLING, bool(centre)]).encode())
    fp.update(b"all" if asked is None else asked.tobytes())
    fingerprint = fp.hexdigest()
    meta_file = out_path / "meta.json"
    if meta_file.exists():
        if json.loads(meta_file.read_text()).get("fingerprint") != fingerprint:
            raise ValueError(f"{out_path} holds vectors pooled from different files or for different videos; "
                             f"delete it or use another folder")
        return Store(out_path)

    started = time.time()
    index = read_index(index_path)
    if len(index) and (index["line"].min() < 0 or index["line"].max() >= total):
        raise ValueError(f"the index names line {int(index['line'].max()):,}, but the parts hold {total:,} lines")
    photos_in_index = int(index["photo_id"].nunique())
    use = index if asked is None else index[index["photo_id"].isin(asked)]
    photos = np.unique(use["photo_id"].to_numpy())
    slot = np.full(total, -1, dtype=np.int32)                 # line -> row of its video in `sums`
    slot[use["line"].to_numpy()] = np.searchsorted(photos, use["photo_id"].to_numpy()).astype(np.int32)
    sums = np.zeros((len(photos), dim), dtype=np.float64)
    counts = np.zeros(len(photos), dtype=np.int64)
    not_finite, at, part_meta = 0, 0, []
    for p, n_rows, size in zip(parts, part_rows, sizes):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for start in range(0, n_rows, chunk_rows):
                block = np.fromfile(f, dtype=FEATURE_DTYPE, count=min(chunk_rows, n_rows - start) * dim)
                h.update(memoryview(block))
                block = block.reshape(-1, dim)
                sl = slot[at:at + len(block)]
                good = sl >= 0
                finite = np.isfinite(block).all(axis=1)
                not_finite += int((good & ~finite).sum())
                good &= finite
                if good.any():
                    order = np.argsort(sl[good], kind="stable")
                    who, first = np.unique(sl[good][order], return_index=True)
                    sums[who] += np.add.reduceat(block[good][order], first, axis=0)
                    counts[who] += np.diff(np.append(first, int(good.sum())))
                at += len(block)
        part_meta.append({"name": p.name, "rows": int(n_rows), "bytes": int(size), "sha256": h.hexdigest()})
        log(f"  pooled {p.name}: {at:,} of {total:,} lines ({(time.time() - started) / 60:.1f} min)")
    norms = np.linalg.norm(sums, axis=1)
    has = (counts > 0) & (norms > 0)
    per_video = counts[has]
    meta = {
        "source": "SegMM segment features", "pooling": POOLING + (CENTRING if centre else ""), "centred": bool(centre),
        "fingerprint": fingerprint,
        "parts": part_meta, "index_sha256": index_hash, "lines": total, "segments": int(len(index)),
        "lines_without_photo": int(total - len(index)), "photos_in_index": photos_in_index,
        "photos_asked": int(len(photos) if asked is None else len(asked)),
        "photos_without_vector": int((len(photos) if asked is None else len(asked)) - has.sum()),
        "segments_pooled": int(per_video.sum()), "segments_not_finite": not_finite,
        "segments_per_video": ({"min": int(per_video.min()), "median": float(np.median(per_video)),
                                "mean": float(per_video.mean()), "max": int(per_video.max())} if len(per_video) else {}),
        "segment_numbers": {"min": int(index["segment"].min()), "max": int(index["segment"].max())} if len(index) else {},
        "pool_seconds": round(time.time() - started, 1),
    }
    vectors = sums[has] / norms[has, None]                    # a mean and a sum point the same way
    shared = vectors.mean(axis=0) if len(vectors) else np.zeros(dim)
    meta["shared_direction_norm"] = float(np.linalg.norm(shared))    # 1 would mean every video has the same vector
    if centre:
        vectors -= shared
    return build_photo_store(out_path, photos[has], vectors, meta)
