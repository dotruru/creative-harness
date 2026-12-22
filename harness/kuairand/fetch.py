"""Download the development data (KuaiRand-1K and the captions file) and the two candidate
embedding models. The owner approved these files on 22 December 2026; nothing else is fetched.

File names, sizes and md5 sums were read from the Zenodo records on 22 December 2026:
https://zenodo.org/records/10439422 (KuaiRand) and https://zenodo.org/records/18159199 (captions).
Each download goes in its own folder. Only the csv members of the archive are unpacked: the
archive also ships a load_data_1k.py, which is never extracted or run.
"""
from __future__ import annotations

import hashlib
import subprocess
import tarfile
from pathlib import Path

from harness.kuairand import paths

FILES = {
    "KuaiRand-1K.tar.gz": {
        "url": "https://zenodo.org/records/10439422/files/KuaiRand-1K.tar.gz",
        "md5": "6b0b9c8222d67fcd4c676218edca3f1f",
        "bytes": 1_135_436_720,
        "dir": "archive-1k",
    },
    "kuairand_video_captions.csv": {
        "url": "https://zenodo.org/records/18159199/files/kuairand_video_captions.csv",
        "md5": "9fd4e7587ffd0c8dc289d013858fb229",
        "bytes": 3_222_932_768,
        "dir": "captions",
    },
}
MODELS = {"bge-m3": "BAAI/bge-m3", "e5-large": "intfloat/multilingual-e5-large"}
MODEL_FILES = ["config.json", "tokenizer*", "sentencepiece*", "special_tokens_map.json",
               "model.safetensors", "pytorch_model.bin", "1_Pooling/*", "modules.json"]


def md5(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify(path: Path, expected_md5: str) -> None:
    got = md5(path)
    if got != expected_md5:
        raise ValueError(f"{path.name}: md5 {got} does not match the published {expected_md5}")


def safe_csv_members(tar: tarfile.TarFile) -> list[tarfile.TarInfo]:
    """Regular .csv files only, with no absolute path and no '..' part."""
    out = []
    for m in tar.getmembers():
        p = Path(m.name)
        if m.isfile() and p.suffix == ".csv" and not p.is_absolute() and ".." not in p.parts:
            out.append(m)
    return out


def download(name: str, root: Path | None = None) -> Path:
    root = root or paths.RAW
    spec = FILES[name]
    dest_dir = root / spec["dir"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / name
    if not (dest.exists() and dest.stat().st_size == spec["bytes"]):
        subprocess.run(["curl", "-L", "--fail", "--silent", "--show-error", "-C", "-", "-o", str(dest),
                        spec["url"]], check=True)
    verify(dest, spec["md5"])
    return dest


def unpack_1k(root: Path | None = None) -> Path:
    root = root or paths.RAW
    archive = root / FILES["KuaiRand-1K.tar.gz"]["dir"] / "KuaiRand-1K.tar.gz"
    out = root / "KuaiRand-1K"
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        for m in safe_csv_members(tar):
            target = out / Path(m.name).name
            if target.exists() and target.stat().st_size == m.size:
                continue
            with tar.extractfile(m) as src, open(target, "wb") as dst:
                while block := src.read(1 << 22):
                    dst.write(block)
    return out


def fetch_models() -> dict[str, str]:
    from huggingface_hub import snapshot_download

    return {k: snapshot_download(repo, allow_patterns=MODEL_FILES) for k, repo in MODELS.items()}


def main(what: str = "all") -> None:
    if what in ("all", "data"):
        for name in FILES:
            print(f"downloading {name}", flush=True)
            print(f"  ok: {download(name)}", flush=True)
        print(f"unpacked csv files to {unpack_1k()}", flush=True)
    if what in ("all", "models"):
        for k, p in fetch_models().items():
            print(f"model {k}: {p}", flush=True)
