"""Weights Repository module for Learnable Representations in the default repository"""
from pathlib import Path
import os

import torch as tr
from vre.utils import fetch, get_project_root
from vre.logger import vre_logger as logger

WEIGHTS_URL = "https://huggingface.co/datasets/Meehai/vre-weights-repository/resolve/main"
WEIGHTS_DIR = Path(os.getenv("VRE_WEIGHTS_DIR", get_project_root() / "vre_weights"))

def fetch_weights(paths: list[str | list[str]]) -> list[Path]:
    """
    Fetches weights from the weights repository if missing in VRE_WEIGHTS_DIR. Returns the local paths.
    Paths are relative to the weights repository: "<repr>/weights/<ckpt>".
    """
    assert isinstance(paths, list), (paths, type(paths))
    assert all(isinstance(p, (str, list)) for p in paths), paths
    res = []
    for path in paths:
        if isinstance(path, list):
            res.append(fetch_weights(path))
            continue
        local_path = WEIGHTS_DIR / path
        res.append(local_path if local_path.exists() else fetch(f"{WEIGHTS_URL}/{path}", local_path))
    return res

def vre_load_weights(path: Path | list[Path | str]) -> dict[str, tr.Tensor]:
    """load weights from disk. weights can be sharded as well. Sometimes we store this due to git-lfs big files bug."""
    logger.debug(f"Loading weights from '{path}'")

    if isinstance(path, (str, Path)) and path.is_dir():
        path = list(path.iterdir())

    if isinstance(path, list):
        res = {}
        for item in path:
            res = {**res, **tr.load(item, map_location="cpu")}
    else:
        res = tr.load(path, map_location="cpu")
    return res
