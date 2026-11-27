from pathlib import Path
from tempfile import TemporaryDirectory
import pytest
from vre_repository.utils import weights_repository
from vre_repository.utils.weights_repository import fetch_weights, WEIGHTS_URL

def test_fetch_weights_local_hit_no_download(monkeypatch: pytest.MonkeyPatch):
    weights_dir = Path(TemporaryDirectory().name)
    (weights_dir / "repr/weights").mkdir(parents=True)
    (weights_dir / "repr/weights/a.ckpt").write_bytes(b"ckpt")
    monkeypatch.setattr(weights_repository, "WEIGHTS_DIR", weights_dir)
    monkeypatch.setattr(weights_repository, "fetch", lambda src, dst: pytest.fail("must not download"))

    assert fetch_weights(["repr/weights/a.ckpt"]) == [weights_dir / "repr/weights/a.ckpt"]

def test_fetch_weights_miss_downloads_from_weights_url(monkeypatch: pytest.MonkeyPatch):
    weights_dir = Path(TemporaryDirectory().name)
    fetched = []
    monkeypatch.setattr(weights_repository, "WEIGHTS_DIR", weights_dir)
    monkeypatch.setattr(weights_repository, "fetch", lambda src, dst: fetched.append((src, dst)) or dst)

    res = fetch_weights(["repr/weights/a.ckpt", ["repr/weights/shards/0.pt", "repr/weights/shards/1.pt"]])
    assert res == [weights_dir / "repr/weights/a.ckpt",
                   [weights_dir / "repr/weights/shards/0.pt", weights_dir / "repr/weights/shards/1.pt"]] # nesting kept
    assert fetched == [(f"{WEIGHTS_URL}/repr/weights/a.ckpt", weights_dir / "repr/weights/a.ckpt"),
                       (f"{WEIGHTS_URL}/repr/weights/shards/0.pt", weights_dir / "repr/weights/shards/0.pt"),
                       (f"{WEIGHTS_URL}/repr/weights/shards/1.pt", weights_dir / "repr/weights/shards/1.pt")]

def test_fetch_weights_rejects_path_objects():
    with pytest.raises(AssertionError): # paths are keys in the weights repository, not local files
        fetch_weights([Path("/abs/repr/weights/a.ckpt")])
