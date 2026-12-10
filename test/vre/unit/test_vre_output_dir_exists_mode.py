import sys
from pathlib import Path
import numpy as np
import pytest
from vre_video import VREVideo
from vre import VRE
from vre.utils import get_project_root

sys.path.append(str(get_project_root() / "test/vre"))
from fake_representation import FakeRepresentation

# overwrite deletes the representation's stored files, so this run must recompute and store every frame, whatever
# .repr_metadata.json says about the previous run. Otherwise the output dir is left empty and the run reports 0 frames.
@pytest.mark.xfail(strict=True, reason="output_dir_exists_mode='overwrite' doesn't recompute the frames that "
                                       ".repr_metadata.json records as computed")
def test_vre_run_overwrite_recomputes_every_frame(tmp_path: Path):
    rgb = FakeRepresentation("rgb", n_channels=3)
    rgb.set_io_params(binary_format="npz", image_format="not-set")
    VRE(VREVideo(np.zeros((3, 8, 8, 3), dtype=np.uint8), fps=1), [rgb]).run(tmp_path)
    video = VREVideo(np.full((3, 8, 8, 3), 255, dtype=np.uint8), fps=1)
    res = VRE(video, [rgb]).run(tmp_path, output_dir_exists_mode="overwrite")
    assert res.run_stats["rgb"]["n_computed"] == 3, res.run_stats
    assert [np.load(tmp_path / f"rgb/npz/{i}.npz")["arr_0"].min() for i in range(3)] == [255, 255, 255]

# .repr_metadata.json lists frame 1 as computed but its file is gone. skip_computed must check the disk, not just the
# metadata, and compute the frame again: else the output dir silently lacks a frame that readers expect.
@pytest.mark.xfail(strict=True, reason="skip_computed doesn't recompute frames listed as computed in "
                                       ".repr_metadata.json whose files are missing on disk")
def test_vre_skip_computed_recomputes_frame_missing_on_disk(tmp_path: Path):
    video = VREVideo(np.zeros((3, 16, 16, 3), dtype=np.uint8), fps=1)
    rgb = FakeRepresentation("rgb", n_channels=3)
    rgb.set_io_params(binary_format="npz", image_format="not-set")
    vre = VRE(video=video, representations=[rgb])
    vre.run(tmp_path)
    (tmp_path / "rgb/npz/1.npz").unlink()
    vre.run(tmp_path, output_dir_exists_mode="skip_computed")
    assert (tmp_path / "rgb/npz/1.npz").exists()
