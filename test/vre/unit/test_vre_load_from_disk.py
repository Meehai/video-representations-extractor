import sys
from pathlib import Path
import numpy as np
import pytest
from vre_video import VREVideo
from vre import VRE, ReprOut, MemoryData
from vre.utils import get_project_root

sys.path.append(str(get_project_root() / "test/vre"))
from fake_representation import FakeRepresentation

@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="VRE can't reload a batch of variable-K outputs (one (K, D) array per frame) from disk")
def test_vre_load_from_disk_variable_k_batch(tmp_path: Path):
    """
    Descriptor representations (SIFT, SuperPoint) output (K, D) per frame with K varying per frame, so compute()
    returns an object array. A re-run that needs the stored data (e.g. adding png to an npz-only run) reloads the
    batch from disk and must get back the same arrays compute() gives.
    """
    class VariableK(FakeRepresentation):
        def compute(self, video: VREVideo, ixs: list[int], dep_data: list[ReprOut] | None = None) -> ReprOut:
            output = MemoryData(np.zeros(len(ixs), dtype=object))
            for i, ix in enumerate(ixs):
                output[i] = np.full((ix + 1, 4), ix, dtype=np.float32) # K = ix + 1 descriptors of size 4
            return ReprOut(frames=video[ixs], output=output, key=ixs)

    video = VREVideo(np.zeros((2, 8, 8, 3), dtype=np.uint8), fps=1)
    vre = VRE(video, [rep := VariableK("variable_k", n_channels=4, output_dtype="float32")])
    vre.set_io_parameters(binary_format="npz", image_format="not-set")
    vre.set_compute_params(batch_size=2)
    vre.run(tmp_path, frames=[0, 1])

    loaded = vre._load_from_disk_if_possible(rep, video, [0, 1], tmp_path)
    computed = rep.compute(video, [0, 1])
    assert [x.shape for x in loaded.output] == [(1, 4), (2, 4)]
    assert all(np.array_equal(x, y) for x, y in zip(loaded.output, computed.output))
