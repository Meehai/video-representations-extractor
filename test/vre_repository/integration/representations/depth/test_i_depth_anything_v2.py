"""
Depth Anything V2 with the real weights. The expected values come from the authors' code (its image2tensor + network,
same checkpoints) on CPU, in VRE's units: (1 / disparity).clip(0, 1) for relative depth, meters for metric depth.
VRE's port must reproduce them. They are printed by test/manual/depth_anything_v2/check_reference_parity.py.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
import pytest
from vre_video import VREVideo
from vre import VRE
from vre.utils import get_project_root
from vre_repository.depth.depth_anything_v2 import DepthAnythingV2

EXPECTED = { # variant: ([mean, p5, p50, p95, center] on demo1, the same on demo2)
    "vits": ([0.755348, 0.148341, 1.0, 1.0, 1.0], [0.394406, 0.18371, 0.357981, 0.765957, 0.38029]),
    "metric_hypersim_vits": ([11.0986, 3.78604, 11.9484, 13.9768, 12.6263],
                             [2.12817, 1.52382, 2.13108, 2.68132, 2.08716]),
    "metric_vkitti_vits": ([28.585, 9.51742, 27.6411, 59.7398, 57.0218], [9.1057, 4.26274, 8.48581, 15.8264, 11.1513]),
}

# CI runs the small (vits) checkpoints only (99MB each); vitb and vitl are the same code at a bigger size
@pytest.mark.parametrize("variant", ["vits", "metric_hypersim_vits", "metric_vkitti_vits"])
def test_i_depth_anything_v2_matches_upstream(variant: str):
    demo1 = np.array(Image.open(get_project_root() / "resources/demo1.jpg").convert("RGB")) # 349x640
    demo2 = np.array(Image.open(get_project_root() / "resources/demo2.jpg").convert("RGB")) # 960x1280
    depth_repr = DepthAnythingV2(variant, name="depth_anything_v2", dependencies=[])
    depth_repr.vre_setup() # fetches the weights if needed
    y1 = depth_repr.compute(VREVideo(demo1[None], fps=1), [0]).output[0, ..., 0]
    y2 = depth_repr.compute(VREVideo(demo2[None], fps=1), [0]).output[0, ..., 0]

    assert y1.shape == (518, 952) and y2.shape == (518, 686) # short side 518, aspect kept, multiples of 14
    y1_stats = [y1.mean(), *np.percentile(y1, [5, 50, 95]), y1[259, 476]]
    y2_stats = [y2.mean(), *np.percentile(y2, [5, 50, 95]), y2[259, 343]]
    assert np.allclose(y1_stats, EXPECTED[variant][0], rtol=1e-4, atol=1e-4), y1_stats
    assert np.allclose(y2_stats, EXPECTED[variant][1], rtol=1e-4, atol=1e-4), y2_stats

def test_i_depth_anything_v2_vre_run():
    video = VREVideo(np.random.randint(0, 255, size=(3, 60, 80, 3), dtype=np.uint8), fps=30)
    depth_repr = DepthAnythingV2("metric_vkitti_vits", input_size=56, name="depth_anything_v2", dependencies=[])
    depth_repr.set_compute_params(batch_size=2)
    vre = VRE(video=video, representations=[depth_repr])
    vre.set_io_parameters(binary_format="npz", image_format="png", compress=True, output_size=(30, 40))
    vre.run(output_dir := Path(TemporaryDirectory().name))

    y = np.stack([depth_repr.load_from_disk(output_dir / f"depth_anything_v2/npz/{i}.npz") for i in range(3)])
    assert y.shape == (3, 30, 40, 1) and y.dtype == np.float32 # output_size resizes the depth map
    assert y.min() >= 0 and y.max() <= 80 # meters, vkitti's range
    depth_repr.vre_setup() # vre.run() frees the model when done
    y_computed = depth_repr.resize(depth_repr.compute(video, [0, 1, 2]), (30, 40)).output
    assert np.allclose(y_computed, y, atol=1e-3), np.abs(y_computed - y).max() # what was stored is what we compute
    assert np.array(Image.open(output_dir / "depth_anything_v2/png/0.png")).shape == (30, 40, 3)
