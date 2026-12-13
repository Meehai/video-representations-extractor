import numpy as np
import pytest
import torch as tr
from vre_video import VREVideo
from vre_repository.depth.depth_anything_v2 import DepthAnythingV2
from vre_repository.depth.depth_anything_v2.depth_anything_v2 import get_size

def test_depth_anything_v2():
    video = VREVideo(np.random.randint(0, 255, size=(20, 64, 128, 3), dtype=np.uint8), fps=30)
    depth_repr = DepthAnythingV2("vits", input_size=56, name="depth_anything_v2", dependencies=[])
    depth_repr.vre_setup(load_weights=False)
    assert depth_repr.name == "depth_anything_v2"
    assert depth_repr.compress is True # default
    assert depth_repr.device == "cpu" # default from LearnedRepresentationMixin
    assert depth_repr.n_channels == 1

    out = depth_repr.compute(video, ixs=[0, 1])
    assert out.output.shape == (2, 56, 112, 1) and out.output.dtype == np.float32 # short side 56, aspect kept
    assert out.output.min() >= 0 and out.output.max() <= 1

    out_images = depth_repr.make_images(out)
    assert out_images.shape == (2, 56, 112, 3) and out_images.dtype == np.uint8

    assert depth_repr.size(out) == (2, 56, 112, 1)
    out_resized = depth_repr.resize(out, (64, 128)) # output_size: the frame's size
    assert depth_repr.size(out_resized) == (2, 64, 128, 1)
    assert depth_repr.make_images(out_resized).shape == (2, 64, 128, 3)

    depth_repr.vre_free()
    assert depth_repr.setup_called is False and depth_repr.model is None

def test_depth_anything_v2_relative_is_inverse_disparity():
    video = VREVideo(np.random.randint(0, 255, size=(2, 40, 30, 3), dtype=np.uint8), fps=30)
    depth_repr = DepthAnythingV2("vits", input_size=28, name="depth_anything_v2", dependencies=[])
    depth_repr.vre_setup(load_weights=False)
    with tr.inference_mode():
        disparity = depth_repr.model(depth_repr._preprocess(video[[0, 1]])).numpy() # bigger is closer, 0 at the sky
    y = depth_repr.compute(video, ixs=[0, 1]).output
    assert y.shape == (2, 42, 28, 1) and disparity.shape == (2, 42, 28)
    assert np.allclose(y[..., 0], (1 / disparity).clip(0, 1)) # depth/dpt's convention: bigger is farther, sky is 1

def test_depth_anything_v2_metric_is_meters():
    video = VREVideo(np.random.randint(0, 255, size=(2, 40, 30, 3), dtype=np.uint8), fps=30)
    depth_repr = DepthAnythingV2("metric_vkitti_vits", input_size=28, name="depth_anything_v2", dependencies=[])
    depth_repr.vre_setup(load_weights=False)
    with tr.inference_mode():
        meters = depth_repr.model(depth_repr._preprocess(video[[0, 1]])).numpy()
    y = depth_repr.compute(video, ixs=[0, 1]).output
    assert np.allclose(y[..., 0], meters) # stored as-is
    assert y.min() >= 0 and y.max() <= 80 # sigmoid * max_depth

@pytest.mark.parametrize("variant, max_depth", [("vits", 1), ("vitl", 1), ("metric_hypersim_vits", 20),
                                                ("metric_hypersim_vitl", 20), ("metric_vkitti_vitb", 80)])
def test_depth_anything_v2_depth_range(variant: str, max_depth: float):
    depth_repr = DepthAnythingV2(variant, name="depth_anything_v2", dependencies=[])
    assert (depth_repr.min_depth, depth_repr.max_depth) == (0, max_depth) # relative: [0, 1]; metric: meters
    assert depth_repr.get_weights_paths(variant) == [f"depth/depth_anything_v2/weights/depth_anything_v2_{variant}.pth"]

def test_depth_anything_v2_invalid_parameters():
    with pytest.raises(ValueError):
        DepthAnythingV2("vitg", name="depth_anything_v2", dependencies=[]) # announced, never released
    with pytest.raises(ValueError):
        DepthAnythingV2("vits", input_size=13, name="depth_anything_v2", dependencies=[]) # below the patch size
    with pytest.raises(ValueError):
        DepthAnythingV2.get_weights_paths("vitg")

def test_get_size():
    assert get_size(518, 518, 518) == (518, 518)
    assert get_size(349, 640, 518) == (518, 952) # demo1: the long side 949.9 rounds up to 68 * 14
    assert get_size(960, 1280, 518) == (518, 686) # demo2: the long side 690.7 rounds down to 49 * 14
    assert get_size(1280, 960, 518) == (686, 518) # portrait: the short side is the width
    assert get_size(720, 1280, 518) == (518, 924)
    assert get_size(100, 100, 20) == (28, 28) # 20 rounds to 14, below input_size: rounded up instead
