import numpy as np
import pytest
import torch as tr
from torch.nn import functional as F
from vre_video import VREVideo
from vre.representations.build_representations import build_representation_from_cfg
from vre.representations.mixins import LearnedRepresentationMixin
from vre_repository import get_vre_repository
from vre_repository.descriptor.sift import SIFT
from vre_repository.descriptor.superpoint import SuperPoint
from vre_repository.descriptor.superpoint.superpoint_impl import SuperPointNet, simple_nms, sample_descriptors

def test_superpoint():
    tr.manual_seed(0)
    video = VREVideo(np.random.default_rng(0).integers(0, 255, size=(20, 64, 128, 3), dtype=np.uint8), fps=30)
    superpoint_repr = SuperPoint(max_keypoints=10, name="superpoint", dependencies=[])
    superpoint_repr.vre_setup(load_weights=False)
    assert superpoint_repr.name == "superpoint"
    assert superpoint_repr.compress is True # default
    assert superpoint_repr.device == "cpu" # default from LearnedRepresentationMixin
    assert superpoint_repr.n_channels == 256

    out = superpoint_repr.compute(video, [0, 1])
    assert len(out.output) == 2 and out.output.dtype == object # one (K, 256) array per frame, K varies
    descriptors, extra = out.output[0], out.extra[0]
    assert len(descriptors) == 10 and descriptors.shape[1] == 256 and descriptors.dtype == np.float32, descriptors.shape
    assert np.allclose(np.linalg.norm(descriptors, axis=1), 1, atol=1e-5) # unit norm
    assert set(extra) == {"frame_size", "keypoints_ij", "responses"}
    assert extra["frame_size"] == (64, 128)
    assert extra["keypoints_ij"].shape == (10, 2) and extra["keypoints_ij"].dtype == np.float32
    assert extra["responses"].shape == (10, ) and extra["responses"].dtype == np.float32
    assert (np.diff(extra["responses"]) <= 0).all() and (extra["responses"] > 0.005).all() # strongest first
    assert (extra["keypoints_ij"] >= 4).all() and (extra["keypoints_ij"] < [64 - 4, 128 - 4]).all() # remove_borders=4
    assert np.array_equal(extra["keypoints_ij"], np.round(extra["keypoints_ij"])) # process size == frame size: pixels

    out_images = superpoint_repr.make_images(out)
    assert out_images.shape == (2, 64, 128, 3) and out_images.dtype == np.uint8

    assert superpoint_repr.size(out) == (2, ) # (N, ?, 256) as ? == variable number of keypoints/descriptors
    out_resized = superpoint_repr.resize(out, (32, 64)) # we can resize it though
    assert superpoint_repr.size(out_resized) == (2, )
    assert superpoint_repr.make_images(out_resized).shape == (2, 32, 64, 3)

    superpoint_repr.vre_free()
    assert superpoint_repr.setup_called is False and superpoint_repr.model is None

def test_superpoint_stored_like_sift():
    video = VREVideo(np.random.default_rng(0).integers(0, 255, size=(1, 64, 128, 3), dtype=np.uint8), fps=30)
    sift_repr = SIFT(max_keypoints=10, name="sift", dependencies=[])
    superpoint_repr = SuperPoint(max_keypoints=10, name="superpoint", dependencies=[])
    superpoint_repr.vre_setup(load_weights=False)
    out_sift, out_superpoint = sift_repr.compute(video, [0]), superpoint_repr.compute(video, [0])
    assert set(out_superpoint.extra[0]) == {"frame_size", "keypoints_ij", "responses"} # what a consumer relies on...
    assert set(out_superpoint.extra[0]) < set(out_sift.extra[0]) # ...SIFT has it too (plus angles, octave, sizes)
    assert out_sift.extra[0]["frame_size"] == out_superpoint.extra[0]["frame_size"] == (64, 128)
    assert out_sift.extra[0]["keypoints_ij"].dtype == out_superpoint.extra[0]["keypoints_ij"].dtype == np.float32
    assert out_sift.extra[0]["responses"].dtype == out_superpoint.extra[0]["responses"].dtype == np.float32
    assert out_sift.output.dtype == out_superpoint.output.dtype == object # one (K, D) array per frame
    assert out_sift.output[0].dtype == out_superpoint.output[0].dtype == np.float32 # D: 128 vs 256

def test_superpoint_from_cfg():
    cfg = {"type": "descriptor/superpoint", "dependencies": [], "parameters": {"max_keypoints": 500, "process_scale": 0.5}}
    superpoint_repr = build_representation_from_cfg(cfg, name="superpoint", representation_types=get_vre_repository(),
                                                    built_so_far=[], compute_defaults={}, learned_defaults={},
                                                    io_defaults={})
    assert isinstance(superpoint_repr, SuperPoint) and isinstance(superpoint_repr, LearnedRepresentationMixin)
    assert superpoint_repr.max_keypoints == 500 and superpoint_repr.process_scale == 0.5
    assert superpoint_repr.get_weights_paths() == ["descriptor/superpoint/weights/superpoint_v6_from_tf.pth"]

def test_superpoint_process_scale():
    video = VREVideo(np.random.default_rng(0).integers(0, 255, size=(1, 128, 256, 3), dtype=np.uint8), fps=30)
    superpoint_repr = SuperPoint(process_scale=0.5, name="superpoint", dependencies=[])
    superpoint_repr.vre_setup(load_weights=False)
    assert superpoint_repr._preprocess(video[[0]]).shape == (1, 1, 64, 128) # the network sees the frame at half size
    keypoints_ij = superpoint_repr.compute(video, [0]).extra[0]["keypoints_ij"]
    assert len(keypoints_ij) > 0
    assert np.array_equal((keypoints_ij - 0.5) / 2, np.round((keypoints_ij - 0.5) / 2)) # pixel p at half size: 2p + 0.5
    assert (keypoints_ij >= 0).all() and (keypoints_ij <= [127, 255]).all() # in the frame, not in the 64x128 input

def test_superpoint_process_size():
    frames = np.random.default_rng(0).integers(0, 255, size=(1, 349, 640, 3), dtype=np.uint8)
    superpoint_repr = SuperPoint(name="superpoint", dependencies=[])
    superpoint_quarter = SuperPoint(process_scale=0.25, name="superpoint", dependencies=[])
    superpoint_tiny = SuperPoint(process_scale=0.001, name="superpoint", dependencies=[])
    assert superpoint_repr._preprocess(frames).shape == (1, 1, 352, 640) # each side rounded to a multiple of 8
    assert superpoint_quarter._preprocess(frames).shape == (1, 1, 88, 160) # 349 / 4 = 87.25 -> 88
    assert superpoint_tiny._preprocess(frames).shape == (1, 1, 8, 8) # at least one 8x8 cell

def test_superpoint_preprocess_grey():
    frames = np.zeros((2, 16, 24, 3), dtype=np.uint8)
    frames[0, ..., 0] = 255 # red
    frames[1] = 255 # white
    superpoint_repr = SuperPoint(name="superpoint", dependencies=[])
    x = superpoint_repr._preprocess(frames)
    assert x.shape == (2, 1, 16, 24) and x.dtype == tr.float32 # one grey channel...
    assert tr.allclose(x[0], tr.tensor(0.299)) and tr.allclose(x[1], tr.tensor(1.0)) # ...in [0, 1], luma weights

def test_superpoint_max_keypoints_is_a_prefix():
    tr.manual_seed(0)
    video = VREVideo(np.random.default_rng(0).integers(0, 255, size=(1, 64, 128, 3), dtype=np.uint8), fps=30)
    superpoint_all = SuperPoint(name="superpoint", dependencies=[])
    superpoint_5 = SuperPoint(max_keypoints=5, name="superpoint", dependencies=[])
    superpoint_all.vre_setup(load_weights=False)
    superpoint_5.vre_setup(load_weights=False)
    superpoint_5.model.load_state_dict(superpoint_all.model.state_dict()) # same weights: only max_keypoints differs
    out_all, out_5 = superpoint_all.compute(video, [0]), superpoint_5.compute(video, [0])
    assert len(out_all.output[0]) > 5 and len(out_5.output[0]) == 5
    assert np.array_equal(out_5.extra[0]["keypoints_ij"], out_all.extra[0]["keypoints_ij"][0:5]) # the strongest 5
    assert np.array_equal(out_5.extra[0]["responses"], out_all.extra[0]["responses"][0:5])
    assert np.array_equal(out_5.output[0], out_all.output[0][0:5])

def test_superpoint_deterministic_and_batch_independent():
    tr.manual_seed(0)
    video = VREVideo(np.random.default_rng(0).integers(0, 255, size=(3, 64, 128, 3), dtype=np.uint8), fps=30)
    superpoint_repr = SuperPoint(name="superpoint", dependencies=[])
    superpoint_repr.vre_setup(load_weights=False)
    out_batch = superpoint_repr.compute(video, [0, 1, 2])
    out_again = superpoint_repr.compute(video, [0, 1, 2])
    out_one = superpoint_repr.compute(video, [1])
    assert all(np.array_equal(a["keypoints_ij"], b["keypoints_ij"]) for a, b in zip(out_batch.extra, out_again.extra))
    assert all(np.array_equal(a, b) for a, b in zip(out_batch.output, out_again.output)) # same input: same output
    assert np.array_equal(out_batch.extra[1]["keypoints_ij"], out_one.extra[0]["keypoints_ij"]) # not batch dependent
    assert np.allclose(out_batch.output[1], out_one.output[0], atol=1e-5)

def test_superpoint_no_keypoints():
    video = VREVideo(np.zeros((2, 64, 128, 3), dtype=np.uint8), fps=30)
    superpoint_repr = SuperPoint(detection_threshold=0.999, name="superpoint", dependencies=[])
    superpoint_repr.vre_setup(load_weights=False)
    out = superpoint_repr.compute(video, [0, 1])
    assert out.output[0].shape == (0, 256) # K == 0 keeps the shapes, so VRE's n_channels check holds
    assert out.extra[0]["keypoints_ij"].shape == (0, 2) and out.extra[0]["responses"].shape == (0, )
    assert np.array_equal(superpoint_repr.make_images(out), video[[0, 1]]) # nothing drawn on the frames
    assert superpoint_repr.resize(out, (32, 64)).extra[0]["keypoints_ij"].shape == (0, 2)

def test_superpoint_bad_args():
    with pytest.raises(ValueError):
        SuperPoint(max_keypoints=0, name="superpoint", dependencies=[])
    with pytest.raises(ValueError):
        SuperPoint(process_scale=0, name="superpoint", dependencies=[])
    with pytest.raises(ValueError):
        SuperPoint(detection_threshold=1, name="superpoint", dependencies=[]) # a probability: never above 1
    with pytest.raises(ValueError):
        SuperPoint(nms_radius=-1, name="superpoint", dependencies=[])
    with pytest.raises(ValueError):
        SuperPoint(remove_borders=-1, name="superpoint", dependencies=[])

def test_superpoint_net_state_dict():
    state_dict = {k: v for k, v in SuperPointNet().state_dict().items() if not k.endswith("num_batches_tracked")}
    assert len(state_dict) == 72 # 12 conv-relu-bn blocks: conv weight + bias, bn weight + bias + running mean + var
    assert state_dict["backbone.0.0.conv.weight"].shape == (64, 1, 3, 3) # grey input
    assert state_dict["backbone.3.1.bn.running_var"].shape == (128, )
    assert state_dict["detector.1.conv.weight"].shape == (65, 256, 1, 1) # 8x8 positions in a cell + 'no keypoint'
    assert state_dict["descriptor.1.conv.weight"].shape == (256, 256, 1, 1)
    SuperPointNet().load_state_dict(state_dict) # strict, as superpoint_v6_from_tf.pth: it has no num_batches_tracked

def test_superpoint_net_scores_layout():
    net = SuperPointNet().eval()
    logits = tr.full((1, 65, 2, 3), -20.0) # the detector's output for a 16x24 input: a 2x3 grid of 8x8 cells
    logits[0, 64] = 0 # every cell: 'no keypoint'...
    logits[0, 3 * 8 + 5, 1, 2] = 20 # ...except cell (1, 2): its pixel (3, 5)
    net.detector.forward = lambda features: logits
    with tr.no_grad():
        scores, descriptors = net(tr.rand(1, 1, 16, 24))
    assert scores.shape == (1, 16, 24) and descriptors.shape == (1, 256, 2, 3)
    assert scores[0, 8 * 1 + 3, 8 * 2 + 5] > 0.99 # pixel (11, 21) of the image
    assert scores.sum() < 1.01 # nothing anywhere else
    assert tr.allclose(descriptors.norm(dim=1), tr.tensor(1.0), atol=1e-5) # unit norm per cell

def test_simple_nms():
    scores = tr.zeros(1, 9, 9)
    scores[0, 2, 2], scores[0, 2, 4], scores[0, 7, 7] = 0.5, 0.9, 0.3
    nms = simple_nms(scores, radius=2)
    assert nms[0, 2, 4] == scores[0, 2, 4] and nms[0, 2, 2] == 0 # 2 px from a stronger one: suppressed
    assert nms[0, 7, 7] == scores[0, 7, 7] # 5 px from both: kept
    assert tr.equal(simple_nms(scores, radius=0), scores) # radius 0: every pixel is its own max

    chain = tr.zeros(1, 1, 10)
    chain[0, 0, 0], chain[0, 0, 3], chain[0, 0, 6] = 0.9, 0.8, 0.7
    expected = chain.clone()
    expected[0, 0, 3] = 0 # 0.8 is suppressed by 0.9...
    assert tr.equal(simple_nms(chain, radius=3), expected) # ...and 0.7, hidden only by 0.8, is back

def test_sample_descriptors():
    descriptors = F.normalize(tr.randn(4, 2, 3), dim=0) # (D, h, w): 2x3 cells = a 16x24 image
    keypoints_xy = tr.tensor([[8 * 2 + 3.5, 8 * 1 + 3.5], [3.5, 3.5]]) # the centers of cells (1, 2) and (0, 0)
    res = sample_descriptors(keypoints_xy, descriptors)
    assert res.shape == (2, 4)
    assert tr.allclose(res[0], descriptors[:, 1, 2], atol=1e-6) and tr.allclose(res[1], descriptors[:, 0, 0], atol=1e-6)
    between = sample_descriptors(tr.tensor([[7.5, 3.5]]), descriptors)[0] # x = 7.5: halfway between 2 cell centers
    assert tr.allclose(between, F.normalize(descriptors[:, 0, 0] + descriptors[:, 0, 1], dim=0), atol=1e-6)
    assert sample_descriptors(tr.zeros(0, 2), descriptors).shape == (0, 4) # no keypoints

if __name__ == "__main__":
    test_superpoint()
