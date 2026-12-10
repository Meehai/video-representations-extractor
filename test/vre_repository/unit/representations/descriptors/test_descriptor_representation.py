import numpy as np
import pytest
from vre import ReprOut, MemoryData
from vre_repository.descriptor.sift import SIFT
from vre_repository.descriptor.superpoint import SuperPoint

@pytest.mark.parametrize("descriptor_type", [SIFT, SuperPoint])
def test_descriptor_resize(descriptor_type: type):
    descriptor_repr = descriptor_type(name="descriptor", dependencies=[])
    descriptors = np.empty(1, dtype=object) # one (K, D) array per frame
    descriptors[0] = np.random.rand(2, descriptor_repr.n_channels).astype(np.float32)
    extra = {"frame_size": (4, 6), "keypoints_ij": np.array([[0, 0], [3, 5]], np.float32),
             "responses": np.array([0.9, 0.1], np.float32), "angles": np.array([10, 20], np.float32)}
    out = ReprOut(frames=None, output=MemoryData(descriptors), extra=[extra], key=[0])

    out_resized = descriptor_repr.resize(out, (8, 12))
    assert out_resized.extra[0]["frame_size"] == (8, 12)
    assert np.allclose(out_resized.extra[0]["keypoints_ij"], [[0.5, 0.5], [6.5, 10.5]]) # x2 around pixel centers
    assert out_resized.output[0] is descriptors[0] # descriptors are not resized
    assert np.array_equal(out_resized.extra[0]["responses"], extra["responses"]) # nor any other key
    assert np.array_equal(out_resized.extra[0]["angles"], extra["angles"])
    assert out.extra[0]["frame_size"] == (4, 6) # the input is not modified
    assert np.allclose(descriptor_repr.resize(out_resized, (4, 6)).extra[0]["keypoints_ij"], extra["keypoints_ij"])
    assert np.array_equal(descriptor_repr.resize(out, [4, 6]).extra[0]["keypoints_ij"], extra["keypoints_ij"]) # same

def test_descriptor_resize_keypoints_as_pairs():
    descriptors = np.empty(1, dtype=object)
    descriptors[0] = np.zeros((2, 128), np.float32)
    extra = {"frame_size": (4, 6), "keypoints_ij": [(0.0, 0.0), (3.0, 5.0)], "responses": [0.9, 0.1]}
    out_resized = SIFT(name="sift", dependencies=[]).resize(ReprOut(frames=None, output=MemoryData(descriptors),
                                                                    extra=[extra], key=[0]), (8, 12))
    assert np.allclose(out_resized.extra[0]["keypoints_ij"], [[0.5, 0.5], [6.5, 10.5]]) # a list of (i, j) works too

@pytest.mark.parametrize("descriptor_type", [SIFT, SuperPoint])
def test_descriptor_make_images(descriptor_type: type):
    descriptor_repr = descriptor_type(name="descriptor", dependencies=[])
    frames = np.full((2, 100, 200, 3), 255, dtype=np.uint8) # white frames, twice the keypoints' frame size
    descriptors = np.empty(2, dtype=object)
    descriptors[0] = np.zeros((1, descriptor_repr.n_channels), np.float32)
    descriptors[1] = np.zeros((0, descriptor_repr.n_channels), np.float32)
    extra = [{"frame_size": (50, 100), "keypoints_ij": np.array([[10, 20]], np.float32), "responses": np.ones(1)},
             {"frame_size": (50, 100), "keypoints_ij": np.zeros((0, 2), np.float32), "responses": np.zeros(0)}]

    images = descriptor_repr.make_images(ReprOut(frames=frames, output=MemoryData(descriptors), extra=extra, key=[0, 1]))
    assert images.shape == (2, 50, 100, 3) and images.dtype == np.uint8 # at the keypoints' frame size
    assert images[0, 10, 20].tolist() == [0, 0, 255] # a blue disk at the keypoint...
    assert images[0, 0, 0].tolist() == [255, 255, 255] # ...on top of the frame
    assert (images[1] == 255).all() # no keypoints: just the frame
    assert (frames == 255).all() # the frames themselves are not drawn on

    images = descriptor_repr.make_images(ReprOut(frames=None, output=MemoryData(descriptors), extra=extra, key=[0, 1]))
    assert images.shape == (2, 50, 100, 3) # no frames: black background
    assert images[0, 10, 20].tolist() == [0, 0, 255] and images[0, 0, 0].tolist() == [0, 0, 0]

    with pytest.raises(AssertionError): # the keypoints are in extra: without it there is nothing to draw
        descriptor_repr.make_images(ReprOut(frames=frames, output=MemoryData(descriptors), key=[0, 1]))
