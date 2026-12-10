"""
SuperPoint with the real weights. The expected values come from rpautrat/SuperPoint's superpoint_pytorch.py (the model
the weights were converted for) on CPU, same weights and inputs (test/manual/superpoint/check_reference_parity.py):
VRE's port must reproduce them. SuperPoint is stored like SIFT, so the same matching code works on both.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
import pytest
from vre_video import VREVideo
from vre import VRE
from vre.utils import get_project_root
from vre_repository.descriptor.sift import SIFT
from vre_repository.descriptor.superpoint import SuperPoint

EXPECTED = { # case: (K, keypoints_ij[0:3], responses[0:3], descriptors[0, 0:4], keypoints_ij.mean(0), descriptors[:, 0:4].mean(0))
    "demo1": (1130, [[232.0, 445.0], [232.0, 123.0], [241.0, 493.0]], [0.68826574, 0.6017437, 0.54169738],
              [0.1219453, -0.09124681, 0.05022138, 0.02349843], [174.45398, 328.47433],
              [0.02223935, -0.01353527, 0.02933081, 0.02248522]),
    "demo2": (2976, [[769.0, 901.0], [668.0, 1192.0], [603.0, 820.0]], [0.74150217, 0.72313672, 0.69093060],
              [-0.04540844, -0.0425804, 0.01095678, 0.04602356], [616.90021, 688.22681],
              [0.0182811, -0.02112536, 0.0029688, 0.02241973]),
    "demo2_scale0.5": (996, [[458.5, 556.5], [572.5, 510.5], [494.5, 602.5]], [0.70943236, 0.70624477, 0.68040508],
                       [0.0279, -0.06002906, -0.05432608, 0.06718354], [611.3233, 707.48596],
                       [0.0173933, -0.03071262, -0.00402869, 0.0284823]),
}

@pytest.mark.parametrize("case", ["demo1", "demo2", "demo2_scale0.5"])
def test_i_superpoint_matches_reference(case: str):
    demo1 = np.array(Image.open(get_project_root() / "resources/demo1.jpg").convert("RGB"))[0:344] # 349 -> 8 * 43
    demo2 = np.array(Image.open(get_project_root() / "resources/demo2.jpg").convert("RGB")) # 960x1280
    image, process_scale = {"demo1": (demo1, 1.0), "demo2": (demo2, 1.0), "demo2_scale0.5": (demo2, 0.5)}[case]
    superpoint_repr = SuperPoint(process_scale=process_scale, name="superpoint", dependencies=[])
    superpoint_repr.vre_setup() # fetches the weights if needed
    out = superpoint_repr.compute(VREVideo(image[None], fps=1), [0])
    keypoints_ij, responses, descriptors = out.extra[0]["keypoints_ij"], out.extra[0]["responses"], out.output[0]

    exp_k, exp_top_ij, exp_top_responses, exp_descriptor, exp_mean_ij, exp_mean_descriptors = EXPECTED[case]
    assert len(keypoints_ij) == len(responses) == len(descriptors) == exp_k, len(keypoints_ij)
    assert np.array_equal(keypoints_ij[0:3], exp_top_ij), keypoints_ij[0:3] # frame pixels, strongest first
    assert np.allclose(responses[0:3], exp_top_responses, atol=1e-5), responses[0:3]
    assert np.allclose(descriptors[0, 0:4], exp_descriptor, atol=1e-5), descriptors[0, 0:4]
    assert np.allclose(keypoints_ij.mean(axis=0), exp_mean_ij, atol=1e-3), keypoints_ij.mean(axis=0) # all of them
    assert np.allclose(descriptors[:, 0:4].mean(axis=0), exp_mean_descriptors, atol=1e-5), descriptors[:, 0:4].mean(0)

@pytest.mark.parametrize("descriptor_type", [SIFT, SuperPoint])
def test_i_descriptors_match_a_shifted_frame(descriptor_type: type):
    demo2 = np.array(Image.open(get_project_root() / "resources/demo2.jpg").convert("RGB"))
    frames = np.stack([demo2[100:580, 100:740], demo2[113:593, 121:761]]) # 480x640, the 2nd one moved by (13, 21) px
    descriptor_repr = descriptor_type(max_keypoints=500, name="descriptor", dependencies=[])
    vre = VRE(video=VREVideo(frames, fps=1), representations=[descriptor_repr])
    vre.set_io_parameters(binary_format="npz", image_format="png", compress=True)
    vre.run(output_dir := Path(TemporaryDirectory().name))

    # the same consumer code for both: descriptors in npz/<frame>.npz, keypoints in npz/<frame>_extra.npz
    descriptors0 = np.load(output_dir / "descriptor/npz/0.npz")["arr_0"]
    descriptors1 = np.load(output_dir / "descriptor/npz/1.npz")["arr_0"]
    keypoints0_ij = np.load(output_dir / "descriptor/npz/0_extra.npz", allow_pickle=True)["arr_0"].item()["keypoints_ij"]
    keypoints1_ij = np.load(output_dir / "descriptor/npz/1_extra.npz", allow_pickle=True)["arr_0"].item()["keypoints_ij"]
    distances = (descriptors0 ** 2).sum(1)[:, None] + (descriptors1 ** 2).sum(1)[None] - 2 * descriptors0 @ descriptors1.T
    nn01, nn10 = distances.argmin(axis=1), distances.argmin(axis=0) # L2 nearest neighbours, both ways
    mutual = np.flatnonzero(nn10[nn01] == np.arange(len(descriptors0)))
    shifts = keypoints0_ij[mutual] - keypoints1_ij[nn01[mutual]] # frame 1 pixel (i, j) is frame 0 pixel (i + 13, j + 21)
    assert len(mutual) >= 200, len(mutual)
    assert np.allclose(np.median(shifts, axis=0), [13, 21], atol=0.5), np.median(shifts, axis=0)
    assert (np.abs(shifts - [13, 21]).max(axis=1) <= 1.5).mean() >= 0.85 # most mutual matches are the right pixel
    assert np.array(Image.open(output_dir / "descriptor/png/0.png")).shape == (480, 640, 3)

def test_i_superpoint_vre_run():
    demo1 = np.array(Image.open(get_project_root() / "resources/demo1.jpg").convert("RGB"))[0:344] # 344x640
    video = VREVideo(np.stack([demo1, demo1[:, ::-1], demo1[::-1]]), fps=1)
    superpoint_repr = SuperPoint(max_keypoints=100, name="superpoint", dependencies=[])
    superpoint_repr.set_compute_params(batch_size=2)
    vre = VRE(video=video, representations=[superpoint_repr])
    vre.set_io_parameters(binary_format="npz", image_format="png", compress=True, output_size=(172, 320))
    vre.run(output_dir := Path(TemporaryDirectory().name))

    superpoint_repr.vre_setup() # vre.run() frees the model when done
    out = [*superpoint_repr.compute(video, [0, 1]).extra, *superpoint_repr.compute(video, [2]).extra] # the run's batches
    descriptors = [*superpoint_repr.compute(video, [0, 1]).output, *superpoint_repr.compute(video, [2]).output]
    for i in range(3):
        stored_descriptors = superpoint_repr.load_from_disk(output_dir / f"superpoint/npz/{i}.npz")
        stored_extra = np.load(output_dir / f"superpoint/npz/{i}_extra.npz", allow_pickle=True)["arr_0"].item()
        assert stored_descriptors.shape == (100, 256) and np.array_equal(stored_descriptors, descriptors[i]) # as computed
        assert stored_extra["frame_size"] == (172, 320) # output_size: the keypoints follow it...
        assert np.allclose(stored_extra["keypoints_ij"], (out[i]["keypoints_ij"] + 0.5) / 2 - 0.5) # ...around pixel centers
        assert np.array_equal(stored_extra["responses"], out[i]["responses"]) # ...the rest is kept
    assert np.array(Image.open(output_dir / "superpoint/png/0.png")).shape == (172, 320, 3) # images follow it too
