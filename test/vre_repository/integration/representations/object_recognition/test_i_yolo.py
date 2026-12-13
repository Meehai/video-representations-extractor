"""
YOLO with the real weights. The expected values are ultralytics' own: YOLO("yolo11n.pt").predict(frame) on CPU, same
checkpoint, defaults (test/manual/yolo/check_reference_parity.py): VRE's port must give the same objects.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
import pytest
from vre_video import VREVideo
from vre import VRE
from vre.utils import get_project_root
from vre_repository.object_recognition.yolo import YOLO

EXPECTED = { # case: (classes, objects[0:3], objects.mean(0)), objects: (K, 6) x1, y1, x2, y2, score, class_id
    "demo1": ([4, 4], # airplane
              [[8.1323, 106.2807, 633.6058, 289.0554, 0.8951, 4], [46.5264, 249.5498, 145.7108, 274.4243, 0.3338, 4]],
              [27.3294, 177.9152, 389.6583, 281.7399, 0.6144, 4]),
    "demo2": ([63, 66, 41, 64, 62, 62, 41, 39, 41, 73], # laptop, keyboard, cup, mouse, tv, tv, cup, bottle, cup, book
              [[56.9511, 404.1144, 355.2507, 660.1944, 0.9257, 63], [327.9389, 556.8478, 720.5498, 749.3375, 0.9025, 66],
               [1127.7052, 755.6684, 1250.5931, 887.9509, 0.8928, 41]],
              [661.4548, 531.4646, 881.4831, 712.6673, 0.7483, 55.2]),
}

@pytest.mark.parametrize("case", ["demo1", "demo2"])
def test_i_yolo_matches_ultralytics(case: str):
    frame = np.array(Image.open(get_project_root() / f"resources/{case}.jpg").convert("RGB")) # 349x640, 960x1280
    yolo = YOLO("yolo11n", name="yolo", dependencies=[])
    yolo.vre_setup() # fetches the weights if needed
    objects = yolo.compute(VREVideo(frame[None], fps=1), [0]).output[0]

    exp_classes, exp_top, exp_mean = EXPECTED[case]
    assert objects[:, 5].astype(int).tolist() == exp_classes, objects[:, 5] # same objects, same order (best first)
    assert np.allclose(objects[0:3, 0:4], np.array(exp_top)[:, 0:4], atol=1e-2), objects[0:3] # boxes: frame pixels
    assert np.allclose(objects[0:3, 4], np.array(exp_top)[:, 4], atol=1e-3), objects[0:3, 4]
    assert np.allclose(objects.mean(axis=0), exp_mean, atol=1e-2), objects.mean(axis=0) # all of them

def test_i_yolo_batch_independent():
    demo1 = np.array(Image.open(get_project_root() / "resources/demo1.jpg").convert("RGB"))
    video = VREVideo(np.stack([demo1, demo1[:, ::-1]]), fps=1)
    yolo = YOLO("yolo11n", name="yolo", dependencies=[])
    yolo.vre_setup()
    out_batch, out_one = yolo.compute(video, [0, 1]), yolo.compute(video, [1])
    assert len(out_batch.output[1]) == len(out_one.output[0]) > 0
    assert np.allclose(out_batch.output[1], out_one.output[0], atol=1e-3)
    assert np.allclose(out_batch.output[1][0, [0, 2]], 640 - out_batch.output[0][0, [2, 0]], atol=2) # mirrored best

def test_i_yolo_vre_run():
    demo2 = np.array(Image.open(get_project_root() / "resources/demo2.jpg").convert("RGB")) # 960x1280
    video = VREVideo(np.stack([demo2, demo2[:, ::-1], demo2[::-1]]), fps=1)
    yolo = YOLO("yolo11n", name="yolo", dependencies=[])
    yolo.set_compute_params(batch_size=2)
    vre = VRE(video=video, representations=[yolo])
    vre.set_io_parameters(binary_format="npz", image_format="png", compress=True, output_size=(480, 320))
    vre.run(output_dir := Path(TemporaryDirectory().name))

    yolo.vre_setup() # vre.run() frees the model when done
    objects = [*yolo.compute(video, [0, 1]).output, *yolo.compute(video, [2]).output] # the run's batches
    for i in range(3):
        stored = yolo.load_from_disk(output_dir / f"yolo/npz/{i}.npz")
        stored_extra = np.load(output_dir / f"yolo/npz/{i}_extra.npz", allow_pickle=True)["arr_0"].item()
        assert stored.shape == objects[i].shape and stored.dtype == np.float32 and len(stored) > 0
        assert stored_extra["frame_size"] == (480, 320) # output_size: the boxes follow it...
        assert np.allclose(stored[:, 0:4], objects[i][:, 0:4] * [0.25, 0.5, 0.25, 0.5]) # ...x / 4, y / 2
        assert np.array_equal(stored[:, 4:6], objects[i][:, 4:6]) # ...scores and classes are kept
    assert np.array(Image.open(output_dir / "yolo/png/0.png")).shape == (480, 320, 3) # images follow it too
