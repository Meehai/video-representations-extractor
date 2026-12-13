import numpy as np
import pytest
import torch as tr
from vre_video import VREVideo
from vre.representations.build_representations import build_representation_from_cfg
from vre.representations.mixins import LearnedRepresentationMixin
from vre_repository import get_vre_repository
from vre_repository.object_recognition.yolo import YOLO
from vre_repository.object_recognition.yolo.yolo_impl import (
    YOLODetector, YOLO11, letterbox, make_anchors, non_max_suppression, load_ultralytics_checkpoint)

def test_yolo():
    tr.manual_seed(0)
    video = VREVideo(np.random.default_rng(0).integers(0, 255, size=(20, 64, 128, 3), dtype=np.uint8), fps=30)
    yolo = YOLO("yolo11n", conf=0.01, name="yolo", dependencies=[])
    yolo.vre_setup(load_weights=False)
    assert yolo.name == "yolo" and yolo.variant == "yolo11n"
    assert yolo.compress is True # default
    assert yolo.device == "cpu" # default from LearnedRepresentationMixin
    assert yolo.n_channels == 6

    out = yolo.compute(video, [0, 1])
    assert len(out.output) == 2 and out.output.dtype == object # one (K, 6) array per frame, K varies
    objects = out.output[0]
    assert len(objects) > 0 and objects.shape[1] == 6 and objects.dtype == np.float32, objects.shape
    assert out.extra == [{"frame_size": (64, 128)}] * 2
    assert (objects[:, 0:4] >= 0).all() and (objects[:, [0, 2]] <= 128).all() and (objects[:, [1, 3]] <= 64).all()
    assert (objects[:, 0] <= objects[:, 2]).all() and (objects[:, 1] <= objects[:, 3]).all() # x1 <= x2, y1 <= y2
    assert (np.diff(objects[:, 4]) <= 0).all() and (objects[:, 4] > 0.01).all() and (objects[:, 4] <= 1).all()
    assert np.array_equal(objects[:, 5], np.round(objects[:, 5])) and (objects[:, 5] >= 0).all() # class ids...
    assert (objects[:, 5] < 80).all() # ...of COCO's 80 classes

    out_images = yolo.make_images(out)
    assert out_images.shape == (2, 64, 128, 3) and out_images.dtype == np.uint8

    assert yolo.size(out) == (2, ) # (N, ?, 6) as ? == variable number of objects
    out_resized = yolo.resize(out, (32, 64))
    assert np.allclose(out_resized.output[0][:, 0:4], objects[:, 0:4] / 2, atol=1e-5) # boxes follow the frame size
    assert yolo.make_images(out_resized).shape == (2, 32, 64, 3)

    yolo.vre_free()
    assert yolo.setup_called is False and yolo.model is None

def test_yolo_from_cfg():
    cfg = {"type": "object-recognition/yolo", "dependencies": [], "parameters": {"variant": "yolo11s", "conf": 0.5}}
    yolo = build_representation_from_cfg(cfg, name="yolo", representation_types=get_vre_repository(), built_so_far=[],
                                         compute_defaults={}, learned_defaults={}, io_defaults={})
    assert isinstance(yolo, YOLO) and isinstance(yolo, LearnedRepresentationMixin)
    assert yolo.variant == "yolo11s" and yolo.conf == 0.5 # set...
    assert yolo.iou == 0.7 and yolo.max_det == 300 and yolo.imgsz == 640 # ...or ultralytics' predict defaults
    assert yolo.get_weights_paths("yolo11s") == ["object_recognition/yolo/weights/yolo11s.pt"]

def test_yolo_variants():
    assert [YOLO.get_weights_paths(f"yolo11{s}")[0] for s in "nsmlx"] == \
        [f"object_recognition/yolo/weights/yolo11{s}.pt" for s in "nsmlx"]
    assert [YOLO(f"yolo11{s}", name="yolo", dependencies=[]).classes for s in "nsmlx"] == \
        [YOLO("yolo11n", name="yolo", dependencies=[]).classes] * 5 # all COCO

def test_yolo_bad_args():
    with pytest.raises(ValueError):
        YOLO("yolo11xxl", name="yolo", dependencies=[]) # not a variant
    with pytest.raises(ValueError):
        YOLO.get_weights_paths("yolo11xxl")
    with pytest.raises(ValueError):
        YOLO("yolo11n", conf=1, name="yolo", dependencies=[]) # a probability: never above 1
    with pytest.raises(ValueError):
        YOLO("yolo11n", iou=1.5, name="yolo", dependencies=[])
    with pytest.raises(ValueError):
        YOLO("yolo11n", max_det=0, name="yolo", dependencies=[])
    with pytest.raises(ValueError):
        YOLO("yolo11n", imgsz=16, name="yolo", dependencies=[])

def test_yolo_deterministic():
    tr.manual_seed(0)
    video = VREVideo(np.random.default_rng(0).integers(0, 255, size=(3, 64, 128, 3), dtype=np.uint8), fps=30)
    yolo = YOLO("yolo11n", conf=0.01, name="yolo", dependencies=[])
    yolo.vre_setup(load_weights=False)
    out_batch, out_again = yolo.compute(video, [0, 1, 2]), yolo.compute(video, [0, 1, 2])
    assert all(np.array_equal(a, b) for a, b in zip(out_batch.output, out_again.output)) # same input: same output

def test_yolo_no_objects():
    video = VREVideo(np.zeros((2, 64, 128, 3), dtype=np.uint8), fps=30)
    yolo = YOLO("yolo11n", conf=0.999, name="yolo", dependencies=[])
    yolo.vre_setup(load_weights=False)
    out = yolo.compute(video, [0, 1])
    assert out.output[0].shape == (0, 6) and out.output[0].dtype == np.float32 # K == 0 keeps the shapes
    assert np.array_equal(yolo.make_images(out), video[[0, 1]]) # nothing drawn on the frames
    assert yolo.resize(out, (32, 64)).output[0].shape == (0, 6)

def test_yolo_detector_like_ultralytics():
    params = {s: sum(p.numel() for p in YOLODetector(YOLO11, s, nc=80).parameters()) for s in "nsmlx"}
    assert params == {"n": 2624080, "s": 9458752, "m": 20114688, "l": 25372160, "x": 56966176} # ultralytics' yolo11*
    state_dict = YOLODetector(YOLO11, "n", nc=80).state_dict()
    assert len(state_dict) == 499 # the keys of ultralytics' yolo11n.pt
    assert state_dict["model.0.conv.weight"].shape == (16, 3, 3, 3) # Conv(3, 64 * 0.25, 3, 2)
    assert state_dict["model.10.m.0.attn.qkv.conv.weight"].shape == (256, 128, 1, 1) # C2PSA, 2 heads
    assert state_dict["model.23.cv3.0.0.0.conv.weight"].shape == (64, 1, 3, 3) # Detect: depthwise class branch
    assert state_dict["model.23.cv3.2.2.weight"].shape == (80, 80, 1, 1) # 80 classes
    assert tr.equal(state_dict["model.23.dfl.conv.weight"].flatten(), tr.arange(16.0)) # fixed DFL bins
    assert YOLODetector(YOLO11, "n", nc=80).strides == [8, 16, 32] # P3, P4, P5
    assert "model.8.m.0.m.0.cv1.conv.weight" in YOLODetector(YOLO11, "m", nc=80).state_dict() # m/l/x: C3k blocks

def test_yolo_detector_forward():
    net = YOLODetector(YOLO11, "n", nc=3).eval()
    with tr.no_grad():
        boxes, scores = net(tr.rand(2, 3, 64, 96))
    assert boxes.shape == (2, 8 * 12 + 4 * 6 + 2 * 3, 4) # one box per cell of the 3 levels (strides 8, 16, 32)
    assert scores.shape == (2, 8 * 12 + 4 * 6 + 2 * 3, 3) and (scores >= 0).all() and (scores <= 1).all()

def test_make_anchors():
    feats = [tr.zeros(1, 4, 2, 3), tr.zeros(1, 4, 1, 2)] # 2x3 cells at stride 8, 1x2 at stride 16
    anchors, strides = make_anchors(feats, [8, 16])
    assert anchors.T.tolist() == [[0.5, 0.5], [1.5, 0.5], [2.5, 0.5], [0.5, 1.5], [1.5, 1.5], [2.5, 1.5], # (x, y)
                                  [0.5, 0.5], [1.5, 0.5]] # cell centers, in cells, row-major, level after level
    assert strides.tolist() == [[8, 8, 8, 8, 8, 8, 16, 16]]

def test_letterbox():
    x = tr.full((1, 3, 720, 1280), 50.0)
    y, ratio, (top, left) = letterbox(x, imgsz=640, stride=32)
    assert y.shape == (1, 3, 384, 640) and ratio == 0.5 # 360x640, padded to a multiple of 32
    assert (top, left) == (12, 0) # centered
    assert (y[:, :, 0:12] == 114).all() and (y[:, :, 372:] == 114).all() and (y[:, :, 12:372] == 50).all()

    y, ratio, (top, left) = letterbox(tr.zeros(1, 3, 349, 640), imgsz=640, stride=32)
    assert y.shape == (1, 3, 352, 640) and ratio == 1 and (top, left) == (1, 0) # 3 rows: 1 above, 2 below

    y, ratio, (top, left) = letterbox(tr.zeros(1, 3, 100, 50), imgsz=320, stride=32)
    assert y.shape == (1, 3, 320, 160) and ratio == 3.2 and (top, left) == (0, 0) # upscaled, 160 is 5 * 32

    x = tr.tensor([0.0, 1.0]).repeat(1, 3, 2, 1) # 2x2: columns 0 and 1. Downscaled 2x: their mean, 0.5...
    assert letterbox(x, imgsz=1, stride=1)[0].flatten().tolist() == [1, 1, 1] # ...rounded half up, as cv2 does

def test_non_max_suppression():
    boxes = tr.tensor([[0, 0, 10, 10], [1, 1, 10, 10], [0, 0, 10, 10], [50, 50, 60, 60], [20, 20, 30, 30]]).float()
    scores = tr.tensor([[0.9, 0.0], [0.8, 0.0], [0.0, 0.7], [0.1, 0.0], [0.6, 0.0]]) # (A, nc)
    objects = non_max_suppression(boxes, scores, conf=0.25, iou=0.7, max_det=300)
    assert objects[:, [0, 1, 2, 3, 5]].tolist() == [[0, 0, 10, 10, 0], # the best...
                                                    [0, 0, 10, 10, 1], # ...same box, other class: kept
                                                    [20, 20, 30, 30, 0]] # 2nd box: IoU 0.81 with the 1st, dropped
    assert tr.allclose(objects[:, 4], tr.tensor([0.9, 0.7, 0.6])) # best first
    assert len(non_max_suppression(boxes, scores, conf=0.25, iou=0.9, max_det=300)) == 4 # 0.81 < 0.9: kept
    assert len(non_max_suppression(boxes, scores, conf=0.05, iou=0.7, max_det=300)) == 4 # the 0.1 one too
    assert len(non_max_suppression(boxes, scores, conf=0.25, iou=0.7, max_det=2)) == 2 # the best 2
    assert non_max_suppression(boxes, scores, conf=0.95, iou=0.7, max_det=300).shape == (0, 6) # nothing

def test_load_ultralytics_checkpoint_refuses_other_pickles(tmp_path):
    tr.save({"weights": tr.zeros(2)}, path := tmp_path / "weights.pt")
    with pytest.raises(KeyError): # loads (plain tensors), but has no ultralytics 'model'
        load_ultralytics_checkpoint(path)
    tr.save({"model": np.zeros(2)}, path := tmp_path / "numpy.pt")
    with pytest.raises(ValueError): # numpy's pickled globals are refused: never unpickled
        load_ultralytics_checkpoint(path)
