import numpy as np
import pytest
from vre import ReprOut, MemoryData
from vre_repository.object_recognition.yolo import YOLO

def test_object_recognition_resize():
    yolo = YOLO("yolo11n", name="yolo", dependencies=[])
    objects = np.empty(2, dtype=object) # one (K, 6) array per frame
    objects[0] = np.array([[10, 20, 30, 40, 0.9, 2], [0, 0, 200, 100, 0.5, 0]], dtype=np.float32)
    objects[1] = np.zeros((0, 6), dtype=np.float32)
    out = ReprOut(frames=None, output=MemoryData(objects), extra=[{"frame_size": (100, 200)}] * 2, key=[0, 1])

    out_resized = yolo.resize(out, (50, 400)) # half the height, twice the width
    assert out_resized.output[0].dtype == np.float32
    assert np.allclose(out_resized.output[0], [[20, 10, 60, 20, 0.9, 2], [0, 0, 400, 50, 0.5, 0]]) # x * 2, y / 2
    assert out_resized.output[1].shape == (0, 6) # no objects: nothing to move
    assert [e["frame_size"] for e in out_resized.extra] == [(50, 400), (50, 400)]
    assert out.extra[0]["frame_size"] == (100, 200) and objects[0][0, 0] == 10 # the input is not modified
    assert np.allclose(yolo.resize(out_resized, (100, 200)).output[0], objects[0]) # and back

def test_object_recognition_make_images():
    yolo = YOLO("yolo11n", name="yolo", dependencies=[])
    frames = np.full((2, 100, 200, 3), 128, dtype=np.uint8) # grey frames, twice the boxes' frame size
    objects = np.empty(2, dtype=object)
    objects[0] = np.array([[10, 20, 60, 45, 0.9, 2]], dtype=np.float32)
    objects[1] = np.zeros((0, 6), dtype=np.float32)
    extra = [{"frame_size": (50, 100)}] * 2

    images = yolo.make_images(ReprOut(frames=frames, output=MemoryData(objects), extra=extra, key=[0, 1]))
    assert images.shape == (2, 50, 100, 3) and images.dtype == np.uint8 # at the boxes' frame size
    assert (images[0, 30, 10] != 128).any() and (images[0, 30, 60] != 128).any() # the box's left and right sides...
    assert (images[0, 30, 35] == 128).all() and (images[0, 48, 90] == 128).all() # ...not its inside nor outside
    assert (images[1] == 128).all() # no objects: just the frame
    assert (frames == 128).all() # the frames themselves are not drawn on

    images = yolo.make_images(ReprOut(frames=None, output=MemoryData(objects), extra=extra, key=[0, 1]))
    assert images.shape == (2, 50, 100, 3) # no frames: black background
    assert (images[0, 30, 10] != 0).any() and (images[0, 30, 35] == 0).all()

    with pytest.raises(AssertionError): # the frame size is in extra: without it there is nothing to draw on
        yolo.make_images(ReprOut(frames=frames, output=MemoryData(objects), key=[0, 1]))

def test_object_recognition_classes():
    yolo = YOLO("yolo11n", name="yolo", dependencies=[])
    assert yolo.n_channels == 6 # x1, y1, x2, y2, score, class_id
    assert len(yolo.classes) == 80 and yolo.classes[0] == "person" and yolo.classes[2] == "car" # COCO
    assert yolo.is_classification is True # class ids, not values: no normalization in readers
