#!/usr/bin/env python3
"""
Parity of VRE's `object-recognition/yolo` against ultralytics itself (the reference), same checkpoints, same frames.
Per variant, case and device it prints:
- net: both networks on the same input (ultralytics' letterbox): max |diff| of the boxes (px) and class scores.
- input: max |diff| of the letterboxed inputs, in [0, 255] (ultralytics resizes uint8 with cv2, VRE floats with torch).
- e2e: ultralytics' predict() vs VRE's compute() with the default parameters: number of objects each, how many match
  (same class, IoU > 0.5), whether both are in the same order (classes, best first), max |diff| of the boxes (px) and
  scores over the matched objects.
Then ultralytics' objects on cpu with yolo11n: the values
test/vre_repository/integration/representations/object_recognition/test_i_yolo.py expects from VRE.
Needs ultralytics, which VRE does not depend on: install it apart and put it on the path, e.g.
  pip install --no-deps --target /tmp/ultralytics ultralytics==8.3.229 opencv-python-headless
  PYTHONPATH=/tmp/ultralytics python check_reference_parity.py [yolo11n yolo11s ...]
Not a CI test.
"""
import sys
import numpy as np
import torch as tr
from torchvision.ops import box_iou
from PIL import Image
from ultralytics import YOLO as UltralyticsYOLO # pylint: disable=import-error
from ultralytics.data.augment import LetterBox # pylint: disable=import-error
from vre_video import VREVideo
from vre.utils import get_project_root
from vre_repository.object_recognition.yolo import YOLO
from vre_repository.object_recognition.yolo.yolo_impl import letterbox
from vre_repository.utils import fetch_weights

def frames() -> dict[str, np.ndarray]:
    """the cases: name -> (H, W, 3) uint8 RGB"""
    demo1 = np.array(Image.open(get_project_root() / "resources/demo1.jpg").convert("RGB"))
    demo2 = np.array(Image.open(get_project_root() / "resources/demo2.jpg").convert("RGB"))
    video = VREVideo(get_project_root() / "resources/test_video.mp4")
    return {"demo1": demo1, "demo2": demo2, "video_1000": video[1000], "video_5000": video[5000]}

def check_one(variant: str, device: str, cases: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """prints the diffs of one variant on one device, returns ultralytics' objects per case"""
    path = fetch_weights(YOLO.get_weights_paths(variant))[0]
    reference = UltralyticsYOLO(str(path))
    reference_net = UltralyticsYOLO(str(path)).model.float().eval().to(device) # unfused, fp32
    yolo = YOLO(variant, name="yolo", dependencies=[])
    yolo.device = device
    yolo.vre_setup()
    res = {}
    for name, frame in cases.items():
        ref_input = LetterBox(640, auto=True, stride=32)(image=frame) # uint8, as predict() makes it
        x = tr.from_numpy(ref_input).permute(2, 0, 1)[None].float().to(device)
        vre_input = letterbox(tr.from_numpy(frame.copy()).permute(2, 0, 1)[None].float().to(device), 640, 32)[0]
        with tr.inference_mode():
            ref_out = reference_net(x / 255)[0][0] # (4 + nc, A): xywh, scores
            boxes, scores = yolo.model(x / 255)
        ref_xyxy = tr.cat((ref_out[0:2] - ref_out[2:4] / 2, ref_out[0:2] + ref_out[2:4] / 2)).T
        net_box_diff = (ref_xyxy - boxes[0]).abs().max().item()
        net_score_diff = (ref_out[4:].T - scores[0]).abs().max().item()
        input_diff = (vre_input - x).abs().max().item() if vre_input.shape == x.shape else f"shape {vre_input.shape}"

        ref_objects = reference.predict(frame[..., ::-1].copy(), device=device, verbose=False)[0].boxes.data.cpu()
        objects = yolo.compute(VREVideo(frame[None], fps=1), [0]).output[0]
        same_order = len(ref_objects) == len(objects) and np.array_equal(ref_objects[:, 5].numpy(), objects[:, 5])
        # each reference object <-> the VRE object of its class it overlaps most (IoU > 0.5): near-tied scores swap
        ious = box_iou(ref_objects[:, 0:4], tr.from_numpy(objects[:, 0:4])) * \
            (ref_objects[:, 5:6] == tr.from_numpy(objects[:, 5])[None])
        pairs = [(i, ious[i].argmax().item()) for i in range(len(ref_objects)) if len(objects) and ious[i].max() > 0.5]
        box_diff = max([np.abs(ref_objects[i, 0:4].numpy() - objects[j, 0:4]).max() for i, j in pairs], default=0)
        score_diff = max([abs(ref_objects[i, 4].item() - objects[j, 4]) for i, j in pairs], default=0)
        print(f"[{variant} {device} {name} {frame.shape[0:2]}] net: boxes {net_box_diff:.2e} scores "
              f"{net_score_diff:.2e} | input: {input_diff} | e2e: K {len(ref_objects)} vs {len(objects)}, matched "
              f"{len(pairs)}, same order {same_order}, boxes {box_diff:.2e}px, scores {score_diff:.2e}")
        res[name] = ref_objects.numpy()
    yolo.vre_free()
    return res

def main():
    """main fn"""
    variants = sys.argv[1:] if len(sys.argv) > 1 else ["yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"]
    devices = ["cpu", "cuda"] if tr.cuda.is_available() else ["cpu"]
    cases = frames()
    expected = {}
    for variant in variants:
        for device in devices:
            res = check_one(variant, device, cases)
            if variant == "yolo11n" and device == "cpu":
                expected = res
    np.set_printoptions(precision=4, suppress=True, linewidth=120)
    for name, objects in expected.items():
        print(f"{name}: K={len(objects)}, classes {objects[:, 5].astype(int).tolist()}\n{objects[0:3]}")

if __name__ == "__main__":
    main()
