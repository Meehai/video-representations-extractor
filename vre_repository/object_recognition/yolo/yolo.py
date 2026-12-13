"""YOLO object detection in plain torch: ultralytics' checkpoints as-is, no ultralytics dependency. See README"""
import numpy as np
import torch as tr
from overrides import overrides

from vre_video import VREVideo
from vre.utils import MemoryData
from vre import ReprOut
from vre.representations.mixins import LearnedRepresentationMixin
from vre_repository.utils import fetch_weights
from vre_repository.object_recognition import ObjectRecognitionRepresentation

from .yolo_impl import YOLODetector, YOLO11, COCO_CLASSES, letterbox, non_max_suppression, load_ultralytics_checkpoint

VARIANTS = {f"yolo11{scale}": (YOLO11, scale, COCO_CLASSES) for scale in "nsmlx"} # variant: (arch, scale, classes)

class YOLO(ObjectRecognitionRepresentation, LearnedRepresentationMixin):
    """
    YOLO detections per frame, stored as ObjectRecognitionRepresentation (boxes in frame pixels, score, class id).
    Defaults are ultralytics' predict defaults: same checkpoint and parameters, same detections.
    - variant: the checkpoint: yolo11n, yolo11s, yolo11m, yolo11l, yolo11x (fast -> accurate). COCO's 80 classes.
    - conf: keep the objects scoring above this.
    - iou: NMS threshold: of 2 boxes of the same class overlapping more than this, keep the best one.
    - max_det: at most this many objects per frame.
    - imgsz: the network sees the frame resized so its longest side is imgsz (aspect ratio kept), then padded to a
      multiple of 32. Boxes are mapped back to the frame.
    """
    def __init__(self, variant: str, conf: float = 0.25, iou: float = 0.7, max_det: int = 300, imgsz: int = 640,
                 **kwargs):
        if variant not in VARIANTS:
            raise ValueError(f"{variant=} must be one of {list(VARIANTS)}")
        ObjectRecognitionRepresentation.__init__(self, classes=VARIANTS[variant][2], **kwargs)
        LearnedRepresentationMixin.__init__(self)
        if not 0 <= conf < 1:
            raise ValueError(f"{conf=} must be in [0, 1): scores are probabilities")
        if not 0 <= iou <= 1:
            raise ValueError(f"{iou=} must be in [0, 1]")
        if max_det < 1:
            raise ValueError(f"{max_det=} must be >= 1")
        if imgsz < 32:
            raise ValueError(f"{imgsz=} must be >= 32")
        self.variant = variant
        self.conf = conf
        self.iou = iou
        self.max_det = max_det
        self.imgsz = imgsz
        self.model: YOLODetector | None = None

    @overrides
    def compute(self, video: VREVideo, ixs: list[int], dep_data: list[ReprOut] | None = None) -> ReprOut:
        assert self.setup_called is True and self.model is not None, (self.setup_called, self.model is not None)
        frames = video[ixs]
        assert frames.ndim == 4 and frames.shape[-1] == 3 and frames.dtype == np.uint8, (frames.shape, frames.dtype)
        frame_size = frames.shape[1:3]
        with tr.inference_mode():
            x = tr.from_numpy(frames).to(self.device).permute(0, 3, 1, 2).float()
            x, ratio, (top, left) = letterbox(x, self.imgsz, stride=max(self.model.strides))
            boxes, scores = self.model(x / 255)
            objects = [non_max_suppression(b, s, self.conf, self.iou, self.max_det) for b, s in zip(boxes, scores)]
        output = np.empty(len(ixs), dtype=object) # K varies per frame
        for i, frame_objects in enumerate(objects):
            frame_objects = frame_objects.cpu().numpy()
            frame_objects[:, 0:4] = (frame_objects[:, 0:4] - [left, top, left, top]) / ratio # input -> frame pixels
            frame_objects[:, 0:4] = frame_objects[:, 0:4].clip(0, [frame_size[1], frame_size[0]] * 2) # in the frame
            output[i] = frame_objects
        return ReprOut(frames=frames, output=MemoryData(output), extra=[{"frame_size": frame_size} for _ in ixs],
                       key=ixs)

    @staticmethod
    @overrides
    def get_weights_paths(variant: str | None = None) -> list[str]:
        if variant not in VARIANTS:
            raise ValueError(f"{variant=} must be one of {list(VARIANTS)}")
        return [f"object_recognition/yolo/weights/{variant}.pt"]

    @overrides
    def vre_setup(self, load_weights: bool = True):
        assert self.setup_called is False
        arch, scale, classes = VARIANTS[self.variant]
        self.model = YOLODetector(arch, scale, nc=len(classes))
        if load_weights:
            state_dict, checkpoint_classes = load_ultralytics_checkpoint(fetch_weights(self.get_weights_paths(
                self.variant))[0])
            if checkpoint_classes != list(classes):
                raise ValueError(f"[{self}] the checkpoint's classes are not {self.variant}'s: {checkpoint_classes}")
            self.model.load_state_dict(state_dict)
        self.model = self.model.eval().to(self.device)
        self.setup_called = True

    @overrides
    def vre_free(self):
        assert self.setup_called is True and self.model is not None, (self.setup_called, self.model is not None)
        if str(self.device).startswith("cuda"):
            self.model.to("cpu")
            tr.cuda.empty_cache()
        self.model = None
        self.setup_called = False
