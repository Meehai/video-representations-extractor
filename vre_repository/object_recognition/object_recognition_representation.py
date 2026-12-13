"""object_recognition_representation.py - boxes + score + class per detected object (e.g. YOLO)"""
from abc import ABC
import colorsys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from overrides import overrides
from vre import Representation
from vre.utils import ReprOut, MemoryData
from vre.representations.mixins import NpIORepresentationMixin
from vre_repository.vre_image_utils import image_resize_batch

class ObjectRecognitionRepresentation(NpIORepresentationMixin, Representation, ABC):
    """
    Detected objects, best first. For each frame i:
    - output[i]: (K, 6) float32, one row per object: x1, y1, x2, y2, score, class_id. The box corners are in pixels of
      frame_size, (0, 0) the frame's top-left corner, (w, h) its bottom-right one. score in [0, 1], descending.
      class_id indexes self.classes. K varies per frame, so output is an object array. Stored as npz/<frame>.npz.
    - extra[i]: 'frame_size' (h, w) the boxes are in. Stored as npz/<frame>_extra.npz.
    resize() scales the boxes to the new size. make_images() draws the boxes and their labels.
    """
    def __init__(self, classes: list[str], **kwargs):
        Representation.__init__(self, **kwargs)
        assert len(classes) > 0 and all(isinstance(c, str) for c in classes), classes
        self.classes = list(classes)

    @property
    @overrides
    def n_channels(self) -> int:
        return 6 # x1, y1, x2, y2, score, class_id

    @overrides
    def make_images(self, data: ReprOut) -> np.ndarray:
        assert data.extra is not None, f"[{self}] the frame size is in extra: nothing to draw without it"
        h, w = data.extra[0]["frame_size"]
        images = np.zeros((len(data.output), h, w, 3), dtype=np.uint8) if data.frames is None \
            else image_resize_batch(data.frames, h, w)
        return np.stack([self._draw_objects(image, objects) for image, objects in zip(images, data.output)])

    @overrides
    def resize(self, data: ReprOut, new_size: tuple[int, int]) -> ReprOut:
        assert data.extra is not None, f"[{self}] the frame size is in extra: cannot resize without it"
        output = np.empty(len(data.output), dtype=object) # K varies per frame
        for i, (objects, extra) in enumerate(zip(data.output, data.extra)):
            (h, w), (new_h, new_w) = extra["frame_size"], new_size
            output[i] = (objects * np.array([new_w / w, new_h / h, new_w / w, new_h / h, 1, 1])).astype(np.float32)
        extra = [{**e, "frame_size": tuple(new_size)} for e in data.extra]
        output_images = None if data.output_images is None else \
            image_resize_batch(data.output_images, *new_size, interpolation="nearest")
        return ReprOut(frames=data.frames, output=MemoryData(output), key=data.key, extra=extra,
                       output_images=output_images)

    def _draw_objects(self, image: np.ndarray, objects: np.ndarray) -> np.ndarray:
        """one frame's (K, 6) objects as boxes + 'class score' labels, colored by class, all on one PIL copy"""
        pil_image = Image.fromarray(image)
        draw = ImageDraw.Draw(pil_image)
        line_width, font = max(1, min(image.shape[0:2]) // 250), ImageFont.load_default(max(10, image.shape[0] // 40))
        for x1, y1, x2, y2, score, class_id in np.asarray(objects, dtype=np.float32).reshape(-1, 6)[::-1].tolist():
            color = _class_color(int(class_id)) # best last: drawn on top
            draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
            label = f"{self.classes[int(class_id)]} {score:.2f}"
            text_h = draw.textbbox((0, 0), label, font=font)[3]
            text_xy = (x1, y1 - text_h if y1 >= text_h else y1) # above the box, if it fits
            draw.rectangle(draw.textbbox(text_xy, label, font=font), fill=color)
            draw.text(text_xy, label, fill=(0, 0, 0), font=font)
        return np.array(pil_image)

def _class_color(class_id: int) -> tuple[int, int, int]:
    """a bright, deterministic color per class: hues spread by the golden ratio"""
    r, g, b = colorsys.hsv_to_rgb((class_id * 0.618033988749895) % 1, 0.75, 1.0)
    return round(r * 255), round(g * 255), round(b * 255)
