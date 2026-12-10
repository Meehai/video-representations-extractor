"""descriptor_representation.py - keypoints + one descriptor per keypoint (e.g. SIFT, SuperPoint)"""
from abc import ABC
import numpy as np
from PIL import Image, ImageDraw
from overrides import overrides
from vre import Representation
from vre.utils import ReprOut
from vre.representations.mixins import NpIORepresentationMixin
from vre_repository.vre_image_utils import image_resize_batch

class DescriptorRepresentation(NpIORepresentationMixin, Representation, ABC):
    """
    Keypoints + one descriptor per keypoint, strongest first. For each frame i:
    - output[i]: (K, n_channels) float32 descriptors. K varies per frame, so output is an object array.
      Stored as npz/<frame>.npz.
    - extra[i]: 'frame_size' (h, w) the keypoints are in, 'keypoints_ij' (K, 2) float32 (row, col) in pixels (pixel
      centers at integers), 'responses' (K, ) float32 (detector strength, descending), plus the representation's own
      keys. Stored as npz/<frame>_extra.npz.
    resize() moves the keypoints to the new size and keeps the descriptors. make_images() draws the keypoints.
    """
    @overrides
    def make_images(self, data: ReprOut) -> np.ndarray:
        assert data.extra is not None, f"[{self}] the keypoints are in extra: nothing to draw without it"
        h, w = data.extra[0]["frame_size"]
        images = np.zeros((len(data.output), h, w, 3), dtype=np.uint8) if data.frames is None \
            else image_resize_batch(data.frames, h, w)
        radius = max(1, min(h, w) // 100)
        return np.stack([_draw_keypoints(image, extra["keypoints_ij"], radius)
                         for image, extra in zip(images, data.extra)])

    @overrides
    def resize(self, data: ReprOut, new_size: tuple[int, int]) -> ReprOut:
        assert data.extra is not None, f"[{self}] the keypoints are in extra: nothing to resize without it"
        extra = [_resize_extra(e, tuple(new_size)) for e in data.extra]
        output_images = None if data.output_images is None else \
            image_resize_batch(data.output_images, *new_size, interpolation="nearest")
        return ReprOut(frames=data.frames, output=data.output, key=data.key, extra=extra, output_images=output_images)

def _resize_extra(extra: dict, new_size: tuple[int, int]) -> dict:
    """one frame's extra at new_size: keypoints scaled around pixel centers, the other keys kept as they are"""
    if tuple(extra["frame_size"]) == new_size:
        return extra
    scale = np.array(new_size, dtype=np.float32) / np.array(extra["frame_size"], dtype=np.float32)
    keypoints_ij = np.asarray(extra["keypoints_ij"], dtype=np.float32).reshape(-1, 2)
    return {**extra, "frame_size": new_size, "keypoints_ij": (keypoints_ij + 0.5) * scale - 0.5}

def _draw_keypoints(image: np.ndarray, keypoints_ij: np.ndarray, radius: int) -> np.ndarray:
    """a filled blue disk per keypoint, all drawn on one PIL copy of the image"""
    pil_image = Image.fromarray(image)
    draw = ImageDraw.Draw(pil_image)
    for i, j in np.asarray(keypoints_ij, dtype=np.float32).reshape(-1, 2).tolist():
        draw.ellipse((j - radius, i - radius, j + radius, i + radius), fill=(0, 0, 255))
    return np.array(pil_image)
