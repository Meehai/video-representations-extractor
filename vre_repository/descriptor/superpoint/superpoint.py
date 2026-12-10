"""SuperPoint keypoints + descriptors (DeTone et al., 2018) in plain torch. Weights: rpautrat/SuperPoint, see README"""
import numpy as np
import torch as tr
from torch.nn import functional as F
from overrides import overrides

from vre_video import VREVideo
from vre.utils import MemoryData
from vre import ReprOut
from vre.representations.mixins import LearnedRepresentationMixin
from vre_repository.utils import fetch_weights
from vre_repository.descriptor import DescriptorRepresentation

from .superpoint_impl import SuperPointNet, CELL, DESCRIPTOR_DIM, simple_nms, sample_descriptors

GREY = (0.299, 0.587, 0.114) # RGB -> grey, as the reference model does it

class SuperPoint(DescriptorRepresentation, LearnedRepresentationMixin):
    """
    SuperPoint keypoints + 256-d unit-norm descriptors per frame, stored like SIFT (see DescriptorRepresentation).
    'responses' are the detector's probabilities. No angles, sizes or octaves: SuperPoint has none.
    - max_keypoints: keep only the strongest K (None = all above detection_threshold).
    - process_scale: the network sees the frame resized by this, each side rounded to a multiple of 8 (its cell).
      Keypoints are mapped back to the frame. < 1: faster, fewer and coarser keypoints.
    - detection_threshold, nms_radius and remove_borders (both in pixels at process scale): the reference's defaults.
    """
    def __init__(self, max_keypoints: int | None = None, process_scale: float = 1.0, detection_threshold: float = 0.005,
                 nms_radius: int = 4, remove_borders: int = 4, **kwargs):
        DescriptorRepresentation.__init__(self, **kwargs)
        LearnedRepresentationMixin.__init__(self)
        if max_keypoints is not None and max_keypoints < 1:
            raise ValueError(f"{max_keypoints=} must be >= 1, or None for all")
        if process_scale <= 0:
            raise ValueError(f"{process_scale=} must be > 0")
        if not 0 <= detection_threshold < 1:
            raise ValueError(f"{detection_threshold=} must be in [0, 1): scores are probabilities")
        if nms_radius < 0 or remove_borders < 0:
            raise ValueError(f"{nms_radius=} and {remove_borders=} must be >= 0")
        self.max_keypoints = max_keypoints
        self.process_scale = process_scale
        self.detection_threshold = detection_threshold
        self.nms_radius = nms_radius
        self.remove_borders = remove_borders
        self.model: SuperPointNet | None = None

    @property
    @overrides
    def n_channels(self) -> int:
        return DESCRIPTOR_DIM

    @overrides
    def compute(self, video: VREVideo, ixs: list[int], dep_data: list[ReprOut] | None = None) -> ReprOut:
        assert self.setup_called is True and self.model is not None, (self.setup_called, self.model is not None)
        frames = video[ixs]
        frame_size = frames.shape[1:3]
        with tr.inference_mode():
            x = self._preprocess(frames)
            scores, descriptors = self.model(x)
            scores = self._suppress(scores)
            keypoints = [self._keypoints(s, d, frame_size) for s, d in zip(scores, descriptors)]
        output = np.empty(len(ixs), dtype=object) # K varies per frame
        extra = []
        for i, (keypoints_ij, responses, frame_descriptors) in enumerate(keypoints):
            output[i] = frame_descriptors
            extra.append({"frame_size": frame_size, "keypoints_ij": keypoints_ij, "responses": responses})
        return ReprOut(frames=frames, output=MemoryData(output), extra=extra, key=ixs)

    @staticmethod
    @overrides
    def get_weights_paths(variant: str | None = None) -> list[str]:
        assert variant is None, variant
        return ["descriptor/superpoint/weights/superpoint_v6_from_tf.pth"]

    @overrides
    def vre_setup(self, load_weights: bool = True):
        assert self.setup_called is False
        self.model = SuperPointNet()
        if load_weights:
            path = fetch_weights(SuperPoint.get_weights_paths())[0]
            self.model.load_state_dict(tr.load(path, map_location="cpu"))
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

    def _process_size(self, frame_size: tuple[int, int]) -> tuple[int, int]:
        """(H, W) -> the (h, w) the network sees: process_scale * (H, W), each side rounded to a multiple of CELL"""
        return tuple(max(CELL, round(s * self.process_scale / CELL) * CELL) for s in frame_size)

    def _preprocess(self, frames: np.ndarray) -> tr.Tensor:
        """uint8 (B, H, W, 3) -> grey float (B, 1, h, w) in [0, 1], at the process size"""
        assert frames.ndim == 4 and frames.shape[-1] == 3 and frames.dtype == np.uint8, (frames.shape, frames.dtype)
        x = tr.from_numpy(frames).to(self.device).permute(0, 3, 1, 2).float() / 255
        x = (x * x.new_tensor(GREY).view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
        if (size := self._process_size(frames.shape[1:3])) != frames.shape[1:3]:
            x = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)
        return x

    def _suppress(self, scores: tr.Tensor) -> tr.Tensor:
        """(B, h, w) -> non-maxima (nms_radius) set to 0, the remove_borders wide border to -1, as the reference"""
        scores = simple_nms(scores, self.nms_radius)
        if (border := self.remove_borders) > 0:
            scores[:, :border] = -1
            scores[:, -border:] = -1
            scores[:, :, :border] = -1
            scores[:, :, -border:] = -1
        return scores

    def _keypoints(self, scores: tr.Tensor, descriptors: tr.Tensor,
                   frame_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        One frame's (h, w) scores + (D, h/CELL, w/CELL) dense descriptors -> keypoints_ij (K, 2) in frame pixels,
        responses (K, ) and descriptors (K, D), strongest first (ties: row-major).
        """
        ij = tr.nonzero(scores > self.detection_threshold) # (K, 2), row-major
        responses = scores[ij[:, 0], ij[:, 1]]
        order = tr.sort(responses, descending=True, stable=True).indices[0:self.max_keypoints]
        ij, responses = ij[order], responses[order]
        keypoint_descriptors = sample_descriptors(ij.flip(1).float(), descriptors) # sampled at process scale, (x, y)
        scale = ij.new_tensor([frame_size[0] / scores.shape[0], frame_size[1] / scores.shape[1]], dtype=tr.float32)
        keypoints_ij = (ij.float() + 0.5) * scale - 0.5 # process -> frame pixels, around pixel centers
        return keypoints_ij.cpu().numpy(), responses.cpu().numpy(), keypoint_descriptors.cpu().numpy()
