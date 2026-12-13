"""Depth Anything V2 (relative or metric depth) in plain torch: the authors' checkpoints as-is. See README.md"""
import numpy as np
import torch as tr
from torch.nn import functional as F
from overrides import overrides

from vre_video import VREVideo
from vre.utils import MemoryData
from vre import ReprOut
from vre.representations.mixins import LearnedRepresentationMixin
from vre_repository.utils import fetch_weights
from vre_repository.depth import DepthRepresentation

from .depth_anything_v2_impl import DepthAnythingV2Model, PATCH_SIZE

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VARIANTS = { # variant: (encoder, max_depth). max_depth=None: relative depth, else metric (meters)
    "vits": ("vits", None),
    "vitb": ("vitb", None),
    "vitl": ("vitl", None),
    "metric_hypersim_vits": ("vits", 20),
    "metric_hypersim_vitb": ("vitb", 20),
    "metric_hypersim_vitl": ("vitl", 20),
    "metric_vkitti_vits": ("vits", 80),
    "metric_vkitti_vitb": ("vitb", 80),
    "metric_vkitti_vitl": ("vitl", 80),
}

class DepthAnythingV2(DepthRepresentation, LearnedRepresentationMixin):
    """
    Depth Anything V2 depth per frame, at the network's resolution (output_size resizes it). Bigger is farther.
    - variant: the checkpoint (vits, vitb, vitl: small, base, large).
      - vits, vitb, vitl: relative depth. The network gives disparity, stored like depth/dpt:
        (1 / disparity).clip(0, 1).
      - metric_hypersim_vit{s,b,l} (indoor, up to 20m), metric_vkitti_vit{s,b,l} (outdoor, up to 80m): meters.
    - input_size: the frame's short side is resized to this, the aspect ratio is kept, and both sides are rounded to
      multiples of 14 (the patch size). 518 is what the models were trained at and upstream's default.
    """
    def __init__(self, variant: str, input_size: int = 518, **kwargs):
        if variant not in VARIANTS:
            raise ValueError(f"{variant=} must be one of {list(VARIANTS)}")
        if input_size < PATCH_SIZE:
            raise ValueError(f"{input_size=} must be >= {PATCH_SIZE} (the patch size)")
        max_depth = VARIANTS[variant][1]
        DepthRepresentation.__init__(self, min_depth=0, max_depth=1 if max_depth is None else max_depth, **kwargs)
        LearnedRepresentationMixin.__init__(self)
        self.variant = variant
        self.input_size = input_size
        self.model: DepthAnythingV2Model | None = None

    @overrides
    def compute(self, video: VREVideo, ixs: list[int], dep_data: list[ReprOut] | None = None) -> ReprOut:
        assert self.setup_called is True and self.model is not None, (self.setup_called, self.model is not None)
        frames = video[ixs]
        with tr.inference_mode():
            y = self.model(self._preprocess(frames))
            if self.model.max_depth is None: # disparity (0 at the sky) -> depth/dpt's convention
                y = (1 / y).clip(0, 1)
        return ReprOut(frames=frames, output=MemoryData(y.cpu().numpy()[..., None]), key=ixs)

    @staticmethod
    @overrides
    def get_weights_paths(variant: str | None = None) -> list[str]:
        if variant not in VARIANTS:
            raise ValueError(f"{variant=} must be one of {list(VARIANTS)}")
        return [f"depth/depth_anything_v2/weights/depth_anything_v2_{variant}.pth"]

    @overrides
    def vre_setup(self, load_weights: bool = True):
        assert self.setup_called is False
        self.model = DepthAnythingV2Model(*VARIANTS[self.variant])
        if load_weights:
            path = fetch_weights(self.get_weights_paths(self.variant))[0]
            self.model.load_state_dict(tr.load(path, map_location="cpu", weights_only=True))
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

    def _preprocess(self, frames: np.ndarray) -> tr.Tensor:
        """uint8 (B, H, W, 3) -> ImageNet-normalized float (B, 3, h, w), (h, w) = get_size(H, W, input_size)"""
        assert frames.ndim == 4 and frames.shape[-1] == 3 and frames.dtype == np.uint8, (frames.shape, frames.dtype)
        x = tr.from_numpy(frames).to(self.device).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=get_size(*frames.shape[1:3], self.input_size), mode="bicubic", align_corners=False)
        mean = tr.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        std = tr.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        return (x - mean) / std

def get_size(height: int, width: int, input_size: int) -> tuple[int, int]:
    """
    The network's (h, w) for a (height, width) frame, as upstream's Resize(keep_aspect_ratio=True,
    ensure_multiple_of=14, resize_method='lower_bound'): scaled so the short side is input_size, then each side rounded
    to a multiple of 14, rounded up instead if that went below input_size.
    """
    assert height > 0 and width > 0 and input_size >= PATCH_SIZE, (height, width, input_size)
    scale = max(input_size / height, input_size / width)
    res = []
    for side in (height * scale, width * scale):
        rounded = round(side / PATCH_SIZE) * PATCH_SIZE # half to even, like upstream's np.round
        res.append(rounded if rounded >= input_size else int(np.ceil(side / PATCH_SIZE)) * PATCH_SIZE)
    return res[0], res[1]
