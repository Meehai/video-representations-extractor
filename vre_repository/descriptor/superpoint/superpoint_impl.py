"""
SuperPoint (DeTone et al., 2018) in plain torch, inference only. A port of rpautrat/SuperPoint's superpoint_pytorch.py
(MIT, Copyright (c) 2018 Paul-Edouard Sarlin & Remi Pautrat): module names match it, so superpoint_v6_from_tf.pth loads
here with strict=True. The network returns the dense outputs, simple_nms and sample_descriptors make keypoints of them.
"""
from collections import OrderedDict
import torch as tr
from torch import nn
from torch.nn import functional as F

CELL = 8 # the detector scores 8x8 pixel cells: 64 positions + 1 'no keypoint' bin per cell
DESCRIPTOR_DIM = 256

class VGGBlock(nn.Sequential):
    """conv -> relu -> batchnorm, the order (and eps) of the TF model the weights come from"""
    def __init__(self, c_in: int, c_out: int, kernel_size: int, relu: bool = True):
        super().__init__(OrderedDict([
            ("conv", nn.Conv2d(c_in, c_out, kernel_size=kernel_size, padding=(kernel_size - 1) // 2)),
            ("activation", nn.ReLU(inplace=True) if relu else nn.Identity()),
            ("bn", nn.BatchNorm2d(c_out, eps=0.001)),
        ]))

class SuperPointNet(nn.Module):
    """
    grey (B, 1, H, W) in [0, 1], H and W multiples of CELL -> scores (B, H, W) in [0, 1] (per-pixel keypoint
    probability) and descriptors (B, DESCRIPTOR_DIM, H/CELL, W/CELL) (unit norm along dim 1).
    """
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Sequential(VGGBlock(1, 64, 3), VGGBlock(64, 64, 3), nn.MaxPool2d(kernel_size=2, stride=2)),
            nn.Sequential(VGGBlock(64, 64, 3), VGGBlock(64, 64, 3), nn.MaxPool2d(kernel_size=2, stride=2)),
            nn.Sequential(VGGBlock(64, 128, 3), VGGBlock(128, 128, 3), nn.MaxPool2d(kernel_size=2, stride=2)),
            nn.Sequential(VGGBlock(128, 128, 3), VGGBlock(128, 128, 3)),
        )
        self.detector = nn.Sequential(VGGBlock(128, 256, 3), VGGBlock(256, CELL * CELL + 1, 1, relu=False))
        self.descriptor = nn.Sequential(VGGBlock(128, 256, 3), VGGBlock(256, DESCRIPTOR_DIM, 1, relu=False))

    def forward(self, x: tr.Tensor) -> tuple[tr.Tensor, tr.Tensor]:
        """forward"""
        assert x.ndim == 4 and x.shape[1] == 1 and x.shape[2] % CELL == 0 and x.shape[3] % CELL == 0, x.shape
        features = self.backbone(x)
        descriptors = F.normalize(self.descriptor(features), p=2, dim=1)
        scores = F.softmax(self.detector(features), dim=1)[:, :-1] # (B, 64, H/8, W/8), 'no keypoint' bin dropped
        return F.pixel_shuffle(scores, CELL)[:, 0], descriptors # channel r*8+c of a cell -> its pixel (r, c)

def simple_nms(scores: tr.Tensor, radius: int) -> tr.Tensor:
    """
    (B, H, W) -> same shape: the scores that are the max of their (2r+1)^2 window, the rest 0. Two more passes bring
    back the maxima that were only suppressed by an already-suppressed neighbour (the reference's fast NMS).
    """
    assert radius >= 0, radius
    def _max_pool(x: tr.Tensor) -> tr.Tensor:
        return F.max_pool2d(x, kernel_size=radius * 2 + 1, stride=1, padding=radius)
    zeros = tr.zeros_like(scores)
    max_mask = scores == _max_pool(scores)
    for _ in range(2):
        supp_mask = _max_pool(max_mask.float()) > 0
        supp_scores = tr.where(supp_mask, zeros, scores)
        new_max_mask = supp_scores == _max_pool(supp_scores)
        max_mask = max_mask | (new_max_mask & (~supp_mask))
    return tr.where(max_mask, scores, zeros)

def sample_descriptors(keypoints_xy: tr.Tensor, descriptors: tr.Tensor) -> tr.Tensor:
    """
    (K, 2) float pixel (x, y) + one frame's dense (D, H/CELL, W/CELL) descriptors -> (K, D): bilinear at each pixel's
    center (a cell's center is pixel CELL * c + 3.5), then L2-normalized.
    """
    d, h, w = descriptors.shape
    grid = (keypoints_xy + 0.5) / keypoints_xy.new_tensor([w * CELL, h * CELL]) * 2 - 1 # [-1, 1], align_corners=False
    res = F.grid_sample(descriptors[None], grid.view(1, 1, -1, 2), mode="bilinear", align_corners=False)
    return F.normalize(res.reshape(d, -1), p=2, dim=0).T
