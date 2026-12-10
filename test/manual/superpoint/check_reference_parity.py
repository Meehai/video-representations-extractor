#!/usr/bin/env python3
"""
Parity of VRE's `descriptor/superpoint` against rpautrat/SuperPoint's superpoint_pytorch.py (the code the weights were
converted for), copied below as-is apart from formatting. Same weights (superpoint_v6_from_tf.pth), same inputs.

Prints, per case and device, whether both give the same keypoints (as sets: the reference keeps raster order, VRE sorts
by response) and the max |diff| of their responses and descriptors; 0.0 == bit-identical. Then prints the values
test/vre_repository/integration/representations/descriptors/test_i_superpoint.py expects (cpu).
The process_scale case feeds the reference VRE's resized grey frame and maps its keypoints back to the frame like VRE.
Usage: check_reference_parity.py. Not a CI test.

Reference code: MIT License, Copyright (c) 2018 Paul-Edouard Sarlin & Remi Pautrat.
https://github.com/rpautrat/SuperPoint/blob/master/superpoint_pytorch.py
"""
from collections import OrderedDict
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from PIL import Image
from vre_video import VREVideo
from vre.utils import get_project_root
from vre_repository.descriptor.superpoint import SuperPoint
from vre_repository.utils import fetch_weights

# ---- reference: rpautrat/SuperPoint superpoint_pytorch.py ----
def sample_descriptors(keypoints, descriptors, s: int = 8):
    """Interpolate descriptors at keypoint locations"""
    b, c, h, w = descriptors.shape
    keypoints = (keypoints + 0.5) / (keypoints.new_tensor([w, h]) * s)
    keypoints = keypoints * 2 - 1  # normalize to (-1, 1)
    descriptors = torch.nn.functional.grid_sample(
        descriptors, keypoints.view(b, 1, -1, 2), mode="bilinear", align_corners=False)
    descriptors = torch.nn.functional.normalize(descriptors.reshape(b, c, -1), p=2, dim=1)
    return descriptors

def batched_nms(scores, nms_radius: int):
    """nms"""
    assert nms_radius >= 0
    def max_pool(x):
        return torch.nn.functional.max_pool2d(x, kernel_size=nms_radius * 2 + 1, stride=1, padding=nms_radius)
    zeros = torch.zeros_like(scores)
    max_mask = scores == max_pool(scores)
    for _ in range(2):
        supp_mask = max_pool(max_mask.float()) > 0
        supp_scores = torch.where(supp_mask, zeros, scores)
        new_max_mask = supp_scores == max_pool(supp_scores)
        max_mask = max_mask | (new_max_mask & (~supp_mask))
    return torch.where(max_mask, scores, zeros)

class VGGBlock(nn.Sequential):
    """conv-relu-bn"""
    def __init__(self, c_in, c_out, kernel_size, relu=True):
        padding = (kernel_size - 1) // 2
        conv = nn.Conv2d(c_in, c_out, kernel_size=kernel_size, stride=1, padding=padding)
        activation = nn.ReLU(inplace=True) if relu else nn.Identity()
        bn = nn.BatchNorm2d(c_out, eps=0.001)
        super().__init__(OrderedDict([("conv", conv), ("activation", activation), ("bn", bn)]))

class ReferenceSuperPoint(nn.Module):
    """the reference model (max_num_keypoints=None: every keypoint, raster order)"""
    default_conf = {"nms_radius": 4, "max_num_keypoints": None, "detection_threshold": 0.005, "remove_borders": 4,
                    "descriptor_dim": 256, "channels": [64, 64, 128, 128, 256]}

    def __init__(self, **conf):
        super().__init__()
        conf = {**self.default_conf, **conf}
        self.conf = SimpleNamespace(**conf)
        self.stride = 2 ** (len(self.conf.channels) - 2)
        channels = [1, *self.conf.channels[:-1]]
        backbone = []
        for i, c in enumerate(channels[1:], 1):
            layers = [VGGBlock(channels[i - 1], c, 3), VGGBlock(c, c, 3)]
            if i < len(channels) - 1:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            backbone.append(nn.Sequential(*layers))
        self.backbone = nn.Sequential(*backbone)
        c = self.conf.channels[-1]
        self.detector = nn.Sequential(VGGBlock(channels[-1], c, 3), VGGBlock(c, self.stride**2 + 1, 1, relu=False))
        self.descriptor = nn.Sequential(VGGBlock(channels[-1], c, 3),
                                        VGGBlock(c, self.conf.descriptor_dim, 1, relu=False))

    def forward(self, data):
        """single image (b=1) path of the reference forward"""
        image = data["image"]
        if image.shape[1] == 3:  # RGB to gray
            scale = image.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
            image = (image * scale).sum(1, keepdim=True)
        features = self.backbone(image)
        descriptors_dense = torch.nn.functional.normalize(self.descriptor(features), p=2, dim=1)
        scores = self.detector(features)
        scores = torch.nn.functional.softmax(scores, 1)[:, :-1]
        b, _, h, w = scores.shape
        assert b == 1, b
        scores = scores.permute(0, 2, 3, 1).reshape(b, h, w, self.stride, self.stride)
        scores = scores.permute(0, 1, 3, 2, 4).reshape(b, h * self.stride, w * self.stride)
        scores = batched_nms(scores, self.conf.nms_radius)
        if self.conf.remove_borders:
            pad = self.conf.remove_borders
            scores[:, :pad] = -1
            scores[:, :, :pad] = -1
            scores[:, -pad:] = -1
            scores[:, :, -pad:] = -1
        scores = scores.squeeze(0)
        idxs = torch.where(scores > self.conf.detection_threshold)
        keypoints = torch.stack(idxs[-2:], dim=-1).flip(1).float() # (i, j) -> (x, y)
        keypoint_scores = scores[idxs]
        descriptors = sample_descriptors(keypoints[None], descriptors_dense, self.stride).squeeze(0).transpose(0, 1)
        return {"keypoints": keypoints, "keypoint_scores": keypoint_scores, "descriptors": descriptors}
# ---- end of reference ----

devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
demo1 = np.array(Image.open(get_project_root() / "resources/demo1.jpg").convert("RGB")) # 349x640
demo2 = np.array(Image.open(get_project_root() / "resources/demo2.jpg").convert("RGB")) # 960x1280
cases = {"demo1": (demo1[0:344], 1.0), "demo2": (demo2, 1.0), "demo2_scale0.5": (demo2, 0.5)} # sides multiple of 8
state_dict = torch.load(fetch_weights(SuperPoint.get_weights_paths())[0], map_location="cpu")

for device in devices:
    reference = ReferenceSuperPoint().eval()
    reference.load_state_dict(state_dict)
    reference = reference.to(device)
    for name, (image, process_scale) in cases.items():
        rep = SuperPoint(process_scale=process_scale, name="superpoint", dependencies=[])
        rep.device = device
        rep.vre_setup()
        out = rep.compute(VREVideo(image[None], fps=1), [0])
        keypoints_ij, responses, descriptors = out.extra[0]["keypoints_ij"], out.extra[0]["responses"], out.output[0]
        with torch.no_grad():
            x = rep._preprocess(image[None]) # grey [0, 1] at the process size, as the reference takes it
            y = reference({"image": x})
        ref_ij = y["keypoints"].flip(1).cpu().numpy() # (x, y) -> (i, j), process pixels
        ref_ij = (ref_ij + 0.5) * (np.array(image.shape[0:2]) / np.array(x.shape[2:4])) - 0.5 # -> frame pixels
        ref_responses, ref_descriptors = y["keypoint_scores"].cpu().numpy(), y["descriptors"].cpu().numpy()
        order, ref_order = np.lexsort(keypoints_ij.T[::-1]), np.lexsort(ref_ij.T[::-1]) # row-major, both
        same = len(order) == len(ref_order) and np.array_equal(keypoints_ij[order], ref_ij[ref_order])
        print(f"[{device}] {name} {image.shape[0:2]} -> {tuple(x.shape[2:4])}: K={len(keypoints_ij)} "
              f"(reference: {len(ref_ij)}), same keypoints: {same}", end="")
        if same:
            print(f", max|diff| responses={np.abs(responses[order] - ref_responses[ref_order]).max()}, "
                  f"descriptors={np.abs(descriptors[order] - ref_descriptors[ref_order]).max()}")
        else:
            print()
        if device == "cpu":
            print(f'    "{name}": ({len(keypoints_ij)}, {keypoints_ij[0:3].tolist()}, {responses[0:3].tolist()}, '
                  f'{descriptors[0, 0:4].tolist()}, {keypoints_ij.mean(axis=0).tolist()}, '
                  f'{descriptors[:, 0:4].mean(axis=0).tolist()}),')
        rep.vre_free()
