#!/usr/bin/env python3
"""
Parity of VRE's `depth/depth-anything-v2` against the authors' code (the reference), same checkpoints, same frames.
Per variant, device and case it prints max |diff| (and mean |diff| for e2e) of:
- input: the network's input: upstream's image2tensor (cv2 bicubic, float64) vs VRE's _preprocess (torch bicubic).
- net: both networks on the same input (upstream's), in the network's units: disparity (relative) or meters (metric).
- e2e: upstream's network on its input vs VRE's compute(), in VRE's units: (1 / disparity).clip(0, 1) or meters.
On cuda the diffs are bigger: torch's convolutions use TF32 by default (torch.backends.cudnn.allow_tf32 = False: cpu's).
Then upstream's outputs on cpu for vits, metric_hypersim_vits and metric_vkitti_vits, [mean, p5, p50, p95, center] on
demo1 and demo2: the values test/vre_repository/integration/representations/depth/test_i_depth_anything_v2.py expects.
Needs the authors' repository and cv2, which VRE does not depend on: get them apart and put them on the path, e.g.
  git clone https://github.com/DepthAnything/Depth-Anything-V2 /tmp/da2 # tested at a561b84
  pip install --no-deps --target /tmp/da2_libs opencv-python-headless
  PYTHONPATH=/tmp/da2:/tmp/da2_libs python check_reference_parity.py [vits metric_vkitti_vitl ...]
Not a CI test.
"""
import sys
import numpy as np
import torch as tr
from PIL import Image
from depth_anything_v2.dpt import DepthAnythingV2 as Reference # pylint: disable=import-error
from metric_depth.depth_anything_v2.dpt import DepthAnythingV2 as MetricReference # pylint: disable=import-error
from vre_video import VREVideo
from vre.utils import get_project_root
from vre_repository.depth.depth_anything_v2 import DepthAnythingV2
from vre_repository.depth.depth_anything_v2.depth_anything_v2 import VARIANTS
from vre_repository.depth.depth_anything_v2.depth_anything_v2_impl import ENCODERS
from vre_repository.utils import fetch_weights

def frames() -> dict[str, np.ndarray]:
    """the cases: name -> (H, W, 3) uint8 RGB"""
    demo1 = np.array(Image.open(get_project_root() / "resources/demo1.jpg").convert("RGB"))
    demo2 = np.array(Image.open(get_project_root() / "resources/demo2.jpg").convert("RGB"))
    video = VREVideo(get_project_root() / "resources/test_video.mp4")
    return {"demo1": demo1, "demo2": demo2, "video_1000": video[1000], "video_5000": video[5000]}

def reference_model(variant: str, device: str) -> tr.nn.Module:
    """upstream's model with the variant's checkpoint, as its README builds it"""
    encoder, max_depth = VARIANTS[variant]
    features, out_channels = ENCODERS[encoder][4], list(ENCODERS[encoder][5])
    model = Reference(encoder=encoder, features=features, out_channels=out_channels) if max_depth is None else \
        MetricReference(encoder=encoder, features=features, out_channels=out_channels, max_depth=max_depth)
    model.load_state_dict(tr.load(fetch_weights(DepthAnythingV2.get_weights_paths(variant))[0], map_location="cpu"))
    return model.eval().to(device)

def check_one(variant: str, device: str, cases: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """prints the diffs of one variant on one device, returns upstream's outputs per case in VRE's units"""
    reference = reference_model(variant, device)
    depth = DepthAnythingV2(variant, name="depth_anything_v2", dependencies=[])
    depth.device = device
    depth.vre_setup()
    res = {}
    for name, frame in cases.items():
        x, _ = reference.image2tensor(frame[..., ::-1].copy()) # upstream reads BGR (cv2.imread)
        x = x.to(device)
        vre_input = depth._preprocess(frame[None]) # pylint: disable=protected-access
        input_diff = (vre_input - x).abs().max().item() if vre_input.shape == x.shape else f"shape {vre_input.shape}"
        with tr.inference_mode():
            y_net = reference(x)[0]
            net_diff = (y_net - depth.model(x)[0]).abs().max().item()
        y_ref = (y_net if depth.model.max_depth is not None else (1 / y_net).clip(0, 1)).cpu().numpy()
        y = depth.compute(VREVideo(frame[None], fps=1), [0]).output[0, ..., 0]
        e2e = f"{np.abs(y - y_ref).max():.2e} (mean {np.abs(y - y_ref).mean():.2e})" if y.shape == y_ref.shape \
            else f"shape {y.shape} vs {y_ref.shape}"
        print(f"[{variant} {device} {name} {frame.shape[0:2]} -> {tuple(x.shape[2:])}] input: {input_diff:.2e} | "
              f"net: {net_diff:.2e} (range {y_net.min():.3f}..{y_net.max():.3f}) | e2e: {e2e}")
        res[name] = y_ref
    depth.vre_free()
    return res

def main():
    """main fn"""
    variants = sys.argv[1:] if len(sys.argv) > 1 else list(VARIANTS)
    devices = ["cpu", "cuda"] if tr.cuda.is_available() else ["cpu"]
    cases = frames()
    expected = {}
    for variant in variants:
        for device in devices:
            res = check_one(variant, device, cases)
            if device == "cpu":
                expected[variant] = res
    print("EXPECTED = { # variant: ([mean, p5, p50, p95, center] on demo1, the same on demo2), upstream on cpu")
    for variant in ["vits", "metric_hypersim_vits", "metric_vkitti_vits"]:
        if variant in expected:
            stats = [[y.mean(), *np.percentile(y, [5, 50, 95]), y[y.shape[0] // 2, y.shape[1] // 2]]
                     for y in (expected[variant]["demo1"], expected[variant]["demo2"])]
            print(f"    \"{variant}\": ({[float(f'{v:.6g}') for v in stats[0]]}, {[float(f'{v:.6g}') for v in stats[1]]}),")
    print("}")

if __name__ == "__main__":
    main()
