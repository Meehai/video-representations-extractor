**Menu Title**: VRE repository
**Menu Position**: 4

### VRE Repository

VRE has a built-in representations repository of various ported algorithms and ML models. See
[here](../../../vre_repository/__init__.py) the list of these built-in representations.

Weights live in the [vre-weights-repository](https://huggingface.co/datasets/Meehai/vre-weights-repository) HF
dataset, laid out as `<representation>/weights/<ckpt>` (e.g. `depth/dpt/weights/depth_dpt_midas.pth`). They are
downloaded on first use into `VRE_WEIGHTS_DIR` (default: `<project root>/vre_weights/`).
The heavy model deps (torch, torchvision) install with VRE itself. For the CPU-only torch build:
`pip install -e ".[cpu]" --extra-index-url https://download.pytorch.org/whl/cpu`.
