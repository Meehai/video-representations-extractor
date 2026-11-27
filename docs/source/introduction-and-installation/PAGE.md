**Menu Title**: Introduction and installation
**Menu Position**: 1

# Introduction

The purpose of this tool is to export various representations starting from RGB videos only.Representations are defined as ways of 'looking at the world'. One can watch at various levels of information:
- low level: colors, edges
- mid level: depth, orientation of planes (normals)
- high level: semantics and actions

## Installation

### 2.1 Google Colab
Here's a recent google colab run: [link](https://colab.research.google.com/drive/1vAp71H-TLewhF56odv33TkmGwwhuoFJ-?usp=sharing)
that is based in [this examples notebook](../../../examples/semantic_mapper/semantic_mapper.ipynb).

### 2.2 Local installation: Pip (recommended)

```
conda create -n vre python=3.12 anaconda # CI runs 3.12; setup.py requires >=3.11
pip install video-representations-extractor
[VRE_DEVICE=cuda CUDA_VISIBLE_DEVICES=0] vre example/video.mp4 --config_path example/cfg.yaml -o example/output
```

### 2.3 Local installation: Development
You can, of course, clone this repository and add it to your path for development:
```
conda create -n vre python=3.12 anaconda # CI runs 3.12; setup.py requires >=3.11
[GIT_LFS_SKIP_SMUDGE=1] git clone https://gitlab.com/open-visual-robotics/video-representations-extractor /local/vre/dir
cd /local/vre/dir
pip install -e .   # editable: vre, vre_repository, vendored pkg/ and the cli/ tools are on the path
# Check that the installation worked (requires pytest)
python -m pytest test/vre test/vre_repository/unit test/vre_repository/integration test/vre_repository/end_to_end
[VRE_DEVICE=cuda CUDA_VISIBLE_DEVICES=0] bash test/vre_repository/end_to_end/run_all.sh # run the e2e tests
[VRE_DEVICE=cuda CUDA_VISIBLE_DEVICES=0] vre example/video.mp4 --config_path example/cfg.yaml -o example/output
```

Note: the install includes `vre_repository` (the built-in models: torch, torchvision). For the CPU-only torch build:
`pip install -e ".[cpu]" --extra-index-url https://download.pytorch.org/whl/cpu`.

## Usage

Using the VRE CLI tool is as simple as:
```bash
vre <path/to/video.mp4> --config_path <path/to/cfg> -o <path/to/export_dir>
```

For testing that the installation works (pip or development), we run with this test video first:
```bash
mkdir example/
curl "https://gitlab.com/open-visual-robotics/video-representations-extractor/-/raw/master/resources/test_video.mp4" \
  -o example/video.mp4 # you can of course use any video, not just our test one
curl https://gitlab.com/open-visual-robotics/video-representations-extractor/-/raw/master/test/vre_repository/end_to_end/vre_batched/cfg.yaml -o example/cfg.yaml
```

**Single image usage**

You can get the representations for a single image (or a directory of images) by placing your image in a standalone
directory.

```bash
vre <path/to/dir_of_images> --config_path <path/to/cfg> -o <path/to/export_dir>
```

For understanding a bit more about the architecture and design of this tool, see the [architecture and design](../architecture-and-design/PAGE.md) page.
