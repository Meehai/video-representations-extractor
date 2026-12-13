# Representation: Depth Anything V2 (torch-only, upstream checkpoints as-is)

**Created**: 2026-12-13
**Priority**: 2
**Closed**: 2026-12-13

**Labels**: representation

## Description

Depth Anything V2 as `depth/depth-anything-v2`, all 9 released checkpoints, no dependency beyond torch: the authors'
checkpoints as-is, same depth as their code. Branch `depth-anything-v2`.

- `depth/depth_anything_v2/depth_anything_v2_impl.py`: port of the authors' DINOv2 ViT + DPT head, same state_dict keys
  (strict load). Position embeddings as upstream (`scale_factor` + 0.1 offset), so it does not reuse
  `embeddings/dinov2` (transformers >= 4.45, `size=`).
- Variants: `vits`, `vitb`, `vitl` (relative), `metric_hypersim_vit{s,b,l}` (indoor, 20m), `metric_vkitti_vit{s,b,l}`
  (outdoor, 80m). vitg was never released.
- Output at the network's resolution (short side `input_size`=518, multiples of 14). Relative: the network's disparity
  stored like `depth/dpt`, `(1 / disparity).clip(0, 1)`, consistent across the depth representations for now.
  Metric: meters, `max_depth` 20 or 80.
- Weights: `depth/depth_anything_v2/weights/depth_anything_v2_<variant>.pth`, HF `depth-anything/Depth-Anything-V2-*`.
  Small Apache-2.0, Base/Large CC-BY-NC-4.0 (upstream README); metric HF cards say Apache-2.0.
- e2e (`vre_batched`): DA2-small replaces `depth/dpt` (~3x faster on cpu), `normals/depth-svd` uses it.
  mask2former is dropped from it too: 32s of the ~59s run; fastsam and safeuav cover segmentation (the
  task-mapped e2e keeps its precomputed mask2former outputs). CI weights cache bumped to v3, so the e2e caches
  drop the checkpoints they no longer use.

Known caveats (not addressed here):
- `(1 / disparity).clip(0, 1)` depends on each network's scale: vitl's disparities are ~100x vits', so its values
  squeeze into ~[0.001, 0.04]. To revisit for all the depth representations at once.
- No fp16: room for speed on cuda if needed.

## Done when

- [x] code applied, registered in `get_vre_repository()`
- [x] same depth as the authors' code on all 9 variants, cpu and cuda (`test/manual/depth_anything_v2/check_reference_parity.py`)
- [x] unit + integration tests, `vre_batched` e2e cfg, `examples/cfg.yaml`, README
- [x] weights uploaded to the weights repository as `depth/depth_anything_v2/weights/depth_anything_v2_<variant>.pth`
  (HF 208aad6)
- [x] review gate green in CI (MR !272, pipeline 3192668551)
