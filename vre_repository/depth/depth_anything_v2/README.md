# Depth Anything V2 in VRE

Per-frame depth with [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), as
`depth/depth-anything-v2`. Pure torch: `depth_anything_v2_impl.py` ports the authors' code (a DINOv2 ViT + a DPT head)
with the same module names, so their checkpoints load as-is.

```yaml
depth_da2:
  type: depth/depth-anything-v2
  dependencies: []
  parameters:
    variant: vits   # relative: vits, vitb, vitl (small, base, large: fast -> accurate)
                    # metric: metric_hypersim_vit{s,b,l} (indoor, up to 20m), metric_vkitti_vit{s,b,l} (outdoor, 80m)
    input_size: 518 # optional. The frame's short side is resized to this, aspect kept, both sides multiples of 14
```

518 is what the models were trained at and upstream's default.

## Output

A `DepthRepresentation`: `npz/<frame>.npz`, key `arr_0`, `(h, w, 1)` float32 at the network's resolution: the frame
scaled so its short side is `input_size`, both sides rounded to multiples of 14 (720x1280 -> 518x924). `output_size`
resizes it. Bigger is farther:
- relative (`vits`, `vitb`, `vitl`): the network predicts affine-invariant disparity (bigger is closer, 0 at the sky),
  stored like `depth/dpt`: `(1 / disparity).clip(0, 1)`, so the sky is 1. Not metric, and the scale is each network's
  own (on our demo images it reaches ~9 with vits, ~18 with vitb, ~700 with vitl): only the ordering compares
  across variants.
- metric (`metric_*`): meters, in `[0, 20]` (hypersim) or `[0, 80]` (vkitti).

Images: the spectral colormap over each frame's 1st-95th percentiles.

## Speed

ms/frame, 720x1280 frames (518x924 network input), batch size 1, fp32; cuda: RTX 4050 laptop, cpu: 16 threads.
The metric variants run as fast as their encoder.

| variant | cuda | cpu | parameters |
|---|---|---|---|
| vits | 109 | 1084 | 24.8M |
| vitb | 274 | 3348 | 97.5M |
| vitl | 829 | 8398 | 335.3M |
| `depth/dpt`, for scale | 276 | 3436 | 344M |

## Compatibility with the authors' code

`test/manual/depth_anything_v2/check_reference_parity.py` runs the authors' code (commit `a561b84`) and VRE on the same
checkpoints and frames, all 9 variants:
- input: within 3e-4 (ImageNet-normalized units): upstream resizes float64 with cv2, VRE float32 with torch, both bicubic.
- end to end, in VRE's units: on cpu within 4.2e-3 (relative) and 1.5e-3m (metric) at worst, the mean difference at
  most 1.2e-4. On cuda up to 0.1 (vitl) and 0.05m (vkitti) on a few pixels, the mean difference at most 1.2e-5 and
  1.4e-3m: torch's convolutions use TF32 by default; with `torch.backends.cudnn.allow_tf32 = False` cuda is as close
  as cpu.

Attention is `F.scaled_dot_product_attention` (upstream: eager, or xformers if installed): float noise. Position
embeddings are interpolated like upstream (bicubic, `scale_factor` with a +0.1 offset), not like `embeddings/dinov2`
(transformers >= 4.45, `size=`): the two DINOv2 ports are not interchangeable.

## Weights

The authors' checkpoints, as-is: `weights/depth_anything_v2_<variant>.pth`, from
`https://huggingface.co/depth-anything/Depth-Anything-V2-{Small,Base,Large}` and
`https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-{Hypersim,VKITTI}-{Small,Base,Large}`. Plain state
dicts, read with torch's `weights_only` loader. Licenses: upstream's README puts Small under Apache-2.0 and Base/Large
under CC-BY-NC-4.0 (non-commercial); the metric checkpoints' HF cards say Apache-2.0. The code is Apache-2.0.

| checkpoint | size | sha256 |
|---|---|---|
| depth_anything_v2_vits.pth | 99MB | `715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378` |
| depth_anything_v2_vitb.pth | 390MB | `0d2b7002e62d39d655571c371333340bd88f67ab95050c03591555aa05645328` |
| depth_anything_v2_vitl.pth | 1.3GB | `a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345` |
| depth_anything_v2_metric_hypersim_vits.pth | 99MB | `b782898d8a3e8be1f639de33837ed85e9b4b73e40f8f5e5cd99067588d722545` |
| depth_anything_v2_metric_hypersim_vitb.pth | 390MB | `9dc9e274c5eff55c6daf27b660c0ced0eca4e8593a6da90cdcb04d2b4d3f3fa2` |
| depth_anything_v2_metric_hypersim_vitl.pth | 1.3GB | `6f82ff2bc543ac02ddff4aa31fa363676a8305dd3ccf04e80e2af115a044cb6d` |
| depth_anything_v2_metric_vkitti_vits.pth | 99MB | `9203e538d35255c90dda4b7fedb47ff33fe725497bcca3b1e53b3a65ee63f0cb` |
| depth_anything_v2_metric_vkitti_vitb.pth | 390MB | `4dad67a7cc10b462bca48e6b8569c762b8eb3c1adada170a3851a6d3ba37bb3e` |
| depth_anything_v2_metric_vkitti_vitl.pth | 1.3GB | `239b1054a369e66da2576e9a118d6d7c12d90dc8ebe609579a9a09cd8e05fe38` |

The Giant model (vitg, 1.3B) was announced but never released. Adding it: DINOv2's SwiGLU FFN + an `ENCODERS` entry.
