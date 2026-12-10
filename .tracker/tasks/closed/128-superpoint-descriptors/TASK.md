# Representation: SuperPoint keypoints + descriptors (torch-only, stored like SIFT)

**Created**: 2026-12-09
**Priority**: 2
**Closed**: 2026-12-10

**Labels**: representation

## Description

Real-time SIFT-like keypoints + descriptors as `descriptor/superpoint`, stored exactly like SIFT so a consumer can swap
one for the other (only SIFT's own extra keys differ). Branch `superpoints`.

- `DescriptorRepresentation` owns the keypoints + descriptors format (docstring), `make_images` (all keypoints drawn in
  one PIL pass per frame, not one image copy per keypoint) and `resize` (keypoints scaled around pixel centers,
  descriptors kept). SIFT drops its own copies; its extras become arrays (`keypoints_ij` (K, 2) float32, `responses`,
  `angles`, `sizes` float32, `octave` int64), like SuperPoint's.
- `descriptor/superpoint/superpoint_impl.py`: port of rpautrat/SuperPoint's `superpoint_pytorch.py` (MIT), same
  state_dict keys. Bit-identical with it on cpu and cuda (`test/manual/superpoint/check_reference_parity.py`).
- Parameters: `max_keypoints`, `process_scale` (as SIFT), `detection_threshold`, `nms_radius`, `remove_borders`.
- Weights: `descriptor/superpoint/weights/superpoint_v6_from_tf.pth` (rpautrat, MIT, 5MB). Not Magic Leap's
  `superpoint_v1.pth`: noncommercial license, no redistribution.

Known caveats (not addressed here):
- Speed (RTX 4050 laptop, fp32): 720p 64 ms/frame, `process_scale: 0.5` 16 ms. fp16 autocast on cuda is 1.5-1.75x
  faster and keeps ~99% of the keypoints: add it if real-time needs it.
- SIFT under `output_size`: keypoints now move around pixel centers, `(k + 0.5) * s - 0.5`, not `k * s` (<= 0.5 px).
- `vre_reader` never loads `_extra.npz`, so it cannot draw SIFT or SuperPoint (see 83).
- Reloading a batch from disk fails for both when batch_size > 1 (see 129).

## Done when

- [x] code applied, registered in `get_vre_repository()`
- [x] weights uploaded to the weights repository as `descriptor/superpoint/weights/superpoint_v6_from_tf.pth`
- [x] bit-identical with the reference on cpu and cuda
- [x] unit + integration tests, `vre_batched` e2e cfg, `examples/cfg.yaml`, superpoint README
- [x] review gate green in CI (!267, pipeline 3178922439)
