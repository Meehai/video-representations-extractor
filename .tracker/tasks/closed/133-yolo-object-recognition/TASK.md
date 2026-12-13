# Representation: YOLO object recognition (torch-only, ultralytics checkpoints as-is)

**Created**: 2026-12-13
**Priority**: 2
**Closed**: 2026-12-13

**Labels**: representation

## Description

YOLO object detection as `object-recognition/yolo`, no `ultralytics` dependency: ultralytics' checkpoints as-is, same
objects as `YOLO(ckpt).predict()`. New variants keep the interface (`variant: yolo11n`). Boxes only, no segmentation
(FastSAM's track). Branch `yolo`.

- `ObjectRecognitionRepresentation` owns the format: per frame `(K, 6)` float32 `x1, y1, x2, y2, score, class_id`
  (frame pixels, best first) in `npz/<frame>.npz`, `frame_size` in `_extra.npz`; `make_images` (boxes + labels),
  `resize` (scales the boxes). `classes` on the representation (COCO for yolo11).
- `object_recognition/yolo/yolo_impl.py`: port of ultralytics' modules (Conv, C3k2, C3k, SPPF, C2PSA, Detect, ...),
  same state_dict keys, built from the architecture's yaml (`YOLO11`) like ultralytics' parse_model. Checkpoints load
  with torch's `weights_only` loader (ultralytics classes stubbed, anything else refused): no pickled code runs.
- Parameters: `variant` (yolo11n/s/m/l/x), `conf`, `iou`, `max_det`, `imgsz` (ultralytics' predict defaults).
- Weights: `object_recognition/yolo/weights/yolo11{n,s,m,l,x}.pt`, Ultralytics' releases (AGPL-3.0).
- robochan's `YOLODataProducer` (ultralytics-based) stays as it is: robochan does not depend on VRE.

Known caveats (not addressed here):
- Reloading a batch from disk fails when batch_size > 1 and K differs per frame (see 129), like SIFT/SuperPoint.
- `vre_reader` never loads `_extra.npz`, so it cannot draw the boxes (see 83).
- No Conv+BN fusing and no fp16 (ultralytics fuses when it predicts): room for speed if needed.

## Done when

- [x] code applied, registered in `get_vre_repository()`
- [x] same objects as ultralytics on all 5 variants, cpu and cuda (`test/manual/yolo/check_reference_parity.py`)
- [x] unit + integration tests, `vre_batched` e2e cfg, `examples/cfg.yaml`, yolo README
- [x] weights uploaded to the weights repository as `object_recognition/yolo/weights/yolo11{n,s,m,l,x}.pt` (HF 416a923)
- [x] review gate green in CI (merged 6070a17, master pipeline 3192390248)
