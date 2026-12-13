# YOLO in VRE

Object detection (boxes + score + class per object) with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics),
as `object-recognition/yolo`. Pure torch, no `ultralytics` dependency: `yolo_impl.py` ports ultralytics' modules with the
same names, so its checkpoints (`yolo11n.pt`, ...) load as-is, and gives the same objects as `YOLO(ckpt).predict()`.

```yaml
yolo:
  type: object-recognition/yolo
  dependencies: []
  parameters:
    variant: yolo11n # yolo11n, yolo11s, yolo11m, yolo11l, yolo11x: fast -> accurate. COCO's 80 classes
    conf: 0.25       # keep the objects scoring above this
    iou: 0.7         # NMS: of 2 boxes of the same class overlapping more than this, keep the best one
    max_det: 300     # at most this many objects per frame
    imgsz: 640       # the network sees the frame resized so its longest side is this, padded to a multiple of 32
```

All but `variant` are optional; the defaults are ultralytics' predict defaults.

## Output

An `ObjectRecognitionRepresentation`:
- `npz/<frame>.npz`, key `arr_0`: `(K, 6)` float32, one row per object, best first: `x1, y1, x2, y2, score, class_id`.
  The box corners are in pixels of `frame_size`: `(0, 0)` is the frame's top-left corner, `(w, h)` its bottom-right
  one. `class_id` indexes the representation's `classes` (COCO: 0 is person, 2 is car, ...). K varies per frame.
- `npz/<frame>_extra.npz` (`np.load(path, allow_pickle=True)["arr_0"].item()`): `{"frame_size": (h, w)}`, the
  `output_size` if set, else the video's.
- Images: the boxes and their `class score` labels on the frame, one color per class.

`output_size` scales the boxes; scores and classes are kept.

## Speed

ms/frame, 720x1280 frames, batch size 1, fp32, `imgsz: 640`; cuda: RTX 4050 laptop, cpu: 16 threads.

| variant | cuda | cpu | parameters |
|---|---|---|---|
| yolo11n | 7 | 63 | 2.6M |
| yolo11s | 8 | 92 | 9.5M |
| yolo11m | 15 | 268 | 20.1M |
| yolo11l | 21 | 340 | 25.4M |
| yolo11x | 40 | 553 | 57.0M |

## Compatibility with ultralytics

`test/manual/yolo/check_reference_parity.py` runs ultralytics 8.3.229 and VRE on the same checkpoints and frames.
All 5 variants: the network's input is bit-identical, and so are the objects up to float noise: same objects, same
order; on cpu boxes within 2e-4 px and scores within 4e-6. On cuda, within 0.06 px and 3e-3: torch's convolutions use
TF32 by default, which amplifies any float difference (the network: 4e-4 px with `torch.backends.cudnn.allow_tf32 = False`).

The checkpoint is read with torch's `weights_only` loader: ultralytics' classes in the pickle become empty
`nn.Module`s (only their tensors are read), torch's modules are allowed, anything else is refused. No pickled code
runs, and the classes must be the variant's (COCO).

## Adding a variant

- Same architecture, other weights (e.g. a fine-tuned yolo11n): an entry in `VARIANTS` (`yolo.py`) + the checkpoint in
  the weights repository.
- Another architecture (e.g. YOLOv8, YOLO12): its ultralytics yaml as a config next to `YOLO11` (`yolo_impl.py`), plus
  its modules if new (`_build_layers` raises on the ones not ported yet). The checkpoint's `state_dict` must load
  strictly. Check it with `check_reference_parity.py`.

## Weights

The checkpoints Ultralytics releases, as-is: `weights/yolo11{n,s,m,l,x}.pt`, from
`https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11{n,s,m,l,x}.pt`. AGPL-3.0, like the ultralytics
code `yolo_impl.py` is ported from (FastSAM's too).

| checkpoint | size | sha256 |
|---|---|---|
| yolo11n.pt | 5.4MB | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| yolo11s.pt | 18MB | `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5` |
| yolo11m.pt | 39MB | `d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95` |
| yolo11l.pt | 49MB | `9ebd0e09d59811db4b1d61e2bc6730649608b1ac47f8dd01e2da6bca7c20023f` |
| yolo11x.pt | 109MB | `7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24` |
