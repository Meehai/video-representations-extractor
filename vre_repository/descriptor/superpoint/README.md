# SuperPoint in VRE

Keypoints + 256-d descriptors per frame from [SuperPoint](https://arxiv.org/abs/1712.07629) (DeTone et al., 2018), as
`descriptor/superpoint`: a learned, GPU-friendly SIFT. Pure torch: `superpoint_impl.py` is a port of
[rpautrat/SuperPoint](https://github.com/rpautrat/SuperPoint)'s `superpoint_pytorch.py` (same module names).

```yaml
superpoint:
  type: descriptor/superpoint
  dependencies: []
  parameters:
    max_keypoints: 2048        # the strongest K per frame. null (default) = all above detection_threshold
    process_scale: 0.5         # the network sees the frame resized by this, sides rounded to a multiple of 8. Default 1
    detection_threshold: 0.005 # min keypoint probability
    nms_radius: 4              # px at process scale: one keypoint per (2r+1)^2 window
    remove_borders: 4          # px at process scale: no keypoints this close to the sides
```

## Output: stored like SIFT

Both are a `DescriptorRepresentation` (keypoints + one descriptor per keypoint): code that reads one reads the other.
- `npz/<frame>.npz`, key `arr_0`: `(K, 256)` float32 descriptors, unit norm, strongest keypoint first. K varies per frame.
- `npz/<frame>_extra.npz` (`np.load(path, allow_pickle=True)["arr_0"].item()`): a dict with
  - `frame_size`: the `(h, w)` the keypoints are in (`output_size` if set, else the video's).
  - `keypoints_ij`: `(K, 2)` float32 `(row, col)`, pixel centers at integers.
  - `responses`: `(K, )` float32, the detector's probabilities, descending.
- Images: the keypoints as blue disks on the frame.

What differs from SIFT:
- descriptors are unit-norm floats in [-1, 1] (SIFT: 0..255, OpenCV's convention). L2 nearest neighbours work on both.
- no `angles`, `octave`, `sizes`: SuperPoint keypoints have no orientation (not rotation invariant) and no scale.
- keypoints are pixels of the process size (`process_scale: 1` gives integers), SIFT's are sub-pixel.

`output_size` moves the keypoints (around pixel centers) and keeps the descriptors.

## Speed

ms/frame, batch size 1, fp32, `max_keypoints: 2048`; cuda: RTX 4050 laptop, cpu: 22 threads.

| frame | process_scale | cuda | cpu |
|---|---|---|---|
| 480x640 | 1 | 20 | 400 |
| 480x640 | 0.5 | 5 | 96 |
| 720x1280 | 1 | 64 | 1219 |
| 720x1280 | 0.5 | 16 | 322 |
| 1080x1920 | 1 | 149 | 2679 |
| 1080x1920 | 0.5 | 37 | 735 |

The first layers have 64 channels at full process size: 1080p takes ~1.5GB of GPU memory per frame in the batch.
cuda convolutions use TF32, so ~0.1% of the keypoints differ from cpu.

## Weights

`weights/superpoint_v6_from_tf.pth` (5MB, sha256 `cd5d19a5061848e248c17728878ea166b66512076d43c77dbcf27f4a88a56084`):
rpautrat's TensorFlow SuperPoint, converted to PyTorch by its authors, MIT license. Fetched on first use from the
weights repository, like every other VRE representation. Source:
`https://github.com/rpautrat/SuperPoint/raw/master/weights/superpoint_v6_from_tf.pth`. Upload it as
`hf upload Meehai/vre-weights-repository superpoint_v6_from_tf.pth descriptor/superpoint/weights/superpoint_v6_from_tf.pth --repo-type dataset`.

Not Magic Leap's `superpoint_v1.pth` (the one SuperGlue and LightGlue use): its license is noncommercial research only
and forbids redistribution, so it cannot be in the weights repository. The two networks were trained apart, so their
descriptors are not interchangeable: matchers trained on Magic Leap's (e.g. the official SuperPoint+LightGlue weights)
do not apply to these. glue-factory calls this one "SuperPoint (open)".

## Compatibility with the reference

Bit-identical to `superpoint_pytorch.py` with the same weights, on cpu and cuda: same keypoints, responses and
descriptors. Frames whose sides are not multiples of 8 are resized to the nearest multiple first; the reference instead
drops the last rows/columns. Check it with `test/manual/superpoint/check_reference_parity.py`.
