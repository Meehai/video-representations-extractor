#!/bin/bash
# vre_parallel shards a frame range over N CPU workers writing into one output dir.
# Checks: every frame of the range is written exactly once, for every representation.
set -ex

export CWD=$(dirname $(readlink -f ${BASH_SOURCE[0]}))
export VRE_ROOT=$CWD/../../../../
export VID=$VRE_ROOT/resources/test_video.mp4

test -e $VID || curl -fL "https://gitlab.com/open-visual-robotics/video-representations-extractor/-/raw/master/resources/test_video.mp4" -o $VID
file --mime-type $VID | grep -q "video/" || { echo "ERROR: $VID is not a valid video file"; exit 1; }

rm -rf $CWD/out/
# 11 frames over 3 workers: 3 + 3 + 5 (last worker takes the remainder)
env -u CUDA_VISIBLE_DEVICES vre_parallel --n_workers 3 $VID --frames 100..111 \
  --config_path $CWD/cfg.yaml -o $CWD/out/ --output_dir_exists_mode skip_computed

for r in rgb hsv; do
  for ext in npz png; do
    test $(ls $CWD/out/$r/$ext/ | wc -l) -eq 11 || { echo "ERROR: $r/$ext has not 11 files"; exit 1; }
    for f in $(seq 100 110); do
      test -f $CWD/out/$r/$ext/$f.$ext || { echo "ERROR: $r/$ext/$f.$ext missing"; exit 1; }
    done
  done
done
echo "vre_parallel OK"
