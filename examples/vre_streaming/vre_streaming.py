#!/usr/bin/env python3
"""vre_streaming -- Tool that 'streams' a VRE frame (or batch) by frame to other external tools like ffmpeg or mpl"""
from argparse import ArgumentParser, Namespace
from datetime import datetime
from typing import Any
from pathlib import Path
from collections import deque
from queue import Queue, Full
import socket
import sys
import os
import time

import numpy as np
from vre_video import VREVideo
from vre_video.video_player import VideoPlayer, VideoState
from vre_video.readers import FdFrameReader
from image_utils import image_resize

from vre import VRE, ReprOut
from vre.representations import build_representations_from_cfg
from vre.representations.mixins import LearnedRepresentationMixin
from vre.logger import vre_logger as logger
from vre_repository.vre_image_utils import collage_fn, image_add_title
from vre_repository import get_vre_repository

os.environ["VRE_COLORIZE_SEMSEG_FAST"] = "1"
os.environ["VRE_PBAR"] = "0"

LATENCIES_MAX_SIZE = 30
OUTPUT_DESTINATIONS = ["socket", "stdout", "vre_video_player"]
TIMEOUT_WRITE_S = 1

class _VREVideoWindow:
    def __init__(self, frame_shape: tuple[int, int, int], fps: float):
        video_state = VideoState(frame_shape=frame_shape, total_frames=-1, fps=fps, show_hud=False)
        self.frame_shape = frame_shape
        self.q = Queue(maxsize=1)
        VideoPlayer(self.q, video_state, daemon=True).start()

    def write(self, data: bytes):
        """write the image to the window"""
        img = np.frombuffer(data, "uint8").reshape(self.frame_shape)
        try:
            self.q.put(img, timeout=TIMEOUT_WRITE_S)
        except Full:
            logger.info("Player window closed. Exitting.")
            sys.exit(0)

    def flush(self):
        """flushes the window"""

def _get_img(res: dict[str, ReprOut], disable_hud: bool, title: str, output_size: tuple[int, int] | None,
             rows_cols: tuple[int, int] | None) -> np.ndarray | None:
    repr_names = list(res.keys())
    if all(res[r].output_images is None for r in res):
        print("Image format not set, not images were computed. Skipping.")
        return None
    assert all(len(res[r].key) == 1 for r in repr_names), f"computed for batch >1 which is not allowed: {res}"

    imgs = [res[r].output_images[0] if res[r].output_images is not None else None for r in repr_names]
    collage = collage_fn(imgs, rows_cols=rows_cols, titles=None if disable_hud else repr_names)
    res = collage if disable_hud else image_add_title(collage, title)
    if output_size is not None:
        res = image_resize(res, *output_size)
    return res

def _build_reader_kwargs(args: Namespace) -> dict[str, Any]:
    """builds the video kwargs that's passed to the VREVideo FrameReader"""
    if args.video_path == "-":
        return {"resolution": args.input_size, "async_worker": not args.disable_async_worker, "fps": args.fps}
    elif args.video_path.startswith("tcp://"):
        return {"resolution": args.input_size, "async_worker": not args.disable_async_worker, "fps": args.fps}
    else:
        assert args.input_size is None, "--input_size cannot be set for video_path that's not stdin"
    return {}

def main(args: Namespace):
    """main fn"""

    logger.info(f"Output destination: '{args.output_destination}'")
    if args.video_path.startswith("tcp://"):
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        url, port = args.video_path.removeprefix("tcp://").split(":")
        logger.info(f"Listening on {url}:{port}")
        server_sock.bind((url, int(port)))
        server_sock.listen()
        conn, addr = server_sock.accept()
        logger.info(f"Accepted connection from {addr}")
        video_path = conn.makefile("rwb")
    else:
        video_path = args.video_path

    video = VREVideo(video_path, **_build_reader_kwargs(args))
    logger.debug(video)
    representations = build_representations_from_cfg(args.config_path, get_vre_repository())
    if args.representations is not None:
        logger.info(f"Explicit subset provided: {args.representations}. Exporting only these.")
        name_to_repr = {r.name: r for r in representations}
        representations = [name_to_repr[name] for name in args.representations]

    for r in [_r for _r in representations if isinstance(_r, LearnedRepresentationMixin)]:
        r.vre_setup()
    vre = VRE(video, representations)
    vre.set_compute_params(batch_size=1)
    vre.set_io_parameters(image_format="png", output_size=video.shape[1:3], binary_format="npz", compress=False)

    # Run a 'dry-run' to see that everything works and we also compute frame_shape.
    first_res = vre[0]
    order = args.representations or list(first_res.keys())
    first_img = _get_img(first_res, args.disable_hud, title="", output_size=args.output_size, rows_cols=args.rows_cols)
    logger.info(f"Succesfully run on first frame. Representations: {order}. Frame shape: {first_img.shape}")

    if args.output_destination == "vre_video_player":
        # Run VRE on the first image so we know the shape of the output and assume it doesn't change
        write_buffer = _VREVideoWindow(frame_shape=first_img.shape, fps=video.fps)
    elif args.output_destination == "socket":
        assert hasattr(video_path, "write") and hasattr(video_path, "flush"), type(video_path)
        write_buffer = video_path
    elif args.output_destination == "stdout":
        write_buffer = sys.stdout.buffer
    else:
        raise NotImplementedError(args.output_destination)

    latencies = deque(maxlen=LATENCIES_MAX_SIZE)
    processing_time = 0
    start = datetime.now()
    title = "Frame: n/a. Processing: n/a (FPS: n/a)"
    while True:
        # Note: suport important to not do list() here because len(fd_frame_reader)==2**31
        for i in range(len(video)):
            now = datetime.now()
            # TODO(132): We should use VideoState from vre_video_player. Currently it is not respected.
            ix = int((now - start).total_seconds() * video.fps) % len(video) if args.realtime else i
            try:
                res = vre[ix]
                res = {k: res[k] for k in order}
                if isinstance(video.reader, FdFrameReader): # for streaming, we use the internal counter for frame ix
                    ix = video.reader.current_frame_ix
            except StopIteration as e:
                logger.info(f"StopIteration raised at {ix=}. Exitting.")
                raise e

            if len(latencies) > 0:
                processing_time = sum(latencies) / len(latencies)
                title = f"Frame: {ix}. Processing: {processing_time:.2f}ms (FPS: {1000/processing_time:.2f})"

            img = _get_img(res, args.disable_hud, title=title, output_size=args.output_size, rows_cols=args.rows_cols)
            write_buffer.write(img.tobytes())
            write_buffer.flush()

            latencies.append(took := (datetime.now() - now).total_seconds()  * 1000) # ms
            time.sleep(max((1 / video.fps) - took / 1000, 0))

def get_args() -> Namespace:
    """cli args"""
    parser = ArgumentParser()
    parser.add_argument("video_path", type=str)
    parser.add_argument("config_path", type=Path)
    # generic parameters
    parser.add_argument("--output_size", type=int, nargs=2, help="(h, w). Must be set if output_dest is stdout/socket")
    parser.add_argument("--rows_cols", type=int,nargs=2,
                        help="(r, c). The grid shape for collage_fn. If not set: square based on #representations")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--representations", nargs="+", help="Subset of representations to run VRE for")
    parser.add_argument("--disable_hud", action="store_true")
    parser.add_argument("--output_destination", choices=OUTPUT_DESTINATIONS, default="vre_video_player")
    # parameters for video_path='-' or video_path='tcp://ip:port'
    parser.add_argument("--input_size", nargs=2, type=int)
    parser.add_argument("--disable_async_worker", action="store_true",
                        help="Set this to true for sync streaming like reading from an mp4. Keep it on for real time")
    parser.add_argument("--fps", type=float, help="The FPS of the incoming source. If unknown, set to 30.", default=30)
    args = parser.parse_args()

    if args.output_size is not None:
        assert all(hw > 0 for hw in args.output_size), args.output_size
    if args.video_path == "-" or args.video_path.startswith("tcp://"):
        assert args.input_size is not None
    else:
        assert args.disable_async_worker is False, "should be set only for stdin read"
    if args.output_destination in ("socket", "stdout"):
        assert args.output_size is not None, "Must be explicit (look at vre frame) and match the right side of the pipe"

    return args

if __name__ == "__main__":
    main(get_args())
