#!/usr/bin/env python3
"""
vre_video_player - a simple video player using tkinter
Usage: ./vre_video_player.py VIDEO [--hud_font_color 255 0 0] [--hud_font_size R G B] [--stats_path STATS.CSV]
                                    [--input_size H W]
If VIDEO is stdin ("-") or a socket (tcp://), '--input_size' must be set as it's passed to VREVideo.
"""
import tkinter as tk
from argparse import ArgumentParser, Namespace
from queue import Queue, Empty
from datetime import datetime
from dataclasses import dataclass, field
import time
import sys
import threading
from PIL import Image, ImageTk
import numpy as np

from vre_video.utils import logger, image_add_text
from vre_video import VREVideo

TIMEOUT_READ_S = 2
TIMEOUT_WRITE_S = 0.5

@dataclass
class VideoState:
    """Holds the state of the video. Shared by the UI and the read_loop (main reading thread)"""
    frame_shape: tuple[int, int, int]
    total_frames: int
    fps: float
    fps_multiplier: float = 1.0
    is_paused: bool = False
    font_color: tuple[int, int, int] = (255, 0, 0)
    font_size: int | None = None
    current_frame: int = 0
    video_path: str = ""
    stats_path: str | None = None
    stats: list = field(default_factory=list)
    show_hud: bool = True

    def __post_init__(self):
        self.font_size = self.font_size or max(10, self.frame_shape[1] // 50)

class VideoPlayer(threading.Thread):
    """with the help of the chat-ge-pe-tees"""
    def __init__(self, queue: Queue, video_state: VideoState, **kwargs):
        super().__init__(**kwargs)
        self.queue = queue
        self.video_state = video_state

        self.root: tk.Tk | None = None
        self.canvas: tk.Canvas | None = None
        self._image_item: int | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._frame_counter = 0
        self._fps_counter = np.full(100, dtype=np.float32, fill_value=float("nan"))
        self._closed: bool = False

    def on_key_press(self, e: tk.Event):
        """event callback for key presses"""
        if e.char == "-":
            self.video_state.fps_multiplier = max(self.video_state.fps_multiplier / 2, 0.25)
            logger.info(f"Speed: {self.video_state.fps_multiplier}x")
        if e.char == "=":
            self.video_state.fps_multiplier = min(self.video_state.fps_multiplier * 2, 4.0)
            logger.info(f"Speed: {self.video_state.fps_multiplier}x")
        if e.keycode == 9: # esc
            logger.info(f"ESC pressed, closing")
            self.close()
        if e.keycode == 65: # space
            self.video_state.is_paused = not self.video_state.is_paused
        if e.keycode == 113: # left arrow -> jump half a second back
            prev_frame = max(0, self.video_state.current_frame + self.video_state.fps // 3)
            logger.info(f"Going back from {self.video_state.current_frame} to {prev_frame}")
            self.video_state.current_frame = int(prev_frame)
        if e.keycode == 114: # right arrow -> jump half a second forward
            next_frame = min(self.video_state.total_frames, self.video_state.current_frame + self.video_state.fps // 3)
            logger.info(f"Going forward from {self.video_state.current_frame} to {next_frame}")
            self.video_state.current_frame = int(next_frame)
        if e.char == "i":
            self.video_state.show_hud = not self.video_state.show_hud

    def run(self):
        """main loop of the window thread"""
        self.root = tk.Tk()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.title(self.video_state.video_path)
        self.canvas = tk.Canvas(self.root, width=self.video_state.frame_shape[1],
                                height=self.video_state.frame_shape[0], highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<KeyPress>", self.on_key_press)
        self.canvas.focus_set()
        self._image_item = self.canvas.create_image(0, 0, anchor=tk.NW)

        while True:
            now = datetime.now()
            self.root.update()
            if self._closed:
                break

            try:
                img_arr = self.queue.get(block=True, timeout=TIMEOUT_READ_S * 10**(self._frame_counter == 0)) # * 10s
            except Empty:
                logger.warning("Empty queue. Exitting")
                self.close()
                break

            if self.video_state.show_hud:
                avg_fps = np.nanmean(self._fps_counter) if self._frame_counter > 0 else 0
                text = ""
                if self.video_state.current_frame != 0:
                    text = f"Frame: {self.video_state.current_frame}. "
                text += f"Avg fps: {avg_fps:.2f}"
                img_arr = image_add_text(img_arr, text=text, position=(0, 18), font_size_px=self.video_state.font_size,
                                         font_color=self.video_state.font_color)

            pil_img = Image.fromarray(img_arr)
            cw, ch, w, h = self.canvas.winfo_width(), self.canvas.winfo_height(), pil_img.width, pil_img.height
            # Resize the image based on the video player size
            if cw > 1 and ch > 1: # canvas is 1x1 until the window is mapped
                scale = min(cw / w, ch / h)
                new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
                pil_img = pil_img.resize(new_size, Image.Resampling.BILINEAR)

            self._photo = ImageTk.PhotoImage(image=pil_img)
            self.canvas.itemconfig(self._image_item, image=self._photo)

            self._frame_counter += 1
            if not self.video_state.is_paused:
                took = (datetime.now() - now).total_seconds()
                self._fps_counter[self._frame_counter % len(self._fps_counter)] = 1 / took

    def close(self):
        """Closes the video player"""
        self._closed = True
        self.root.destroy()

def read_loop(video: VREVideo, video_state: VideoState, q: Queue):
    """simply reads the current frame as given by video.current_frame and writes to the queue."""
    while True:
        try:
            q.put(video[video_state.current_frame], timeout=TIMEOUT_WRITE_S)
        except Exception as e:
            logger.info(f"Program closed: {e}")
            sys.exit(0)

        if video_state.stats_path is not None:
            raise NotImplementedError
            # stats.append(datetime.now().replace(tzinfo=None).isoformat())
            # if len(stats) % 100 == 0 and len(stats) > 0:
            #     with open(stats_path, "w" if len(stats) == 100 else "a") as fp:
            #         fp.write("frame,timestmap\n"+"\n".join(f"{i},{row}" for i, row in enumerate(stats)))

        next_frame = (video_state.current_frame + (not video_state.is_paused)) % len(video)  # +0 or +1
        video_state.current_frame = int(next_frame)
        time.sleep(1 / (video.fps * video_state.fps_multiplier))

def get_args() -> Namespace:
    """cli args"""
    parser = ArgumentParser()
    parser.add_argument("video_path")
    parser.add_argument("--input_size", nargs=2, type=int, help="Must be set if video_path is a socket or stdin")
    parser.add_argument("--fps", type=float, help="Must be set if video_path is a socket or stdin. If webcam, use 1.")
    parser.add_argument("--stats_path", help="If set, it will output a per-frame stats file with timestamps for fps")
    parser.add_argument("--hud_font_size", type=int, help="Size in pixels. If not set, will use a default")
    parser.add_argument("--hud_font_color", help="R G B tuple. If not set, defaults to white.", nargs=3, type=int)
    args = parser.parse_args()
    if args.video_path == "-":
        assert args.input_size is not None, "--input_size must be set when reading frames from socket/stdin"
        assert args.fps is not None, "--fps must be set when reading frames from socket/stdin"
    return args

def main(args: Namespace):
    """main fn"""
    q = Queue(maxsize=1)
    reader_kwargs = {}
    if args.video_path == "-":
        reader_kwargs = {"resolution": args.input_size, "fps": args.fps, "async_worker": True}
    video = VREVideo(args.video_path, **reader_kwargs)
    video_state = VideoState(frame_shape=video.frame_shape, total_frames=len(video),
                             fps=video.fps, video_path=args.video_path, stats_path=args.stats_path)
    VideoPlayer(q, video_state).start()
    read_loop(video, video_state, q)

if __name__ == "__main__":
    main(get_args())
