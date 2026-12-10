# vre_streaming: vre video player replaces matplotlib

**Created**: 2026-12-10
**Priority**: 2
**Closed**: 2026-12-10

**Labels**: streaming, docs

## Description

`vre_streaming` shows frames in the tkinter vre video player (`vre_video.video_player`, `pkg/vre-video`) instead of
matplotlib. Branch `vre-streaming-vre-video-player`.

- `--output_destination`: `vre_video_player` (default), `stdout`, `socket`. `matplotlib` is gone.
- `--output_size`: optional for the player (native collage size if unset), required for stdout/socket, where it must
  match the reader (e.g. `ffplay -video_size WxH`). `_get_frame_shape` runs vre on frame 0 to size the window.
- Player (moved from `examples/vre-video-player/` to `vre_video/video_player.py`, CLI `vre_video_player`): `VideoContainer` -> `VideoState` dataclass (no `VREVideo` inside, so any producer
  can feed it); resizable window, frames scaled to fit (aspect kept); one canvas image item reused (was one per frame,
  unbounded); `close()` on Esc / window X / empty queue (no `TclError`); seeks clamped to `[0, total_frames - 1]`;
  `--hud_font_size` / `--hud_font_color` reach `VideoState`; `--stats_path` dropped (was a stub).
- Docs: `examples/vre_streaming/README.md`, `how2webcam.md`, `docs/source/cli-tools/PAGE.md`. Examples use the player
  unless they target ffplay/ffmpeg or a socket.
- `setup.py`: pytest / pytest-rerunfailures pinned.

Memory: ~1.9 GB RES is torch + CUDA + weights, same with `--output_destination stdout`; the player adds ~50 MB.

Known caveats (not addressed here):
- `--realtime` ignores the player's pause / seek / speed keys (`VideoState` is not read back by `vre_streaming`, see 132).
- stdin/tcp input: frame 0 is consumed by `_get_frame_shape` and not shown.
- The player edits live in `pkg/vre-video` only; they go upstream (vre-video) after the merge, then the pin is bumped.

## Done when

- [x] player is the default destination; `--output_size` rules as above
- [x] player: resize to window, clean close, no canvas item growth
- [x] docs updated
