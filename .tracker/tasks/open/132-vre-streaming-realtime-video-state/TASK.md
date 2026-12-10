# vre_streaming: --realtime respects the player's VideoState

**Created**: 2026-12-10
**Priority**: 3
**Closed**: n/a

**Labels**: streaming

## Description

With `--output_destination vre_video_player`, the player's keys (space pause, left/right seek, `-`/`=` speed) change
`VideoState`, but `vre_streaming` never reads it back: the frame index comes from wall-clock time (`--realtime`) or the
loop counter. The keys do nothing. `vre_streaming.py` main loop marks it with `TODO(132)`.

`_VREVideoWindow` owns the `VideoState`; the main loop should take `ix` from it (current_frame, is_paused,
fps_multiplier), like `read_loop` in `vre_video/video_player.py` does. Only for seekable inputs: stdin/tcp
(`FdFrameReader`) cannot seek, so there only pause applies (or nothing).

## Done when

- [ ] pause / seek / speed keys work for file inputs with the player
- [ ] stdin/tcp inputs keep working (keys documented as no-op or pause-only)
- [ ] `TODO(132)` removed
