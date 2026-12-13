from io import BytesIO
import numpy as np
import pytest
from vre_video.readers import FdFrameReader

def test_FdFrameReader_async_worker_stops_at_end_of_stream():
    frames = np.stack([np.full((4, 6, 3), v, dtype=np.uint8) for v in (1, 1, 2)])
    reader = FdFrameReader(BytesIO(frames.tobytes() + b"truncated"), resolution=(4, 6), fps=30)
    reader.worker.join(timeout=5)
    assert not reader.worker.is_alive()
    assert reader.current_frame_ix == 2 # the repeated frame is not counted as a new one
    with pytest.raises(StopIteration):
        reader[0]

def test_FdFrameReader_sync_reads_every_frame_then_stops():
    frames = np.stack([np.full((4, 6, 3), v, dtype=np.uint8) for v in (1, 2)])
    reader = FdFrameReader(BytesIO(frames.tobytes() + b"truncated"), resolution=(4, 6), fps=30, async_worker=False)
    assert np.array_equal(reader[0], frames[0])
    assert np.array_equal(reader[1], frames[1])
    with pytest.raises(StopIteration):
        reader[2]
