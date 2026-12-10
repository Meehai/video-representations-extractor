import sys
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose
from vre_video import VREVideo
from vre import VRE
from vre.utils import get_project_root, MemoryData, DiskData, ReprOut
from vre.representations import TaskMapper
from vre.representations.mixins import NpIORepresentationMixin

sys.path.append(str(get_project_root() / "test/vre"))
from fake_representation import FakeRepresentation

class FakeQuantizedRepresentation(FakeRepresentation):
    """memory_fmt is (H, W, 1) float32 in [0:1], disk_fmt is (H, W) uint8 in [0:255]"""
    def compute(self, video: VREVideo, ixs: list[int], dep_data: list[ReprOut] | None = None) -> ReprOut:
        return ReprOut(frames=video[ixs], output=MemoryData(video[ixs][..., 0:1] / 255).astype(np.float32), key=ixs)

    def memory_to_disk_fmt(self, memory_data: MemoryData) -> DiskData:
        return (np.array(memory_data[..., 0]) * 255).round().astype(np.uint8)

    def disk_to_memory_fmt(self, disk_data: DiskData) -> MemoryData:
        return MemoryData(disk_data[..., None].astype(np.float32) / 255)

class FakeTaskMapper(NpIORepresentationMixin, TaskMapper):
    """concatenates its dependencies on the channels axis"""
    def merge_fn(self, dep_data: list[MemoryData]) -> MemoryData:
        return MemoryData(np.concatenate([x.astype(np.float32) for x in dep_data], axis=-1))

    def make_images(self, data: ReprOut) -> np.ndarray:
        raise NotImplementedError("no image is exported")

def test_TaskMapper_compute_from_dependencies_paths(tmp_path: Path):
    """a TaskMapper computed from its dependencies' files (as MultiTaskDataset does) equals what VRE stored for it"""
    video = VREVideo(np.random.default_rng(0).integers(0, 256, size=(3, 8, 10, 3), dtype=np.uint8), fps=1)
    rgb = FakeRepresentation("rgb", n_channels=3)
    quantized = FakeQuantizedRepresentation("quantized", n_channels=1)
    one = FakeTaskMapper("one", n_channels=3, dependencies=[rgb])
    two = FakeTaskMapper("two", n_channels=4, dependencies=[rgb, quantized])
    nested = FakeTaskMapper("nested", n_channels=5, dependencies=[two, quantized])
    vre = VRE(video, [rgb, quantized, one, two, nested]).set_io_parameters(binary_format="npz", image_format="not-set")
    _ = vre.run(tmp_path, frames=[0, 1, 2])

    y_one = one.compute_from_dependencies_paths(tmp_path / "rgb/npz/1.npz") # one dependency: a single Path
    y_two = two.compute_from_dependencies_paths([tmp_path / "rgb/npz/1.npz", tmp_path / "quantized/npz/1.npz"])
    y_nested = nested.compute_from_dependencies_paths([tmp_path / "two/npz/1.npz", tmp_path / "quantized/npz/1.npz"])

    assert all(isinstance(y, MemoryData) for y in [y_one, y_two, y_nested]), [type(y) for y in [y_one, y_two, y_nested]]
    assert_allclose(y_one, one.disk_to_memory_fmt(one.load_from_disk(tmp_path / "one/npz/1.npz")))
    assert_allclose(y_two, two.disk_to_memory_fmt(two.load_from_disk(tmp_path / "two/npz/1.npz")))
    assert_allclose(y_nested, nested.disk_to_memory_fmt(nested.load_from_disk(tmp_path / "nested/npz/1.npz")))
