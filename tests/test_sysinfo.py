import sys

import numpy as np
import pytest

from embedserve.sysinfo import disk_bytes_read, evict_from_page_cache, lifetime_peak_footprint


def test_counters_are_nonnegative_where_supported():
    read = disk_bytes_read()
    assert read is None or read >= 0
    footprint = lifetime_peak_footprint()
    if sys.platform == "darwin":
        assert footprint is not None and footprint > 0


def test_evict_leaves_contents_unchanged(tmp_path):
    data = np.random.default_rng(0).integers(0, 255, size=1 << 20, dtype=np.uint8)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.bin").write_bytes(data.tobytes())
    (tmp_path / "empty.bin").write_bytes(b"")
    evict_from_page_cache(tmp_path)
    evict_from_page_cache(tmp_path / "sub" / "a.bin")
    assert (tmp_path / "sub" / "a.bin").read_bytes() == data.tobytes()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS disk counter")
def test_evicted_file_is_read_from_disk(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(np.random.default_rng(1).bytes(8 << 20))
    path.read_bytes()  # now cached
    evict_from_page_cache(path)
    before = disk_bytes_read()
    path.read_bytes()
    assert disk_bytes_read() - before >= 4 << 20
