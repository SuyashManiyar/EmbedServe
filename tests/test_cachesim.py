import collections
import subprocess
from pathlib import Path

import numpy as np
import pytest

SIM = Path(__file__).parents[1] / "scripts" / "cachesim"


@pytest.mark.skipif(not SIM.exists(), reason="build scripts/cachesim first (see its header)")
def test_cachesim_matches_reference_lru_and_bounds(tmp_path):
    rng = np.random.default_rng(0)
    trace = (rng.zipf(1.2, 50_000) % 2000).astype(np.uint32)
    path = tmp_path / "t.u32"
    trace.tofile(path)
    caps = [0, 20, 200, 2000]
    out = subprocess.run([str(SIM), str(path), "2000", *map(str, caps)],
                         capture_output=True, text=True, check=True).stdout
    hits = {(p, int(c)): int(h) for p, c, h, _ in (line.split() for line in out.splitlines())}

    def lru(cap):
        d, h = collections.OrderedDict(), 0
        for k in trace.tolist():
            if k in d:
                h += 1
                d.move_to_end(k)
            elif cap:
                d[k] = 1
                if len(d) > cap:
                    d.popitem(last=False)
        return h

    compulsory = len(trace) - len(np.unique(trace))
    for c in caps:
        assert hits["lru", c] == lru(c)
        assert hits["belady", c] >= max(hits["lru", c], hits["s3fifo", c])
    assert hits["lru", 2000] == hits["s3fifo", 2000] == hits["belady", 2000] == compulsory


@pytest.mark.skipif(not SIM.exists(), reason="build scripts/cachesim first (see its header)")
@pytest.mark.parametrize("cap", [1, 10, 37, 200])
def test_cpp_s3fifo_hot_tier_matches_cachesim(tmp_path, cap):
    from embedserve.tiers import InMemoryColdTier, TierManager, cpp_available

    if not cpp_available():
        pytest.skip("C++ extension not built")
    rng = np.random.default_rng(cap)
    trace = (rng.zipf(1.1, 30_000) % 1000).astype(np.uint32)
    path = tmp_path / "t.u32"
    trace.tofile(path)
    out = subprocess.run([str(SIM), str(path), "1000", str(cap)], capture_output=True, text=True, check=True).stdout
    want = {p: int(h) for p, _, h, _ in (line.split() for line in out.splitlines())}
    for backend, policy in [("cpp", "lru"), ("cpp_s3fifo", "s3fifo")]:
        tm = TierManager(1, cap, InMemoryColdTier(dim=1), hot_backend=backend)
        tm.load(0, np.arange(1000), np.zeros((1000, 1), dtype=np.float32))
        for k in trace.tolist():  # one key per lookup: no batch effects
            tm.lookup(0, [k])
        assert tm.hits == want[policy], backend
        assert len(tm.hot) <= cap
