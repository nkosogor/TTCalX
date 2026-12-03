"""aoflag_gpu: bit-exact AOFlagger 3.2 (LWA_opt_GH1.lua) band-hour flagging on the GPU.

The expected flags (tests/data/aoflag_ref_*.npz) come from AOFlagger's Python API on the
deterministic inputs of aoflag_fixture.py.  The long-double emulation is checked against the
host's x87 long double when g++ is available (x86-64)."""
import os
import platform
import shutil
import subprocess

import numpy as np
import pytest

from aoflag_fixture import CASES, make_inputs

HERE = os.path.dirname(os.path.abspath(__file__))


def _cupy_ok():
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


CUPY = _cupy_ok()
needs_cupy = pytest.mark.skipif(not CUPY, reason="needs CuPy + a CUDA device")


def _expected(name):
    z = np.load(os.path.join(HERE, "data", "aoflag_ref_%s.npz" % name))
    shape = tuple(int(v) for v in z["shape"])
    return np.unpackbits(z["bits"])[: int(np.prod(shape))].astype(bool).reshape(shape)


def test_constants():
    from ttcalx_imager.aoflag_gpu import constants
    c = constants()
    assert c[9:18].view(np.int32).tolist() == [1, 2, 4, 8, 16, 32, 64, 128, 256]
    assert c[0] == np.float32(6.0)
    assert c[18 + 8] == 1.0 and c[35 + 13] == 1.0       # kernel centres


@pytest.mark.skipif(shutil.which("g++") is None or platform.machine() != "x86_64",
                    reason="needs g++ on x86-64 (x87 long double)")
def test_long_double_emulation(tmp_path):
    src = tmp_path / "t.cpp"
    src.write_text(r'''
#include "aoflag_gpu.cu"
#include <cstdio>
#include <random>
#include <cstring>
static bool same(float a, float b) { return (std::isnan(a) && std::isnan(b)) || memcmp(&a, &b, 4) == 0; }
int main() {
  std::mt19937_64 g(7); std::vector<float> v(400); long bad = 0;
  for (int it = 0; it < 200000; ++it) {
    int n = 1 + g() % 300;
    for (int i = 0; i < n; ++i) {
      double u = std::uniform_real_distribution<double>(0, 1)(g);
      float x = (float)ldexp(u, (int)(g() % 120) - 60 + (it % 3 == 0 ? 0 : (it % 3 == 1 ? -100 : 60)));
      v[i] = std::isfinite(x) ? x : 1.0f;
    }
    long double s = 0; xf e = xf_zero();
    for (int i = 0; i < n; ++i) { float p = v[i] * v[i]; s += p; e = rms_add(e, v[i]); }
    if (!same((float)sqrtl(s / (size_t)n), rms_from(e, n))) ++bad;
    double mean = v[g() % n]; long double s2 = 0; xf e2 = xf_zero();
    for (int i = 0; i < n; ++i) { s2 += (v[i] - mean) * (v[i] - mean); e2 = sd_add(e2, v[i], mean); }
    if (!same((float)sqrtl(s2 / (size_t)n), sd_from(e2, n))) ++bad;
  }
  printf("%ld\n", bad); return bad != 0;
}
''')
    import ttcalx_imager
    inc = os.path.dirname(ttcalx_imager.__file__)
    exe = tmp_path / "t"
    subprocess.check_call(["g++", "-O2", "-ffp-contract=off", "-std=c++14", "-I", inc, "-o",
                           str(exe), str(src)])
    assert subprocess.run([str(exe)]).returncode == 0


@needs_cupy
@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_aoflagger(name):
    from ttcalx_imager.aoflag_gpu import flag_hour
    d, f = make_inputs(name)
    ref = _expected(name)
    out = flag_hour(d, f, batch=7)                       # several batches incl. a partial one
    assert out.dtype == bool and out.shape == f.shape
    new = out.any(axis=3)
    assert np.array_equal(out, f | new[..., None])      # OR'd into every correlation
    assert int((new != ref).sum()) == 0


@needs_cupy
def test_device_arrays_and_rows():
    import cupy as cp
    from ttcalx_imager.aoflag_gpu import flag_hour
    d, f = make_inputs("rfi40")
    ref = _expected("rfi40")
    rows = np.arange(0, d.shape[1], 2)
    out = flag_hour(cp.asarray(d), cp.asarray(f), rows=rows, batch=5)
    assert isinstance(out, cp.ndarray)
    out = cp.asnumpy(out)
    assert np.array_equal(out[:, rows].any(axis=3), ref[:, rows])
    skip = np.setdiff1d(np.arange(d.shape[1]), rows)
    assert np.array_equal(out[:, skip], f[:, skip])     # rows not listed: unchanged


def test_strategy_guard(tmp_path):
    from ttcalx_imager.aoflag_gpu import STRATEGY_MD5, StrategyMismatch, check_strategy
    p = tmp_path / "other.lua"
    p.write_text("function execute(input) end\n")
    with pytest.raises(StrategyMismatch):
        check_strategy(str(p))
    real = "/lustre/ghellbourg/AOFlagger_strat_opt/LWA_opt_GH1.lua"
    if os.path.exists(real):
        check_strategy(real)
    assert len(STRATEGY_MD5) == 32


@needs_cupy
def test_bad_inputs_raise():
    from ttcalx_imager.aoflag_gpu import flag_hour
    d, f = make_inputs("len1")
    with pytest.raises(TypeError):
        flag_hour(d.astype(np.complex128), f)
    with pytest.raises(TypeError):
        flag_hour(d, f.astype(np.uint8))
    with pytest.raises(TypeError):
        flag_hour(d, f.astype(np.int32))
    with pytest.raises(ValueError):
        flag_hour(d[..., :2], f[..., :2])
    with pytest.raises(ValueError):
        flag_hour(d, f[:, :-1])
    with pytest.raises(IndexError):
        flag_hour(d, f, rows=[0, d.shape[1]])
    with pytest.raises(IndexError):
        flag_hour(d, f, rows=[-1])
    with pytest.raises(TypeError):
        flag_hour(d, f, rows=[0.5])


@needs_cupy
def test_batch_choice_and_buffers():
    from ttcalx_imager import aoflag_gpu as ag
    nb = ag.choose_batch(359, 48, 61776, mem_gb=6)
    assert 1 <= nb <= ag.MAX_GRID_Z // 4
    assert nb * ag.bytes_per_baseline(359, 48) <= 6e9
    assert ag.choose_batch(359, 48, 100000, mem_gb=1e6) <= ag.MAX_GRID_Z // 4
    d, f = make_inputs("rfi40")
    a = ag.flag_hour(d, f)               # automatic batch
    b = ag.flag_hour(d, f, batch=3)      # cached buffers replaced, same flags
    assert np.array_equal(a, b)
    ag.free_buffers()


@needs_cupy
def test_full_mask_modes():
    from ttcalx_imager.aoflag_gpu import flag_hour
    d, f = make_inputs("rfi40")
    f = f.copy()
    f[:, 1, :, 0] = True                 # initial mask (OR over correlations) full, one correlation set
    a = flag_hour(d, f)                  # "or": the full mask in every correlation (gsi aoflag_hour)
    assert a[:, 1].all()
    k = flag_hour(d, f, full_mask="keep")   # "keep": unchanged (fast-calibration aoflag_worker)
    assert np.array_equal(k[:, 1], f[:, 1])
    assert np.array_equal(a.any(axis=3), k.any(axis=3))
    others = np.ones(f.shape[1], bool)
    others[1] = False
    assert np.array_equal(a[:, others], k[:, others])
    with pytest.raises(ValueError):
        flag_hour(d, f, full_mask="drop")


@needs_cupy
def test_channel_limit():
    from ttcalx_imager import aoflag_gpu as ag
    n = ag.MAX_CHAN + 1
    with pytest.raises(ValueError):
        ag.flag_hour(np.zeros((2, 1, n, 4), np.complex64), np.zeros((2, 1, n, 4), bool))


@needs_cupy
def test_out_argument():
    import cupy as cp
    from ttcalx_imager.aoflag_gpu import flag_hour
    d, f = make_inputs("rfi40")
    ref = flag_hour(d, f)
    o = np.zeros_like(f)
    assert flag_hour(d, f, rows=[], out=o) is o and np.array_equal(o, f)     # no rows: copy of flags
    o = np.zeros_like(f)
    assert flag_hour(d, f, out=o) is o and np.array_equal(o, ref)
    dg, fg = cp.asarray(d), cp.asarray(f)
    og = cp.zeros_like(fg)
    assert flag_hour(dg, fg, out=og) is og and np.array_equal(cp.asnumpy(og), ref)
    assert flag_hour(dg, fg, out=fg) is fg and np.array_equal(cp.asnumpy(fg), ref)   # in place
    with pytest.raises(TypeError):
        flag_hour(d, f, out=cp.zeros_like(fg))


@needs_cupy
@pytest.mark.parametrize("name", sorted(CASES))
def test_paths_identical(name, monkeypatch):
    """Early exits / shared-memory sumthreshold, page-locked in-place input, device arrays and the
    opt-in fused kernel give the same flags."""
    import cupy as cp
    from ttcalx_imager import aoflag_gpu as ag
    d, f = make_inputs(name)
    a = ag.flag_hour(d, f)
    monkeypatch.setattr(ag, "EARLY_EXIT", False)          # early exits off, shared-memory path kept
    assert np.array_equal(a, ag.flag_hour(d, f))
    monkeypatch.setattr(ag, "SUMTHR_SMEM_MAX", 0)         # ... and the global-memory path
    b = ag.flag_hour(d, f)
    monkeypatch.undo()
    assert np.array_equal(a, b)
    dp, fp = np.ascontiguousarray(d).copy(), np.ascontiguousarray(f).copy()
    ag.register_host(dp)
    ag.register_host(fp)
    try:
        assert ag.is_pinned(dp)
        c = ag.flag_hour(dp, fp, out=fp)
        assert c is fp and np.array_equal(a, fp)
    finally:
        ag.unregister_host(dp)
        ag.unregister_host(fp)
    g = cp.asnumpy(ag.flag_hour(cp.asarray(d), cp.asarray(f)))
    assert np.array_equal(a, g)
    monkeypatch.setenv("AOFLAG_GPU_FUSED", "1")
    h = cp.asnumpy(ag.flag_hour(cp.asarray(d), cp.asarray(f)))
    assert np.array_equal(a, h)
    ag.free_buffers()
