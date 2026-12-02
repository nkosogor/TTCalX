"""aoflag_gpu amplitude entry point (flag_hour_amp) and provenance().

flag_hour_amp must give, bit for bit, the mask flag_hour ORs into every correlation: checked against the
stored CPU AOFlagger references (tests/data/aoflag_ref_*.npz) and against flag_hour on random band-hours.
The GPU tests skip without CuPy or a CUDA device; amplitude() and provenance() run anywhere."""
import os

import numpy as np
import pytest

from aoflag_fixture import CASES, make_inputs
from ttcalx_imager import aoflag_gpu as ag

HERE = os.path.dirname(os.path.abspath(__file__))


def _cupy_ok() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


needs_cupy = pytest.mark.skipif(not _cupy_ok(), reason="needs CuPy + a CUDA device")


def _expected(name):
    z = np.load(os.path.join(HERE, "data", "aoflag_ref_%s.npz" % name))
    shape = tuple(int(v) for v in z["shape"])
    return np.unpackbits(z["bits"])[: int(np.prod(shape))].astype(bool).reshape(shape)


def _case(nt, nrow, nf, seed):
    rng = np.random.default_rng(seed)
    d = (rng.normal(size=(nt, nrow, nf, 4)) + 1j * rng.normal(size=(nt, nrow, nf, 4))).astype(np.complex64)
    d[rng.random((nt, nrow, nf)) < 0.01] *= 40                      # RFI-like spikes
    d[:, :, nf // 3] *= 25                                          # a bad channel
    d[nt // 2] *= 12                                                # a bad timestep
    d[0, 1, 2, 3] = np.complex64(np.nan)
    f = np.zeros(d.shape, bool)
    f[:, 2] = True                                                  # a fully flagged row
    f[rng.random((nt, nrow, nf)) < 0.02, rng.integers(0, 4)] = True
    return d, f


def test_amplitude_is_rounded_float32_modulus():
    d, _ = _case(3, 4, 8, 0)
    re, im = d.real, d.imag
    ref = np.sqrt(np.add(np.multiply(re, re), np.multiply(im, im)))
    a = ag.amplitude(d)
    assert a.dtype == np.float32
    assert np.array_equal(a.view(np.uint32)[np.isfinite(ref)], ref.view(np.uint32)[np.isfinite(ref)])
    assert np.array_equal(np.isnan(a), np.isnan(ref))


def test_provenance_without_gpu():
    p = ag.provenance()
    assert p["strategy_md5"] == ag.STRATEGY_MD5
    assert len(p["source_sha256"]) == 64 and p["source_sha256"] == ag.source_sha256()
    assert p["module"].endswith("aoflag_gpu.py")
    assert p["package_version"]
    assert p["git_commit"] is None or len(p["git_commit"]) == 40
    assert ag.matches_pin(p["source_sha256"][:12], p)
    assert not ag.matches_pin("0" * 12, p)
    assert ag.matches_pin("", p)                                     # no pin: anything matches


@needs_cupy
@pytest.mark.parametrize("name", sorted(CASES))
def test_amp_matches_aoflagger(name):
    import cupy as cp
    d, f = make_inputs(name)
    ref = _expected(name)
    orig = cp.asarray(f.any(axis=3).astype(np.uint8))
    m = ag.flag_hour_amp(cp.asarray(ag.amplitude(d)), orig, batch=7).get()
    assert int((m.astype(bool) != ref).sum()) == 0


@needs_cupy
@pytest.mark.parametrize("nt,nrow,nf", [(6, 40, 192), (60, 30, 48), (359, 6, 48)])
def test_amp_equals_complex(nt, nrow, nf):
    import cupy as cp
    d, f = _case(nt, nrow, nf, nt)
    rows = np.flatnonzero(np.arange(nrow) % 7 != 0)
    ref = ag.flag_hour(cp.asarray(d), cp.asarray(f), rows=rows).get()
    orig = f.any(axis=3).astype(np.uint8)
    m = ag.flag_hour_amp(cp.asarray(ag.amplitude(d)), cp.asarray(orig), rows=rows).get()
    assert np.array_equal(m.astype(bool), ref.any(axis=3))
    assert np.array_equal(ref[:, rows], (f | m.astype(bool)[..., None])[:, rows])


@needs_cupy
def test_mask_in_place_and_rows_not_listed():
    import cupy as cp
    d, f = _case(20, 12, 48, 1)
    amp, orig = cp.asarray(ag.amplitude(d)), cp.asarray(f.any(axis=3).astype(np.uint8))
    before = orig.get()
    out = ag.flag_hour_amp(amp, orig, rows=np.array([1, 3]), mask=orig)
    assert out is orig
    o = out.get()
    others = [r for r in range(12) if r not in (1, 3)]
    assert np.array_equal(o[:, others], before[:, others])
    assert np.all(o[:, [1, 3]] >= before[:, [1, 3]])


@needs_cupy
@pytest.mark.parametrize("batch", [1, 3, None])
def test_batches_full_rows_unaligned(batch):
    import cupy as cp
    d, f = _case(48, 10, 48, 7)
    f[:, 5] = True                                                  # a second fully flagged row
    ref = ag.flag_hour(cp.asarray(d), cp.asarray(f)).get()
    amp = ag.amplitude(d)
    buf = cp.empty(amp.size + 1, cp.float32)                        # 4-byte offset: not float4-aligned
    a = buf[1:].reshape(amp.shape)
    a[...] = cp.asarray(amp)
    assert a.data.ptr % 16
    orig = cp.asarray(f.any(axis=3).astype(np.uint8))
    m = ag.flag_hour_amp(a, orig, batch=batch).get()
    assert np.array_equal(m.astype(bool), ref.any(axis=3))


@needs_cupy
def test_bad_inputs():
    import cupy as cp
    a = cp.zeros((4, 3, 8, 4), cp.float32)
    o = cp.zeros((4, 3, 8), cp.uint8)
    with pytest.raises(TypeError):
        ag.flag_hour_amp(a.get(), o)
    with pytest.raises(ValueError):
        ag.flag_hour_amp(a.astype(cp.float64), o)
    with pytest.raises(ValueError):
        ag.flag_hour_amp(a, o[:, :2])
    with pytest.raises(IndexError):
        ag.flag_hour_amp(a, o, rows=[0, 0])
    assert ag.flag_hour_amp(a, o, rows=[]).get().sum() == 0
