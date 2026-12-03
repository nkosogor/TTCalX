"""aoflag_gpu.flag_window_amp: the strategy without its final threshold_timestep_rms(4).

flag_hour_amp may add only whole (time, baseline) columns to flag_window_amp's mask (the final test flags
time steps), and the two agree everywhere else; private work buffers (make_work) give the same result."""
import numpy as np
import pytest


def _cupy_ok() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


needs_cupy = pytest.mark.skipif(not _cupy_ok(), reason="needs CuPy + a CUDA device")


@needs_cupy
def test_window_is_the_strategy_without_the_final_timestep_test():
    import cupy as cp
    from ttcalx_imager import aoflag_gpu as ag
    rng = np.random.default_rng(4)
    nt, nr, nf = 96, 40, 48
    d = (rng.normal(size=(nt, nr, nf, 4)) + 1j * rng.normal(size=(nt, nr, nf, 4))).astype(np.complex64)
    d[rng.random((nt, nr, nf)) < 0.01] *= 40
    d[:, :, 7] *= 20
    d[nt // 2] *= 8
    d[nt // 3, 5] *= 30
    f = rng.random((nt, nr, nf)) < 0.02
    f[:, 3] = True
    amp = cp.asarray(ag.amplitude(d))
    orig = cp.asarray(f.astype(np.uint8))
    hour = ag.flag_hour_amp(amp, orig).get() != 0
    win, crms = ag.flag_window_amp(amp, orig)
    win = win.get() != 0
    crms = crms.get()
    assert np.all(win <= hour)                                    # the final test only adds flags
    extra = hour & ~win
    col = extra.any(axis=2)                                       # (time, row) columns the final test flagged
    assert np.array_equal(extra, col[:, :, None] & ~win)          # ... whole columns
    assert col.any()
    assert np.isnan(crms[3]).all() and np.isfinite(crms[np.arange(nr) != 3]).any()
    w = ag.make_work(16, nf, nt)                                  # private buffers: same result
    win2, crms2 = ag.flag_window_amp(amp, orig, work=w)
    assert np.array_equal(win2.get() != 0, win)
    assert np.array_equal(crms2.get(), crms, equal_nan=True)


def test_make_work_checks_sizes():
    from ttcalx_imager import aoflag_gpu as ag
    with pytest.raises(ValueError):
        ag.make_work(0, 48, 10)
    with pytest.raises(ValueError):
        ag.make_work(4, ag.MAX_CHAN + 1, 10)
