"""StreamingFlagger on the GPU: the exact window strategy, and the study's UNIFORM masks reproduced bit for bit.

* flag_window_amp is the strategy without its final timestep test: flag_hour_amp adds only whole (time,
  baseline) columns to its mask, and both agree everywhere else.
* On a real band-hour (the camB2 study: a past hour + a target hour of gsi flagger inputs), StreamingFlagger
  with float32 storage reproduces camB2's UNIFORM masks (masks/UNIFORM/<band>/mask.npy, written by
  cf2_pass1.py + cf2_score.py + write_mask.py) for the target hour.  The rows are a subset of the cross
  baselines (every part of the flagger works per baseline).  Data locations (skipped when absent):
    CAMERA_FLAG_PAST    past-hour dump dir   (default /lustre/nkosogor/winflag/peeled/55MHz_0309-0409UTC)
    CAMERA_FLAG_TARGET  target-hour dump dir (default /lustre/nkosogor/camB/dumps/55_reg)
    CAMERA_FLAG_REF     reference mask dir   (default /lustre/nkosogor/camB2/masks/UNIFORM/55)
    CAMERA_FLAG_ROWS    "<first>:<count>" cross rows (default 20480:2048), or "all"
  A dump dir holds amp.npy (nt, nrow, nchan, 4) |V|, mask_in.npy (nt, nrow, nchan), cross_rows.npy,
  antenna1.npy, antenna2.npy.  The dumps are read in row slices per time step (no memory map).
* On real rows whose amplitudes exceed float16's 65504 (the ~5-m baselines and the brightest rows of an 82 MHz
  band-hour), the float16 store (scaled per baseline) does not overflow and its flags stay within the float16
  rounding of the float32 store's:
    CAMERA_FLAG_WIDE    dump dir (default /lustre/nkosogor/camB/dumps/82_reg)
    CAMERA_FLAG_REPORT  optional JSON file for the comparison's numbers
"""
import json
import os

import numpy as np
import pytest

from ttcalx_imager.camera_flag import UNIFORM, CameraFlagConfig, StreamingFlagger


def _cupy_ok() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


needs_cupy = pytest.mark.skipif(not _cupy_ok(), reason="needs CuPy + a CUDA device")

PAST = os.environ.get("CAMERA_FLAG_PAST", "/lustre/nkosogor/winflag/peeled/55MHz_0309-0409UTC")
TARGET = os.environ.get("CAMERA_FLAG_TARGET", "/lustre/nkosogor/camB/dumps/55_reg")
REF = os.environ.get("CAMERA_FLAG_REF", "/lustre/nkosogor/camB2/masks/UNIFORM/55")
_have_data = all(os.path.exists(os.path.join(d, f)) for d, f in
                 ((PAST, "amp.npy"), (PAST, "mask_in.npy"), (TARGET, "amp.npy"), (TARGET, "mask_in.npy"),
                  (TARGET, "cross_rows.npy"), (REF, "mask.npy")))
needs_data = pytest.mark.skipif(not _have_data, reason="camB2 reference data not found (CAMERA_FLAG_* paths)")


def _rows(xr: np.ndarray) -> np.ndarray:
    spec = os.environ.get("CAMERA_FLAG_ROWS", "20480:2048")
    if spec == "all":
        return xr
    a, n = (int(x) for x in spec.split(":"))
    return xr[a:a + n]


def _read_rows(path: str, rows: np.ndarray) -> np.ndarray:
    """(nt, len(rows), ...) of a (nt, nrow, ...) .npy file, read run by run of consecutive rows per time step."""
    rows = np.asarray(rows, np.int64)
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0(f) if version == (1, 0)
                                 else np.lib.format.read_array_header_2_0(f))
        assert not fortran
        off = f.tell()
        tail = tuple(shape[2:])
        per_row = int(np.prod(tail, dtype=np.int64)) * dtype.itemsize
        cuts = np.flatnonzero(np.diff(rows) != 1) + 1
        runs = [(int(r[0]), len(r)) for r in np.split(rows, cuts)]
        out = np.empty((shape[0], rows.size) + tail, dtype)
        for t in range(shape[0]):
            j = 0
            for r0, n in runs:
                f.seek(off + (t * shape[1] + r0) * per_row)
                out[t, j:j + n] = np.fromfile(f, dtype, count=n * per_row // dtype.itemsize).reshape((n,) + tail)
                j += n
    return out


def _load(d: str, rows: np.ndarray):
    return _read_rows(os.path.join(d, "amp.npy"), rows), _read_rows(os.path.join(d, "mask_in.npy"), rows) != 0


@needs_cupy
@needs_data
def test_streaming_reproduces_camB2_uniform_masks():
    xr = np.load(os.path.join(TARGET, "cross_rows.npy"))
    rows = _rows(xr)
    ap, mp = _load(PAST, rows)
    at, mt = _load(TARGET, rows)
    ref = _read_rows(os.path.join(REF, "mask.npy"), rows)
    ntp, ntt = ap.shape[0], at.shape[0]
    assert ref.shape[0] == ntt
    cfg = CameraFlagConfig(store="float32")                       # the study's masks were made in float32
    assert cfg.key().startswith("120_12p60+h+P90+L.rollH.95")
    f = StreamingFlagger(len(rows), ap.shape[2], cfg)
    S = cfg.block
    r = ntp % S                                                   # blocks aligned to the target hour's start
    got = {}
    amp = np.concatenate([ap, at])
    msk = np.concatenate([mp, mt])
    for i in range(ntp + ntt):
        for d in f.push(amp[i], msk[i], new_hour=(i == ntp), new_block=(r > 0 and i == r), tag=i):
            got[d.index] = d.mask
    for d in f.flush():
        got[d.index] = d.mask
    f.close()
    diff = 0
    for t in range(ntt):
        diff += int((got[ntp + t] != (ref[t] != 0)).sum())
    assert diff == 0, f"{diff} flags differ from camB2 UNIFORM ({ntt} x {len(rows)} x {ap.shape[2]})"


@needs_cupy
@needs_data
def test_float16_store_is_close_to_float32():
    """float16 storage (the default) against float32 on the same rows: the study measured ~1e-3 of the added
    flags; here the bound is generous (fraction of all samples)."""
    xr = np.load(os.path.join(TARGET, "cross_rows.npy"))
    rows = _rows(xr)[:512]
    at, mt = _load(TARGET, rows)
    out = {}
    for store in ("float16", "float32"):
        f = StreamingFlagger(len(rows), at.shape[2], CameraFlagConfig(store=store))
        ms = []
        for i in range(at.shape[0]):
            ms += [d.mask for d in f.push(at[i], mt[i], new_hour=(i == 0))]
        ms += [d.mask for d in f.flush()]
        out[store] = np.stack(ms)
        f.close()
    frac = float((out["float16"] != out["float32"]).mean())
    assert frac < 1e-3, frac


def test_uniform_is_the_default():
    assert UNIFORM == CameraFlagConfig()
    assert UNIFORM.window == 120 and UNIFORM.lookahead == 12 and UNIFORM.past_bins == 10
    assert UNIFORM.history == 359 and UNIFORM.persist_frac == 0.9 and UNIFORM.lane == "full"
    assert UNIFORM.lane_frac == 0.95 and UNIFORM.store == "float16"


WIDE = os.environ.get("CAMERA_FLAG_WIDE", "/lustre/nkosogor/camB/dumps/82_reg")
_have_wide = all(os.path.exists(os.path.join(WIDE, f)) for f in
                 ("amp.npy", "mask_in.npy", "cross_rows.npy", "antenna1.npy", "antenna2.npy"))
# the ~5-m baselines that overflowed float16 in the 73 and 32 MHz validation replays, and the brightest rows at
# 82 MHz (up to 5e6)
WIDE_PAIRS = ((322, 331), (202, 205), (204, 205), (330, 339), (168, 174), (88, 192), (12, 18),
              (278, 279), (178, 179), (274, 275), (112, 114),
              (136, 137), (136, 138), (136, 139), (136, 140), (136, 142), (137, 138), (137, 139), (137, 140),
              (138, 139), (138, 142), (13, 282), (13, 346))


@needs_cupy
@pytest.mark.skipif(not _have_wide, reason="camB dump not found (CAMERA_FLAG_WIDE)")
def test_float16_store_without_overflow_on_short_baselines():
    """A real band-hour (cold start, UNIFORM) on rows whose amplitudes exceed 65504: the float16 store keeps
    them finite (store_overflow 0) and its flags differ from the float32 store's only at the float16-rounding
    level; no short baseline is flagged wholesale."""
    xr = np.load(os.path.join(WIDE, "cross_rows.npy"))
    a1 = np.load(os.path.join(WIDE, "antenna1.npy"))[xr]
    a2 = np.load(os.path.join(WIDE, "antenna2.npy"))[xr]
    pos = [int(i) for p in WIDE_PAIRS for i in np.flatnonzero((a1 == p[0]) & (a2 == p[1]))]
    pos = sorted(set(pos) | set(range(20480, 20480 + 1024)))
    rows = xr[pos]
    amp, msk = _load(WIDE, rows)
    with np.errstate(over="ignore"):
        naive = int(np.isinf(amp.astype(np.float16)).sum() - np.isinf(amp).sum())
    assert naive > 0, "the rows do not exceed float16's range: the test would not exercise the scaling"
    out, stats = {}, {}
    for store in ("float16", "float32"):
        f = StreamingFlagger(len(rows), amp.shape[2], CameraFlagConfig(store=store))
        ms = []
        for i in range(amp.shape[0]):
            ms += [d.mask for d in f.push(amp[i], msk[i], new_hour=(i == 0))]
        ms += [d.mask for d in f.flush()]
        out[store] = np.stack(ms)
        stats[store] = dict(store_overflow=f.stats["store_overflow"], store_underflow=f.stats["store_underflow"],
                            flagged=float(out[store].mean()))
        f.close()
    d = out["float16"] != out["float32"]
    per_row = d.mean(axis=(0, 2))
    short = [j for j, p in enumerate(pos) if (int(a1[p]), int(a2[p])) in WIDE_PAIRS]
    rep = dict(dump=WIDE, n_rows=len(rows), n_time=int(amp.shape[0]), naive_float16_overflow=naive,
               stats=stats, differ=int(d.sum()), differ_fraction=float(d.mean()),
               f16_only=int((out["float16"] & ~out["float32"]).sum()),
               f32_only=int((out["float32"] & ~out["float16"]).sum()),
               max_row_differ_fraction=float(per_row.max()),
               short_rows={f"{int(a1[pos[j]])}-{int(a2[pos[j]])}": dict(
                   differ_fraction=float(per_row[j]), f16_flagged=float(out["float16"][:, j].mean()),
                   f32_flagged=float(out["float32"][:, j].mean())) for j in short})
    print(json.dumps(rep, indent=1))
    if os.environ.get("CAMERA_FLAG_REPORT"):
        with open(os.environ["CAMERA_FLAG_REPORT"], "w") as fh:
            json.dump(rep, fh, indent=1)
    assert stats["float16"]["store_overflow"] == 0
    assert rep["differ_fraction"] < 1e-3, rep["differ_fraction"]
    assert rep["max_row_differ_fraction"] < 0.02, rep["max_row_differ_fraction"]
