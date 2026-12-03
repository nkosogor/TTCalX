"""Streaming AOFlagger for a radio camera: final flags one block at a time, with a short look-ahead.

The whole-hour AOFlagger (``aoflag_gpu.flag_hour``) needs the complete band-hour before any snapshot can be
imaged.  ``StreamingFlagger`` decides the flags of every block of ``block`` snapshots (1 min at 10 s) once
``lookahead`` more snapshots (2 min) have arrived, from GPU-resident state.  Its default configuration is the
"UNIFORM" option-B setting chosen in the camB / camB2 studies (key ``120_12p60+h+P90+L.rollH.95``, one setting
for every band):

window   The exact AOFlagger strategy (LWA_opt_GH1, ``aoflag_gpu``) WITHOUT its final
         threshold_timestep_rms(4) on a ``window``-snapshot (20 min) full-resolution amplitude window that ends
         ``lookahead`` snapshots after the block, preceded by ``past_bins`` 1-min bins of the past (each bin's
         mean over its unflagged snapshots, repeated ``block`` times; a bin is flagged when fewer than
         ``bin_min_unflagged`` of its snapshots are unflagged).  The window starts at a block boundary.
h        AOFlagger's final timestep test (|v| > 4 sd, iterative, median-subtracted) per baseline over the
         trailing ``history`` (359) per-snapshot residual RMS values; each value comes from the window in which
         its snapshot was decided.
P90      Self-persistent cells: (baseline, channel) cells in the window mask for >= ``persist_frac`` of the
         trailing ``history`` snapshots (needs ``persist_min`` snapshots of history).
L.95     Hour-so-far lane: for every block, the FULL strategy on the current clock hour so far through the end of
         the block (before ``lane_min`` snapshots of the hour, on the trailing ``history`` snapshots); cells flagged
         in >= ``lane_frac`` of that span are flagged in the block.  ``lane="full"`` runs it at full resolution
         from a host ring buffer; ``lane="binned"`` runs it on the 1-min bins (all on the GPU, no host buffer;
         cheaper, not the studied setting); ``lane="off"`` drops it.

The final mask of a snapshot is window | h | P90 | lane, per (cross baseline, channel); the caller ORs it into
the 4 correlations, as the whole-hour flagger's mask is.  Fractions are quantised to 1/250 before the
thresholds, as in the study's reference implementation (camB2 ``cf2_pass1.py`` / ``cf2_score.py``); the masks
are checked bit for bit against that implementation's UNIFORM masks (tests/test_camera_flag_gpu.py, GPU + data)
and the bookkeeping against an index-based emulation of it (tests/test_camera_flag.py, no GPU).

Amplitudes are stored as ``store`` (float16 by default: ~4.7 GB of GPU state per band at 61776 x 48; the exact
float32 strategy runs on the up-cast values); ``store="float32"`` keeps them as given.  float16 storage is
scaled per (snapshot, baseline) by a power of two (``encode_f16``): the baseline's largest amplitude is stored in
[2**14, 2**15) and the int8 exponent beside it, and the up-cast multiplies by 2**k again (``decode_f16``).
Power-of-two scaling is exact, so the strategy sees every amplitude rounded to float16's 11 significant bits
with no overflow (short baselines reach 5e6, beyond float16's 65504) and full precision down to 2**-29 of the
baseline's maximum; smaller values are stored as float16 subnormals.  The 1-min bins are stored the same way.
``stats["store_overflow"]`` (finite amplitudes stored as inf; 0 by construction) and
``stats["store_underflow"]`` (non-zero amplitudes stored as float16 subnormals or zero) count the rest.

Usage (one band, snapshots in time order; amp = |V| per correlation as ``aoflag_gpu.amplitude``, mask = the OR
of the 4 input flags, both over the cross-correlation rows)::

    f = StreamingFlagger(n_rows, n_chan)                     # CuPy + the GPU AOFlagger
    for snap in stream:
        for d in f.push(amp, mask, new_hour=snap.first_of_hour, tag=snap.stem):
            image(d.tag, d.mask)                             # final flags, (n_rows, n_chan) bool
    for d in f.flush():                                      # end of the stream: no more look-ahead
        image(d.tag, d.mask)

``backend="numpy"`` with a ``strategy`` (e.g. ``ThresholdStrategy``) runs the same bookkeeping without a GPU
(tests, dry runs).  Not thread-safe: one caller thread per instance.

Failures (e.g. a GPU out of memory) leave the state usable.  ``push`` appends the snapshot (``n`` counts it) and
then decides the blocks that are ready.  An exception while appending leaves the state as it was before the call
(``n`` unchanged): the same push can be made again.  An exception while deciding leaves the snapshot appended,
keeps the decisions already made in that call, and leaves the block that failed undecided: ``decide()`` (or the
next ``push`` / ``flush``) decides it again and returns the kept decisions with the new ones, so every snapshot is
still decided once, in order, with the masks of an uninterrupted stream.  ``flush`` can be called again after an
exception.
"""
from __future__ import annotations

import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

LANE_MODES = ("full", "binned", "off")
STORE_DTYPES = ("float16", "float32")
QUANT = 250            # fractions are quantised to 1/QUANT before the thresholds (the reference's uint8 maps)


@dataclass(frozen=True)
class CameraFlagConfig:
    """Settings of StreamingFlagger; the defaults are the UNIFORM configuration (all bands)."""

    block: int = 6                 # snapshots per decision block (1 min at 10 s)
    window: int = 120              # full-resolution snapshots in the window (20 min)
    lookahead: int = 12            # snapshots after the block that its window includes (2 min)
    past_bins: int = 10            # 1-min bins of the past before the window (0 = none)
    bin_min_unflagged: int = 3     # a bin is flagged when fewer of its snapshots (at most its length) are unflagged
    history: int = 359             # trailing snapshots of the timestep-RMS history and of the persistence count
    ts_threshold: float = 4.0      # AOFlagger's threshold_timestep_rms(4)
    ts_max_iter: int = 100
    persist_frac: float = 0.90     # P90 (0 = off)
    persist_min: int = 60          # snapshots of history the persistent mask needs
    lane: str = "full"             # full | binned | off
    lane_frac: float = 0.95
    lane_min: int = 60             # snapshots of the clock hour before the lane runs on the hour so far
    store: str = "float16"         # float16 | float32
    lane_capacity: int = 400       # full lane: host ring (snapshots); must hold the hour so far + the look-ahead
    # memory knobs (the masks do not depend on them: rows and baselines are flagged independently)
    row_batch: int = 1024          # rows per window / lane gather on the device
    window_mem_gb: float = 1.0     # work memory of the window strategy
    lane_mem_gb: float = 1.0       # work memory of the lane strategy
    host_threads: int = 4          # threads gathering the full lane's rows from the host ring

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        def pos_int(name: str, v: Any, minimum: int = 1) -> None:
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < minimum:
                raise ValueError(f"camera flagger: {name} must be an integer >= {minimum}, got {v!r}")
        for name in ("block", "window", "history", "row_batch", "host_threads", "ts_max_iter"):
            pos_int(name, getattr(self, name))
        for name in ("lookahead", "past_bins", "bin_min_unflagged", "persist_min", "lane_min"):
            pos_int(name, getattr(self, name), 0)
        if self.window < self.block + self.lookahead:
            raise ValueError(f"camera flagger: window ({self.window}) must cover the block and the look-ahead "
                             f"({self.block} + {self.lookahead})")
        if self.lane not in LANE_MODES:
            raise ValueError(f"camera flagger: lane must be one of {LANE_MODES}, got {self.lane!r}")
        if self.store not in STORE_DTYPES:
            raise ValueError(f"camera flagger: store must be one of {STORE_DTYPES}, got {self.store!r}")
        for name in ("persist_frac", "lane_frac"):
            v = getattr(self, name)
            if not (isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0):
                raise ValueError(f"camera flagger: {name} must be in [0, 1], got {v!r}")
        if not float(self.ts_threshold) > 0:
            raise ValueError(f"camera flagger: ts_threshold must be > 0, got {self.ts_threshold!r}")
        if self.lane == "full" and self.lane_capacity < self.history + self.lookahead + 2 * self.block:
            raise ValueError(f"camera flagger: lane_capacity ({self.lane_capacity}) must hold history + "
                             f"lookahead + 2 blocks ({self.history + self.lookahead + 2 * self.block})")
        for name in ("window_mem_gb", "lane_mem_gb"):
            if not float(getattr(self, name)) > 0:
                raise ValueError(f"camera flagger: {name} must be > 0")

    @property
    def prefix(self) -> int:
        """Snapshots of up-sampled past bins before a full window."""
        return self.past_bins * self.block

    @property
    def lane_bins(self) -> int:
        """Binned lane: trailing bins before the hour has lane_min snapshots (ceil(history / block))."""
        return -(-self.history // self.block)

    def key(self) -> str:
        """The study's variant key, e.g. 120_12p60+h+P90+L.rollH.95."""
        k = f"{self.window}_{self.lookahead}" + (f"p{self.prefix}" if self.past_bins else "") + "+h"
        if self.persist_frac > 0:
            k += f"+P{int(round(self.persist_frac * 100))}"
        if self.lane != "off":
            k += f"+L.{'rollH' if self.lane == 'full' else 'dsH'}.{int(round(self.lane_frac * 100))}"
        return k + ("" if self.store == "float32" else ".fp16")

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


UNIFORM = CameraFlagConfig()


@dataclass
class Decision:
    """The final flags of one snapshot."""

    index: int                 # position in the stream (0 = first pushed)
    tag: Any                   # the caller's tag given to push (e.g. the snapshot stem)
    block: int                 # block number in the stream
    mask: np.ndarray           # (n_rows, n_chan) bool: window | timestep | persistent | lane
    lookahead: int             # snapshots after the block that its window saw (< config.lookahead at a flush)
    parts: Optional[Dict[str, Any]] = None   # keep_parts=True: window (R, F) bool, crms (R,) float32,
    #                                          timestep (R,) bool, persistent / lane (R, F) bool or None


@dataclass
class _Block:
    index: int
    start: int
    end: Optional[int]         # None while open
    hour_start: int            # stream index of the hour's first snapshot
    hour_block0: int           # block number of the hour's first block


# ---------------------------------------------------------------------------------------------- strategies

class AOFlaggerStrategy:
    """The exact GPU AOFlagger (``aoflag_gpu``) as StreamingFlagger's strategy: ``window`` without the final
    timestep test (flag_window_amp), ``full`` the complete strategy (flag_hour_amp).  ``module`` replaces the
    installed ``ttcalx_imager.aoflag_gpu`` (e.g. a pinned file loaded by the caller)."""

    def __init__(self, module=None, window_mem_gb: float = 1.0, lane_mem_gb: float = 2.0):
        if module is None:
            from . import aoflag_gpu as module
        self.ag = module
        self.window_mem = float(window_mem_gb) * 1e9
        self.lane_mem = float(lane_mem_gb) * 1e9
        self._work: Dict[Tuple[int, int], Any] = {}

    def _window_work(self, n_chan: int, n_time: int):
        key = (n_chan, n_time)
        w = self._work.get(key)
        if w is None:
            if len(self._work) >= 2:                     # steady state uses one shape; start-up / flush others
                self._work.pop(next(iter(self._work)))
            nb = max(1, int(self.window_mem // self.ag.bytes_per_baseline(n_time, n_chan)))
            w = self._work[key] = self.ag.make_work(nb, n_chan, n_time)
        return w

    def window(self, amp, orig):
        nt, _, nf, _ = amp.shape
        return self.ag.flag_window_amp(amp, orig, work=self._window_work(nf, nt))

    def full(self, amp, orig):
        nt, _, nf, _ = amp.shape
        nb = max(1, int(self.lane_mem // self.ag.bytes_per_baseline(nt, nf)))
        try:
            return self.ag.flag_hour_amp(amp, orig, batch=nb)
        finally:
            self.ag.drop_work(nf, nt)                     # the lane's time axis changes every block

    def release(self) -> None:
        self._work.clear()


class ThresholdStrategy:
    """A simple stand-in strategy for tests and dry runs WITHOUT a GPU (NOT AOFlagger): a sample is flagged
    when any correlation's amplitude exceeds ``k`` times the median over the baseline's unflagged samples; the
    window part reports per-time RMS over the unflagged channels of the XX + YY amplitude.  Works on numpy or
    CuPy arrays."""

    def __init__(self, k: float = 5.0):
        self.k = float(k)

    @staticmethod
    def _xp(a):
        try:
            import cupy as cp
            if isinstance(a, cp.ndarray):
                return cp
        except ImportError:
            pass
        return np

    def _flags(self, amp, orig):
        xp = self._xp(amp)
        o = orig.astype(bool)
        a = amp.max(axis=3)
        valid = ~o & xp.isfinite(a)
        ref = xp.where(valid, a, xp.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)        # all-NaN baselines (fully flagged)
            med = xp.nanmedian(ref, axis=(0, 2), keepdims=True)
        med = xp.nan_to_num(med, nan=0.0)
        new = valid & (a > self.k * med) | ~xp.isfinite(a)
        return o | new

    def window(self, amp, orig):
        xp = self._xp(amp)
        m = self._flags(amp, orig)
        s = amp[..., 0] + amp[..., 3]
        ok = ~m
        n = ok.sum(axis=2)
        with np.errstate(all="ignore"):
            r = xp.sqrt(xp.where(ok, s * s, 0).sum(axis=2) / xp.maximum(n, 1)).astype(xp.float32)
        r = xp.where(n > 0, r, xp.nan).T
        full = orig.astype(bool).all(axis=(0, 2))
        r[full] = xp.nan
        return m.astype(xp.uint8), xp.ascontiguousarray(r)

    def full(self, amp, orig):
        xp = self._xp(amp)
        m, r = self.window(amp, orig)
        ts = timestep_flags(r, r.shape[1], 4.0, 100, xp)
        return (m.astype(bool) | ts.T[:, :, None]).astype(xp.uint8)

    def release(self) -> None:
        pass


# ---------------------------------------------------------------------------------------------- helpers

def timestep_flags(H, ntest: int, threshold: float = 4.0, max_iter: int = 100, xp=np):
    """AOFlagger's threshold_timestep_rms rule on per-baseline history rows H (n_rows, n) (NaN = missing),
    with the median over the whole history (AOFlagger slides a 511-sample median): v = H - median, iterative
    |v| > threshold * sqrt(mean v^2) clipping; returns the flags (n_rows, ntest) of the last ntest columns
    (z = |v| / sd_final > threshold), as the camB2 reference (cf2_score.ts_z)."""
    H = H.astype(xp.float64)
    fin = xp.isfinite(H)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)            # all-NaN rows (baselines never run)
        med = xp.nanmedian(xp.where(fin, H, xp.nan), axis=1, keepdims=True)
    v = H - med
    sd = None
    for _ in range(max_iter):
        ok = xp.isfinite(v)
        n = ok.sum(1, keepdims=True)
        sd = xp.sqrt(xp.where(ok, v * v, 0).sum(1, keepdims=True) / xp.maximum(n, 1))
        new = ok & (xp.abs(v) > threshold * sd) & (n > 0)
        if not bool(new.any()):
            break
        v = xp.where(new, xp.nan, v)
    vt = H[:, H.shape[1] - ntest:] - med
    with np.errstate(all="ignore"):
        z = xp.abs(vt) / sd
    z = xp.where(xp.isfinite(vt) & (sd > 0), z, xp.nan).astype(xp.float32)
    return xp.nan_to_num(z, nan=0) > threshold


F16_TOP = 15                    # a row's largest amplitude is stored in [2**(F16_TOP - 1), 2**F16_TOP)
F16_MIN_NORMAL = 2.0 ** -14     # the smallest normal float16
F16_EXP_LIMIT = 120             # |exponent| bound: 2**k stays a normal float32


def pow2(k, xp=np):
    """2.0 ** k as float32, exactly, for integer k in [-126, 127] (built from the exponent bits)."""
    k = xp.asarray(k).astype(np.int32)
    return ((k + 127) << 23).astype(np.int32).view(np.float32)


def _row_shape(k, ndim: int) -> Tuple[int, ...]:
    return tuple(k.shape) + (1,) * (ndim - k.ndim)


def encode_f16(a, xp=np) -> Tuple[Any, Any, int, int]:
    """float16 storage of non-negative amplitudes a (n_rows, ...) float32, scaled per row by a power of two.

    Returns (values float16 like a, exponents int8 (n_rows,), overflow, underflow): a ~= values * 2**exponents,
    with each row's largest finite value scaled into [2**14, 2**15).  Scaling by 2**-k is exact, so
    decode_f16(values, exponents) equals a rounded to float16's 11 significant bits wherever the scaled value is a
    normal float16 (rows' values down to 2**-29 of the row maximum).  overflow counts finite values stored as inf
    (none unless an exponent hits F16_EXP_LIMIT); underflow counts non-zero values stored as float16 subnormals or
    zero.  NaN and inf are stored as they are; a row without a positive finite value gets exponent 0."""
    R = a.shape[0]
    flat = a.reshape(R, -1)
    mx = flat.max(axis=1)
    mn = flat.min(axis=1)
    bad = ~(xp.isfinite(mx) & xp.isfinite(mn))
    if bool(bad.any()):                               # NaN / inf in a row: its finite values set the scale
        fin = xp.isfinite(flat)
        mx = xp.where(bad, xp.where(fin, flat, 0).max(axis=1), mx)
        mn = xp.where(bad, xp.where(fin, flat, xp.inf).min(axis=1), mn)
    _, e = xp.frexp(mx)                               # mx = f * 2**e, f in [0.5, 1)
    k = xp.where(mx > 0, e.astype(np.int32) - F16_TOP, 0)
    k = xp.clip(k, -F16_EXP_LIMIT, F16_EXP_LIMIT).astype(np.int8)
    scale = pow2(-k.astype(np.int32), xp)
    s = flat * scale[:, None]
    with np.errstate(over="ignore", under="ignore"):
        v = s.astype(np.float16)
    over = under = 0
    hi = xp.flatnonzero(mx * scale >= np.float32(65520.0))           # rows whose maximum rounds to inf
    if hi.size:
        over = int(xp.count_nonzero(xp.isinf(v[hi]) & xp.isfinite(flat[hi])))
    lo = xp.flatnonzero(mn * scale < np.float32(F16_MIN_NORMAL))     # rows with a value below the normal range
    if lo.size:
        sl = s[lo]
        under = int(xp.count_nonzero((sl > 0) & (sl < np.float32(F16_MIN_NORMAL))))
    return v.reshape(a.shape), k, over, under


def decode_f16(v, k, xp=np):
    """float32 amplitudes from float16 values v (..., n_rows, ...) and their int8 exponents k (..., n_rows):
    v * 2**k, exact."""
    return v.astype(np.float32) * pow2(k, xp).reshape(_row_shape(k, v.ndim))


def quantised_fraction(count, n: int, xp=np):
    """round(250 * count / n) as the reference stores fractions (uint8 maps)."""
    return xp.rint(count / float(n) * QUANT)


def _pack(m, xp):
    """Bool (..., n) -> uint8 (..., ceil(n / 8)), big bit order."""
    n = m.shape[-1]
    pad = (-n) % 8
    if pad:
        m = xp.concatenate([m, xp.zeros(m.shape[:-1] + (pad,), bool)], axis=-1)
    w = xp.asarray((1 << np.arange(7, -1, -1)).astype(np.uint8))
    return (m.reshape(m.shape[:-1] + (-1, 8)).astype(xp.uint8) * w).sum(-1, dtype=xp.uint8)


def _unpack(p, n: int, xp):
    sh = xp.asarray(np.arange(7, -1, -1).astype(np.uint8))
    return ((p[..., None] >> sh) & 1).astype(bool).reshape(p.shape[:-1] + (-1,))[..., :n]


class _Ring:
    """Time-indexed ring of (n_rows, ...) frames on xp; frame i lives at i % cap."""

    def __init__(self, xp, cap: int, shape: Tuple[int, ...], dtype):
        self.xp, self.cap = xp, int(cap)
        self.data = xp.zeros((self.cap,) + tuple(shape), dtype)
        self.have = [-1] * self.cap                # stream index held by each slot

    def put(self, i: int, frame) -> None:
        self.data[i % self.cap] = frame
        self.have[i % self.cap] = i

    def check(self, a: int, b: int) -> None:
        if b - a > self.cap or any(self.have[i % self.cap] != i for i in range(a, b)):
            raise RuntimeError(f"camera flagger ring: frames [{a}, {b}) are not all held (capacity {self.cap})")

    def take(self, a: int, b: int, rows: slice):
        """Frames [a, b) of rows, in time order (a copy)."""
        self.check(a, b)
        xp = self.xp
        i0, i1 = a % self.cap, (b - 1) % self.cap + 1
        if b - a == 0:
            return self.data[0:0, rows]
        if i0 < i1:
            return self.data[i0:i1, rows].copy()
        return xp.concatenate([self.data[i0:, rows], self.data[:i1, rows]], axis=0)

    def nbytes(self) -> int:
        return int(self.data.nbytes)


class _BinRing:
    """1-min bins (block means) by block number: values (cap, n_rows, n_chan, 4), flags (cap, n_rows, n_chan) and,
    for float16 values, their per-row exponents (cap, n_rows) int8 (encode_f16)."""

    def __init__(self, xp, cap: int, n_rows: int, n_chan: int, dtype):
        self.xp, self.cap = xp, int(cap)
        self.val = xp.zeros((self.cap, n_rows, n_chan, 4), dtype)
        self.flag = xp.zeros((self.cap, n_rows, n_chan), bool)
        self.exp = xp.zeros((self.cap, n_rows), np.int8) if dtype == np.float16 else None
        self.have = [-1] * self.cap

    def put(self, k: int, val, flag, exp=None) -> None:
        self.val[k % self.cap] = val
        self.flag[k % self.cap] = flag
        if self.exp is not None:
            self.exp[k % self.cap] = exp
        self.have[k % self.cap] = k

    def value(self, slot: int, rows: slice):
        """The float32 bin values of one slot's rows."""
        if self.exp is None:
            return self.val[slot, rows].astype(np.float32)
        return decode_f16(self.val[slot, rows], self.exp[slot, rows], self.xp)

    def slots(self, ks: Sequence[int]) -> List[int]:
        bad = [k for k in ks if self.have[k % self.cap] != k]
        if bad:
            raise RuntimeError(f"camera flagger bins {bad[:5]} are not held (capacity {self.cap})")
        return [k % self.cap for k in ks]

    def nbytes(self) -> int:
        return int(self.val.nbytes + self.flag.nbytes + (0 if self.exp is None else self.exp.nbytes))


def bin_capacity(c: CameraFlagConfig) -> int:
    """1-min bins held by block number: the window's past bins reach past_bins blocks before its first block,
    which is about (window + lookahead) / block blocks before the newest; the binned lane needs the hour so far."""
    ahead = -(-c.lookahead // c.block) + 1
    cap = c.past_bins + -(-(c.window + c.lookahead) // c.block) + 8
    if c.lane == "binned":
        cap = max(cap, c.lane_bins + ahead + 12)
    return cap


def estimate_memory(n_rows: int, n_chan: int, config: CameraFlagConfig = UNIFORM) -> Dict[str, int]:
    """Bytes a StreamingFlagger(n_rows, n_chan, config) on the GPU needs, without allocating anything.

    device_state  the resident state (rings, bins, RMS history, persistence): equal to memory()["device"]
    device_kept   the window strategy's work buffers (window_mem_gb), kept between blocks
    device_step   the larger of the window step's and the lane step's transient arrays for one row batch (the
                  lane's with the lane strategy's work, lane_mem_gb), freed after the step
    device_work   device_kept + device_step: the most the steps add while they run; an estimate, not a bound
                  on CuPy's pool
    device_peak   device_state + device_work
    host          the full lane's host ring: equal to memory()["host"]

    Whatever else shares the device pool stays allocated through a step (in gsi's camera engine the snapshot
    imager's cached plans and tables: ~70 % of its per-snapshot peak), so a caller budgets
    state + kept + max(step + resident, imaging peak), not state + work + imaging.  Measured (A4000, 61776 x 48,
    float16, zenith-path imaging at 3122 px, row_batch 2048 / lane_mem_gb 2): pool high-water 13.5-13.6 GB for
    9.3 GB of flagger peak.  row_batch 1024 / lane_mem_gb 1 (the defaults) halve the lane step's arrays and
    work (3.62 -> 1.81 GB) without changing a mask."""
    c = config
    R, F = int(n_rows), int(n_chan)
    isz = 2 if c.store == "float16" else 4
    f16 = c.store == "float16"
    Fb = (F + 7) // 8
    ring = c.window + c.block
    state = ring * R * F * 4 * isz + ring * R * F + (ring * R if f16 else 0)
    if c.past_bins > 0 or c.lane == "binned":
        cap = bin_capacity(c)
        state += cap * R * F * 4 * isz + cap * R * F + (cap * R if f16 else 0)
    state += R * c.history * 4 + c.history * R * Fb + R * F * 4
    host = 0
    if c.lane == "full":
        host = c.lane_capacity * R * F * 4 * isz + c.lane_capacity * R * Fb + (c.lane_capacity * R if f16 else 0)
    nr = min(c.row_batch, R)
    up = 32 if f16 else 4 * isz + 16             # float32 up-cast of a stored frame (decode: two temporaries)
    L = c.prefix + c.window
    window_step = L * nr * F * (16 + 1 + 1) + c.window * nr * F * (4 * isz + up) + c.block * R * F * 2
    if c.lane == "full":
        n = min(c.lane_capacity, c.history + c.lookahead + 2 * c.block)
        lane_step = n * nr * F * (16 + 4 * isz + (16 if f16 else 0) + 3) + n * nr * Fb + int(c.lane_mem_gb * 1e9)
    elif c.lane == "binned":
        n = c.lane_bins + 2
        lane_step = n * nr * F * (16 + up + 3) + int(c.lane_mem_gb * 1e9)
    else:
        lane_step = 0
    kept = int(c.window_mem_gb * 1e9)
    step = int(max(window_step, lane_step))
    work = kept + step
    return dict(device_state=int(state), device_kept=kept, device_step=step, device_work=int(work),
                device_peak=int(state + work), host=int(host))


# ---------------------------------------------------------------------------------------------- the flagger

class StreamingFlagger:
    """Causal block-by-block AOFlagger state for one band (see the module docstring).

    n_rows: cross-correlation baselines per snapshot (the rows of every push); n_chan: channels.
    config: CameraFlagConfig (default UNIFORM).  backend: "cupy" (GPU) or "numpy".  strategy: the window /
    full strategy (default AOFlaggerStrategy on CuPy; required with numpy).  keep_parts: every Decision also
    carries the parts of its mask (diagnostics; costs host copies)."""

    def __init__(self, n_rows: int, n_chan: int, config: CameraFlagConfig = UNIFORM, backend: str = "cupy",
                 strategy=None, aoflag_module=None, keep_parts: bool = False):
        if backend not in ("cupy", "numpy"):
            raise ValueError(f"backend must be cupy or numpy, got {backend!r}")
        if n_rows < 1 or n_chan < 1:
            raise ValueError(f"need n_rows >= 1 and n_chan >= 1, got {(n_rows, n_chan)}")
        config.validate()
        self.cfg = config
        self.keep_parts = bool(keep_parts)
        self.n_rows, self.n_chan = int(n_rows), int(n_chan)
        if backend == "cupy":
            import cupy as cp
            self.xp = cp
            self.strategy = strategy or AOFlaggerStrategy(aoflag_module, config.window_mem_gb, config.lane_mem_gb)
        else:
            if strategy is None:
                raise ValueError("backend numpy needs a strategy (the GPU AOFlagger needs CuPy)")
            self.xp = np
            self.strategy = strategy
        self.backend = backend
        xp, c = self.xp, config
        self.sdt = np.float16 if c.store == "float16" else np.float32
        R, F = self.n_rows, self.n_chan
        # device state
        f16 = self.sdt == np.float16
        self.amp = _Ring(xp, c.window + c.block, (R, F, 4), self.sdt)          # the window's full resolution
        self.aexp = _Ring(xp, c.window + c.block, (R,), np.int8) if f16 else None   # float16: row exponents
        self.msk = _Ring(xp, c.window + c.block, (R, F), np.uint8)
        self._bins_needed = c.past_bins > 0 or c.lane == "binned"
        self.bins = _BinRing(xp, bin_capacity(c), R, F, self.sdt) if self._bins_needed else None
        self.crms = xp.full((R, c.history), np.nan, np.float32)               # timestep-RMS history ring
        self.pers_bits = xp.zeros((c.history, R, (F + 7) // 8), np.uint8)       # window masks of the history
        self.pers_count = xp.zeros((R, F), np.int32)
        self._pers_lo = 0                                                       # count covers [_pers_lo, _pers_hi)
        self._pers_hi = 0
        # host ring of the full-resolution lane
        self.lane_amp = self.lane_msk = self.lane_exp = None
        if c.lane == "full":
            self.lane_amp = np.zeros((c.lane_capacity, R, F, 4), self.sdt)
            if f16:
                self.lane_exp = np.zeros((c.lane_capacity, R), np.int8)
            self.lane_msk = np.zeros((c.lane_capacity, R, (F + 7) // 8), np.uint8)
            self.lane_have = [-1] * c.lane_capacity
            self._pool = ThreadPoolExecutor(max_workers=c.host_threads, thread_name_prefix="camflag-gather")
        else:
            self._pool = None
        # bookkeeping
        self.n = 0                       # snapshots pushed
        self.blocks: List[_Block] = []   # recent blocks (pruned)
        self._open: Optional[_Block] = None
        self._next_block = 0
        self._hour_start = 0
        self._hour_block0 = 0
        self._tags: Dict[int, Any] = {}
        self._decided = 0                # blocks decided
        self._ready: List[Decision] = []  # decisions made before an exception, returned by the next call
        self.flushed = False
        self.stats: Dict[str, Any] = dict(pushed=0, decided=0, blocks=0, store_overflow=0, store_underflow=0,
                                          lane_truncated=0,
                                          timing={}, flags={})
        self.reports: List[Dict[str, Any]] = []   # per decided block (kept short)

    # ------------------------------------------------------------------ public
    def push(self, amp: np.ndarray, mask: np.ndarray, new_hour: bool = False, new_block: bool = False,
             tag: Any = None) -> List[Decision]:
        """Append the next snapshot: amp (n_rows, n_chan, 4) float32 |V|, mask (n_rows, n_chan) bool / uint8 (the
        OR of the 4 input flags), both host numpy arrays.  new_hour: the snapshot starts a clock hour (and a block);
        new_block: it starts a block.  Returns the snapshots whose flags became final (oldest first)."""
        if self.flushed:
            raise RuntimeError("push after flush: start a new StreamingFlagger")
        t0 = time.perf_counter()
        amp = np.asarray(amp)
        mask = np.asarray(mask)
        if amp.shape != (self.n_rows, self.n_chan, 4):
            raise ValueError(f"amp must be {(self.n_rows, self.n_chan, 4)}, got {amp.shape}")
        if mask.shape != (self.n_rows, self.n_chan):
            raise ValueError(f"mask must be {(self.n_rows, self.n_chan)}, got {mask.shape}")
        i = self.n
        if new_hour or i == 0:
            new_block = True
        # what can fail (the encoding, the device copies, the bin of the block this snapshot closes) comes before
        # the state changes, so an exception here leaves the flagger as it was (module docstring, Failures)
        exps = exps_d = None
        over = under = 0
        if self.sdt == np.float16:
            stored, exps, over, under = encode_f16(np.asarray(amp, dtype=np.float32), np)
            exps_d = self.xp.asarray(exps)
        else:
            stored = np.ascontiguousarray(amp, dtype=np.float32)
        m8 = (mask != 0).astype(np.uint8)
        stored_d = self.xp.asarray(stored)
        m8_d = self.xp.asarray(m8)
        lane_bits = _pack(m8.astype(bool), np) if self.lane_amp is not None else None
        if self._open is not None and (new_block or i - self._open.start >= self.cfg.block):
            self._close(i)                    # (a full block is still open only when its close failed)
        # the state changes: copies into the preallocated rings
        if new_hour or i == 0:
            self._hour_start = i
            self._hour_block0 = self._next_block
        if self._open is None:
            self._open = _Block(self._next_block, i, None, self._hour_start, self._hour_block0)
            self._next_block += 1
            self.blocks.append(self._open)
        if exps_d is not None:
            self.aexp.put(i, exps_d)
        self.amp.put(i, stored_d)
        self.msk.put(i, m8_d)
        if self.lane_amp is not None:
            k = i % self.cfg.lane_capacity
            self.lane_amp[k] = stored
            if exps is not None:
                self.lane_exp[k] = exps
            self.lane_msk[k] = lane_bits
            self.lane_have[k] = i
        self._tags[i] = tag
        self.n = i + 1
        self.stats["pushed"] = self.n
        self.stats["store_overflow"] += over
        self.stats["store_underflow"] += under
        self._time("push", t0)
        return self.decide()

    def decide(self) -> List[Decision]:
        """Close the open block if it is full and decide the blocks that are ready: what ``push`` does after
        appending its snapshot.  After a ``push`` that raised while deciding (``n`` counts its snapshot), call
        this (or push the next snapshot) to get its decisions; those made before the exception come first."""
        if self._open is not None and self.n - self._open.start >= self.cfg.block:
            self._close(self.n)
        return self._decide_ready(final=False)

    def flush(self) -> List[Decision]:
        """End of the stream: close the open block and decide every remaining block with the look-ahead there
        is.  No push afterwards; after an exception, call flush again."""
        if self.flushed:
            return []
        if self._open is not None:
            self._close(self.n)
        out = self._decide_ready(final=True)
        self.flushed = True
        return out

    def pending(self) -> int:
        """Snapshots pushed whose flags are not final yet."""
        return len(self._tags)

    def memory(self) -> Dict[str, int]:
        """Bytes of the state: device (rings, bins, history, persistence) and host (lane ring)."""
        dev = self.amp.nbytes() + self.msk.nbytes() + int(self.crms.nbytes) + int(self.pers_bits.nbytes) \
            + int(self.pers_count.nbytes) + (self.bins.nbytes() if self.bins is not None else 0) \
            + (self.aexp.nbytes() if self.aexp is not None else 0)
        host = 0 if self.lane_amp is None else int(self.lane_amp.nbytes + self.lane_msk.nbytes) \
            + (0 if self.lane_exp is None else int(self.lane_exp.nbytes))
        if self.backend == "numpy":
            return dict(device=0, host=dev + host)
        return dict(device=dev, host=host)

    def close(self) -> None:
        """Drop the state and the strategy's work buffers."""
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self.strategy.release()
        self.amp = self.aexp = self.msk = self.bins = None
        self.lane_amp = self.lane_msk = self.lane_exp = None
        self.crms = self.pers_bits = self.pers_count = None
        if self.backend == "cupy":
            self.xp.get_default_memory_pool().free_all_blocks()

    # ------------------------------------------------------------------ blocks
    def _close(self, end: int) -> None:
        """Close the open block at `end`; its bin is made first, so an exception leaves the block open."""
        b = self._open
        if self.bins is not None:
            self._make_bin(b, end)
        b.end = end
        self._open = None
        self.stats["blocks"] += 1

    def _amp_take(self, a: int, b: int, rows: slice):
        """Stored amplitudes of snapshots [a, b), rows, as float32 (float16 storage: up-cast and rescaled)."""
        v = self.amp.take(a, b, rows)
        if self.aexp is None:
            return v.astype(np.float32)
        return decode_f16(v, self.aexp.take(a, b, rows), self.xp)

    def _make_bin(self, b: _Block, end: int) -> None:
        """The 1-min bin of block b ending at `end`: mean of the stored amplitudes over its unflagged snapshots
        (float32, then the store dtype), flagged when fewer than min(bin_min_unflagged, length) snapshots are
        unflagged."""
        xp = self.xp
        t0 = time.perf_counter()
        d = self._amp_take(b.start, end, slice(None))
        m = self.msk.take(b.start, end, slice(None)) != 0
        w = (~m).astype(xp.float32)
        n = w.sum(0)
        # flagged samples contribute exactly 0 (a non-finite input amplitude must not make the mean NaN)
        v = xp.where(w[..., None] > 0, d, 0).astype(xp.float32).sum(0) / xp.maximum(n, 1)[..., None]
        flag = n < min(self.cfg.bin_min_unflagged, end - b.start)
        if self.sdt == np.float16:
            v16, exps, over, under = encode_f16(v, xp)
            self.bins.put(b.index, v16, flag, exps)
            self.stats["store_overflow"] += over
            self.stats["store_underflow"] += under
        else:
            self.bins.put(b.index, v, flag)
        self._time("bins", t0)

    def _block_at(self, i: int) -> _Block:
        """The block holding stream index i."""
        for b in reversed(self.blocks):
            if b.start <= i and (b.end is None or i < b.end):
                return b
        raise RuntimeError(f"camera flagger: no block holds snapshot {i}")

    def _decide_ready(self, final: bool) -> List[Decision]:
        """Decide every block that is ready, oldest first.  An exception keeps the decisions made before it for
        the next call (the failed block stays undecided and its state untouched)."""
        out: List[Decision] = self._ready
        self._ready = []
        try:
            while True:
                pend = [b for b in self.blocks if b.index == self._decided]
                if not pend:
                    break
                b = pend[0]
                if b.end is None:
                    break
                if not final and b.end + self.cfg.lookahead > self.n:
                    break
                out.extend(self._decide(b, min(self.n, b.end + self.cfg.lookahead)))
                self._decided += 1
        except BaseException:
            self._ready = out
            raise
        self._prune()
        return out

    def _prune(self) -> None:
        """Forget blocks no window, bin, persistence or lane span can reach any more."""
        c = self.cfg
        keep_from = self.n - (c.window + c.block + (c.past_bins + 2) * c.block + c.history + c.lookahead)
        hs = min([b.hour_start for b in self.blocks if b.index >= self._decided] or [self.n])
        self.blocks = [b for b in self.blocks if b.end is None or b.end > min(keep_from, hs)
                       or b.index >= self._decided - 1]

    # ------------------------------------------------------------------ one block
    def _window_span(self, b: _Block, ee: int) -> Tuple[int, List[int]]:
        """(start, past bins) of block b's window ending at ee: the start is the beginning of the block holding
        ee - window (0 before the stream); the past bins are the past_bins blocks before the window's first
        block, if all of them come after the stream's first block (which may be partial)."""
        c = self.cfg
        target = ee - c.window
        if target <= 0:
            return 0, []
        first = self._block_at(target)
        ss = first.start
        if c.past_bins and first.index >= c.past_bins + 1:
            return ss, list(range(first.index - c.past_bins, first.index))
        return ss, []

    def _decide(self, b: _Block, ee: int) -> List[Decision]:
        xp, c = self.xp, self.cfg
        R, F, S = self.n_rows, self.n_chan, c.block
        s, e = b.start, b.end
        ss, pbins = self._window_span(b, ee)
        npre = len(pbins) * S
        L = npre + (ee - ss)
        t0 = time.perf_counter()
        noTS = xp.empty((e - s, R, F), bool)
        crms_b = xp.empty((R, e - s), np.float32)
        slots = self.bins.slots(pbins) if pbins else []
        for r0 in range(0, R, c.row_batch):
            rs = slice(r0, min(R, r0 + c.row_batch))
            nr = rs.stop - rs.start
            A = xp.empty((L, nr, F, 4), np.float32)
            O = xp.empty((L, nr, F), np.uint8)
            for j, sl in enumerate(slots):
                A[j * S:(j + 1) * S] = self.bins.value(sl, rs)[None]
                O[j * S:(j + 1) * S] = self.bins.flag[sl, rs][None]
            A[npre:] = self._amp_take(ss, ee, rs)
            O[npre:] = self.msk.take(ss, ee, rs)
            m, cr = self.strategy.window(A, O)
            del A, O
            noTS[:, rs] = m[npre + s - ss:npre + e - ss] != 0
            crms_b[rs] = cr[:, npre + s - ss:npre + e - ss]
            del m, cr
        self._sync()
        self._time("window", t0)
        # h: the timestep test on the trailing history, this block's values included
        t0 = time.perf_counter()
        h0 = max(0, e - c.history)
        H = xp.empty((R, e - h0), np.float32)
        if s > h0:
            H[:, :s - h0] = self._crms_take(h0, s)
        H[:, s - h0:] = crms_b
        ts = timestep_flags(H, e - s, c.ts_threshold, c.ts_max_iter, xp)      # (R, e - s)
        del H
        self._sync()
        self._time("timestep", t0)
        # P: persistent cells of the window masks over [max(0, s - history), s)
        t0 = time.perf_counter()
        pers = None
        if c.persist_frac > 0:
            nh = self._pers_hi - self._pers_lo
            if nh >= c.persist_min and nh > 0:
                q = quantised_fraction(self.pers_count, nh, xp)
                pers = q >= int(round(c.persist_frac * QUANT))
        self._sync()
        self._time("persist", t0)
        # lane
        t0 = time.perf_counter()
        lane = self._lane(b) if c.lane != "off" else None
        self._sync()
        self._time("lane", t0)
        # final masks
        t0 = time.perf_counter()
        final = noTS | ts.T[:, :, None]
        if pers is not None:
            final |= pers[None]
        if lane is not None:
            final |= lane[None]
        host = final.get() if self.backend == "cupy" else final
        parts = self._parts(noTS, crms_b, ts, pers, lane) if self.keep_parts else None
        # state for the next blocks (the persistence update computes before it changes anything), then the counts
        self._pers_advance(s, e, noTS)
        self._crms_put(s, crms_b)
        self._account(b, noTS, ts, pers, lane, final)
        out = []
        for j, i in enumerate(range(s, e)):
            pj = None if parts is None else dict(window=parts["window"][j], crms=parts["crms"][:, j],
                                                 timestep=parts["timestep"][:, j], persistent=parts["persistent"],
                                                 lane=parts["lane"])
            out.append(Decision(index=i, tag=self._tags.pop(i, None), block=b.index, mask=host[j],
                                lookahead=ee - e, parts=pj))
        self.stats["decided"] += e - s
        self._time("final", t0)
        return out

    def _parts(self, noTS, crms_b, ts, pers, lane) -> Dict[str, Any]:
        def host(x):
            if x is None:
                return None
            return x.get() if self.backend == "cupy" else x.copy()
        return dict(window=host(noTS), crms=host(crms_b), timestep=host(ts), persistent=host(pers), lane=host(lane))

    # ------------------------------------------------------------------ history / persistence
    def _crms_take(self, a: int, b: int):
        H = self.cfg.history
        i0, i1 = a % H, (b - 1) % H + 1
        if i0 < i1:
            return self.crms[:, i0:i1]
        return self.xp.concatenate([self.crms[:, i0:], self.crms[:, :i1]], axis=1)

    def _crms_put(self, s: int, crms_b) -> None:
        H = self.cfg.history
        for j in range(crms_b.shape[1]):
            self.crms[:, (s + j) % H] = crms_b[:, j]

    def _pers_advance(self, s: int, e: int, noTS) -> None:
        """Count window masks over [max(0, e - history), e) after block [s, e)."""
        xp, H = self.xp, self.cfg.history
        if self._pers_hi != s:
            raise RuntimeError(f"camera flagger: persistence count at {self._pers_hi}, block starts at {s}")
        lo_new = max(0, e - H)
        # what allocates first (the masks leaving the span, read before the new ones overwrite their ring slots),
        # then the count changes: an exception leaves it as it was
        drop = [_unpack(self.pers_bits[i % H], self.n_chan, xp).astype(np.int32)
                for i in range(self._pers_lo, lo_new)]
        bits = _pack(noTS, xp)
        add = noTS.sum(0, dtype=np.int32)
        for x in drop:
            self.pers_count -= x
        self._pers_lo = max(self._pers_lo, lo_new)
        for j, i in enumerate(range(s, e)):
            self.pers_bits[i % H] = bits[j]
        self.pers_count += add
        self._pers_hi = e

    # ------------------------------------------------------------------ lane
    def _lane_span(self, b: _Block) -> Tuple[int, int]:
        c = self.cfg
        e = b.end
        if e - b.hour_start >= c.lane_min:
            return b.hour_start, e
        return max(0, e - c.history), e

    def _lane(self, b: _Block):
        c = self.cfg
        if b.end - b.start < c.block and b.start == 0:
            return None                           # the stream's partial first block: no lane (too short a span)
        if c.lane == "binned":
            return self._lane_binned(b)
        a, e = self._lane_span(b)
        cap = c.lane_capacity
        if a < self.n - cap:                      # an hour longer than the host ring: its newest part
            self.stats["lane_truncated"] += 1
            a = self.n - cap
        if any(self.lane_have[i % cap] != i for i in range(a, e)):
            raise RuntimeError(f"camera flagger lane: snapshots [{a}, {e}) are not all in the host ring")
        return self._lane_full(a, e)

    def _lane_full(self, a: int, e: int):
        """Full strategy on host-ring snapshots [a, e), all rows in row batches -> cells flagged in >= lane_frac."""
        xp, c = self.xp, self.cfg
        R, F = self.n_rows, self.n_chan
        n = e - a
        cap = c.lane_capacity
        idx = [i % cap for i in range(a, e)]
        out = xp.empty((R, F), bool)
        thr = np.float32(c.lane_frac - 1e-6)
        for r0 in range(0, R, c.row_batch):
            r1 = min(R, r0 + c.row_batch)
            ha = np.empty((n, r1 - r0, F, 4), self.sdt)
            hm = np.empty((n, r1 - r0, (F + 7) // 8), np.uint8)
            he = None if self.lane_exp is None else np.empty((n, r1 - r0), np.int8)

            def gather(lo: int, hi: int) -> None:
                for j in range(lo, hi):
                    ha[j] = self.lane_amp[idx[j], r0:r1]
                    hm[j] = self.lane_msk[idx[j], r0:r1]
                    if he is not None:
                        he[j] = self.lane_exp[idx[j], r0:r1]
            step = max(1, -(-n // c.host_threads))
            list(self._pool.map(lambda lo: gather(lo, min(n, lo + step)), range(0, n, step)))
            if he is None:
                A = xp.asarray(ha).astype(np.float32)
            else:
                A = decode_f16(xp.asarray(ha), xp.asarray(he), xp)
            O = _unpack(xp.asarray(hm), F, xp).astype(np.uint8)
            m = self.strategy.full(A, O)
            del A, O
            cnt = (m != 0).sum(0)
            q = quantised_fraction(cnt, n, xp).astype(np.uint8)
            out[r0:r1] = (q.astype(np.float32) / np.float32(QUANT)) >= thr
            del m, cnt, q
        return out

    def _lane_binned(self, b: _Block):
        """Full strategy on the 1-min bins of the hour so far through block b (before lane_min snapshots of the
        hour: the trailing lane_bins bins), all on the device."""
        xp, c = self.xp, self.cfg
        R, F = self.n_rows, self.n_chan
        kd = b.index
        if (kd + 1 - b.hour_block0) * c.block >= c.lane_min:
            k0 = b.hour_block0
        else:
            k0 = max(0, kd + 1 - c.lane_bins)
        held = [k for k in range(k0, kd + 1) if self.bins.have[k % self.bins.cap] == k]
        if len(held) < kd + 1 - k0:
            self.stats["lane_truncated"] += 1
            k0 = kd + 1 - len(held)
            while self.bins.have[k0 % self.bins.cap] != k0:
                k0 += 1
        sl = self.bins.slots(list(range(k0, kd + 1)))
        n = len(sl)
        out = xp.empty((R, F), bool)
        thr = np.float32(c.lane_frac - 1e-6)
        for r0 in range(0, R, c.row_batch):
            rs = slice(r0, min(R, r0 + c.row_batch))
            A = xp.stack([self.bins.value(k, rs) for k in sl])
            O = xp.stack([self.bins.flag[k, rs] for k in sl]).astype(np.uint8)
            m = self.strategy.full(A, O)
            cnt = (m != 0).sum(0)
            q = quantised_fraction(cnt, n, xp).astype(np.uint8)
            out[rs] = (q.astype(np.float32) / np.float32(QUANT)) >= thr
            del A, O, m, cnt, q
        return out

    # ------------------------------------------------------------------ accounting
    def _sync(self) -> None:
        if self.backend == "cupy":
            self.xp.cuda.Device().synchronize()

    def _time(self, k: str, t0: float) -> None:
        tm = self.stats["timing"]
        tm[k] = tm.get(k, 0.0) + time.perf_counter() - t0

    def _account(self, b: _Block, noTS, ts, pers, lane, final) -> None:
        def cnt(x) -> int:
            return 0 if x is None else int(x.sum())
        n_snap = b.end - b.start
        rep = dict(block=b.index, start=b.start, end=b.end, window=cnt(noTS), timestep_rows=cnt(ts),
                   persistent_cells=cnt(pers), lane_cells=cnt(lane), final=cnt(final),
                   samples=n_snap * self.n_rows * self.n_chan)
        fl = self.stats["flags"]
        for k in ("window", "final", "samples"):
            fl[k] = fl.get(k, 0) + rep[k]
        fl["timestep_rows"] = fl.get("timestep_rows", 0) + rep["timestep_rows"]
        fl["persistent_cell_blocks"] = fl.get("persistent_cell_blocks", 0) + rep["persistent_cells"]
        fl["lane_cell_blocks"] = fl.get("lane_cell_blocks", 0) + rep["lane_cells"]
        self.reports.append(rep)
        if len(self.reports) > 512:
            del self.reports[:256]

    def summary(self) -> Dict[str, Any]:
        """Configuration, counts, timings and memory (JSON-safe)."""
        return dict(config=self.cfg.as_dict(), key=self.cfg.key(), backend=self.backend,
                    n_rows=self.n_rows, n_chan=self.n_chan, memory=self.memory() if self.amp is not None else {},
                    **{k: v for k, v in self.stats.items()})
