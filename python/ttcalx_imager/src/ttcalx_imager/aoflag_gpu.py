"""Bit-exact GPU (CuPy) AOFlagger for OVRO-LWA band-hours (strategy LWA_opt_GH1.lua).

Flags each cross-correlation baseline's time x frequency image (all snapshots of a band-hour,
4 correlations as 8 real/imaginary images, the OR of the 4 correlations' flags as the initial
mask) exactly as gsi v3 ``aoflag_hour`` does through AOFlagger's Python API, and ORs the result
into every correlation's flags.

What it reproduces (``AOFLAGGER_REFERENCE``): AOFlagger 3.2.1 as shipped in the ``aoflagger``
Python wheel of the ``development`` env (bundled ``libaoflagger-050bda61.so.0``, a PORTABLE build
whose SumThreshold runs the AVX2 code paths), running the strategy file with md5
``STRATEGY_MD5`` (/lustre/ghellbourg/AOFlagger_strat_opt/LWA_opt_GH1.lua); also checked equal to
the aoflagger 3.2 CLI.  Any other strategy is NOT implemented: use ``check_strategy(path)``.

The CUDA source (``aoflag_gpu.cu``) reproduces, operation by operation and rounding by rounding:
  per polarization (XX, XY, YX, YY), on the amplitude image:
    sumthreshold_masked (Rayleigh, lengths 1..256, horizontal + vertical, factor 16)
    threshold_timestep_rms 3.5 / threshold_channel_rms 12 (x87 long-double statistics emulated)
    downsample x3 in time (masked), low_pass_filter(16, 26, 2.5, 5.0), upsample, residual
    sumthreshold_masked on the residual (factor 4)
  scale_invariant_rank_operator_masked(0.2, 0.2, penalty 0.1), threshold_timestep_rms 4 on
  |XX + YY| of the residuals, flag_nans.

    out = flag_hour(data, flags, rows=cross_rows)

``data``: (n_time, n_rows, n_chan, 4) complex64, ``flags``: same shape, bool; numpy or CuPy (the
result has the type of ``flags``).  numpy inputs run on every visible GPU (``AOFLAG_GPU_DEVICES``)
in batches of baselines sized from the free GPU memory (``AOFLAG_GPU_MEM_GB``, default 6 GB), with
pinned double-buffered staging (page-locked inputs, see register_host, are copied by DMA);
flag_many runs several inputs through one queue.  ``rows``: the rows to flag -- pass the
cross-correlations (a1 != a2): gsi never flags autocorrelations with AOFlagger; ``rows=None``
flags EVERY row, autocorrelations included.  Rows not listed are returned unchanged.  Baselines
whose initial mask is full are not run (the output is the full mask): ``full_mask="or"`` (default,
gsi aoflag_hour) sets all their correlations, ``"keep"`` (fast-calibration aoflag_worker) leaves
them as they are.  At most MAX_CHAN (4096) channels; any number of time steps.

Environment: ``AOFLAG_GPU_MEM_GB`` (work memory cap, default 6), ``AOFLAG_GPU_CACHE_DIR``
(compiled-module cache, default /dev/shm/aoflag_gpu_<uid>; ``off`` disables),
``AOFLAG_GPU_DEVICES`` (numpy path GPUs, default all), ``AOFLAG_GPU_HOST_THREADS`` (host copy
threads, default 8), ``AOFLAG_GPU_EARLY_EXIT=0`` / ``AOFLAG_GPU_SUMTHR_SMEM_MAX=0`` (disable two exact
speed-ups, for checks), ``AOFLAG_GPU_FUSED=1`` (CuPy inputs: the one-block-per-baseline kernel),
``AOFLAG_GPU_PROFILE=1`` (per-kernel times in ``PROFILE``; synchronising, tuning only).
"""
from __future__ import annotations

import hashlib
import math
import os
import tempfile
import time
from typing import Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "aoflag_gpu.cu")
LENGTHS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
STRATEGY_MD5 = "78a63457d23484d6b49ad8ea3de45d0e"      # LWA_opt_GH1.lua, the strategy implemented
STRATEGY_PATH = "/lustre/ghellbourg/AOFlagger_strat_opt/LWA_opt_GH1.lua"
AOFLAGGER_REFERENCE = ("AOFlagger 3.2.1, Python API wheel (development env, bundled libaoflagger-050bda61.so.0, "
                       "PORTABLE build, AVX2 SumThreshold paths); equal to the aoflagger 3.2 CLI")
MAX_GRID_Z = 65535
MAX_CHAN = 4096          # k_vsum keeps a column's masks as bits in 128-word per-thread arrays
COMPILE_INFO = {}      # filled by the first compile: seconds, cache hit, key


class StrategyMismatch(RuntimeError):
    pass


def strategy_md5(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def check_strategy(path: str) -> None:
    """Raise StrategyMismatch unless `path` is the strategy this port implements (md5)."""
    got = strategy_md5(path)
    if got != STRATEGY_MD5:
        raise StrategyMismatch(f"{path}: md5 {got}, aoflag_gpu implements LWA_opt_GH1.lua md5 {STRATEGY_MD5} only")

NVRTC_OPTIONS = ("--fmad=false", "-ftz=false", "-prec-div=true", "-prec-sqrt=true",
                 "--device-int128", "-std=c++14")
_KERNELS = ("k_prep", "k_finite", "k_wmode", "k_vinit", "k_hsum", "k_vsum", "k_colrms",
            "k_rowrms", "k_timestep", "k_channel", "k_m1", "k_down", "k_hconv",
            "k_vconv_resid", "k_combine", "k_sir_h", "k_sir_v", "k_final", "k_scatter",
            "k_tr_u8", "k_tr_f32", "k_tr_or_u8", "k_fused", "k_scatter_bits",
            "k_wmode_blk", "k_rowrms_w", "k_colrms_w", "k_allflag", "k_sumthr_smem", "k_linemax", "k_timestep_blk", "k_missbits", "k_fillrows",
            "k_prep_amp", "k_mask_out")


def source_sha256() -> str:
    """SHA-256 over this module's two source files (aoflag_gpu.py, then aoflag_gpu.cu): identifies the
    kernels a run used, installed or not."""
    h = hashlib.sha256()
    for p in (os.path.abspath(__file__), _SRC):
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def _git(*args: str) -> Optional[str]:
    import subprocess
    try:
        r = subprocess.run(["git", "-C", _HERE, *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _package_version() -> Optional[str]:
    try:
        with open(os.path.join(_HERE, "__init__.py")) as f:
            for line in f:
                if line.startswith("__version__"):
                    return line.split("=", 1)[1].strip().strip("\"'")
    except OSError:
        pass
    return None


def provenance() -> dict:
    """What flags a run: the module file, the ttcalx_imager version beside it, the SHA-256 of the sources,
    the git commit of the checkout when the module is a tracked file of one (None otherwise; ``git_dirty``
    tells whether its sources differ from that commit), the strategy md5 and the reference reproduced.
    Callers record it with their results and may pin it (matches_pin)."""
    names = [os.path.basename(os.path.abspath(__file__)), os.path.basename(_SRC)]
    tracked = _git("ls-files", "--error-unmatch", *names) is not None
    commit = _git("rev-parse", "HEAD") if tracked else None
    dirty = bool(_git("status", "--porcelain", "--", *names)) if commit else None
    return dict(module=os.path.abspath(__file__), package_version=_package_version(),
                source_sha256=source_sha256(), git_commit=commit, git_dirty=dirty,
                strategy_md5=STRATEGY_MD5, reference=AOFLAGGER_REFERENCE)


def matches_pin(pin: str, prov: Optional[dict] = None) -> bool:
    """True when `pin` (a caller's configured kernel pin) names these kernels: empty (no pin), a prefix
    (>= 7 hex digits) of the clean git commit, or a prefix (>= 7) of source_sha256()."""
    pin = (pin or "").strip().lower()
    if not pin:
        return True
    if len(pin) < 7:
        return False
    prov = prov or provenance()
    if prov.get("source_sha256", "").startswith(pin):
        return True
    commit = prov.get("git_commit") or ""
    return bool(commit) and not prov.get("git_dirty") and commit.startswith(pin)


def constants() -> np.ndarray:
    """struct AofConst: ThresholdConfig thresholds, lengths, low-pass kernels (as AOFlagger)."""
    f32 = np.float32
    log2 = float(f32(math.log(2.0)))
    thr = [f32(float(f32(6.0)) * math.pow(float(f32(1.5)), math.log(L) / log2) / L) for L in LENGTHS]
    hk = [f32(math.exp(-0.5 * float(x) * float(x) / 2.5)) for x in range(-8, 9)]
    vk = [f32(math.exp(-0.5 * float(y) * float(y) / 5.0)) for y in range(-13, 14)]
    buf = np.zeros(9 + 9 + 17 + 27, dtype=np.float32)
    buf[0:9] = thr
    buf[9:18].view(np.int32)[:] = LENGTHS
    buf[18:35] = hk
    buf[35:62] = vk
    return buf


_MOD = {}


class _Kernel:
    def __init__(self, fn, name):
        self.fn, self.name = fn, name

    def __call__(self, grid, block, args):
        self.fn(grid, block, args)


def _cache_dir() -> Optional[str]:
    d = os.environ.get("AOFLAG_GPU_CACHE_DIR", "")
    if d.lower() == "off":
        return None
    if not d:
        base = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
        d = os.path.join(base, f"aoflag_gpu_{os.getuid()}")
    return d


def _module(defines: str = ""):
    """Compile once per process (NVRTC directly: cp.RawModule would force -ftz=true); the
    binary is cached on local disk keyed by source + options + arch + NVRTC version."""
    import cupy as cp
    from cupy.cuda import compiler, function, nvrtc
    dev = cp.cuda.Device()
    key = (dev.id, defines)
    if key not in _MOD:
        t0 = time.perf_counter()
        with open(_SRC) as fh:
            code = defines + fh.read()
        arch = dev.compute_capability
        h = hashlib.sha256("\0".join([code, " ".join(NVRTC_OPTIONS), arch, str(nvrtc.getVersion()),
                                       cp.__version__]).encode()).hexdigest()[:32]
        cdir, binary, hit = _cache_dir(), None, False
        path = os.path.join(cdir, h + ".bin") if cdir else None
        if path and os.path.exists(path):
            try:
                with open(path, "rb") as fh:
                    binary = fh.read()
                hit = True
            except OSError:
                binary = None
        if binary is None:
            binary = compiler.compile_using_nvrtc(code, options=NVRTC_OPTIONS)
            if isinstance(binary, tuple):
                binary = binary[0]
            if isinstance(binary, str):
                binary = binary.encode()
            if path:
                try:
                    os.makedirs(cdir, exist_ok=True)
                    tmp = path + f".{os.getpid()}.tmp"
                    with open(tmp, "wb") as fh:
                        fh.write(binary)
                    os.replace(tmp, path)
                except OSError:
                    pass
        mod = function.Module()
        mod.load(binary)
        _MOD[key] = (mod, {k: _Kernel(mod.get_function(k), k) for k in _KERNELS})
        COMPILE_INFO[key] = dict(seconds=round(time.perf_counter() - t0, 3), cache_hit=hit, key=h)
    return _MOD[key][1]


class _Work:
    """Device buffers for batches of up to `nb` baselines of an (H = n_chan, W = n_time) image."""

    def __init__(self, nb: int, H: int, W: int):
        import cupy as cp
        self.nb, self.H, self.W = nb, H, W
        self.Ws = (W + 2) // 3
        P, Ps, ni = H * W, H * self.Ws, 4 * nb
        f4, u1 = cp.float32, cp.uint8
        self.amp = cp.empty((ni, P), f4)        # amplitude, then residual (in place)
        self.fimg = cp.empty((ni, P), f4)       # finite copy of the image being thresholded
        self.vimg = cp.empty((ni, P), f4)       # nth_element scratch, then stacked columns
        self.mask = cp.empty((ni, P), u1)       # sumthreshold result S1 / S2
        self.vmask = cp.empty(ni * W * ((H + 31) // 32), cp.uint32)   # k_vsum valid-mask bits
        self.m1 = cp.empty((ni, P), u1)
        self.fimgT = cp.empty((ni, P), f4)      # transposed copies for the horizontal passes
        HWd = (H + 31) // 32
        self.mtb = cp.empty(ni * W * HWd, cp.uint32)       # mask column bits (k_vsum -> k_hsum)
        self.missb = cp.empty(nb * W * HWd, cp.uint32)     # missing-flag column bits (per baseline)
        self.rowmiss = cp.empty(nb * H, u1)
        self.orig = cp.empty((nb, P), u1)
        self.small = cp.empty((4, ni, Ps), f4)  # value, weight, h-convolved value, weight
        self.tf = cp.empty(ni, f4)
        self.crms = cp.empty((ni, W), f4)
        self.lmax = cp.empty(ni * (H + W), f4)   # row, column maxima of |fimg| (early exits)
        self.rrms = cp.empty((ni, H), f4)
        self.fcol = cp.empty((ni, W), u1)
        self.frow = cp.empty((ni, H), u1)
        self.work = cp.empty((ni, 2 * max(W, H) + 512), f4)
        self.comb = cp.empty((nb, P), u1)
        self.simg = cp.empty((nb, P), f4)
        self.nonfin = cp.empty((nb, P), u1)
        self.out = cp.empty((nb, P), u1)
        n_sir = nb * max(H * (W + 1), W * (H + 1))   # SIR scratch: lines x (length + 1)
        self.sirw = cp.empty(n_sir, f4)
        self.siri = cp.empty(2 * n_sir, cp.int32)
        self.C = cp.asarray(constants())
        dev = cp.cuda.Device()
        small = P <= 4096
        self.wm_threads = int(os.environ.get("AOFLAG_GPU_WMODE_THREADS", "64" if small else "128"))
        self.wm_blocks = dev.attributes["MultiProcessorCount"] * int(
            os.environ.get("AOFLAG_GPU_WMODE_BPS", "32" if small else "16"))
        self.wm_stride = (2 * P + 4 + 63) // 64 * 64
        self.wm_scr = cp.empty(self.wm_blocks * self.wm_stride, f4)
        self.counter = cp.zeros(1, cp.int32)
        self._stage = None

    def staging(self, nb: int):
        """Pinned host + device buffers for the input block of the numpy path (allocated once)."""
        import cupy as cp
        n = nb * self.H * self.W * 4
        if self._stage is None or self._stage[0].size < n:
            self._stage = None
            hd = np.frombuffer(cp.cuda.alloc_pinned_memory(n * 8), np.complex64, n)
            hf = np.frombuffer(cp.cuda.alloc_pinned_memory(n), np.bool_, n)
            self._stage = (hd, hf, cp.empty(n, cp.complex64), cp.empty(n, cp.bool_))
        return self._stage


LINE_SERIAL = 64          # lines longer than this: x87 sums with a warp per line (k_rowrms_w / k_colrms_w)

PROFILE = {}   # kernel name -> ms, filled when AOFLAG_GPU_PROFILE=1 (synchronising: for tuning only)
_PROF_ON = os.environ.get("AOFLAG_GPU_PROFILE", "0") == "1"


def _launch(k, n, args, block=128):
    if n > 0:
        _launch_grid(k, ((n + block - 1) // block,), (block,), args)


def _launch_grid(k, grid, block, args):
    if not _PROF_ON:
        k(grid, block, args)
        return
    import cupy as cp
    e0, e1 = cp.cuda.Event(), cp.cuda.Event()
    e0.record()
    k(grid, block, args)
    e1.record()
    e1.synchronize()
    name = k.name
    PROFILE[name] = PROFILE.get(name, 0.0) + cp.cuda.get_elapsed_time(e0, e1)


def _transpose(k, src, dst, n, R, C):
    """n matrices [R][C] -> [C][R]."""
    if n > 0:
        _launch_grid(k, ((C + 31) // 32, (R + 31) // 32, n), (32, 8, 1),
                     (src, dst, np.int32(R), np.int32(C)))


def _sumthreshold(K, w: "_Work", nb: int, img, maskA, shiftA: int, sens: float):
    """ThresholdConfig::ExecuteWithMissing (missing = the original flags) into w.mask.

    The horizontal pass reads the mask as column bit words (w.mtb) and writes new flags
    straight into w.mask; the vertical pass then refreshes w.mtb from its columns (no
    transposes per length)."""
    H, W, ni = w.H, w.W, 4 * nb
    i32, f32 = np.int32, np.float32
    _launch(K["k_finite"], ni * H * W, (img, w.fimg, np.int64(ni * H * W)))
    w.counter.fill(0)
    _launch_grid(K["k_wmode_blk"], (w.wm_blocks,), (w.wm_threads,),
                 (w.fimg, maskA, i32(shiftA), w.orig, i32(ni), i32(H), i32(W), f32(sens), w.tf,
                  w.wm_scr, np.int64(w.wm_stride), w.counter))
    smem = sumthr_smem_bytes(H, W)
    if smem <= SUMTHR_SMEM_MAX:
        fn = K["k_sumthr_smem"]
        _smem_attr(fn, smem)
        _launch_smem(fn, (ni,), (SUMTHR_THREADS,), (img, w.orig, w.tf, w.C, i32(ni), i32(H), i32(W),
                                                     w.mask, i32(1 if EARLY_EXIT else 0)), smem)
        return
    w.mask[:ni].fill(0)
    w.mtb[: ni * W * ((H + 31) // 32)].fill(0)
    _launch(K["k_vinit"], ni * W, (w.fimg, w.orig, i32(ni), i32(H), i32(W), w.vimg, w.vmask))
    _transpose(K["k_tr_f32"], w.fimg, w.fimgT, ni, H, W)
    rmax, cmax = w.lmax[: ni * H], w.lmax[ni * H: ni * (H + W)]
    if EARLY_EXIT:
        _launch(K["k_linemax"], ni * (H + W), (w.fimg, w.orig, w.fimgT, w.orig, i32(ni), i32(H), i32(W),
                                                rmax, cmax))
    else:
        rmax = cmax = np.uint64(0)
    thr = constants()[:9]
    for L, t in zip(LENGTHS, thr):
        if L <= W:
            _launch(K["k_hsum"], ni * H, (w.fimgT, w.mtb, w.missb, w.rowmiss, w.mask, w.tf, i32(ni),
                                          i32(H), i32(W), i32(L), f32(t), rmax))
        _launch(K["k_vsum"], ni * W, (w.vimg, w.vmask, w.mask, w.missb, w.tf, i32(ni), i32(H),
                                      i32(W), i32(L), f32(t), w.mtb, cmax))


SUMTHR_THREADS = 128
EARLY_EXIT = os.environ.get("AOFLAG_GPU_EARLY_EXIT", "1") != "0"   # exact SumThreshold line exits
SUMTHR_SMEM_MAX = int(os.environ.get("AOFLAG_GPU_SUMTHR_SMEM_MAX", str(24 * 1024)))   # >= 4 blocks / SM


def sumthr_smem_bytes(H: int, W: int) -> int:
    """Shared memory of k_sumthr_smem (image + 3 row-major bit masks + column padding bits)."""
    Wp, WW, HW = W | 1, (W + 31) // 32, (H + 31) // 32
    return _r16(H * Wp * 4) + 3 * _r16(H * WW * 4) + _r16(W * HW * 4) + _r16(H * 4) + _r16(W * 4)


def _smem_attr(k, smem: int) -> None:
    """Allow `smem` bytes of dynamic shared memory for kernel k (beyond the default 48 KB)."""
    if smem > 48 * 1024 and getattr(k, "smem_set", 0) < smem:
        from cupy.cuda import driver
        driver.funcSetAttribute(k.fn.ptr, 8, smem)   # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        k.smem_set = smem


def timestep_smem_bytes(W: int) -> int:
    NS = 1
    while NS < W:
        NS <<= 1
    return (2 * _r16(W * 4) + 2 * _r16(NS * 4) + _r16((W + 1) * 4) + _r16(((W + 31) // 32) * 4)
            + _r16((2 * 16 + 16) * 4) + _r16(W))


def _timestep(K, w, n_img, threshold):
    """threshold_timestep_rms on w.crms[:n_img] -> w.fcol (k_timestep_blk)."""
    W = w.W
    if os.environ.get("AOFLAG_GPU_TS_OLD") == "1":
        _launch(K["k_timestep"], n_img, (w.crms, np.int32(n_img), np.int32(W), np.float64(threshold), w.work,
                                         np.int64(w.work.shape[1]), w.fcol), block=32)
        return
    smem = timestep_smem_bytes(W)
    if smem > SMEM_LIMIT:                # very long time axis: the one-thread-per-image kernel
        _launch(K["k_timestep"], n_img, (w.crms, np.int32(n_img), np.int32(W), np.float64(threshold), w.work,
                                         np.int64(w.work.shape[1]), w.fcol), block=32)
        return
    _smem_attr(K["k_timestep_blk"], smem)
    w.counter.fill(0)
    _launch_smem(K["k_timestep_blk"], (min(n_img, w.wm_blocks),), (128,),
                 (w.crms, np.int32(n_img), np.int32(W), np.float64(threshold), w.fcol, w.counter), smem)


def _rms_rows(K, w, n_img, img, mask, out):
    H, W, i32 = w.H, w.W, np.int32
    if W > LINE_SERIAL:
        _launch(K["k_rowrms_w"], 32 * n_img * H, (img, mask, i32(n_img), i32(H), i32(W), out), block=256)
    else:
        _launch(K["k_rowrms"], n_img * H, (img, mask, i32(n_img), i32(H), i32(W), out))


def _rms_cols(K, w, n_img, img, mask, out):
    H, W, i32 = w.H, w.W, np.int32
    if H > LINE_SERIAL:
        _launch(K["k_colrms_w"], 32 * n_img * W, (img, mask, i32(n_img), i32(H), i32(W), out), block=256)
    else:
        _launch(K["k_colrms"], n_img * W, (img, mask, i32(n_img), i32(H), i32(W), out))


def _flag_batch(K, w: "_Work", nb: int, data_f32, flag_u8, rows_d, sT: int, sR: int, amp_in=None,
                final_timestep: bool = True):
    """Run the strategy on `nb` baselines; result (nb, H*W) u8 in w.out.  amp_in = (sTo, sRo): data_f32
    holds amplitudes (4 per sample) and flag_u8 one OR-ed flag byte per sample (flag_hour_amp).
    final_timestep=False: the strategy without its last step, threshold_timestep_rms(4) on the residual
    (flag_window_amp); w.crms[:nb] then holds the per-timestep RMS values that step would have tested."""
    H, W, Ws, ni = w.H, w.W, w.Ws, 4 * nb
    P, Ps = H * W, H * Ws
    i32, i64, f64 = np.int32, np.int64, np.float64
    if amp_in is None:
        _launch(K["k_prep"], nb * P, (data_f32, flag_u8, rows_d, i64(sT), i64(sR), i32(nb), i32(H),
                                      i32(W), w.amp, w.orig))
    else:
        _launch(K["k_prep_amp"], nb * P, (data_f32, flag_u8, rows_d, i64(sT), i64(sR), i64(amp_in[0]),
                                          i64(amp_in[1]), i32(nb), i32(H), i32(W), w.amp, w.orig))
    _launch(K["k_missbits"], nb * (W + H), (w.orig, i32(nb), i32(H), i32(W), w.missb, w.rowmiss))
    # iteration 1: sumthreshold 16, timestep / channel RMS, masked low-pass, residual
    _sumthreshold(K, w, nb, w.amp, w.orig, 2, 16.0)
    _rms_cols(K, w, ni, w.amp, w.mask, w.crms)
    _timestep(K, w, ni, 3.5)
    _rms_rows(K, w, ni, w.amp, w.mask, w.rrms)
    _launch(K["k_channel"], ni, (w.rrms, i32(ni), i32(H), f64(12.0), w.work,
                                 i64(w.work.shape[1]), w.frow), block=32)
    _launch(K["k_m1"], ni * P, (w.mask, w.fcol, w.frow, w.orig, i32(ni), i32(H), i32(W), w.m1))
    sv, sw, hv, hw = w.small[0], w.small[1], w.small[2], w.small[3]
    _launch(K["k_down"], ni * Ps, (w.amp, w.m1, i32(ni), i32(H), i32(W), i32(Ws), sv, sw))
    _launch(K["k_hconv"], ni * Ps, (w.C, sv, i64(ni * Ps), i32(H), i32(Ws), hv))
    _launch(K["k_hconv"], ni * Ps, (w.C, sw, i64(ni * Ps), i32(H), i32(Ws), hw))
    _launch(K["k_vconv_resid"], ni * P, (w.C, hv, hw, w.amp, i32(ni), i32(H), i32(W), i32(Ws),
                                         w.amp))
    # final sumthreshold 4 on the residual (mode estimated with M1)
    _sumthreshold(K, w, nb, w.amp, w.m1, 0, 4.0)
    _launch(K["k_combine"], nb * P, (w.mask, w.orig, w.amp, i32(nb), i32(H), i32(W), w.comb,
                                     w.simg, w.nonfin))
    _launch(K["k_sir_h"], nb * H, (w.comb, w.orig, i32(nb), i32(H), i32(W), w.sirw, w.siri,
                                   i64(W + 1)))
    _launch(K["k_sir_v"], nb * W, (w.comb, w.orig, i32(nb), i32(H), i32(W), w.sirw, w.siri,
                                   i64(H + 1)))
    _rms_cols(K, w, nb, w.simg, w.comb, w.crms)
    if final_timestep:
        _timestep(K, w, nb, 4.0)
    else:
        w.fcol[:nb].fill(0)
    _launch(K["k_final"], nb * P, (w.comb, w.fcol, w.nonfin, i32(nb), i32(H), i32(W), w.out))


BYTES_PER_PIXEL = 170     # device bytes per baseline per (time x channel) pixel: work buffers + input block
_WORK = {}


def _mem_cap() -> float:
    return float(os.environ.get("AOFLAG_GPU_MEM_GB", "6")) * 1e9


def bytes_per_baseline(n_time: int, n_chan: int) -> int:
    return BYTES_PER_PIXEL * n_time * n_chan


def choose_batch(n_time: int, n_chan: int, n_rows: int, mem_gb: Optional[float] = None) -> int:
    """Baselines per GPU pass: work memory <= mem_gb (AOFLAG_GPU_MEM_GB, default 6) and <= 90% of
    the free device memory, 4 * batch <= 65535 (gridDim.z of the per-image kernels)."""
    import cupy as cp
    if mem_gb is None:
        mem_gb = float(os.environ.get("AOFLAG_GPU_MEM_GB", "6"))
    free, _ = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    avail = free + (pool.total_bytes() - pool.used_bytes())
    budget = min(mem_gb * 1e9, 0.9 * avail)
    nb = int(budget // bytes_per_baseline(n_time, n_chan))
    nb = min(nb, MAX_GRID_Z // 4, max(1, n_rows))
    if nb < 1:
        raise MemoryError(f"aoflag_gpu: one baseline of {n_time} x {n_chan} needs "
                          f"{bytes_per_baseline(n_time, n_chan) / 1e6:.0f} MB, budget {budget / 1e9:.2f} GB")
    return nb


def choose_batch_all(n_time: int, n_chan: int, mem_gb: Optional[float] = None) -> int:
    """choose_batch on every device of the numpy path (devices()); the smallest."""
    import cupy as cp
    nb = None
    for d in devices():
        with cp.cuda.Device(d):
            b = choose_batch(n_time, n_chan, 1 << 30, mem_gb)
        nb = b if nb is None else min(nb, b)
    return nb


def _work(nb: int, H: int, W: int) -> "_Work":
    """Work buffers for at least `nb` baselines of (H, W), reused across calls: a cached set with
    room for nb is returned as is (re-allocating per call fragments the pool and stalls)."""
    import cupy as cp
    key = (cp.cuda.Device().id, H, W)
    w = _WORK.get(key)
    if w is None or w.nb < nb:
        for k in [k for k in _WORK if k[0] == key[0]]:
            del _WORK[k]
        cp.get_default_memory_pool().free_all_blocks()
        w = _WORK[key] = _Work(nb, H, W)
    return w


def free_buffers() -> None:
    """Release the cached work buffers and return CuPy's unused pool memory to the device."""
    import cupy as cp
    _WORK.clear()
    _STAGES.clear()
    _FUSED.clear()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()


def make_work(n_baselines: int, n_chan: int, n_time: int) -> "_Work":
    """Private work buffers for batches of up to `n_baselines` baselines of (n_chan x n_time) images on the
    current device, for a caller that keeps its own set (flag_window_amp(work=...)) instead of the module's
    shared cache, which holds one image shape per device.  BYTES_PER_PIXEL * n_time * n_chan bytes each."""
    if n_baselines < 1 or n_chan < 1 or n_time < 1:
        raise ValueError(f"make_work needs positive sizes, got {(n_baselines, n_chan, n_time)}")
    if n_chan > MAX_CHAN:
        raise ValueError(f"at most {MAX_CHAN} channels are supported, got {n_chan}")
    return _Work(min(int(n_baselines), MAX_GRID_Z // 4), int(n_chan), int(n_time))


def drop_work(n_chan: int, n_time: int) -> None:
    """Drop the shared cached work buffers of one image shape on the current device (no-op if none), e.g. after
    a one-off call whose time axis the next call will not reuse; the memory goes back to CuPy's pool."""
    import cupy as cp
    _WORK.pop((cp.cuda.Device().id, int(n_chan), int(n_time)), None)


def _check_inputs(data, flags, rows, xp):
    if data.ndim != 4 or data.shape[3] != 4:
        raise ValueError(f"data must be (n_time, n_rows, n_chan, 4), got {data.shape}")
    if flags.shape != data.shape:
        raise ValueError(f"flags shape {flags.shape} != data shape {data.shape}")
    if data.dtype != np.complex64:
        raise TypeError(f"data must be complex64, got {data.dtype}")
    if flags.dtype != np.bool_:
        raise TypeError(f"flags must be bool, got {flags.dtype}")
    if 0 in data.shape:
        raise ValueError(f"empty data {data.shape}")
    if data.shape[2] > MAX_CHAN:
        raise ValueError(f"at most {MAX_CHAN} channels are supported, got {data.shape[2]}")
    nrow = data.shape[1]
    if rows is None:
        rows = np.arange(nrow, dtype=np.int64)
    else:
        if hasattr(rows, "get"):
            rows = rows.get()
        rows = np.asarray(rows)
        if rows.ndim == 1 and rows.size == 0:
            rows = rows.astype(np.int64)                 # [] (float64 by default): no rows
        if rows.ndim != 1 or not (np.issubdtype(rows.dtype, np.integer)):
            raise TypeError("rows must be a 1-D array of integer row indices")
        rows = rows.astype(np.int64)
        if rows.size and (rows.min() < 0 or rows.max() >= nrow):
            raise IndexError(f"rows out of range [0, {nrow})")
        if np.unique(rows).size != rows.size:
            raise ValueError("rows has duplicates")
    return rows


# ---------------------------------------------------------------------------------------------
# Fused path: k_fused runs the whole strategy per baseline in one thread block (shared memory)
# ---------------------------------------------------------------------------------------------
FUSED_THREADS = 512
SMEM_LIMIT = 101376 - 64          # sm_86 opt-in shared memory per block, minus static shared


def _r16(n: int) -> int:
    return (n + 15) // 16 * 16


def fused_smem_bytes(H: int, W: int) -> int:
    """Dynamic shared memory of k_fused for an (H = n_chan, W = n_time) image (its layout)."""
    Wp, WW, HW = W | 1, (W + 31) // 32, (H + 31) // 32
    RB, CB = H * WW, W * HW
    NS = 1
    while NS < W:
        NS <<= 1
    return (_r16(H * Wp * 4) + 6 * _r16(RB * 4) + _r16(CB * 4) + _r16(WW * 4) + 2 * _r16(W * 4)
            + _r16(H * 4) + _r16(NS * 4) + _r16((W + 1) * 4) + _r16(NS * 4) + _r16((2 * 16 + 16) * 4)
            + _r16(W) + _r16(H))


def fused_gstride(H: int, W: int) -> int:
    """Global scratch floats per k_fused block."""
    P, Ps = H * W, H * ((W + 2) // 3)
    nsir = max(H * (W + 1), W * (H + 1))
    n = 8 * P + 4 * Ps + 2 * (P // 2 + 1) + 2 * nsir
    return (n + 63) // 64 * 64


def fused_ok(H: int, W: int) -> bool:
    return (os.environ.get("AOFLAG_GPU_FUSED", "0") == "1" and fused_smem_bytes(H, W) <= SMEM_LIMIT
            and W >= 1 and H >= 1)


_FUSED = {}


def _fused_state(K, H: int, W: int):
    """(blocks, threads, smem, scratch) for k_fused on this device, allocated once per shape."""
    import cupy as cp
    dev = cp.cuda.Device()
    key = (dev.id, H, W)
    st = _FUSED.get(key)
    if st is None:
        smem = fused_smem_bytes(H, W)
        fn = K["k_fused"].fn
        from cupy.cuda import driver
        driver.funcSetAttribute(fn.ptr, 8, smem)   # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        nsm = dev.attributes["MultiProcessorCount"]
        threads = FUSED_THREADS
        per_sm = max(1, min(int(os.environ.get("AOFLAG_GPU_BLOCKS_PER_SM", "0")) or 99,
                            (100 * 1024) // max(1, smem + 1024), 1536 // threads))
        blocks = nsm * per_sm
        scratch = cp.empty(blocks * fused_gstride(H, W), cp.float32)
        st = _FUSED[key] = dict(blocks=blocks, threads=threads, smem=smem, scratch=scratch,
                                C=cp.asarray(constants()), counter=cp.zeros(1, cp.int32))
    return st


def _fused_run(K, st, dv, fv, rows_d, sT: int, sR: int, nb: int, H: int, W: int, outb, dbg=None):
    """k_fused on nb baselines (rows_d) of the float view dv / u8 flags fv -> outb (nb, H * WW)."""
    import cupy as cp
    st["counter"].fill(0)
    args = (dv, fv, rows_d, np.int64(sT), np.int64(sR), np.int32(nb), np.int32(H), np.int32(W),
            st["C"], st["scratch"], np.int64(fused_gstride(H, W)), outb, st["counter"],
            dbg if dbg is not None else np.uint64(0))
    _launch_smem(K["k_fused"], (st["blocks"],), (st["threads"],), args, st["smem"])


def _launch_smem(k, grid, block, args, smem):
    if not _PROF_ON:
        k.fn(grid, block, args, shared_mem=smem)
        return
    import cupy as cp
    e0, e1 = cp.cuda.Event(), cp.cuda.Event()
    e0.record()
    k.fn(grid, block, args, shared_mem=smem)
    e1.record()
    e1.synchronize()
    PROFILE[k.name] = PROFILE.get(k.name, 0.0) + cp.cuda.get_elapsed_time(e0, e1)


def flag_fused_device(data, flags, rows, out=None, dbg=None, K=None, full_mask: str = "or"):
    """Fused path on CuPy arrays: data (nt, nrow, nf, 4) complex64, flags same shape bool, rows
    (CuPy int64) -> new flags (out, or a copy of flags; out may be flags).  No input checks."""
    import cupy as cp
    K = K or _module()
    nt, nrow, nf, _ = data.shape
    st = _fused_state(K, nf, nt)
    if out is None:
        out = flags.copy()
    elif out is not flags:
        out[...] = flags
    sT, sR = nrow * nf * 4, nf * 4
    rows = _unflagged(K, flags.view(cp.uint8).reshape(-1), rows, sT, sR, nt, nf, full_mask,
                      out.view(cp.uint8).reshape(-1))
    nb = int(rows.size)
    if nb == 0:
        return out
    WW = (nt + 31) // 32
    outb = cp.empty((nb, nf * WW), cp.uint32)
    _fused_run(K, st, data.view(cp.float32).reshape(-1), flags.view(cp.uint8).reshape(-1), rows,
               sT, sR, nb, nf, nt, outb, dbg)
    _launch(K["k_scatter_bits"], nb * nf * nt, (outb, rows, np.int64(sT), np.int64(sR), np.int32(nb),
                                                 np.int32(nf), np.int32(nt), out.view(cp.uint8).reshape(-1)))
    return out



FULL_MASK_MODES = ("or", "keep")


def _unflagged(K, fu8, rows_d, sT: int, sR: int, nt: int, nf: int, full_mask: str = "or", out_u8=None):
    """The rows whose initial mask (OR over the correlations) is not full; those are the rows the
    strategy runs on.  A baseline with a full initial mask gets the full mask as the strategy's
    output; with full_mask "or" every correlation flag of it is set in out_u8 (gsi aoflag_hour:
    AOFlagger's output ORed into all correlations), with "keep" its flags are left as they are
    (fast-calibration aoflag_worker skips such baselines)."""
    import cupy as cp
    n = int(rows_d.size)
    if n == 0:
        return rows_d
    allf = cp.empty(n, cp.int32)
    _launch(K["k_allflag"], 32 * n, (fu8, rows_d, np.int64(sT), np.int64(sR), np.int32(n), np.int32(nt),
                                     np.int32(nf), allf), block=256)
    full = allf != 0
    if full_mask == "or" and out_u8 is not None:
        fr = rows_d[full]
        m = int(fr.size)
        if m:
            _launch(K["k_fillrows"], m * nt * nf, (out_u8, fr, np.int64(sT), np.int64(sR), np.int32(m),
                                                   np.int32(nt), np.int32(nf)))
    return rows_d[~full]


def flag_hour(data, flags, rows=None, batch: Optional[int] = None, defines: str = "",
              strategy: Optional[str] = None, out=None, full_mask: str = "or"):
    """AOFlagger (LWA_opt_GH1) on a band-hour; returns the new flags (type of `flags`).

    data: (n_time, n_rows, n_chan, 4) complex64; flags: same shape, bool (numpy or CuPy);
    n_chan <= MAX_CHAN.
    rows: the rows to flag -- pass the cross-correlations; None = every row (autocorrelations too).
    batch: baselines per GPU pass (default: from AOFLAG_GPU_MEM_GB and the free memory of every
    device used).
    out: array of the type and shape of `flags` to write the result into (may be `flags` itself,
    to update it in place); default a new array.  Rows not flagged are copied from `flags`.
    full_mask: baselines whose initial mask (OR over the correlations) is full are not run (the
    strategy only adds flags, so its output is the full mask).  "or" (default): their flags become
    the full mask in every correlation, as gsi aoflag_hour (AOFlagger's output ORed into all 4
    correlations) and the earlier versions of this module; "keep": their flags are left as they
    are, as fast-calibration's aoflag_worker (which skips such baselines).  The OR over the
    correlations is the same either way.
    numpy inputs run on every visible GPU (AOFLAG_GPU_DEVICES, e.g. "0,1"; default all), with
    pinned double-buffered staging; page-locked inputs (register_host) are copied by DMA.
    strategy: optional path of the caller's strategy file, checked against STRATEGY_MD5.
    Raises TypeError / ValueError / IndexError on bad inputs, StrategyMismatch on another
    strategy, and the CUDA error if a kernel fails (the device is synchronised before return).
    """
    import cupy as cp
    if strategy is not None:
        check_strategy(strategy)
    if full_mask not in FULL_MASK_MODES:
        raise ValueError(f"full_mask must be one of {FULL_MASK_MODES}, got {full_mask!r}")
    on_gpu = isinstance(flags, cp.ndarray)
    if on_gpu != isinstance(data, cp.ndarray):
        raise TypeError("data and flags must both be numpy or both CuPy arrays")
    rows = _check_inputs(data, flags, rows, cp if on_gpu else np)
    nt, nrow, nf, _ = data.shape
    if out is not None:
        if isinstance(out, cp.ndarray) != on_gpu or out.shape != flags.shape or out.dtype != np.bool_:
            raise TypeError("out must be a bool array of the type and shape of flags")
        if on_gpu and not out.flags.c_contiguous:
            raise ValueError("out must be C-contiguous")
    if rows.size == 0:
        if out is None:
            return flags.copy()
        if out is not flags:
            out[...] = flags
        return out
    K = _module(defines)
    if on_gpu:
        flags_c = cp.ascontiguousarray(flags)
        if out is None:
            res = flags_c.copy()
        else:
            res = out
            if res is not flags:
                res[...] = flags_c
        if fused_ok(nf, nt):
            flag_fused_device(cp.ascontiguousarray(data), flags_c if res is not flags_c else res.copy(),
                              cp.asarray(rows, dtype=cp.int64), out=res, K=K, full_mask=full_mask)
            cp.cuda.Device().synchronize()
            return res
    if batch is None:
        if on_gpu:
            nb = choose_batch(nt, nf, 1 << 30)       # the memory budget, not this call's row count
            cached = _WORK.get((cp.cuda.Device().id, nf, nt))
            if cached is not None:
                nb = max(nb, cached.nb) if cached.nb * bytes_per_baseline(nt, nf) <= _mem_cap() else nb
        else:
            nb = choose_batch_all(nt, nf)
    else:
        nb = int(batch)
    if nb < 1:
        raise ValueError("batch must be >= 1")
    nb = min(nb, MAX_GRID_Z // 4)
    if not on_gpu:
        return _flag_host(data, flags, rows, nb, defines, out, full_mask)
    w = _work(nb, nf, nt)
    nb = min(nb, w.nb)
    d = cp.ascontiguousarray(data)
    fin_arr = flags_c if res is not flags_c else res.copy()      # the input mask stays unchanged
    dv = d.view(cp.float32).reshape(-1)
    fv = res.view(cp.uint8).reshape(-1)
    fin = fin_arr.view(cp.uint8).reshape(-1)
    sT, sR = nrow * nf * 4, nf * 4
    rows = cp.asnumpy(_unflagged(K, fin, cp.asarray(rows, dtype=cp.int64), sT, sR, nt, nf, full_mask, fv))
    for b0 in range(0, len(rows), nb):
        r = cp.asarray(rows[b0:b0 + nb], dtype=cp.int64)
        n = int(r.size)
        _flag_batch(K, w, n, dv, fin, r, sT, sR)
        _launch(K["k_scatter"], n * nf * nt, (w.out, r, np.int64(sT), np.int64(sR),
                                              np.int32(n), np.int32(nf), np.int32(nt), fv))
    cp.cuda.Device().synchronize()
    return res


def amplitude(data: np.ndarray, out: Optional[np.ndarray] = None, tmp: Optional[np.ndarray] = None) -> np.ndarray:
    """|V| of complex64 `data` as k_prep computes it: sqrtf(re * re + im * im) in float32, each operation
    rounded (no fused multiply-add), so flag_hour_amp on it gives flag_hour's flags on `data`."""
    re, im = data.real, data.imag
    if out is None:
        out = np.empty(data.shape, np.float32)
    if tmp is None:
        tmp = np.empty(data.shape, np.float32)
    np.multiply(re, re, out=out)
    np.multiply(im, im, out=tmp)
    np.add(out, tmp, out=out)
    np.sqrt(out, out=out)
    return out


def flag_hour_amp(amp, orig, rows=None, mask=None, batch: Optional[int] = None, defines: str = "",
                  strategy: Optional[str] = None):
    """flag_hour on amplitude input, CuPy arrays.  The strategy only reads |V| of each correlation and the
    OR of the 4 correlations' flags, so with amp = amplitude(data) and orig = flags.any(axis=3) the result
    is the mask flag_hour(data, flags, rows) ORs into every correlation.

    amp: (n_time, n_rows, n_chan, 4) float32; orig: (n_time, n_rows, n_chan) uint8 / bool; rows: the rows
    to flag (None = all).  Returns mask (n_time, n_rows, n_chan) uint8: orig OR-ed with the strategy's
    flags for the listed rows, orig for the others (written into `mask` when given; it may be `orig`
    itself).  Rows whose initial mask is full are not run; their mask is full either way, so flag_hour's
    full_mask modes give the same mask here."""
    import cupy as cp
    if strategy is not None:
        check_strategy(strategy)
    if not (isinstance(amp, cp.ndarray) and isinstance(orig, cp.ndarray)):
        raise TypeError("flag_hour_amp takes CuPy arrays")
    if amp.ndim != 4 or amp.shape[3] != 4 or amp.dtype != np.float32:
        raise ValueError(f"amp must be (n_time, n_rows, n_chan, 4) float32, got {amp.shape} {amp.dtype}")
    if orig.shape != amp.shape[:3] or orig.dtype not in (np.uint8, np.bool_):
        raise ValueError(f"orig must be {amp.shape[:3]} uint8 or bool, got {orig.shape} {orig.dtype}")
    if 0 in amp.shape:
        raise ValueError(f"empty amp {amp.shape}")
    nt, nrow, nf, _ = amp.shape
    if nf > MAX_CHAN:
        raise ValueError(f"at most {MAX_CHAN} channels are supported, got {nf}")
    if mask is not None and (not isinstance(mask, cp.ndarray) or mask.shape != orig.shape
                             or mask.dtype not in (np.uint8, np.bool_) or not mask.flags.c_contiguous):
        raise TypeError("mask must be a C-contiguous CuPy uint8 / bool array of the shape of orig")
    if rows is None:
        rows = np.arange(nrow, dtype=np.int64)
    rows = np.asarray(rows.get() if hasattr(rows, "get") else rows)
    if rows.ndim != 1 or (rows.size and not np.issubdtype(rows.dtype, np.integer)):
        raise TypeError("rows must be a 1-D array of integer row indices")
    rows = rows.astype(np.int64)
    if rows.size and (rows.min() < 0 or rows.max() >= nrow or np.unique(rows).size != rows.size):
        raise IndexError("rows out of range or duplicated")
    a = cp.ascontiguousarray(amp)
    if a.data.ptr % 16:
        a = a.copy()                                      # k_prep_amp reads 16-byte float4 groups
    o = cp.ascontiguousarray(orig).view(cp.uint8)
    if mask is None:
        mask = o.copy()
    elif mask is not orig:
        mask[...] = o
    mv = mask.view(cp.uint8)
    if rows.size == 0:
        cp.cuda.Device().synchronize()
        return mask
    full = cp.asnumpy((o[:, rows] != 0).all(axis=(0, 2)))
    rows = rows[~full]
    if rows.size == 0:
        cp.cuda.Device().synchronize()
        return mask
    # in place (mask is orig): the strategy reads each baseline's initial mask before k_mask_out of the
    # same batch writes that baseline, and batches hold distinct rows, so no copy of the input is needed
    K = _module(defines)
    if batch is None:
        nb = choose_batch(nt, nf, 1 << 30)
        cached = _WORK.get((cp.cuda.Device().id, nf, nt))
        if cached is not None:
            nb = max(nb, cached.nb) if cached.nb * bytes_per_baseline(nt, nf) <= _mem_cap() else nb
    else:
        nb = int(batch)
    if nb < 1:
        raise ValueError("batch must be >= 1")
    nb = min(nb, MAX_GRID_Z // 4)
    w = _work(nb, nf, nt)
    nb = min(nb, w.nb)
    av = a.reshape(-1)
    ov = o.reshape(-1)
    sT, sR, sTo, sRo = nrow * nf * 4, nf * 4, nrow * nf, nf
    for b0 in range(0, len(rows), nb):
        r = cp.asarray(rows[b0:b0 + nb], dtype=cp.int64)
        n = int(r.size)
        _flag_batch(K, w, n, av, ov, r, sT, sR, amp_in=(sTo, sRo))
        _launch(K["k_mask_out"], n * nf * nt, (w.out, r, np.int64(sTo), np.int64(sRo), np.int32(n),
                                               np.int32(nf), np.int32(nt), mv.reshape(-1)))
    cp.cuda.Device().synchronize()
    return mask


def flag_window_amp(amp, orig, rows=None, work: Optional["_Work"] = None, batch: Optional[int] = None,
                    defines: str = ""):
    """The strategy WITHOUT its final threshold_timestep_rms(4), on amplitude input (CuPy arrays): the window
    step of a streaming flagger, which applies that last test itself over a longer per-baseline history.

    amp: (n_time, n_rows, n_chan, 4) float32; orig: (n_time, n_rows, n_chan) uint8 / bool (the OR of the 4
    correlations' input flags); rows: the rows to flag (None = all).  Returns (mask, crms):
      mask (n_time, n_rows, n_chan) uint8: orig OR-ed with the strategy's flags before its final timestep
           test, for the listed rows; orig for the others (rows whose initial mask is full are not run);
      crms (n_rows, n_time) float32: per time step, the RMS over the unflagged channels of |XX + YY| of the
           residual -- the values threshold_timestep_rms(4) would test -- for the rows run; NaN elsewhere.
    The final test on crms of the same call (AOFlagger's rule) reproduces flag_hour_amp's mask exactly.
    work: private work buffers (make_work(nb, n_chan, n_time)); default the shared cache (as flag_hour_amp).
    batch: baselines per pass (default: work.nb, or from AOFLAG_GPU_MEM_GB and the free memory)."""
    import cupy as cp
    if not (isinstance(amp, cp.ndarray) and isinstance(orig, cp.ndarray)):
        raise TypeError("flag_window_amp takes CuPy arrays")
    if amp.ndim != 4 or amp.shape[3] != 4 or amp.dtype != np.float32:
        raise ValueError(f"amp must be (n_time, n_rows, n_chan, 4) float32, got {amp.shape} {amp.dtype}")
    if orig.shape != amp.shape[:3] or orig.dtype not in (np.uint8, np.bool_):
        raise ValueError(f"orig must be {amp.shape[:3]} uint8 or bool, got {orig.shape} {orig.dtype}")
    if 0 in amp.shape:
        raise ValueError(f"empty amp {amp.shape}")
    nt, nrow, nf, _ = amp.shape
    if nf > MAX_CHAN:
        raise ValueError(f"at most {MAX_CHAN} channels are supported, got {nf}")
    if work is not None and (work.H != nf or work.W != nt):
        raise ValueError(f"work buffers are for ({work.H} x {work.W}) images, the window is ({nf} x {nt})")
    if rows is None:
        rows = np.arange(nrow, dtype=np.int64)
    rows = np.asarray(rows.get() if hasattr(rows, "get") else rows)
    if rows.ndim != 1 or (rows.size and not np.issubdtype(rows.dtype, np.integer)):
        raise TypeError("rows must be a 1-D array of integer row indices")
    rows = rows.astype(np.int64)
    if rows.size and (rows.min() < 0 or rows.max() >= nrow or np.unique(rows).size != rows.size):
        raise IndexError("rows out of range or duplicated")
    a = cp.ascontiguousarray(amp)
    if a.data.ptr % 16:
        a = a.copy()                                      # k_prep_amp reads 16-byte float4 groups
    o = cp.ascontiguousarray(orig).view(cp.uint8)
    mask = o.copy()
    crms = cp.full((nrow, nt), cp.nan, cp.float32)
    if rows.size:
        full = cp.asnumpy((o[:, rows] != 0).all(axis=(0, 2)))
        rows = rows[~full]
    if rows.size == 0:
        cp.cuda.Device().synchronize()
        return mask, crms
    K = _module(defines)
    if work is None:
        nb = int(batch) if batch is not None else choose_batch(nt, nf, 1 << 30)
        nb = min(nb, MAX_GRID_Z // 4)
        if nb < 1:
            raise ValueError("batch must be >= 1")
        w = _work(nb, nf, nt)
    else:
        w = work
        nb = int(batch) if batch is not None else w.nb
        if nb < 1:
            raise ValueError("batch must be >= 1")
    nb = min(nb, w.nb)
    av, ov, mv = a.reshape(-1), o.reshape(-1), mask.reshape(-1)
    sT, sR, sTo, sRo = nrow * nf * 4, nf * 4, nrow * nf, nf
    for b0 in range(0, len(rows), nb):
        r = cp.asarray(rows[b0:b0 + nb], dtype=cp.int64)
        n = int(r.size)
        _flag_batch(K, w, n, av, ov, r, sT, sR, amp_in=(sTo, sRo), final_timestep=False)
        _launch(K["k_mask_out"], n * nf * nt, (w.out, r, np.int64(sTo), np.int64(sRo), np.int32(n),
                                               np.int32(nf), np.int32(nt), mv))
        crms[r] = w.crms[:n]
    cp.cuda.Device().synchronize()
    return mask, crms


# ---------------------------------------------------------------------------------------------
# Host (numpy) path: all GPUs, pinned double-buffered staging, copy / compute overlap
# ---------------------------------------------------------------------------------------------
_POOL = None
TIMES = {}   # numpy path: seconds per stage, summed over the device threads (diagnostics)


def _tadd(k, t0):
    TIMES[k] = TIMES.get(k, 0.0) + time.perf_counter() - t0


def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(int(os.environ.get("AOFLAG_GPU_HOST_THREADS", "8")))
    return _POOL


def _par(fn, n: int, parts: Optional[int] = None):
    """fn(lo, hi) over [0, n) in parallel slices on the host thread pool (numpy releases the GIL)."""
    parts = parts or int(os.environ.get("AOFLAG_GPU_HOST_THREADS", "8"))
    step = max(1, -(-n // parts))
    futs = [_pool().submit(fn, lo, min(n, lo + step)) for lo in range(0, n, step)]
    for f in futs:
        f.result()


def devices():
    """GPUs used by the numpy path: AOFLAG_GPU_DEVICES ("0,1") or every visible device."""
    import cupy as cp
    env = os.environ.get("AOFLAG_GPU_DEVICES", "")
    if env:
        return [int(x) for x in env.split(",") if x.strip()]
    return list(range(cp.cuda.runtime.getDeviceCount()))


def is_pinned(a) -> bool:
    """True if numpy array `a` is in page-locked (pinned or registered) host memory."""
    import cupy as cp
    try:
        return cp.cuda.runtime.pointerGetAttributes(a.ctypes.data).type == 1
    except Exception:
        return False


def register_host(a) -> None:
    """Page-lock a C-contiguous numpy array (cudaHostRegister) so that flag_hour DMAs it directly.
    Costly (about 0.1-0.3 s per GB); do it once for buffers that are reused.  unregister_host
    undoes it."""
    import cupy as cp
    cp.cuda.runtime.hostRegister(a.ctypes.data, a.nbytes, 0)


def unregister_host(a) -> None:
    import cupy as cp
    cp.cuda.runtime.hostUnregister(a.ctypes.data)


def _span_max(nb: int) -> int:
    """Staged rows per batch: nb flagged rows plus room for rows in between (autocorrelations)."""
    return nb + max(64, nb // 8)


def _batches(rows: np.ndarray, nb: int):
    """Sorted row indices -> (span slice, local indices of the rows in the span) with at most nb
    rows per batch and spans of at most _span_max(nb) rows (rows in between, e.g.
    autocorrelations, are staged but not flagged)."""
    out = []
    i, n = 0, len(rows)
    smax = _span_max(nb)
    while i < n:
        j = min(n, i + nb)
        while j - 1 > i and rows[j - 1] - rows[i] >= smax:
            j = i + max(1, (j - i) // 2)
        r = rows[i:j]
        out.append((slice(int(r[0]), int(r[-1]) + 1), (r - r[0]).astype(np.int64)))
        i = j
    return out


def _host_job(data, flags, rows, out, full_mask="or"):
    """(data, flags, out, pinned, full_mask) of one numpy call; out prepared (copy of flags unless
    in place)."""
    nt = data.shape[0]
    if out is None:
        out = np.empty_like(flags)
        _par(lambda lo, hi: np.copyto(out[lo:hi], flags[lo:hi]), nt)
    elif out is not flags:
        if out.shape != flags.shape or out.dtype != np.bool_:
            raise ValueError("out must be a bool array of the shape of flags")
        _par(lambda lo, hi: np.copyto(out[lo:hi], flags[lo:hi]), nt)
    pinned = (is_pinned(data) and is_pinned(flags) and data.flags.c_contiguous
              and flags.flags.c_contiguous and (out is flags or is_pinned(out)))
    return (data, flags, out, pinned, full_mask)


def _run_host(items, nb, defines):
    """Run (job, (span, local rows)) items on every device, a work queue shared by the devices."""
    import cupy as cp
    import queue
    import threading
    q = queue.Queue()
    for it in items:
        q.put(it)
    TIMES.clear()
    errors = []

    def worker(dev):
        try:
            with cp.cuda.Device(dev):
                _device_worker(q, nb, defines)
        except BaseException as e:   # re-raised in the caller
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(d,)) for d in devices()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]


def _host_batch(nb: int, n_rows: int) -> int:
    """Batch rows for the numpy path: the memory batch, but at least ~3 batches per device so that
    one call keeps every GPU and the copy / compute overlap busy."""
    return max(1, min(nb, -(-n_rows // (3 * len(devices())))))


def _flag_host(data, flags, rows, nb, defines, out, full_mask="or"):
    job = _host_job(data, flags, rows, out, full_mask)
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    nb = _host_batch(nb, len(rows))
    _run_host([(job, b) for b in _batches(rows, nb)], nb, defines)
    return job[2]


def flag_many(calls, batch: Optional[int] = None, strategy: Optional[str] = None,
              full_mask: str = "or"):
    """flag_hour on several numpy inputs at once, e.g. the 15 subbands of a fast calibration:
    calls = [(data, flags, rows, out), ...] (rows / out may be None, as in flag_hour), all of one
    (n_time, n_chan).  Their batches share one work queue over every GPU.  Returns the outputs.
    full_mask: as in flag_hour ("keep" reproduces fast-calibration's aoflag_worker)."""
    import cupy as cp
    if strategy is not None:
        check_strategy(strategy)
    if full_mask not in FULL_MASK_MODES:
        raise ValueError(f"full_mask must be one of {FULL_MASK_MODES}, got {full_mask!r}")
    if not calls:
        return []
    shapes = {(c[0].shape[0], c[0].shape[2]) for c in calls}
    if len(shapes) != 1:
        raise ValueError("flag_many: all inputs must have the same (n_time, n_chan)")
    nt, nf = shapes.pop()
    jobs, items, total = [], [], 0
    for c in calls:
        data, flags = c[0], c[1]
        rows = c[2] if len(c) > 2 else None
        out = c[3] if len(c) > 3 else None
        if isinstance(data, cp.ndarray) or isinstance(flags, cp.ndarray):
            raise TypeError("flag_many takes numpy inputs (use flag_hour for CuPy arrays)")
        rows = _check_inputs(data, flags, rows, np)
        if out is not None and (not isinstance(out, np.ndarray) or out.shape != flags.shape or out.dtype != np.bool_):
            raise TypeError("out must be a bool numpy array of the shape of flags")
        jobs.append(_host_job(data, flags, rows, out, full_mask))
        items.append((jobs[-1], np.sort(rows)))
        total += len(rows)
    K = _module()
    nb = int(batch) if batch else choose_batch_all(nt, nf)
    nb = min(nb, MAX_GRID_Z // 4)
    nb = _host_batch(nb, total)
    _run_host([(job, b) for job, rows in items if len(rows) for b in _batches(rows, nb)], nb, "")
    return [j[2] for j in jobs]


class _Stage:
    """Per device: 2 pinned host slots + 2 device slots for (nt, nb, nf, 4) data and flags."""

    def __init__(self, nt, nb, nf):
        import cupy as cp
        n = nt * nb * nf * 4
        self.n = n
        self.hd = [np.frombuffer(cp.cuda.alloc_pinned_memory(n * 8), np.complex64, n) for _ in range(2)]
        self.hf = [np.frombuffer(cp.cuda.alloc_pinned_memory(n), np.bool_, n) for _ in range(2)]
        self.dd = [cp.empty(n, cp.complex64) for _ in range(2)]
        self.df = [cp.empty(n, cp.bool_) for _ in range(2)]
        self.copy = cp.cuda.Stream(non_blocking=True)
        self.comp = cp.cuda.Stream(non_blocking=True)
        self.ev_in = [cp.cuda.Event() for _ in range(2)]
        self.ev_done = [cp.cuda.Event() for _ in range(2)]


_STAGES = {}


def _stage(nt, nb, nf):
    import cupy as cp
    key = cp.cuda.Device().id
    st = _STAGES.get(key)
    if st is None or st.n < nt * nb * nf * 4:
        _STAGES.pop(key, None)
        st = _STAGES[key] = _Stage(nt, nb, nf)
    return st


def _memcpy2d(dst_ptr, dpitch, src_ptr, spitch, width, height, kind, stream):
    import cupy as cp
    cp.cuda.runtime.memcpy2DAsync(dst_ptr, dpitch, src_ptr, spitch, width, height, kind, stream.ptr)


def _device_worker(q, nb_max, defines):
    """One device: items from the shared queue through two staging slots.  The host gather of the
    next item runs (on a helper thread) while this item's kernels run."""
    import cupy as cp
    import queue
    from concurrent.futures import ThreadPoolExecutor
    K = _module(defines)
    pending = [None, None]
    helper = ThreadPoolExecutor(1)
    st = None

    def finish(s):
        (data, flags, out, pinned, _fm), sel = pending[s]
        nt, nf = data.shape[0], data.shape[2]
        n = sel.stop - sel.start
        t0 = time.perf_counter()
        st.ev_done[s].synchronize()
        _tadd("wait_gpu", t0)
        t0 = time.perf_counter()
        if not pinned:
            hfv = st.hf[s][: nt * n * nf * 4].reshape(nt, n, nf, 4)
            _par(lambda lo, hi: np.copyto(out[lo:hi, sel], hfv[lo:hi]), nt)
        _tadd("host_put", t0)
        pending[s] = None

    def gather(item, s):
        """Free slot s (finish its previous item), then stage item into it (pageable inputs)."""
        if pending[s] is not None:
            finish(s)
        (data, flags, out, pinned, _fm), (sel, loc) = item
        if pinned:
            return
        t0 = time.perf_counter()
        nt, nrow, nf, _ = data.shape
        n = sel.stop - sel.start
        hdv = st.hd[s][: nt * n * nf * 4].reshape(nt, n, nf, 4)
        hfv = st.hf[s][: nt * n * nf * 4].reshape(nt, n, nf, 4)

        def get(lo, hi):
            np.copyto(hdv[lo:hi], data[lo:hi, sel])
            np.copyto(hfv[lo:hi], flags[lo:hi, sel])
        _par(get, nt)
        _tadd("host_get", t0)

    def take():
        try:
            return q.get_nowait()
        except queue.Empty:
            return None

    def ensure(item):
        nonlocal st
        data = item[0][0]
        nt, nf = data.shape[0], data.shape[2]
        if st is None or st.n < nt * _span_max(nb_max) * nf * 4:
            for s in (0, 1):
                if pending[s] is not None:
                    finish(s)
            st = _stage(nt, _span_max(nb_max), nf)

    item = take()
    k = 0
    fut = None
    if item is not None:
        ensure(item)
        fut = helper.submit(gather, item, 0)
    while item is not None:
        job, (sel, loc) = item
        data, flags, out, pinned, full_mask = job
        nt, nrow, nf, _ = data.shape
        w = _work(nb_max, nf, nt)
        rowb = nf * 4                       # flag bytes per (t, row)
        s = k & 1
        fut.result()
        n = sel.stop - sel.start
        shape = (nt, n, nf, 4)
        dd = st.dd[s][: nt * n * nf * 4].reshape(shape)
        df = st.df[s][: nt * n * nf * 4].reshape(shape)
        if pinned:
            r0 = sel.start
            _memcpy2d(dd.data.ptr, n * nf * 32, data.ctypes.data + r0 * nf * 32, nrow * nf * 32,
                      n * nf * 32, nt, 1, st.copy)
            _memcpy2d(df.data.ptr, n * rowb, flags.ctypes.data + r0 * rowb, nrow * rowb, n * rowb, nt, 1,
                      st.copy)
        else:
            dd.set(st.hd[s][: nt * n * nf * 4].reshape(shape), stream=st.copy)
            df.set(st.hf[s][: nt * n * nf * 4].reshape(shape), stream=st.copy)
        st.ev_in[s].record(st.copy)
        st.comp.wait_event(st.ev_in[s])
        nxt = take()
        if nxt is not None:
            if nxt[0][0].shape[0] != nt or nxt[0][0].shape[2] != nf:
                fut = None                    # another shape: staged after this item
            else:
                fut = helper.submit(gather, nxt, (k + 1) & 1)
        t0 = time.perf_counter()
        with st.comp:
            sT, sR = n * nf * 4, nf * 4
            fu8 = df.view(cp.uint8).reshape(-1)
            ridx = _unflagged(K, fu8, cp.asarray(loc), sT, sR, nt, nf, full_mask, fu8)
            m = int(ridx.size)
            for b0 in range(0, m, w.nb):
                rr = ridx[b0:b0 + w.nb]
                mm = int(rr.size)
                _flag_batch(K, w, mm, dd.view(cp.float32).reshape(-1), fu8, rr, sT, sR)
                _launch(K["k_scatter"], mm * nf * nt, (w.out, rr, np.int64(sT), np.int64(sR), np.int32(mm),
                                                       np.int32(nf), np.int32(nt), fu8))
            if pinned:
                r0 = sel.start
                _memcpy2d(out.ctypes.data + r0 * rowb, nrow * rowb, df.data.ptr, n * rowb, n * rowb, nt, 2,
                          st.comp)
            else:
                df.get(out=st.hf[s][: nt * n * nf * 4].reshape(shape), stream=st.comp)
        _tadd("issue", t0)
        st.ev_done[s].record(st.comp)
        pending[s] = (job, sel)
        k += 1
        item = nxt
        if item is not None and fut is None:
            ensure(item)
            fut = helper.submit(gather, item, k & 1)
    for s in (0, 1):
        if pending[s] is not None:
            finish(s)
    helper.shutdown()
    cp.cuda.Device().synchronize()
