# ttcalx-imager

GPU CLEAN imager for OVRO-LWA all-sky data (CuPy + cuFINUFFT + python-casacore) that
reproduces the main-pipeline WSClean products for our settings:

* `ttcalx-image snapshot` — 10-s snapshot: CLEANed Stokes I + dirty Stokes V + QA JSON
  (orca `SNAPSHOT_CLEAN_I_PARAMS` + pilot V).
* `ttcalx-image hour` — 1-h and 6 x 10-min Stokes I (multiscale CLEAN, `I-Deep-Taper-Robust-0`,
  `I-Taper-10min`) and dirty V from a list of peeled snapshot MSes, with the orca snapshot QA.

```bash
pip install -e 'python/ttcalx_imager[gpu,test]'
ttcalx-image snapshot /data/20261023_080003_41MHz.ms --out-dir out/
ttcalx-image hour @list41.txt --band 41 --out out/41MHz --lst-hour 2
ttcalx-image hour --archive 41MHz-2026-10-31-02h-peeled-b000.gsiv --band 41 --out out/41MHz --lst-hour 2
pytest python/ttcalx_imager/tests        # GPU tests are skipped without CuPy/CUDA
```

Full documentation: [docs/src/gpu-clean-imager.md](../../docs/src/gpu-clean-imager.md).

## AOFlagger on the GPU (`aoflag_gpu`)

`ttcalx_imager.aoflag_gpu.flag_hour(data, flags, rows=cross_rows)` runs the OVRO-LWA AOFlagger
strategy `LWA_opt_GH1.lua` (md5 `78a63457d23484d6b49ad8ea3de45d0e`, `aoflag_gpu.STRATEGY_MD5`) on band-hour
time x frequency images (one per cross-correlation baseline, 4 correlations as 8 real/imaginary images, the OR
of the correlations' flags as the initial mask) and ORs the result into every correlation, exactly as gsi v3
`aoflag_hour` does through AOFlagger's Python API.

* Reference reproduced bit for bit: **AOFlagger 3.2.1 of the `aoflagger` Python wheel** in the `development`
  env (bundled `libaoflagger-050bda61.so.0`, PORTABLE build, AVX2 SumThreshold paths); also equal to the
  aoflagger 3.2 CLI. Every operation of the strategy is reproduced with the same float32 rounding sequence
  (libstdc++ `nth_element` permutation for the winsorized mode, AVX2 "Dumas" vertical SumThreshold, the
  horizontal missing-sample window as written, x87 80-bit long-double RMS / standard deviations emulated with
  integer arithmetic, NVRTC `--fmad=false -ftz=false`).
* Only this strategy is implemented: `aoflag_gpu.check_strategy(path)` (or `flag_hour(..., strategy=path)`)
  raises `StrategyMismatch` for any other file.
* `data`: `(n_time, n_rows, n_chan, 4)` complex64, `flags`: same shape bool (other dtypes raise); numpy
  or CuPy (result stays on the GPU). `rows`: rows to flag; **pass the cross-correlations** -- `rows=None`
  flags every row, autocorrelations included. Rows not listed are returned unchanged. Baselines whose
  initial mask (OR over the correlations) is full are not run, their output being the full mask:
  `full_mask="or"` (default) sets all 4 correlations, as gsi `aoflag_hour` (AOFlagger's output ORed into
  every correlation); `full_mask="keep"` leaves their flags as they are, as fast-calibration's
  `aoflag_worker` (which skips them). The OR over the correlations is the same. At most 4096 channels
  (`MAX_CHAN`, checked); any number of time steps.
* numpy inputs run on every visible GPU (`AOFLAG_GPU_DEVICES=0,1` to choose): batches of contiguous row spans
  from a shared queue, two pinned staging slots per GPU, multi-threaded host gather
  (`AOFLAG_GPU_HOST_THREADS`, default 8) overlapped with the kernels. Page-locked inputs
  (`aoflag_gpu.register_host(array)`, ~0.05 s per GB, once per reused buffer) are copied by DMA without
  staging. `flag_hour(..., out=X)` writes the result into X (numpy or CuPy, like `flags`; `out=flags`
  updates in place). `aoflag_gpu.flag_many([(data, flags, rows, out),
  ...])` runs several inputs of one shape (the 15 fast-calibration subbands) through one queue.
* GPU memory: ~170 B per baseline per (time x channel) pixel (2.9 MB for 359 x 48); the batch is chosen so the
  work memory stays below `AOFLAG_GPU_MEM_GB` (default 6) and the free memory; buffers are reused across
  calls of the same shape (`aoflag_gpu.free_buffers()` releases them).
* Exact speed-ups that can be switched off for checks: `AOFLAG_GPU_EARLY_EXIT=0` (SumThreshold lines that
  provably cannot flag are skipped), `AOFLAG_GPU_SUMTHR_SMEM_MAX=0` (small images: the whole SumThreshold in
  shared memory). `AOFLAG_GPU_FUSED=1` (CuPy inputs): one-block-per-baseline kernel, exact, not faster.
* Speed (lwacalim05, 2 x A4000, warm calls, flags identical to AOFlagger, ranges over repeated runs):
  gsi band-hour 359 x 61776 x 48: 3.1-4.1 s of kernels on one GPU, 3.1-3.6 s from pageable numpy on
  2 GPUs, 1.9-2.2 s from page-locked memory (CPU: 28-32 s with 24 processes, 67 s with 10);
  fast-calibration 15 subbands of 6 x 192: 4.1-4.7 s pageable / 2.6 s page-locked on 2 GPUs (CPU as in
  production, 15 x 2 processes: 43.5 s). A process's first call also allocates buffers (~2 s).
* Compiled once per process (~1.5 s NVRTC), cached in `AOFLAG_GPU_CACHE_DIR` (default
  `/dev/shm/aoflag_gpu_<uid>`, `off` disables); `aoflag_gpu.COMPILE_INFO` records time and cache hits.
* `AOFLAG_GPU_PROFILE=1`: per-kernel times in `aoflag_gpu.PROFILE` (synchronising; tuning only).
* Amplitude entry point (gsi v3): `flag_hour_amp(amp, orig, rows=, mask=)` on CuPy arrays, `amp`
  `(n_time, n_rows, n_chan, 4)` float32 = `aoflag_gpu.amplitude(data)` (|V| rounded as the kernels compute it
  from complex data) and `orig` `(n_time, n_rows, n_chan)` uint8 = `flags.any(axis=3)`; returns the per-sample
  mask that `flag_hour(data, flags, rows)` ORs into every correlation (bit for bit; may be written in place
  over `orig`). A caller that builds a band-hour snapshot by snapshot keeps 17 bytes per sample instead of 36.
* Provenance and pinning: `aoflag_gpu.provenance()` gives the module path, the package version, the SHA-256
  of `aoflag_gpu.py` + `aoflag_gpu.cu` (`source_sha256()`), the git commit when the module is a tracked file
  of a checkout (`git_dirty` if modified), the strategy md5 and the reference reproduced; callers record it
  with their flags. `matches_pin(pin)`: a prefix (>= 7 hex digits) of the source hash, or of the clean git
  commit; gsi (`v3.aoflag_gpu_pin`) and fast-calibration (`--aoflag-gpu-pin`) refuse other kernels.
* Tests: `tests/test_aoflag_gpu.py` (expected flags from AOFlagger's Python API on the inputs of
  `tests/aoflag_fixture.py`; the long-double emulation against the host's x87 when g++ is available);
  `tests/test_aoflag_gpu_amp.py` (`flag_hour_amp` against the same references and against `flag_hour`,
  batches, in-place use, unaligned input, input checks; `amplitude` and `provenance` without a GPU).

## Streaming AOFlagger for a radio camera (`camera_flag`)

`ttcalx_imager.camera_flag.StreamingFlagger` decides the flags of every block of 6 snapshots (1 min) once 12 more
(2 min) have arrived, from GPU state, instead of after the whole band-hour (gsi v6 `mode: camera`). Defaults: the
UNIFORM configuration of the camera study (`camera_flag.UNIFORM`, key `120_12p60+h+P90+L.rollH.95`), one setting
for every band:

* window: the exact strategy WITHOUT its final threshold_timestep_rms(4) (`aoflag_gpu.flag_window_amp`) on the 120
  full-resolution snapshots ending 2 min after the block, preceded by 10 one-minute bins of the past (bin means
  over unflagged snapshots, repeated 6x; flagged when < 3 unflagged);
* h: AOFlagger's timestep rule (|v| > 4 sd, iterative, median-subtracted) per baseline over the trailing 359
  per-snapshot residual RMS values, each from the window that decided its snapshot;
* P90: (baseline, channel) cells in the window mask for >= 90 % of the trailing 359 snapshots;
* L.95: every block, the full strategy (`flag_hour_amp`) on the clock hour so far (before 60 snapshots: the
  trailing 359) at full resolution from a host ring (`lane="binned"`: on the 1-min bins on the GPU; `"off"`);
  cells flagged in >= 95 % are flagged;
* the amplitude ring, the 1-min bins and the lane's host ring in float16 (`store="float32"` keeps float32), each
  baseline of each snapshot scaled by a power of two so that its largest amplitude is stored in [2^14, 2^15)
  (an int8 exponent beside it; `encode_f16` / `decode_f16`). The scaling is exact: the strategy sees the
  amplitudes rounded to 11 significant bits, with no overflow (5-m baselines reach 5e6, beyond float16's 65504)
  and full precision down to 2^-29 of the baseline's maximum. `stats["store_overflow"]` (0 by construction) and
  `stats["store_underflow"]` (values stored as float16 subnormals: 3.7e3 of 7.2e7 on the brightest 82 MHz rows)
  count what is left.

```python
from ttcalx_imager import aoflag_gpu
from ttcalx_imager.camera_flag import StreamingFlagger
f = StreamingFlagger(n_cross_rows, n_chan)                     # CuPy, the GPU AOFlagger, UNIFORM
for snap in stream:                                            # time order
    amp = aoflag_gpu.amplitude(data_cross)                     # (rows, chan, 4) float32 |V|
    for d in f.push(amp, flags_cross.any(axis=2), new_hour=snap.first_of_hour, tag=snap.stem):
        use(d.tag, d.mask)                                     # final (rows, chan) bool, OR into the 4 corrs
for d in f.flush():                                            # end of the stream
    use(d.tag, d.mask)
```

* GPU memory (61776 x 48): state 4.7 GB in float16 (ring 3.0 GB, mask ring, 40 bins, RMS history, persistence;
  8.6 GB in float32), plus the window strategy's work buffers (`window_mem_gb`, 1 GB, kept between blocks) and,
  while a step runs, the larger of the window and lane steps' arrays for one row batch with the lane strategy's
  work: 1.8 GB with the defaults `row_batch` 1024 / `lane_mem_gb` 1 (3.6 GB with 2048 / 2, the settings of the
  first validation, where the stream engine's pool reached 13.6 GB of its 14 GB limit beside the snapshot
  imager's resident ~4.5 GB). These knobs only bound memory: rows and baselines are flagged independently, so
  the masks do not depend on them (CPU test; the GPU AOFlagger's batch independence: `test_aoflag_gpu.py`,
  `test_aoflag_gpu_amp.py`). Host ring 9.7 GB (19.1 GB in float32; `lane_capacity` 400 snapshots).
  `estimate_memory(n_rows, n_chan, config)` gives these numbers before allocating (`device_state`,
  `device_kept`, `device_step`, `device_work`, `device_peak`, `host`; gsi checks the GPU budget with them);
  `memory()`, `summary()` and `stats` report counts, timings and memory.
* Failures (a GPU out of memory) leave the state usable: an exception while appending a snapshot leaves `n`
  unchanged (push it again); one while deciding keeps the snapshot and the decisions already made, and
  `decide()` (or the next `push` / `flush`) returns them with the rest, as an uninterrupted stream would.
* `CameraFlagConfig` validates the settings; `backend="numpy"` with a strategy (e.g. `ThresholdStrategy`, a
  stand-in, NOT AOFlagger) runs the same bookkeeping without a GPU; `keep_parts=True` attaches each mask's parts
  (window, RMS values, timestep, persistent, lane) to the decisions.
* `aoflag_gpu.flag_window_amp(amp, orig, rows=, work=)` returns the strategy's mask without its final timestep test
  and the RMS values that test would use (NaN for rows not run); `make_work` / `drop_work` manage private and shared
  work buffers. The final test applied to the same window's values reproduces `flag_hour_amp`.
* Tests: `tests/test_camera_flag.py` (no GPU: an index-based emulation of the study's reference scripts, compared
  part by part for float32 / float16 storage and every lane mode, decision timing, hour starts, validation;
  float16 storage of amplitudes from 1e-6 to 1e6: no overflow, exact masks against the emulation on rounded
  amplitudes, invariance under power-of-two baseline scales; `estimate_memory` against the allocation),
  `tests/test_aoflag_gpu_window.py` and `tests/test_camera_flag_gpu.py` (GPU: the window split; the study's
  UNIFORM masks of a real band-hour reproduced bit for bit; float16 against float32, also on the 82 MHz rows
  above float16's range).

## Tuning environment variables

All are optional.  **The defaults are 748884a's behaviour** for the MS hour job and the snapshot
imager: no chunk cache, cuFFT plans cleared per interval, LAPACK SVD, FFT local RMS, full-size scale
FFTs, FFT residual updates.  The gsi v3 entry points (`hour --archive`, `cli.run_hour_snaps`, the gsi v3
engine) call `ttcalx_imager.use_fast_settings()`, which sets every variable of `FAST_ENV` that is not
already set (value in the third column).  Always on (not gated): the compact w-term factors
(float32 interpolation of the 1-D tables) and the new Hogbom kernels; images are within 748884a's
run-to-run GPU floor (82 MHz MS hour job vs 748884a, 2026-11-02; 2026-10-27 regression set PASS with 86afd89).

| variable | default | `FAST_ENV` | meaning |
|---|---|---|---|
| `TTCALX_CHUNK_CACHE` | `off` | `store` | hour: keep loaded chunks on the GPU (`auto`, if free memory allows, else host), on the host (`host`), on the GPU (`device`) or not at all (`off`). `store`: on the GPU if it fits, else rebuilt per use from the archive records. The gridder gets the same arrays in every mode. |
| `TTCALX_CACHE_MARGIN_GB` | `5` | | chunk cache: free GPU memory to leave. |
| `TTCALX_CACHE_RESERVE` | `0` | `auto` | chunk cache: GPU memory to leave for the multiscale CLEAN of each interval (`auto` = `hour.deconv_reserve_bytes`, ~9 GB at 3122 px, or GB); the larger of this and the margin counts. |
| `TTCALX_CACHE_OOM_FALLBACK` | `0` | `1` | hour: a GPU OOM in an interval with chunks cached on the GPU images it again without the device cache (`cache_fallback` in the summary). `0`: raise. |
| `TTCALX_KEEP_FFT_PLANS` / `TTCALX_FFT_PLAN_CACHE_GB` | `0` / `1.5` | `1` | hour: keep cuFFT plans across intervals in a plan cache of this size (process wide). |
| `TTCALX_SVD_METHOD` | `lapack` | `gram` | w-term factorisation: `np.linalg.svd` or the top eigenpairs of M M^H (2-4x faster, same rank, factors equal to rounding). |
| `TTCALX_RMS_FILTER` | `fft` | `circulant` | local RMS smoothing: complex FFT pair or two SGEMMs with the circulant 1-D kernel (no Bluestein plan; ~1e-6 of the max). |
| `TTCALX_SCALE_FFT` | `full` | `small` | multiscale: scale convolutions on the full P x P FFT size or a smaller one (same linear convolution, rounding). |
| `TTCALX_SPARSE_UPDATE_MAX` | `0` | `64` | max components for the direct (non-FFT) residual update (0 = always FFT; capped at 64). |
| `TTCALX_STRICT_BEAM` | `0` | | `1`: the restoring-beam fit raises `DegeneratePSFError` for a zero / non-finite PSF centre or fit (default: the fit's values as before). A degenerate snapshot is caught before the fit by `check_psf_support` either way. |
| `TTCALX_HOGBOM_MB_BPS` | `2` | | blocks per SM of the cooperative Hogbom kernel (a refused launch or a compile error falls back to the single-block kernel, same components). |
| `TTCALX_HOGBOM_MATRIX_MAX_K` | `4096` | | largest candidate set for the G-matrix Hogbom path. |
| `TTCALX_FAST_EXPAND` | `0` | `1` | archive / v3 records: kept mask unpacked on the GPU, u, v, w expanded with one transfer (same arrays). |
| `TTCALX_FAST_AK` | `0` | `1` | a_k(w) of the w-term with one `searchsorted` per (de)gridding call and one fused kernel (cupy_interp's arithmetic, per-cell slopes precomputed; equal to `cp.interp`). `TTCALX_FAST_AK_FUSED=0`: CuPy's own interp kernel on the shared index. |
| `TTCALX_HOUR_MULTI` | `0` | `1` | hour: dirty I, PSF and dirty V of an I product in one pass over the chunks (same images). |
| `TTCALX_PSF_MEMO` | `0` | `1` | hour: each snapshot's PSF visibilities computed once per band-hour and kept on the host (~8 B/sample). |
| `TTCALX_HOUR_SETUP_FAST` | `0` | `1` | hour: the density grid of a snapshot set re-used by products with the same snapshots; weights, their sum and wmax from one pass. |
| `TTCALX_SVD_PREFETCH` | `0` | `1` | snapshot: w-term factors of the neighbouring 0.25-lambda keys computed in a background thread (the same factors). |
| `TTCALX_FAST_COORDS` | `0` | `1` | reprojection coordinates in one kernel with the same float64 operations (each rounded separately: same bits). |
| `TTCALX_FIT_WINDOW` | `0` | `512` | restoring-beam fit on a centred window of this many pixels (even) instead of copying the whole PSF; falls back to the whole PSF if a fitting box reaches the window (same fit). |
| `TTCALX_FAST_UPSAMPLE` | `0` | `1` | hour: the 2x band-limited model upsampling as four N-point inverse FFTs (polyphase identity) instead of one zero-padded 2N transform, a slow Bluestein one at the hour sizes (values to float32 rounding; 82 MHz hour -13 s). |
| `TTCALX_NUFFT_PRUNED` | unset | `1` | `1` (every scope) or a list of `snap,hour`: NUFFTs as cuFINUFFT spread / interpolation only plus our own fine-grid FFT (row FFTs of the occupied band, tiled transposes, contiguous row FFTs; `pruned.py`). Same transform to float32 rounding (5e-7); 82 MHz 8.2 -> 3.4 ms (type 1), 7.7 -> 2.3 ms (type 2); 82 MHz band-hour -29 %. |
| `TTCALX_FUSED_WACC` | `0` | `1` | pruned type-1 transforms (`TTCALX_NUFFT_PRUNED`): each w-term accumulated inside the last mode gather (`PrunedPlan.execute_acc`) instead of writing the N x N modes and re-reading them in `acc_re`. The same float operations (images at the rerun floor, 0 CLEAN flips in 60 snapshots); 82 MHz snapshot imaging -8 %, 82 MHz band-hour snapshot stage -4.4 % (2026-11-04). |
| `TTCALX_REPROJ_FAST` | `0` | (`HOUR_V5_ENV`: `1`) | hour w-snapshot reprojection (order 3 / 5): B-spline prefilter as one zero-padded real-FFT division by the B-spline transfer function, interpolation in one float32 kernel, instead of cupyx `spline_filter` + `map_coordinates`. Equal to float32 rounding where the image is zero within ~10 px of its edge (the production geometries end 7-12 px beyond the horizon). |
| `TTCALX_SVD_QUANTUM` | `2` | (`HOUR_V5_ENV`: `0.25`) | hour: w-term factorisations for wmax rounded up to this multiple [lambda] (0.25 = the snapshot imager's): each block gets the rank its own w range needs. Other factors within the 1e-4 tolerance. |
| `TTCALX_MS_INCR` | `0` | (not in `HOUR_V5_ENV`) | **Leave off.** With the other v5 switches it moves 73 MHz I-Deep-NoTaper-Robust-0 reproducibly (residual 0.067 sigma, model flux +0.6 %; without it 0 fails) for ~7 s; alone it passes but is not faster (427 vs 420 s).  Multiscale CLEAN (with `TTCALX_SPARSE_UPDATE_MAX`): after a sparse residual update with <= n components the scale images are updated with the same components (S_s * S_k * PSF kernels) instead of recomputed by FFT. Kernels capped at `MultiScaleClean.INCR_CACHE_GB` (1) per interval and made only with `INCR_FREE_GB` (1) of the GPU free, else the FFT path. |
| `TTCALX_FUSED_CAK` | `0` | (`HOUR_V5_ENV`: `1`) | `SampleSet.grid` / `degrid` (with `TTCALX_FAST_AK`; grid also `TTCALX_FUSED_WACC` + pruned plans): a_k(w) evaluated inside the product kernel (no a_k / conj / product temporaries); degrid bitwise, grid the same operations to float32 rounding, so the hour snapshot QA V rms (and any product) can change at float32 rounding level. |
| `TTCALX_WMAX_MEMO` | `0` | (`HOUR_V5_ENV`: `1`) | hour: a w-snapshot block's max abs(w) re-used by every product / interval of the call (bit-identical). |
| `TTCALX_UVMAX_GPU` | `0` | (`HOUR_V5_ENV`: `1`) | hour: the archive snapshots' max abs(u, v, w) computed on the GPU right after the QA drop instead of a host-side expansion per snapshot (bit-identical). |

Hour-stage v5 switches (2026-11-24, op_hour on GSIV checkpoints vs production, compare.py/idtable.py: 0 fails at 55 and 73 MHz at the production rerun floor; 73 MHz 419.7 -> 351.1 s (x1.20), 55 MHz 325.4 -> 286.2 s (x1.14), 64 MHz 312.9 -> 252.9 s (measured with MS_INCR, which alone gave nothing); GPU peak +0.7 GB at 64 MHz from `TTCALX_REPROJ_FAST`, -0.2 GB at 73 MHz): `ttcalx_imager.use_hour_v5_settings()` sets `FAST_ENV` and `HOUR_V5_ENV` (an explicit
value wins); they are not in `FAST_ENV`, so the gsi entry points leave them off unless the caller sets them
(`TTCALX_V5=1`, below, includes them).
`summary["hour_v5"]` lists the ones in effect (a setting equal to the off default, e.g. `TTCALX_SVD_QUANTUM=2`, is not listed; a non-positive quantum is an error).

## v5 switches (default off)

Not in `FAST_ENV`: production behaviour is unchanged unless they are set.  `TTCALX_V5=1` in the environment of
a process that calls `use_fast_settings()` (the gsi v3 engine) sets all of them -- the snapshot switches below and
the hour-stage `HOUR_V5_ENV` rows above (`ttcalx_imager.v5_env()`; an explicit value wins).  For the nightly: `imaging.gpu_env: {TTCALX_V5: "1"}` in the gsi config (the engine also
needs gsi's `small["uvw_stored"]`, branch `exp/gsi-v5-img`; without it the snapshot router has nothing to route).

| variable | default | `TTCALX_V5` | meaning |
|---|---|---|---|
| `TTCALX_SNAP_ZEN` | `0` | `1` | snapshot (gsi v3 engine path): grid dirty I, PSF, the two residuals and dirty V in the snapshot's stored (zenith) frame, K ~ 4-8 w-layers instead of the hour frame's 17-61, reprojected to the production hour grid (`zenith.py`).  Weights, prediction (DFT / degrid switch at `dft_max`), CLEAN, beam fit, restore, QA and FITS are the production code.  `1` / `auto`: per-snapshot router (zenith path when K_hour >= K_zen + `TTCALX_SNAP_ZEN_DK`), `force`: always.  2026-11-24, 2024-12-20 LST 01h, 6 snapshots per band: snapshot time x3.0-3.6 at the hour ends, x1.0-1.1 mid-hour, x2.5 (82 MHz) / x2.2 (55) / x1.4 (23) over the 6; headers equal except BMAJ/BMIN (<= 2e-5 rel.) and BPA (<= 3e-3 deg); I above 10 deg <= 0.007 sigma rms, below 10 deg incl. the horizon <= 0.006 sigma rms / 0.05 sigma max except where CLEAN near-ties occur; dirty I up to 0.67 sigma at the brightest peaks (~1e-4 relative: production itself moves 0.2 sigma for 1e-4 rms per-antenna gain errors; vs an exact DFT the zenith path is 5-40x closer than production); CLEAN near-ties (niter differs) in 7 of 17 zenith-path snapshots, restored max up to 1.7 sigma (55 MHz, one source 1 %), rms 0.013-0.019 sigma in those two; V QA rms -1e-4 relative. Not used with GSI_SVD_QUANTUM > 0 (production path). |
| `TTCALX_SNAP_ZEN_DK` | `4` | | router margin in w-term layers.  2026-11-24 (2026-10-24 10 UTC, consecutive real snapshots, paired zenith vs production on the same GPU, raw unpeeled data): K_h - K_z = 0-1 zenith x0.6-0.95 (slower), 2-3 x1.0-1.4, 4-5 x1.0-1.3, 6-8 x1.05 (82 MHz) to x1.4 (23 MHz), 10-12 x1.25-1.7, 16+ x1.4-2.3.  In the v5 e2e (peeled data, engine times) the snapshots routed at 23-55 MHz with K_h - K_z = 4-5 were x1.2-1.3 faster than v4, up to x1.9-2.2 at the hour ends.  The router's K_h uses the prefetched hour-table factors (`TTCALX_SVD_PREFETCH`). |
| `TTCALX_SNAP_ZEN_GZ` / `_PSFGZ` | `1` / `1.5` | | zenith grid oversampling of the I/V/residual passes / of the PSF pass.  GPU peak per snapshot (82 / 55 / 23 MHz): production 3.4 / 2.3 / 1.3 GB, zenith path 6.5 / 3.9 / 1.8 GB (the 1.5x PSF grid's plan and buffers); PSFGZ 1: 3.0 GB at 82 MHz, ~-10 % time, beam 3-10x further off (BMAJ/BMIN <= 1.1e-4 rel., BPA <= 0.007 deg). |
| `TTCALX_SNAP_ZEN_RING_DEG` / `_RING_PX` | `6` / `8` | | horizon ring: hour pixels below this zenith-frame elevation, or within this many zenith-grid pixels of the zenith-frame horizon, are evaluated per w-layer (exact w-term at the pixel's direction) instead of from the reprojected zenith image (whose w-term factor varies too fast there: 1-2 sigma near bright sources at el ~ 0 without it). |
| `TTCALX_SNAP_ZEN_AK_LOSS` | `1` | | `1`: multiply the zenith-path image by production's per-pixel a_k / b_k linear-interpolation gain (`zenith.gain_map`), so that the products stay production's.  `0`: the loss-free image (see Known issues). |
| `TTCALX_PINNED_H2D` | `0` | (not set) | opt-in only: snapshot DATA / FLAG to the GPU through one page-locked staging buffer (`snapshot.h2d`; the gsi engine's `prepare` uses it when present), the same bytes.  Not in the v5 set: no measured speedup (CuPy 13.6's `cp.asarray` already stages pageable memory through pinned buffers; 107 MB on calim03: 12.9 vs 13.0 ms). |

### Known issues

* **a_k interpolation flux loss (production, not fixed here).**  The snapshot hour-frame gridder interpolates the
  a_k(w) table (600 points over [0, wmax]) and the b_k(x') table (2001 points) linearly; at the hour ends
  (K 45-61) this lowers the image by up to ~0.3 % (55 MHz) / ~0.5 % (73-82 MHz), direction dependent
  (`zenith.gain_map`, 2nd order: 1 - 2 pi^2 [t(1-t) (dw x')^2 + s(1-s) (dx w)^2]).  The zenith path reproduces it
  (`TTCALX_SNAP_ZEN_AK_LOSS=1`) so that v5 is identity-first.  Fixing it is a separate, product-changing step:
  `TTCALX_SNAP_ZEN_AK_LOSS=0` (zenith path without the loss, unvalidated as a product change) and, for the
  production path, finer tables (not implemented).
* The zenith path needs the stored UVW (`small["uvw_stored"]`); the MS-reading paths (`image`, `image_many`) and
  `v_rms_from_samples` always use the production gridding.
* A snapshot imaged more than asin(0.15) ~ 8.6 deg from its own zenith (the hour sky reaches stored-frame
  n < -`zenith.NLOW`, where the extended b_k table would extrapolate) is imaged on the production path:
  `ZenSnapshot` raises `zenith.ZenFar` before any GPU work and `image_arrays` falls back (qa info
  `zen_far_n_min`).
* Whenever the router ran, the snapshot info has `zen_router = {K_h, K_z, routed, used}` (`routed`: the router's
  choice; `used`: the zenith path ran, False after a ZenFar / ZenBadR / out-of-memory fallback).

`SnapshotImager.image_many` reads with a spawned helper process: scripts calling it need an
`if __name__ == "__main__":` guard (or `reader="thread"`). Set `CUPY_CACHE_DIR` if the home
quota is small.
