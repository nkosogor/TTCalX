# Changelog

## v0.6.0 (unreleased, `feature/v0.6-camera`; gsi v6 camera mode)

v0.5.1 plus a streaming AOFlagger for gsi's camera mode. Nothing existing changes behaviour: the peeler, the
imager and the whole-hour AOFlagger are v0.5.1's (`flag_hour`, `flag_hour_amp` give the same flags).

### Streaming flagger (`python/ttcalx_imager/src/ttcalx_imager/camera_flag.py`)

- `StreamingFlagger(n_rows, n_chan, config)`: `push(amp, mask, new_hour=, new_block=, tag=)` returns the snapshots
  whose flags became final; `flush()` at the end of a stream. Default configuration `UNIFORM`
  (`120_12p60+h+P90+L.rollH.95`, the camB / camB2 study's one setting for all bands): per 1-min block, the strategy
  without its final timestep test on a 20-min window ending 2 min after the block + 10 one-minute bins of the past;
  AOFlagger's timestep rule over the trailing 359 RMS values; self-persistent cells (>= 90 %); the hour-so-far lane
  (full strategy every block, >= 95 %; `lane="full" | "binned" | "off"`); float16 storage (`store`).
- `CameraFlagConfig` (validated settings, `key()`), `AOFlaggerStrategy` (the GPU kernels), `ThresholdStrategy`
  (a stand-in for tests and dry runs without a GPU), `timestep_flags` (the history test), `numpy` backend.
- Tests: `tests/test_camera_flag.py` (CPU, part by part against an emulation of the study's reference scripts),
  `tests/test_camera_flag_gpu.py` (GPU + the study's data: UNIFORM masks bit for bit; float16 vs float32).
- float16 storage scaled per (snapshot, baseline) by a power of two (`encode_f16` / `decode_f16`; the 1-min bins
  and the lane's host ring too). Before, amplitudes above 65504 became inf and the strategy flagged those
  baselines: 835,674 values in a 73 MHz band-hour and 26.5 M at 32 MHz, ~165 short baselines flagged for whole
  hours. Now the strategy sees every amplitude rounded to 11 significant bits; `stats["store_underflow"]` counts
  values stored as subnormals. On 1047 rows of an 82 MHz band-hour that a plain float16 cast overflows 506,258
  times (the 5-m baselines and the brightest rows, up to 5e6): 0 overflows, 41 of 1.8e7 flags differ from float32.
- `estimate_memory(n_rows, n_chan, config)`: the device state (equal to `memory()["device"]`), the step work and
  the host ring before allocating; `bin_capacity(config)`.
- `estimate_memory` also returns `device_kept` (the window strategy's work buffers, kept between blocks) and
  `device_step` (the larger step's transient arrays + the lane strategy's work); `device_work` = their sum. A
  caller budgets `state + kept + max(step + what else stays in the pool, its own peak)`: in gsi's camera engine
  the snapshot imager keeps ~70 % of its peak through the lane step (the first validation: pool 13.5-13.6 GB at
  73 / 82 MHz for an estimate of 12.8).
- Defaults `row_batch` 2048 -> 1024 and `lane_mem_gb` 2.0 -> 1.0: the lane step's arrays and work 3.62 -> 1.81 GB
  at 61776 x 48. Memory knobs only (not in `key()`): the masks do not depend on them
  (`test_memory_knobs_do_not_change_the_masks`); the lane strategy runs in passes of half as many baselines.
- Failures leave the flagger usable (gsi retries a camera_push that ran out of GPU memory once instead of stopping
  the band): `push` makes the device copies and the bin of the block it closes before it changes any state, so an
  exception while appending leaves `n` unchanged and the same push can be made again; an exception while deciding
  keeps the snapshot and the decisions already made in that call, leaves the failed block undecided (its
  persistence and RMS history are updated only after everything that can fail), and the new `decide()` (or the
  next `push` / `flush`) returns them all, once and in order, with the masks, parts and counts of an uninterrupted
  stream (`test_a_failure_leaves_the_stream_usable`). The masks of a stream without failures are unchanged.

### GPU AOFlagger (`aoflag_gpu.py`)

- `flag_window_amp(amp, orig, rows=, work=, batch=)`: the strategy without its final threshold_timestep_rms(4) and
  the per-time-step RMS values that test uses. `_flag_batch(..., final_timestep=True)` is unchanged by default.
- `make_work(nb, n_chan, n_time)` (private work buffers), `drop_work(n_chan, n_time)` (drop one shared shape).
- The CUDA source is unchanged; `source_sha256()` of this version starts with `50a2d88b1af0` (gsi
  `camera.kernels_pin`); v0.5.1's pin `cb50580775b5` does not match it (re-pin hour-mode configs that use v0.6.0).
- Tests: `tests/test_aoflag_gpu_window.py` (GPU).

### Pilot V statistics (`snapshot.py`, `hour.py`)

- `snapshot.v_stats_from_samples` returns the pilot V image's central-box rms and its max |V| (orca's snapshot
  QA columns `rms_jy_per_beam`, `peak_jy_per_beam`) from one computation; `v_rms_from_samples` is its rms (the
  same value). `hour.snapshot_v_stats(snaps, N, sdeg, params)`: both per snapshot, as `snapshot_qa`'s
  "compute". gsi camera mode's two-stage QA writes them into the snapshot QA table. Test:
  `tests/test_gpu.py::test_pilot_v_stats_from_samples`.

### Versions

`Project.toml` 0.5.1 -> 0.6.0; the `ttcalx_imager` Python package 0.5.1 -> 0.6.0.

## v0.5.1 (2026-12-03, gsi v5.1 GPU AOFlagger)

v0.5.0 plus the bit-exact GPU AOFlagger, a new module that nothing calls unless a caller opts in. The
peeler, the imager and their defaults are v0.5.0's unchanged.

### Bit-exact GPU AOFlagger (`python/ttcalx_imager/src/ttcalx_imager/aoflag_gpu.py`, `aoflag_gpu.cu`)

- What: the OVRO-LWA AOFlagger strategy `LWA_opt_GH1.lua` (md5 `78a63457...`) on the GPU (CuPy + NVRTC),
  reproducing AOFlagger 3.2.1 (Python wheel of the `development` env) bit for bit. A new module only: nothing
  else in TTCalX changes, and nothing calls it unless a caller opts in (gsi `v3.aoflag_engine: gpu`,
  fast-calibration `--aoflagger-engine gpu`); both fall back to the CPU AOFlagger on any GPU problem.
- API: `flag_hour(data, flags, rows=, out=, full_mask="or"|"keep")` (numpy on all GPUs, or CuPy),
  `flag_many(calls)`, `flag_hour_amp(amp, orig, rows=, mask=)` + `amplitude(data)` (amplitude input for gsi),
  `register_host` / `unregister_host`, `free_buffers`, `check_strategy`, `provenance()`, `source_sha256()`,
  `matches_pin(pin)`. `full_mask="or"` (default) is gsi `aoflag_hour`'s handling of fully flagged baselines,
  `"keep"` fast-calibration `aoflag_worker`'s.
- Exactness: 0 differing flags against the CPU AOFlagger on the stored references (9 synthetic cases, incl.
  1025 / 2048 channels and 2049 / 4100 time steps), the 20 further synthetic suite cases, gsi band-hours
  (13 and 82 MHz, 2 x 1.06e9 samples) and the fast-calibration subbands (15 x 6 x 192, per correlation).
- Speed (lwacalim05, 2 x A4000): gsi band-hour (359 x 61776 x 48) 3.1-4.1 s of kernels on one GPU
  (CPU AOFlagger 28-32 s on 24 processes); fast-calibration 15 subbands 4.1-4.7 s on 2 GPUs (CPU 43.5 s).
- Tests: `tests/test_aoflag_gpu.py`, `tests/test_aoflag_gpu_amp.py` (GPU tests skip without CuPy / a device).
- Kernel pin: `source_sha256()` of this release starts with `cb50580775b5` (gsi `v3.aoflag_gpu_pin`).
- Development history: TTCalX branches `exp/aoflag-gpu` and `exp/aoflag-gpu-fast` (up to 4117323, on 9f6b345);
  this release is that code squashed onto v0.5.0 plus the amplitude entry point and provenance.

### Packaging

- `aoflag_gpu.cu` is package data of `ttcalx_imager` (`[tool.setuptools.package-data]` in `pyproject.toml`), so
  wheels and non-editable installs carry the CUDA source the module compiles at run time (before, only an
  editable install worked). Test: `tests/test_packaging.py` (builds a wheel and lists it).

### Versions

`Project.toml` 0.5.0 -> 0.5.1; the `ttcalx_imager` Python package 0.5.0 -> 0.5.1.

## v0.5.0 (2026-11-24, gsi v5)

Two speed paths, both **off by default**: with default settings the peeler and the imager behave as in v0.4.0
(the peeler bitwise as 748884a). The gsi v5 config turns both on.

### Peeling: `zest_sky_rfi!(...; peel_fast=true)` (`src/gpu/peel_fast.jl`)

- What: the same rk4 peel (sky, then near-field RFI) rearranged for the GPU: ComplexF32 visibilities as read from
  the MS, rows without data compacted out, fused add-back / subtract, host-mapped slot memory. ~3x faster per
  snapshot. Results are another rounding of the default: Float32 level at 55 / 82 MHz; ~1e-3 relative at 23 MHz,
  where an RFI divergence-guard decision occasionally flips (as with `fast_kernels!` on vs off).
- Default: `peel_fast=false`; with `false` the code path is the v0.4.0 one (ComplexF32 visibilities are rejected).
- Enable (Julia): `fast_kernels!(true)` once, then
  `zest_sky_rfi!(vis, meta, mjd, sky, rfi; peel_fast=true, workspace=PeelWorkspace(), solver=:rk4,
  precision=:mixed, rfi_mode=:after, cache_model_sq=true, maxiter=5)`.
  Unsupported options throw `ArgumentError("peel_fast needs ...")`: diagonal gains, a phase prior (`reg`),
  `smooth_flux` / `rfi_smooth_flux`, `restore`, `rfi_mode=:joint`, `initial_gains` (warm start), CPU
  visibilities. One fast peel per process at a time.
- gsi: `peel: {peel_fast: true}` (gsi v5; also needs `fast_kernels`, `workspace`, `precision: mixed`,
  `solver: rk4`).
- Tests: `test/test_peel_fast.jl` (in `test/runtests.jl`; GPU only).

### Imager: `TTCALX_V5=1` (`python/ttcalx_imager`)

- What: `TTCALX_V5=1` in the environment of a process that calls `ttcalx_imager.use_fast_settings()` (the gsi v3
  engine) sets, where not already set, every variable of `ttcalx_imager.v5_env()`:
  - snapshot (`SNAP_V5_ENV`): `TTCALX_SNAP_ZEN=1`, zenith-frame snapshot gridding with a per-snapshot router
    (`zenith.py`); snapshot time x2.2-2.5 at 55-82 MHz over an hour (x3-3.6 at the hour ends). Same products to
    the gridding accuracy, headers equal except BMAJ/BMIN/BPA at the 1e-5 / 1e-3 deg level. Needs the stored UVW
    (gsi `small["uvw_stored"]`); falls back to the production path for snapshots far from their zenith
    (`ZenFar`) and with `GSI_SVD_QUANTUM > 0`.
  - hour stage (`HOUR_V5_ENV`): `TTCALX_REPROJ_FAST=1`, `TTCALX_SVD_QUANTUM=0.25`, `TTCALX_FUSED_CAK=1`,
    `TTCALX_WMAX_MEMO=1`, `TTCALX_UVMAX_GPU=1`; band-hour x1.14-1.20 (55 / 73 MHz), 0 fails vs production.
- Default: unset; none of these are in `FAST_ENV`, so v0.4.0 behaviour. An explicit value of any variable wins.
- Opt-in only, not in the v5 set: `TTCALX_PINNED_H2D` (no measured speedup), `TTCALX_MS_INCR` (leave off: moves
  73 MHz I-Deep-NoTaper-Robust-0).
- Enable: gsi `imaging.gpu_env: {TTCALX_V5: "1"}`; standalone `TTCALX_V5=1` before `use_fast_settings()`, or
  `ttcalx_imager.use_hour_v5_settings()` for the hour stage only.
- Details, tuning knobs and measurements: [python/ttcalx_imager/README.md](python/ttcalx_imager/README.md)
  ("v5 switches", "Known issues").
- Router timing fix (after the gsi v5 e2e test): the router's hour-table rank K_h now goes through the same SVD
  prefetch as production's `snapshot_svd` (`TTCALX_SVD_PREFETCH`, in `FAST_ENV`; keys one and two 0.25-lambda steps
  ahead). Before, the zenith path computed each new hour key's SVD synchronously: +0.3 s on every other snapshot
  at 32 / 36 MHz (alternating 0.25 / 0.55 s in the e2e) and +0.5-1 s on nearly every snapshot at 73-82 MHz. Same
  factors, same router decisions, same images.
- Router decision in the snapshot info: `info["zen_router"] = {K_h, K_z, routed, used}` whenever the router ran
  (`used` False after a ZenFar / ZenBadR / OOM fallback); the gsi v3 engine persists it per snapshot.
- Tests: `python/ttcalx_imager/tests/test_zen.py`, `test_hour_v5.py`.

### Versions

`Project.toml` 0.4.0 -> 0.5.0; the `ttcalx_imager` Python package 0.1.0 -> 0.5.0 (now follows the TTCalX
release number).

## v0.4.0 (gsi v4)

The imager's v4 speed switches in `ttcalx_imager.FAST_ENV`, turned on by the gsi v3 engine; same images as
v0.3.1.
