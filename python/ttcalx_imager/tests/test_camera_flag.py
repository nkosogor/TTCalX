"""StreamingFlagger bookkeeping without a GPU (numpy backend, ThresholdStrategy).

The streaming flagger is compared bit for bit with an index-based emulation written in the style of the camB2
reference scripts (cf2_pass1.py: windows (ss, ee, K) over a past + target hour whose first block is short,
1-min bins, hour-so-far lanes; cf2_score.py: the history timestep test, quantised persistence and lane
fractions, the UNIFORM composition).  The emulation sees the whole stream at once; the flagger sees one snapshot
at a time.  The GPU test (test_camera_flag_gpu.py) checks the real masks of the study."""
import numpy as np
import pytest

from ttcalx_imager.camera_flag import (UNIFORM, CameraFlagConfig, StreamingFlagger, ThresholdStrategy, decode_f16,
                                       encode_f16, estimate_memory, pow2, quantised_fraction, timestep_flags)


def round16(a):
    """The float16 store's expected values, computed independently of the flagger: every amplitude rounded to
    float16's 11 significant bits with an unbounded exponent (each value scaled by its own power of two into
    float16's normal range, rounded, scaled back)."""
    a = np.asarray(a, np.float32)
    _, e = np.frexp(a)
    k = np.where(np.isfinite(a) & (a > 0), e - 15, 0)
    one = np.ones_like(a)
    return (np.ldexp(a, -k).astype(np.float16).astype(np.float32) * np.ldexp(one, k)).astype(np.float32)


class SensitiveStrategy:
    """A test strategy whose output depends on every sample of its input (window start, length, prefix bins,
    lane span): flags are amplitudes above a multiple of the baseline's mean over the whole input, the RMS
    values carry that mean too.  Used so that any bookkeeping difference changes the masks."""

    def window(self, amp, orig):
        o = orig.astype(bool)
        a = amp.max(axis=3)
        ok = ~o & np.isfinite(a)
        wm = np.where(ok, a, 0).sum(axis=(0, 2)) / np.maximum(ok.sum(axis=(0, 2)), 1)          # (R,)
        m = o | (a > 1.25 * wm[None, :, None]) | ~np.isfinite(a)
        s = amp[..., 0] + amp[..., 3]
        good = ~m
        n = good.sum(axis=2)
        with np.errstate(all="ignore"):
            r = (np.where(good, s, 0).max(axis=2) + 1e-3 * wm[None, :]).astype(np.float32)
        r = np.where(n > 0, r, np.nan).T
        r[o.all(axis=(0, 2))] = np.nan
        return m.astype(np.uint8), np.ascontiguousarray(r)

    def full(self, amp, orig):
        o = orig.astype(bool)
        a = amp.max(axis=3)
        ok = ~o & np.isfinite(a)
        cm = np.where(ok, a, 0).sum(axis=0) / np.maximum(ok.sum(axis=0), 1)                    # (R, F)
        return (o | (a > 1.15 * cm[None]) | ~np.isfinite(a)).astype(np.uint8)

    def release(self):
        pass


STRAT = SensitiveStrategy()


def make_stream(T, R, F, seed=0):
    """Heavy-tailed amplitudes (timestep outliers near the 4-sd threshold) and input masks with periodic gaps
    (cells whose flagged fractions sit near the 90 % / 95 % thresholds for some span lengths), so that an
    off-by-one in any span changes the masks."""
    rng = np.random.default_rng(seed)
    amp = np.exp(rng.normal(0.0, 0.7, size=(T, R, F, 4))).astype(np.float32)
    amp[rng.random((T, R, F)) < 0.01] *= 30.0                     # spikes
    amp[:, 3 % R, 5 % F] *= 12.0                                  # a persistent narrowband cell
    amp[T // 2:T // 2 + 3, 7 % R] *= 9.0                          # a burst on one baseline
    amp[T // 3] *= 3.0                                            # a bad timestep (all baselines)
    amp[T // 3 + 17, :, :, 0] *= 40.0                             # a strong one
    mask = rng.random((T, R, F)) < 0.03
    t = np.arange(T)
    for r in (2 % R, 5 % R):                                       # flagged except every per-th snapshot
        for f in range(1, F):
            per, ph = 8 + (3 * f + r) % 17, (5 * f + 2 * r) % 13
            mask[:, r, f] = (t + ph) % per != 0
    for r, off in ((9 % R, 3), (10 % R, -1)):                     # flagged except one 6-snapshot run (one
        for f in range(1, F):                                     # unflagged 1-min bin: binned-lane spans)
            mask[:, r, f] = True
            mask[6 * (f + off):6 * (f + off + 1), r, f] = False
    mask[:, 1] = True                                             # a fully flagged baseline
    mask[:, :, 0] = True                                          # a flagged channel
    return amp, mask


# --------------------------------------------------------------------------- reference emulation (camB2 style)

def emulate(amp, mask, ntp, c: CameraFlagConfig, store=np.float32, parts=False):
    """Final masks (ntt, R, F) of the target hour [ntp, T), computed as cf2_pass1 + cf2_score do (parts=True:
    also the window masks (T, R, F) and RMS values (R, T) of every snapshot)."""
    T, R, F, _ = amp.shape
    S, HIST, W, L, K = c.block, c.history, c.window, c.lookahead, c.prefix
    d = round16(amp) if store == np.float16 else amp.astype(np.float32)
    m0 = mask.astype(bool)
    blocks = ([(0, ntp % S)] if ntp % S else []) + [(s, min(s + S, T)) for s in range(ntp % S, T, S)]
    tb0 = [k for k, (s, e) in enumerate(blocks) if s >= ntp][0]
    # 1-min bins
    ds = np.zeros((len(blocks), R, F, 4), np.float32)
    dsf = np.zeros((len(blocks), R, F), bool)
    for k, (s, e) in enumerate(blocks):
        w = (~m0[s:e]).astype(np.float32)
        n = w.sum(0)
        v = np.where(w[..., None] > 0, d[s:e], 0).sum(0) / np.maximum(n, 1)[..., None]
        if store == np.float16:
            v = round16(v)
        ds[k] = v
        dsf[k] = n < min(c.bin_min_unflagged, e - s)
    # windows
    noTS = np.zeros((T, R, F), bool)
    crms = np.full((R, T), np.nan, np.float32)
    for k, (s, e) in enumerate(blocks):
        ee = min(T, e + L)
        ss = max(0, ee - W)
        ss -= (ss - blocks[0][1]) % S if ss > blocks[0][1] else 0
        kk = K if (K and ss >= K + blocks[0][1]) else 0
        if kk:
            kb = [i for i, (bs, be) in enumerate(blocks) if bs == ss][0]
            up = np.repeat(ds[kb - K // S:kb], S, axis=0)
            upf = np.repeat(dsf[kb - K // S:kb], S, axis=0)
            dd = np.concatenate([up, d[ss:ee]], 0)
            ff = np.concatenate([upf, m0[ss:ee]], 0).astype(np.uint8)
        else:
            dd, ff = d[ss:ee], m0[ss:ee].astype(np.uint8)
        mn, cr = STRAT.window(dd, ff)
        n0 = kk
        noTS[s:e] = mn[n0 + s - ss:n0 + e - ss] != 0
        crms[:, s:e] = cr[:, n0 + s - ss:n0 + e - ss]
    out = np.zeros((T - ntp, R, F), bool)
    cs = np.concatenate([np.zeros((1, R, F), np.int64), np.cumsum(noTS, axis=0)], 0)
    bparts = {}
    for kd, (s, e) in enumerate(blocks):
        hs, hb = (ntp, tb0) if s >= ntp else (0, 0)
        h0 = max(0, e - HIST)
        ts = timestep_flags(crms[:, h0:e], e - s, c.ts_threshold, c.ts_max_iter)
        pers = lane = None
        if c.persist_frac > 0:
            p0 = max(0, s - HIST)
            if s - p0 >= c.persist_min:
                pc = np.rint((cs[s] - cs[p0]) / float(s - p0) * 250).astype(np.uint8)
                pers = (pc >= int(round(c.persist_frac * 250))) & (pc != 255)
        if s == 0 and e - s < S:
            pass                                                 # the partial first block has no lane
        elif c.lane == "full":
            a, b = (hs, e) if e - hs >= c.lane_min else (max(0, e - HIST), e)
            m = STRAT.full(d[a:b], m0[a:b].astype(np.uint8)) != 0
            fl = np.rint(m.mean(0) * 250).astype(np.uint8).astype(np.float32) / 250
            lane = fl >= np.float32(c.lane_frac - 1e-6)
        elif c.lane == "binned":
            nb_hour = c.lane_min // S
            a, b = (hb, kd + 1) if kd + 1 - hb >= nb_hour else (max(0, kd + 1 - c.lane_bins), kd + 1)
            m = STRAT.full(ds[a:b], dsf[a:b].astype(np.uint8)) != 0
            fl = np.rint(m.mean(0) * 250).astype(np.uint8).astype(np.float32) / 250
            lane = fl >= np.float32(c.lane_frac - 1e-6)
        bparts[s] = dict(timestep=ts, persistent=pers, lane=lane)
        if s < ntp:
            continue
        var = noTS[s:e] | m0[s:e] | ts.T[:, :, None]
        if pers is not None:
            var |= pers[None]
        if lane is not None:
            var |= lane[None]
        out[s - ntp:e - ntp] = var
    return (out, noTS, crms, bparts) if parts else out


def stream(amp, mask, ntp, c, push_kw=None):
    """StreamingFlagger over the same stream: block 0 is short (ntp % block), the target hour starts at ntp."""
    T, R, F, _ = amp.shape
    f = StreamingFlagger(R, F, c, backend="numpy", strategy=STRAT, keep_parts=True)
    got = {}
    order = []
    r = ntp % c.block
    for i in range(T):
        ds = f.push(amp[i], mask[i], new_hour=(i == ntp), new_block=(r > 0 and i == r), tag=f"s{i}")
        for d in ds:
            got[d.index] = d
            order.append(d.index)
    for d in f.flush():
        got[d.index] = d
        order.append(d.index)
    return f, got, order


SMALL = dict(block=6, window=24, lookahead=6, past_bins=2, history=40, persist_min=12, lane_min=12,
             lane_capacity=120, row_batch=7, persist_frac=0.9, lane_frac=0.95)


@pytest.mark.parametrize("lane", ["full", "binned", "off"])
@pytest.mark.parametrize("store", ["float32", "float16"])
@pytest.mark.parametrize("ntp", [50, 48])
def test_stream_matches_reference_emulation(lane, store, ntp):
    c = CameraFlagConfig(**SMALL, lane=lane, store=store)
    amp, mask = make_stream(ntp + 80, 24, 16, seed=ntp)
    ref, ref_win, ref_crms, ref_parts = emulate(amp, mask, ntp, c, np.float16 if store == "float16" else np.float32,
                                                True)
    f, got, order = stream(amp, mask, ntp, c)
    T = amp.shape[0]
    assert order == list(range(T))                              # every snapshot once, in order
    win = np.stack([got[i].parts["window"] for i in range(T)])
    crms = np.stack([got[i].parts["crms"] for i in range(T)], axis=1)
    assert np.array_equal(win, ref_win), f"window masks: {int((win != ref_win).sum())} differ"
    assert np.array_equal(crms, ref_crms, equal_nan=True), "window RMS values differ"
    for s0, rp in ref_parts.items():                             # every block, past hour included
        g = got[s0].parts
        assert np.array_equal(g["timestep"], rp["timestep"][:, 0]), f"timestep flags of block at {s0}"
        for k in ("persistent", "lane"):
            assert (g[k] is None) == (rp[k] is None), f"{k} of block at {s0}: present / absent"
            if g[k] is not None:
                assert np.array_equal(g[k], rp[k]), f"{k} cells of block at {s0}: {int((g[k] != rp[k]).sum())} differ"
    mine = np.stack([got[i].mask for i in range(ntp, T)])
    assert mine.shape == ref.shape
    assert np.array_equal(mine, ref), f"{int((mine != ref).sum())} differing flags"
    # the test data exercise every part
    assert ref.sum() > mask[ntp:].sum()
    assert f.stats["flags"]["timestep_rows"] > 0


def test_uniform_parts_exercised_on_small_case():
    c = CameraFlagConfig(**SMALL, lane="full", store="float32")
    amp, mask = make_stream(120, 12, 16, seed=3)
    amp[:, 4, 9] = np.where(np.arange(120)[:, None] % 2 == 0, 30.0, 1.0)   # flagged by the windows ~half the time
    f, got, _ = stream(amp, mask, 50, c)
    fl = f.stats["flags"]
    assert fl["persistent_cell_blocks"] > 0 and fl["lane_cell_blocks"] > 0
    assert f.pending() == 0 and f.flushed


def test_decisions_come_after_the_lookahead():
    c = CameraFlagConfig(**SMALL, lane="off")
    amp, mask = make_stream(40, 5, 8)
    f = StreamingFlagger(5, 8, c, backend="numpy", strategy=STRAT)
    seen = []
    for i in range(40):
        for d in f.push(amp[i], mask[i], tag=i):
            seen.append((i, d.index, d.lookahead))
    # block k = [6k, 6k+6) is decided when snapshot 6k + 6 + lookahead - 1 has been pushed
    for pushed, idx, la in seen:
        blk_end = (idx // 6 + 1) * 6
        assert pushed == blk_end + c.lookahead - 1
        assert la == c.lookahead
    assert f.pending() == 40 - len(seen)
    tail = f.flush()
    assert [d.index for d in tail] == list(range(len(seen), 40))
    assert all(d.lookahead < c.lookahead for d in tail)


def test_hour_start_closes_a_short_block():
    c = CameraFlagConfig(**SMALL, lane="full")
    amp, mask = make_stream(30, 4, 8)
    f = StreamingFlagger(4, 8, c, backend="numpy", strategy=STRAT)
    for i in range(30):
        f.push(amp[i], mask[i], new_hour=(i == 10), tag=i)
    spans = [(b.start, b.end) for b in f.blocks if b.end is not None]
    assert (6, 10) in spans and (10, 16) in spans
    hb = [b for b in f.blocks if b.start == 16][0]
    assert hb.hour_start == 10


def test_push_validation_and_flush_rules():
    c = CameraFlagConfig(**SMALL, lane="off")
    f = StreamingFlagger(3, 8, c, backend="numpy", strategy=STRAT)
    with pytest.raises(ValueError):
        f.push(np.zeros((3, 8, 2), np.float32), np.zeros((3, 8), bool))
    with pytest.raises(ValueError):
        f.push(np.zeros((3, 8, 4), np.float32), np.zeros((3, 7), bool))
    assert f.flush() == []
    with pytest.raises(RuntimeError):
        f.push(np.zeros((3, 8, 4), np.float32), np.zeros((3, 8), bool))
    with pytest.raises(ValueError):
        StreamingFlagger(3, 8, c, backend="numpy")                 # numpy needs a strategy


def test_float16_store_rounds_without_overflow():
    """An amplitude beyond float16's 65504 is stored scaled (no inf, nothing flagged for it); the float16 path
    equals the float32 path on the rounded amplitudes."""
    c = CameraFlagConfig(**{**SMALL, "past_bins": 0}, lane="off", store="float16")
    c32 = CameraFlagConfig(**{**SMALL, "past_bins": 0}, lane="off", store="float32")
    amp, mask = make_stream(60, 6, 8, seed=5)
    amp[20, 2, 3, 1] = 1e6
    with np.errstate(over="ignore"):
        assert np.isinf(np.float16(amp[20, 2, 3, 1]))               # a plain float16 cast would overflow
    f16, g16, _ = stream(amp, mask, 24, c)
    f32, g32, _ = stream(round16(amp), mask, 24, c32)
    assert f16.stats["store_overflow"] == 0 and f16.stats["store_underflow"] == 0
    for i in g16:
        assert np.array_equal(g16[i].mask, g32[i].mask)


def _wide_rows(T, R, F, seed, lo=-20, hi=20):
    """make_stream amplitudes with every baseline scaled by its own power of two in [2**lo, 2**hi] (~1e-6 to
    ~1e6: the 5-m baselines of the 73 / 82 MHz data reach 5e6, beyond float16)."""
    amp, mask = make_stream(T, R, F, seed=seed)
    j = np.random.default_rng(seed + 100).integers(lo, hi + 1, size=R)
    j[0], j[-1] = lo, hi
    return amp, mask, j, (amp * np.ldexp(np.float32(1), j)[None, :, None, None]).astype(np.float32)


def test_encode_decode_f16():
    rng = np.random.default_rng(4)
    R = 64
    a = np.exp(rng.normal(0.0, 1.5, size=(R, 16, 4))).astype(np.float32)          # ~4 decades within a row
    a *= np.logspace(-6, 6, R, dtype=np.float32)[:, None, None]                    # 1e-6 .. 1e6 across rows
    v, k, over, under = encode_f16(a)
    assert v.dtype == np.float16 and k.dtype == np.int8 and k.shape == (R,)
    assert np.isfinite(v).all() and over == 0 and under == 0
    top = np.abs(v.reshape(R, -1)).max(axis=1).astype(np.float32)
    assert (top >= 2.0 ** 14).all() and (top <= 2.0 ** 15).all()
    d = decode_f16(v, k)
    assert d.dtype == np.float32
    assert np.array_equal(d, round16(a))                                           # exact: 11-bit rounding
    assert np.max(np.abs(d / a - 1)) <= 2.0 ** -11
    # stacked frames (time, rows, ...) decode with (time, rows) exponents
    v2, k2, _, _ = encode_f16(2 * a)
    assert np.array_equal(decode_f16(np.stack([v, v2]), np.stack([k, k2])), np.stack([d, 2 * d]))
    # zeros, NaN and inf are kept; a row with only zeros gets exponent 0
    b = a.copy()
    b[0] = 0
    b[1, 0, 0] = np.nan
    b[2, 3, 1] = np.inf
    vb, kb, over, under = encode_f16(b)
    db = decode_f16(vb, kb)
    assert kb[0] == 0 and (db[0] == 0).all()
    assert np.isnan(db[1, 0, 0]) and np.isinf(db[2, 3, 1]) and over == 0
    ok = np.isfinite(b)
    assert np.array_equal(db[ok], round16(b)[ok])
    # a row spanning more than float16's normal range: its smallest values become subnormal (counted), their
    # absolute error stays below 2**-25 of the row's float16 scale
    c = np.full((1, 4, 4), 1e6, np.float32)
    c[0, 0, 0] = 1e-6
    vc, kc, over, under = encode_f16(c)
    assert under == 1 and over == 0
    assert abs(float(decode_f16(vc, kc)[0, 0, 0]) - 1e-6) <= 2.0 ** -25 * float(pow2(kc)[0])
    # the float32 range ends: no inf
    e = np.array([[3e38, 1.0], [1e-40, 0.0]], np.float32).reshape(2, 2, 1)
    ve, ke, over, _ = encode_f16(e)
    assert np.isfinite(ve).all() and over == 0
    assert decode_f16(ve, ke)[0, 0, 0] == round16(e)[0, 0, 0]


def test_pow2_is_exact():
    k = np.arange(-126, 128)
    assert np.array_equal(pow2(k), np.ldexp(np.float32(1), k).astype(np.float32))


@pytest.mark.parametrize("lane", ["full", "binned", "off"])
def test_float16_store_is_invariant_to_baseline_scale(lane):
    """Baselines scaled by powers of two from 2**-20 to 2**20 (~1e-6 to ~1e6) give exactly the masks of the
    unscaled stream: the float16 store neither overflows nor loses precision, and the strategy (scale-free per
    baseline) sees the same rounded amplitudes times the same powers of two."""
    c = CameraFlagConfig(**SMALL, lane=lane, store="float16")
    amp, mask, _, wide = _wide_rows(130, 24, 16, seed=7)
    with np.errstate(over="ignore"):
        assert np.isinf(wide.astype(np.float16)).any()             # a plain float16 cast overflows
    f0, g0, _ = stream(amp, mask, 50, c)
    f1, g1, _ = stream(wide, mask, 50, c)
    assert f1.stats["store_overflow"] == 0 and f1.stats["store_underflow"] == 0
    assert sorted(g0) == sorted(g1)
    for i in g0:
        assert np.array_equal(g0[i].mask, g1[i].mask), f"snapshot {i}: {int((g0[i].mask != g1[i].mask).sum())}"
    win = np.stack([g1[i].mask for i in g1])
    assert win.sum() > mask.sum()


@pytest.mark.parametrize("lane", ["full", "binned"])
def test_float16_store_matches_emulation_on_wide_amplitudes(lane):
    """Amplitudes from ~1e-6 to ~1e6: the float16 stream equals the float32 emulation run on the float16-rounded
    amplitudes and bins, bit for bit."""
    c = CameraFlagConfig(**SMALL, lane=lane, store="float16")
    _, mask, _, wide = _wide_rows(130, 24, 16, seed=11)
    ref = emulate(wide, mask, 50, c, np.float16)
    f, got, _ = stream(wide, mask, 50, c)
    mine = np.stack([got[i].mask for i in range(50, 130)])
    assert np.array_equal(mine, ref), f"{int((mine != ref).sum())} differing flags"
    assert f.stats["store_overflow"] == 0


def test_config_validation_and_key():
    assert UNIFORM.key() == "120_12p60+h+P90+L.rollH.95.fp16"
    assert CameraFlagConfig(store="float32").key() == "120_12p60+h+P90+L.rollH.95"
    assert CameraFlagConfig(lane="binned").key().startswith("120_12p60+h+P90+L.dsH.95")
    assert UNIFORM.prefix == 60 and UNIFORM.lane_bins == 60
    for bad in (dict(lane="rolling"), dict(store="float64"), dict(window=10), dict(block=0),
                dict(persist_frac=1.5), dict(lane_capacity=100), dict(lookahead=-1), dict(ts_threshold=0)):
        with pytest.raises(ValueError):
            CameraFlagConfig(**bad)


def test_memory_and_summary():
    c = CameraFlagConfig(**SMALL, lane="full")
    f = StreamingFlagger(10, 16, c, backend="numpy", strategy=STRAT)
    m = f.memory()
    assert m["device"] == 0 and m["host"] > 0
    s = f.summary()
    assert s["key"] == c.key() and s["n_rows"] == 10
    assert s["store_overflow"] == 0 and s["store_underflow"] == 0
    f.close()


@pytest.mark.parametrize("lane", ["full", "binned", "off"])
@pytest.mark.parametrize("store", ["float16", "float32"])
@pytest.mark.parametrize("past_bins", [0, 2])
def test_estimate_memory_equals_the_allocation(lane, store, past_bins):
    c = CameraFlagConfig(**{**SMALL, "past_bins": past_bins}, lane=lane, store=store)
    f = StreamingFlagger(11, 13, c, backend="numpy", strategy=STRAT)
    est = estimate_memory(11, 13, c)
    assert est["device_state"] + est["host"] == f.memory()["host"]          # numpy: everything on the host
    assert est["device_peak"] == est["device_state"] + est["device_work"] and est["device_work"] > 0
    assert est["device_work"] == est["device_kept"] + est["device_step"] and est["device_kept"] == int(1e9)
    f.close()


def test_estimate_memory_of_a_band():
    """61776 cross baselines x 48 channels, UNIFORM: ~4.7 GB of device state in float16 (9.6 GB host ring),
    ~8.6 GB in float32 (19.1 GB host ring), as the validation measured."""
    e16 = estimate_memory(61776, 48)
    e32 = estimate_memory(61776, 48, CameraFlagConfig(store="float32"))
    assert 4.6e9 < e16["device_state"] < 4.8e9 and 9.5e9 < e16["host"] < 9.8e9
    assert 8.5e9 < e32["device_state"] < 8.7e9 and 19.0e9 < e32["host"] < 19.3e9
    assert 2.7e9 < e16["device_work"] < 2.9e9
    # the defaults (row_batch 1024, lane_mem_gb 1): the lane step is the larger step, half of 2048 / 2 GB's
    old = estimate_memory(61776, 48, CameraFlagConfig(row_batch=2048, lane_mem_gb=2.0))
    assert old["device_state"] == e16["device_state"] and old["device_kept"] == e16["device_kept"] == int(1e9)
    assert 3.6e9 < old["device_step"] < 3.65e9 and 1.8e9 < e16["device_step"] < 1.82e9
    assert abs(2 * e16["device_step"] - old["device_step"]) < 1e6


@pytest.mark.parametrize("lane", ["full", "binned"])
def test_memory_knobs_do_not_change_the_masks(lane):
    """row_batch, window_mem_gb and lane_mem_gb only bound the memory: the same stream gives the same masks and
    RMS values with one row per batch, a few, or all rows at once (baselines are flagged independently)."""
    amp, mask = make_stream(130, 24, 16, seed=5)
    out = {}
    for rb, wm, lm in ((1, 0.5, 0.5), (7, 1.0, 1.0), (24, 1.0, 2.0)):
        c = CameraFlagConfig(**{**SMALL, "row_batch": rb, "window_mem_gb": wm, "lane_mem_gb": lm}, lane=lane)
        f, got, _ = stream(amp, mask, 50, c)
        out[rb] = [(got[i].mask, got[i].parts["crms"]) for i in sorted(got)]
        assert c.key() == CameraFlagConfig(**SMALL, lane=lane).key()
    for rb in (7, 24):
        for (m1, r1), (m2, r2) in zip(out[1], out[rb]):
            assert np.array_equal(m1, m2) and np.array_equal(r1, r2, equal_nan=True)


def test_timestep_flags_rule():
    rng = np.random.default_rng(1)
    H = rng.normal(10.0, 1.0, size=(3, 100)).astype(np.float32)
    H[0, -1] = 30.0                     # an outlier in the tested column
    H[1, :20] = np.nan                  # missing history
    H[2, -2] = 11.0                     # ordinary
    fl = timestep_flags(H, 2)
    assert fl.shape == (3, 2)
    assert fl[0, 1] and not fl[2].any()
    allnan = np.full((1, 10), np.nan, np.float32)
    assert not timestep_flags(allnan, 3).any()


def test_quantised_fraction_matches_uint8_maps():
    cnt = np.array([0, 341, 342, 359], np.int64)
    q = quantised_fraction(cnt, 360)
    assert q.tolist() == np.rint(cnt / 360.0 * 250).tolist()
    assert (q.astype(np.uint8).astype(np.float32) / np.float32(250) >= np.float32(0.95 - 1e-6)).tolist() == \
        [False, False, True, True]


def test_bins_of_short_blocks():
    """A bin is flagged when fewer than min(bin_min_unflagged, length) snapshots are unflagged; its value is the
    mean over the unflagged ones."""
    c = CameraFlagConfig(**SMALL, lane="off")
    f = StreamingFlagger(2, 8, c, backend="numpy", strategy=STRAT)
    amp = np.ones((2, 8, 4), np.float32)
    m_a = np.zeros((2, 8), bool)
    m_b = np.zeros((2, 8), bool)
    m_b[0, 3] = True
    f.push(amp, m_a)
    f.push(2 * amp, m_b, new_block=False)
    f.push(amp, m_a, new_block=True)                              # closes block 0 = 2 snapshots
    k = f.bins.slots([0])[0]
    assert f.bins.flag[k, 0, 3]                                   # 1 of 2 unflagged < min(3, 2)
    assert not f.bins.flag[k, 0, 2]
    v = f.bins.value(k, slice(None))                              # float16 store: up-cast and rescaled
    assert v[0, 3, 0] == 1.0 and v[0, 2, 0] == 1.5


def test_lane_longer_than_host_ring_is_truncated_and_counted():
    c = CameraFlagConfig(**{**SMALL, "lane_capacity": 60}, lane="full")
    amp, mask = make_stream(100, 6, 8, seed=9)
    f = StreamingFlagger(6, 8, c, backend="numpy", strategy=STRAT)
    for i in range(100):
        f.push(amp[i], mask[i])
    f.flush()
    assert f.stats["lane_truncated"] > 0 and f.pending() == 0


def test_threshold_strategy_flags_spikes_without_gpu():
    """The public stand-in strategy (tests / dry runs): spikes and non-finite samples are flagged, fully flagged
    baselines have no RMS values."""
    amp, mask = make_stream(30, 6, 8, seed=2)
    amp[10, 2, 4, 1] = 1e4
    amp[11, 3, 2, 0] = np.nan
    st = ThresholdStrategy(k=5.0)
    m, r = st.window(amp, mask.astype(np.uint8))
    assert m[10, 2, 4] and m[11, 3, 2]
    assert np.isnan(r[1]).all() and r.shape == (6, 30)
    full = st.full(amp, mask.astype(np.uint8))
    assert full.shape == mask.shape and np.all(full >= mask)
    f = StreamingFlagger(6, 8, CameraFlagConfig(**SMALL, lane="binned"), backend="numpy", strategy=st)
    out = [d for i in range(30) for d in f.push(amp[i], mask[i])] + f.flush()
    assert [d.index for d in out] == list(range(30)) and out[10].mask[2, 4]


class FlakyStrategy:
    """STRAT, raising a MemoryError (as a GPU out of memory) at the given window / full calls, once each."""

    def __init__(self, fail_window=(), fail_full=()):
        self.n_window = self.n_full = 0
        self.fail_window, self.fail_full = set(fail_window), set(fail_full)

    def window(self, amp, orig):
        self.n_window += 1
        if self.n_window in self.fail_window:
            raise MemoryError("out of memory (test, window)")
        return STRAT.window(amp, orig)

    def full(self, amp, orig):
        self.n_full += 1
        if self.n_full in self.fail_full:
            raise MemoryError("out of memory (test, full)")
        return STRAT.full(amp, orig)

    def release(self):
        pass


class FlakyBins(StreamingFlagger):
    """A flagger whose 1-min bin fails once for each block end in `fail_at` (a close before the snapshot is
    appended (new_block), and a close of a full block after it)."""

    def __init__(self, *a, fail_at=(), **kw):
        super().__init__(*a, **kw)
        self.fail_at = set(fail_at)

    def _make_bin(self, b, end):
        if end in self.fail_at:
            self.fail_at.discard(end)
            raise MemoryError(f"out of memory (test, bin ending at {end})")
        return super()._make_bin(b, end)


@pytest.mark.parametrize("lane,store", [("full", "float16"), ("binned", "float32"), ("full", "float32")])
@pytest.mark.parametrize("resume", ["decide", "next"])
def test_a_failure_leaves_the_stream_usable(lane, store, resume):
    """GPU out-of-memory errors while appending (a bin) or deciding (window / lane strategy) at several points:
    an append failure leaves n unchanged and the same push succeeds again; a deciding failure keeps the snapshot,
    and decide() (or the next push) returns every decision, once and in order, with the masks, parts and counts of
    a stream without failures."""
    ntp = 50
    c = CameraFlagConfig(**SMALL, lane=lane, store=store)
    amp, mask = make_stream(ntp + 70, 24, 16, seed=11)
    T = amp.shape[0]

    def kw(i):                                               # blocks [0, 2), [2, 8), ..., a short one [62, 63)
        return dict(new_hour=(i == ntp), new_block=i in (2, 63), tag=f"s{i}")
    ref_f = StreamingFlagger(24, 16, c, backend="numpy", strategy=STRAT, keep_parts=True)
    ref = {d.index: d for i in range(T) for d in ref_f.push(amp[i], mask[i], **kw(i))}
    ref.update({d.index: d for d in ref_f.flush()})
    # bins: the block [62, 63) closes before snapshot 63 is appended, [26, 32) after snapshot 31 is
    strat = FlakyStrategy(fail_window={3, 17, 18, 41}, fail_full={5, 22})
    f = FlakyBins(24, 16, c, backend="numpy", strategy=strat, keep_parts=True, fail_at={63, 32})
    got, order = {}, []
    append_failures = decide_failures = 0

    def take(ds):
        for d in ds:
            got[d.index] = d
            order.append(d.index)

    for i in range(T):
        for attempt in range(5):
            n0 = f.n
            try:
                take(f.push(amp[i], mask[i], **kw(i)) if f.n == i else f.decide())
                break
            except MemoryError:
                if f.n == n0 and n0 == i:
                    append_failures += 1                     # nothing appended: push it again
                else:
                    assert f.n == i + 1
                    decide_failures += 1
                    if resume == "next":                     # the next push decides it
                        break
        else:
            pytest.fail(f"snapshot {i}: still failing")
    for attempt in range(5):
        try:
            take(f.flush())
            break
        except MemoryError:
            decide_failures += 1
    assert append_failures >= 1 and decide_failures >= 4 and not f.fail_at
    assert order == list(range(T)) and sorted(ref) == order and f.pending() == 0
    for i in ref:
        assert np.array_equal(got[i].mask, ref[i].mask), i
        assert got[i].tag == ref[i].tag and got[i].block == ref[i].block and got[i].lookahead == ref[i].lookahead
        for k in ("window", "crms", "timestep", "persistent", "lane"):
            a, b = got[i].parts[k], ref[i].parts[k]
            assert (a is None) == (b is None) and (a is None or np.array_equal(a, b, equal_nan=True)), (i, k)
    for k in ("pushed", "decided", "blocks", "flags", "store_overflow", "store_underflow"):
        assert f.stats[k] == ref_f.stats[k], k
