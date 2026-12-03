"""GPU tests (skipped without CuPy/cuFINUFFT/CUDA): gridder vs direct DFT, degrid vs DFT
predict, and a point source recovered by the snapshot CLEAN at the right pixel and flux."""
import math

import numpy as np
import pytest

from conftest import GPU, needs_gpu

pytestmark = [pytest.mark.gpu, needs_gpu]

if GPU:
    import cupy as cp
    from ttcalx_imager import bands
    from ttcalx_imager.gridder import SampleSet, SvdWTerm, dft_predict, from_ws, to_ws
    from ttcalx_imager.snapshot import SnapshotImager


def _samples(n, umax, wmax, seed=0):
    rng = np.random.default_rng(seed)
    r = umax * np.sqrt(rng.uniform(0.01, 1, n)); t = rng.uniform(0, 2 * np.pi, n)
    return r * np.cos(t), r * np.sin(t), rng.uniform(-wmax, wmax, n)


def test_dirty_matches_direct_dft():
    N, sc = 64, 0.025                     # l up to 0.8: strong w-term
    u, v, w = _samples(1500, 12.0, 15.0)
    rng = np.random.default_rng(1)
    vis = (rng.normal(size=u.size) + 1j * rng.normal(size=u.size)).astype(np.complex64)
    wt = rng.uniform(0.5, 1.5, u.size).astype(np.float32)
    svd = SvdWTerm(N, sc, np.abs(w).max() + 1e-3, tol=1e-5)
    S = SampleSet(u, v, w, wt, N, sc, svd=svd, eps=1e-6)
    got = cp.asnumpy(S.grid(cp.asarray(vis)))
    j = (np.arange(N) - N // 2) * sc
    L, M = np.meshgrid(j, j, indexing="ij")              # raw orientation [ix(l), iy(m)]
    inside = L ** 2 + M ** 2 < 1
    n1 = np.sqrt(np.maximum(1 - L ** 2 - M ** 2, 0)) - 1
    ph = np.exp(2j * np.pi * (u[:, None, None] * L + v[:, None, None] * M - w[:, None, None] * n1))
    ref = np.where(inside, np.real(np.tensordot(vis * wt, ph, axes=1)), 0)
    assert np.abs(got - ref).max() < 1e-3 * np.abs(ref).max()     # SVD/interp tables ~1e-4


def test_degrid_matches_dft_predict():
    N, sc = 96, 0.015
    u, v, w = _samples(2000, 20.0, 10.0, seed=4)
    svd = SvdWTerm(N, sc, np.abs(w).max() + 1e-3, tol=1e-5)
    S = SampleSet(u, v, w, np.ones(u.size, np.float32), N, sc, svd=svd, eps=1e-6)
    model = cp.zeros((N, N), cp.float32)
    model[30, 70] = 2.0; model[60, 20] = -0.7; model[48, 48] = 1.0
    q1 = cp.asnumpy(S.degrid(model))
    q2 = cp.asnumpy(dft_predict(*(cp.asarray(a, dtype=cp.float32) for a in (u, v, w)), model, sc))
    assert np.abs(q1 - q2).max() < 1e-3 * np.abs(q2).max()


def test_orientation_roundtrip():
    x = cp.arange(36, dtype=cp.float32).reshape(6, 6)
    assert bool((from_ws(to_ws(x)) == x).all())


def test_point_source_snapshot_clean():
    """10 Jy point source + noise: CLEAN puts it at the right pixel with the right flux."""
    N, sdeg = 256, 0.4
    sc = math.radians(sdeg)
    rng = np.random.default_rng(7)
    ant = rng.normal(0, 60, (80, 3)); ant[:, 2] *= 0.1
    b = (ant[:, None] - ant[None])[np.triu_indices(80, 1)]
    lam = 299792458.0 / np.array([40e6, 42e6, 44e6])
    u = (b[:, 0:1] / lam).ravel(); v = (b[:, 1:2] / lam).ravel(); w = (b[:, 2:3] / lam).ravel()
    y0, x0 = N // 2 + 23, N // 2 - 17                       # WSClean orientation [y, x]
    model = cp.zeros((N, N), cp.float32); model[y0, x0] = 10.0
    vis = cp.asnumpy(dft_predict(*(cp.asarray(a, dtype=cp.float32) for a in (u, v, w)), model, sc))
    vis = (vis + 0.3 * (rng.normal(size=vis.size) + 1j * rng.normal(size=vis.size))).astype(np.complex64)
    im = SnapshotImager()
    r = im.image_arrays(u, v, w, np.ones(u.size, np.float32), vis, None, N, sdeg, bands.SNAPSHOT_CLEAN_I)
    rest = cp.asnumpy(r["restored"]); mdl = cp.asnumpy(r["model"])
    assert np.unravel_index(np.argmax(rest), rest.shape) == (y0, x0)
    assert rest[y0, x0] == pytest.approx(10.0, rel=0.03)
    assert mdl[y0 - 2:y0 + 3, x0 - 2:x0 + 3].sum() == pytest.approx(10.0, rel=0.03)
    bmaj, bmin, bpa = r["info"]["beam"]
    assert 0 < bmin <= bmaj < 20 * sdeg


def test_degenerate_psf_snapshot_raises_specific_error():
    """20261031_101739_32MHz-like: only 28 short baselines (max|uvw| 21.7 lambda) at the 32 MHz
    geometry -> DegeneratePSFError before gridding (was: overflow in exp in the beam fit, then
    'zero-size array to reduction operation' in local_rms_factor)."""
    import warnings
    from ttcalx_imager.beam import DegeneratePSFError
    from ttcalx_imager.clean import horizon_mask, local_rms_factor
    N, sdeg = bands.geometry(32)
    rng = np.random.default_rng(3)
    t = rng.uniform(0, 2 * np.pi, 28); r = rng.uniform(1.2, 21.7, 28); r[0] = 21.7
    u = np.repeat(r * np.cos(t), 24); v = np.repeat(r * np.sin(t), 24); w = rng.uniform(-2, 2, u.size)
    vis = (rng.normal(size=u.size) + 1j * rng.normal(size=u.size)).astype(np.complex64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(DegeneratePSFError, match="degenerate PSF"):
            SnapshotImager().image_arrays(u, v, w, np.ones(u.size, np.float32), vis, None, N, sdeg,
                                          bands.SNAPSHOT_CLEAN_I)
    theo = 1.0 / 21.7 / math.radians(sdeg)
    with pytest.raises(DegeneratePSFError, match="local-RMS"):
        local_rms_factor(cp.ones((N, N), cp.float32), theo, sdeg, horizon_mask(N, sdeg))


def test_hour_orca_products_naming(tmp_path, monkeypatch):
    """image_hour with orca products: one load, WSClean/orca file names, V-only product."""
    import os
    from ttcalx_imager import hour
    rng = np.random.default_rng(3)
    ant = rng.normal(0, 80, (60, 3)); ant[:, 2] *= 0.05
    b = (ant[:, None] - ant[None])[np.triu_indices(60, 1)]
    freqs = np.array([23.0e6, 23.1e6])
    lam = 299792458.0 / freqs

    def snap(i):
        u = (b[:, 0:1] / lam).ravel().astype(np.float32); v = (b[:, 1:2] / lam).ravel().astype(np.float32)
        w = (b[:, 2:3] / lam).ravel().astype(np.float32)
        n = u.size
        noise = lambda: (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64)
        return dict(path=f"s{i}", stem=f"20261024_1000{i}3_23MHz", time=100.0 + 10 * i, tstart=95.0 + 10 * i,
                    freqs=freqs, chan_width=1e5, R=np.eye(3), u=u, v=v, w=w, nw=np.ones(n, np.float32),
                    I=(5.0 + noise()).astype(np.complex64), V=noise(), flagfrac=0.0, zero_frac=0.0,
                    telescope="OVRO-LWA", observer="", field_name="")

    monkeypatch.setattr(hour, "load_all", lambda paths, ra, dec, nproc=8, want_v=True: [snap(i) for i in range(len(paths))])
    prods = bands.hour_products(["I-Deep-NoTaper-Robust-0", "V-Taper-Deep"])
    out = str(tmp_path / "23MHz")
    s = hour.image_hour(["a", "b"], 23, out, phase_centre="02h30m00s 37d12m57.057s", products=prods, qa="none")
    names = sorted(os.listdir(tmp_path))
    for suffix in ("image", "residual", "model", "dirty", "psf"):
        assert f"23MHz-I-Deep-NoTaper-Robust-0-{suffix}.fits" in names
    assert "23MHz-V-Taper-Deep-image.fits" in names
    assert not any("-I-image" in n for n in names)
    assert set(s["products"]) == {"I-Deep-NoTaper-Robust-0", "V-Taper-Deep"}
    assert "I-Deep-NoTaper-Robust-0: deconvolution (incl. major cycles)" in s["timing"]
    assert "V-Taper-Deep: dirty V" in s["timing"]
    assert os.path.exists(f"{out}-summary.json")


def test_multiscale_local_rms_only_in_auto_mask_phase():
    """radler (WSClean 3.4) uses -local-rms only while auto-masking: phase 1 thresholds use the
    minimum local RMS, phase 2 (auto-threshold) uses the MAD noise of the residual with
    unweighted peaks (WSClean logs 'Lowest RMS in image' only for the first deconvolution)."""
    from ttcalx_imager.clean import Convolver, deconvolve_multiscale, local_rms_factor, mad_std, horizon_mask
    N, sdeg, theo = 256, 0.3, 3.0
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[:N, :N] - N // 2
    psf = cp.asarray(np.exp(-0.5 * (xx ** 2 + yy ** 2) / (theo / 2.3548) ** 2), dtype=cp.float32)
    C = Convolver(N, N); K = C.kfft(psf)
    sky = cp.zeros((N, N), cp.float32); sky[100, 100] = 500.0; sky[180, 60] = 30.0; sky[60, 190] = 12.0
    dirty = (C(sky, K) + cp.asarray(rng.normal(0, 1.0, (N, N)), dtype=cp.float32)).astype(cp.float32)
    above = horizon_mask(N, sdeg, 0.0)
    seen = []

    def residual(M):
        R = (dirty - C(M, K)).astype(cp.float32)
        seen.append(mad_std(R[above]))
        return R

    params = bands.DEEP_I.with_(niter=20000)
    _, R, M, info = deconvolve_multiscale(dirty, psf, sdeg, theo, params, residual_fn=residual, beam=(0.9, 0.9, 0.0))
    majors = info["majors"]
    _, minrms0 = local_rms_factor(dirty, theo, sdeg, horizon_mask(N, sdeg, params.horizon_deg), params.local_rms_window)
    assert majors[0]["phase"] == 1 and majors[0]["sigma"] == pytest.approx(minrms0, rel=1e-5)
    p2 = [m for m in majors if m["phase"] == 2]
    assert p2, "no auto-threshold phase"
    for m in p2:
        assert any(m["sigma"] == pytest.approx(s, rel=1e-5) for s in seen)
    # deconvolved down to the auto-threshold: bright source removed from the residual
    assert float(cp.abs(R[95:106, 95:106]).max()) < 5.0


def test_snapshot_psf_includes_w_term():
    """The snapshot PSF is the image of unit visibilities with the w-term (as WSClean's PSF):
    far from the centre it matches a direct DFT with the w-term, not the w-less 2-D FT."""
    N, sdeg = 128, 0.5                                     # l up to 0.56: strong w-term
    sc = math.radians(sdeg)
    u, v, w = _samples(3000, 25.0, 25.0, seed=9)
    rng = np.random.default_rng(2)
    vis = (rng.normal(size=u.size) + 1j * rng.normal(size=u.size)).astype(np.complex64)
    r = SnapshotImager().image_arrays(u, v, w, np.ones(u.size, np.float32), vis, None, N, sdeg,
                                      bands.SNAPSHOT_CLEAN_I.with_(taper_inner_tukey=0.0))
    psf = cp.asnumpy(r["psf"])
    from ttcalx_imager.weights import briggs_weights
    wt = briggs_weights(u, v, np.ones(u.size), N, sc, 0.0, None, xp=np)
    ys, xs = np.array([10, 30, 64, 100, 120, 40]), np.array([15, 110, 20, 64, 100, 64])
    l = (xs - N // 2) * sc; m = (((N - ys) % N) - N // 2) * sc
    n1 = np.sqrt(1 - l ** 2 - m ** 2) - 1
    with_w = np.real(np.exp(2j * np.pi * (np.outer(u, l) + np.outer(v, m) - np.outer(w, n1))).T @ wt) / wt.sum()
    without_w = np.real(np.exp(2j * np.pi * (np.outer(u, l) + np.outer(v, m))).T @ wt) / wt.sum()
    assert psf[N // 2, N // 2] == 1.0
    assert np.abs(psf[ys, xs] - with_w).max() < 2e-4
    assert np.abs(with_w - without_w).max() > 1e-2          # the test is sensitive to the w-term


def test_pilot_v_stats_from_samples():
    """v_stats_from_samples: rms is v_rms_from_samples' value (and hour.snapshot_qa's "compute"), peak the
    image's max |V| (a 5 Jy source at the phase centre); a snapshot without samples gives NaN for both."""
    from ttcalx_imager import hour
    from ttcalx_imager.snapshot import v_rms_from_samples, v_stats_from_samples
    N, sdeg = 128, 0.5
    u, v, w = _samples(3000, 25.0, 25.0, seed=4)
    rng = np.random.default_rng(5)
    V = (5.0 + 0.3 * (rng.normal(size=u.size) + 1j * rng.normal(size=u.size))).astype(np.complex64)
    u, v, w = (x.astype(np.float32) for x in (u, v, w))          # the dtypes of msio.load_samples
    s = dict(u=u, v=v, w=w, nw=np.ones(u.size, np.float32), V=V, stem="x")
    P = bands.SNAPSHOT_CLEAN_I
    d = v_stats_from_samples(s, N, sdeg, P.robust, P.taper_inner_tukey, scope="hour")
    assert d["rms"] == v_rms_from_samples(s, N, sdeg, P.robust, P.taper_inner_tukey, scope="hour")
    assert abs(d["peak"] - 5.0) < 0.1
    assert hour.snapshot_v_stats([s, s], N, sdeg, P) == [d, d]
    assert hour.snapshot_qa([s], N, sdeg, P, qa="compute") == [d["rms"]]
    e = dict(s, u=u[:0], v=v[:0], w=w[:0], nw=s["nw"][:0], V=V[:0])
    assert all(math.isnan(x) for x in v_stats_from_samples(e, N, sdeg).values())


def test_hour_psf_includes_w_term(tmp_path, monkeypatch):
    """Hour PSF (w-snapshot mode, rotated snapshot frames) = image of a unit point source at the
    hour phase centre with the w-term, as WSClean: compare with a direct DFT in the hour frame."""
    from astropy.io import fits
    from ttcalx_imager import hour
    from ttcalx_imager.rotate import analytic_rotation
    from ttcalx_imager.weights import WeightGrid
    rng = np.random.default_rng(5)
    ant = rng.normal(0, 70, (64, 3)); ant[:, 2] *= 0.05
    b = (ant[:, None] - ant[None])[np.triu_indices(64, 1)]
    freqs = np.array([30.0e6]); lam = 299792458.0 / freqs[0]
    dec = math.radians(37.2); ra_h = 1.0
    nsnap = 12; ras = ra_h + (np.arange(nsnap) - nsnap // 2) * math.radians(1.25)   # zenith moves 1.25 deg / 5 min

    def snap(i):
        u, v, w = (b[:, k] / lam for k in range(3))
        n = u.size
        return dict(path=f"s{i}", stem=f"20261024_10{i:02d}03_30MHz", time=100.0 + 300 * i, tstart=95.0 + 300 * i,
                    freqs=freqs, chan_width=1e5, R=analytic_rotation(ras[i], dec, ra_h, dec),
                    u=u.astype(np.float32), v=v.astype(np.float32), w=w.astype(np.float32), nw=np.ones(n, np.float32),
                    I=np.ones(n, np.complex64), V=np.zeros(n, np.complex64), flagfrac=0.0, zero_frac=0.0,
                    telescope="OVRO-LWA", observer="", field_name="")

    snaps = [snap(i) for i in range(nsnap)]
    monkeypatch.setattr(hour, "load_all", lambda paths, ra, dec, nproc=8, want_v=True: [dict(s) for s in snaps])
    N, sdeg = 256, 0.4
    monkeypatch.setattr(hour.bands, "geometry", lambda band: (N, sdeg))
    prod = bands.HourProduct("t", 1, bands.DEEP_I.with_(niter=10))
    out = str(tmp_path / "30MHz")
    hour.image_hour([s["path"] for s in snaps], 30, out, phase_centre=f"{math.degrees(ra_h)} {math.degrees(dec)}",
                    products=[prod], qa="none")
    psf = fits.getdata(f"{out}-t-psf.fits").squeeze().astype(np.float64)
    sc = math.radians(sdeg)
    uh, vh, wh, wt = [], [], [], []
    WG = WeightGrid(N, sc, 0.0, 30.0, xp=np)
    rot = [s["R"] @ np.stack([s["u"], s["v"], s["w"]]).astype(np.float64) for s in snaps]
    for r in rot:
        WG.add(r[0], r[1], np.ones(r.shape[1]))
    WG.finalize()
    for r in rot:
        uh.append(r[0]); vh.append(r[1]); wh.append(r[2]); wt.append(WG.weights(r[0], r[1], np.ones(r.shape[1])))
    uh, vh, wh, wt = (np.concatenate(a).astype(np.float64) for a in (uh, vh, wh, wt))
    c = N // 2
    pts = [(c + 1, c), (c, c + 2), (c - 3, c + 1), (c + 40, c - 70), (c - 90, c + 60), (20, 40), (200, 220), (128, 10)]
    ys = np.array([p[0] for p in pts]); xs = np.array([p[1] for p in pts])
    l = (xs - c) * sc; m = (((N - ys) % N) - c) * sc; n1 = np.sqrt(1 - l ** 2 - m ** 2) - 1
    ref = np.real(np.exp(2j * np.pi * (np.outer(uh, l) + np.outer(vh, m) - np.outer(wh, n1))).T @ wt) / wt.sum()
    ref_now = np.real(np.exp(2j * np.pi * (np.outer(uh, l) + np.outer(vh, m))).T @ wt) / wt.sum()
    err = np.abs(psf[ys, xs] - ref)
    print("hour PSF |err| at core/sidelobe pixels:", np.round(err, 5), " w-term effect:", np.round(np.abs(ref - ref_now), 5))
    assert psf[c, c] == 1.0
    assert err[:3].max() < 2e-3                      # core (beam fit region)
    assert err[3:].max() < 2e-3                      # far sidelobes, where the w-term matters
    assert np.abs(ref - ref_now)[3:].max() > 1e-2    # the test is sensitive to the w-term


def test_hour_date_obs_includes_rejected_first_snapshot(tmp_path, monkeypatch):
    """orca flags QA-rejected snapshots inside the concatenated MS, so WSClean's DATE-OBS is the
    first time step of the interval even if that snapshot was rejected."""
    from astropy.io import fits
    from astropy.time import Time
    from ttcalx_imager import hour
    rng = np.random.default_rng(8)
    ant = rng.normal(0, 60, (40, 3)); ant[:, 2] *= 0.05
    b = (ant[:, None] - ant[None])[np.triu_indices(40, 1)]
    freqs = np.array([50.0e6]); lam = 299792458.0 / freqs[0]

    def snap(i):
        u, v, w = (b[:, k] / lam for k in range(3))
        n = u.size
        return dict(path=f"s{i}", stem=f"s{i}", time=86400.0 * 61337 + 10 * i + 5, tstart=86400.0 * 61337 + 10 * i,
                    freqs=freqs, chan_width=1e5, R=np.eye(3), u=u.astype(np.float32), v=v.astype(np.float32),
                    w=w.astype(np.float32), nw=np.ones(n, np.float32), I=np.ones(n, np.complex64),
                    V=np.zeros(n, np.complex64), flagfrac=0.0, zero_frac=0.0, telescope="OVRO-LWA", observer="", field_name="")

    monkeypatch.setattr(hour, "load_all", lambda paths, ra, dec, nproc=8, want_v=True: [snap(i) for i in range(3)])
    monkeypatch.setattr(hour.bands, "geometry", lambda band: (128, 0.5))
    out = str(tmp_path / "50MHz")
    hour.image_hour(["a", "b", "c"], 50, out, phase_centre="02h30m00s 37d12m57.057s",
                    products=[bands.HourProduct("t", 1, bands.DEEP_I.with_(niter=5))], qa="none", exclude=[0])
    want = Time(61337.0, format="mjd", scale="utc").isot[:21]
    assert fits.getheader(f"{out}-t-image.fits")["DATE-OBS"] == want


def test_multiscale_absolute_threshold_without_auto_mask():
    """-threshold T with auto-mask/auto-threshold off: no mask phase, the whole sky is cleaned
    down to T (residual peak < T at the end), and the iteration cap is reported."""
    from ttcalx_imager.clean import Convolver, deconvolve_multiscale, horizon_mask
    N, sdeg, theo = 256, 0.3, 3.0
    rng = np.random.default_rng(12)
    yy, xx = np.mgrid[:N, :N] - N // 2
    psf = cp.asarray(np.exp(-0.5 * (xx ** 2 + yy ** 2) / (theo / 2.3548) ** 2), dtype=cp.float32)
    C = Convolver(N, N); K = C.kfft(psf)
    sky = cp.zeros((N, N), cp.float32)
    for k in range(40):
        sky[int(rng.integers(30, 226)), int(rng.integers(30, 226))] = float(rng.uniform(2, 50))
    dirty = (C(sky, K) + cp.asarray(rng.normal(0, 0.3, (N, N)), dtype=cp.float32)).astype(cp.float32)
    residual = lambda M: (dirty - C(M, K)).astype(cp.float32)
    T = 1.5
    params = bands.DEEP_I.with_(auto_mask=0.0, auto_threshold=0.0, local_rms=False, threshold=T, niter=10 ** 6)
    _, R, M, info = deconvolve_multiscale(dirty, psf, sdeg, theo, params, residual_fn=residual, beam=(0.9, 0.9, 0.0))
    assert all(m["phase"] == 2 for m in info["majors"])
    assert not info["niter_reached"]
    inside = horizon_mask(N, sdeg, params.horizon_deg)
    assert float(cp.abs(R[inside]).max()) < T * 1.02
    deficit = float(sky.sum() - M.sum())                 # each source may keep < T in the residual
    assert -0.02 * float(sky.sum()) < deficit < 40 * T
    _, _, _, info2 = deconvolve_multiscale(dirty, psf, sdeg, theo, params.with_(niter=50), residual_fn=residual,
                                           beam=(0.9, 0.9, 0.0))
    assert info2["niter_reached"]


def test_multiscale_fits_mask(tmp_path):
    """fits_mask (WSClean -fits-mask): components of every scale only inside the mask; inside it
    the residual is cleaned to the absolute threshold, outside it is left untouched."""
    from astropy.io import fits
    from ttcalx_imager.clean import Convolver, deconvolve_multiscale
    N, sdeg, theo = 256, 0.3, 3.0
    rng = np.random.default_rng(13)
    yy, xx = np.mgrid[:N, :N] - N // 2
    psf = cp.asarray(np.exp(-0.5 * (xx ** 2 + yy ** 2) / (theo / 2.3548) ** 2), dtype=cp.float32)
    C = Convolver(N, N); K = C.kfft(psf)
    sky = cp.zeros((N, N), cp.float32)
    for k in range(30):
        sky[int(rng.integers(40, 216)), int(rng.integers(40, 216))] = float(rng.uniform(5, 40))
    dirty = (C(sky, K) + cp.asarray(rng.normal(0, 0.2, (N, N)), dtype=cp.float32)).astype(cp.float32)
    residual = lambda M: (dirty - C(M, K)).astype(cp.float32)
    mask = np.zeros((N, N), np.float32); mask[:, : N // 2] = 1          # left half only
    p = str(tmp_path / "mask.fits"); fits.writeto(p, mask[None, None])
    T = 1.0
    params = bands.DEEP_I.with_(auto_mask=0.0, auto_threshold=0.0, local_rms=False, threshold=T, niter=10 ** 6,
                                fits_mask=p)
    _, R, M, info = deconvolve_multiscale(dirty, psf, sdeg, theo, params, residual_fn=residual, beam=(0.9, 0.9, 0.0))
    M = cp.asnumpy(M); R = cp.asnumpy(R)
    S = cp.asnumpy(sky); ys, xs = np.nonzero(S[:, N // 2 + 8:]); xs = xs + N // 2 + 8
    # component centres are restricted (large-scale footprints may cross the edge, as in WSClean):
    # sources outside the mask receive no flux
    assert all(M[y - 2:y + 3, x - 2:x + 3].sum() < 0.05 * S[y, x] for y, x in zip(ys, xs))
    assert np.abs(R[30:226, 30:N // 2 - 8]).max() < T * 1.02           # inside: cleaned to T
    assert np.abs(R[:, N // 2 + 8:]).max() > 4.0                        # outside: sources remain


def test_multiscale_max_scales_and_divergence_guard():
    """multiscale_max_scales keeps the first n scales (WSClean -multiscale-max-scales); a
    residual that turns non-finite stops the CLEAN with the last finite model."""
    from ttcalx_imager.clean import Convolver, MultiScaleClean, deconvolve_multiscale
    N, theo = 256, 3.0
    yy, xx = np.mgrid[:N, :N] - N // 2
    psf = cp.asarray(np.exp(-0.5 * (xx ** 2 + yy ** 2) / (theo / 2.3548) ** 2), dtype=cp.float32)
    assert len(MultiScaleClean(psf, N, 0.3, theo, beam=(0.9, 0.9, 0)).scales) > 3
    assert MultiScaleClean(psf, N, 0.3, theo, beam=(0.9, 0.9, 0), max_scales=3).scales == [0, 12.0, 24.0]
    C = Convolver(N, N); K = C.kfft(psf)
    sky = cp.zeros((N, N), cp.float32); sky[100, 120] = 50.0
    dirty = C(sky, K).astype(cp.float32)
    calls = []

    def residual(M):
        calls.append(1)
        R = (dirty - C(M, K)).astype(cp.float32)
        return R if len(calls) < 2 else R * cp.float32(np.nan)       # second major cycle "diverges"
    params = bands.DEEP_I.with_(auto_mask=0.0, auto_threshold=0.0, local_rms=False, threshold=0.01, niter=10 ** 5)
    _, R, M, info = deconvolve_multiscale(dirty, psf, 0.3, theo, params, residual_fn=residual, beam=(0.9, 0.9, 0.0))
    assert info["diverged"] and bool(cp.isfinite(M).all()) and bool(cp.isfinite(R).all())
    assert float(M.sum()) > 40.0


def test_hogbom_multiblock_compile_failure_falls_back(monkeypatch):
    """A cooperative-groups kernel that does not compile (CompileException) falls back to the
    single-block kernel, which gives the same components."""
    from cupy.cuda.compiler import CompileException
    from ttcalx_imager import clean
    rng = np.random.default_rng(3)
    pn = 129; yy, xx = np.mgrid[:pn, :pn] - pn // 2
    psf = cp.asarray(np.exp(-0.5 * (xx ** 2 + yy ** 2) / 4.0), dtype=cp.float32)
    K = clean.HOGBOM_MB_MIN_K + 100
    flat = rng.choice(512 * 512, K, replace=False)
    ys, xs = cp.asarray(flat // 512), cp.asarray(flat % 512)
    vals = cp.asarray(rng.normal(0, 1, K), dtype=cp.float32); fac = cp.ones(K, cp.float32)
    monkeypatch.setattr(clean, "_MB_BROKEN", [False])
    ref = clean.hogbom_on_set(psf, ys, xs, vals.copy(), fac, 0.1, 0.5, 2000)

    def broken():
        raise CompileException("cooperative_groups.h: no such file (test)", "src", "hogbom_mb", ())
    monkeypatch.setattr(clean, "_hogbom_mb_kernel", broken)
    monkeypatch.setattr(clean, "_MB_BROKEN", [False])
    with pytest.warns(UserWarning, match="multi-block Hogbom unavailable"):
        got = clean.hogbom_on_set(psf, ys, xs, vals.copy(), fac, 0.1, 0.5, 2000)
    assert clean._MB_BROKEN[0]
    assert got[1] == ref[1] and bool((got[0] == ref[0]).all())


def test_fast_settings_agree_with_defaults_to_rounding(monkeypatch):
    """Defaults = 748884a's operations (LAPACK SVD, FFT local RMS); the FAST_ENV variants agree to rounding."""
    from ttcalx_imager import FAST_ENV, clean, gridder
    for k in FAST_ENV:
        monkeypatch.delenv(k, raising=False)
    a = gridder._svd_factors(300.0, 1e-4, 600, 2001)
    monkeypatch.setenv("TTCALX_SVD_METHOD", "gram")
    b = gridder._svd_factors(300.0, 1e-4, 600, 2001)
    assert a[0] == b[0]
    ma, mb = a[2] @ a[3], b[2] @ b[3]
    assert np.abs(ma - mb).max() < 1e-6
    img = cp.asarray(np.random.default_rng(1).normal(0, 1, (300, 300)), dtype=cp.float32)
    r0 = clean.rms_image(img, 3.0)
    monkeypatch.setenv("TTCALX_RMS_FILTER", "circulant")
    r1 = clean.rms_image(img, 3.0)
    assert float(cp.abs(r1 - r0).max()) < 1e-4 * float(r0.max())


def test_gsiv_gpu_unpack_and_expand_uvw(monkeypatch):
    """TTCALX_FAST_EXPAND: the GPU mask unpack equals gsiv.unpack_mask and expand_uvw on the GPU equals
    the host expansion bit for bit."""
    from ttcalx_imager import gsiv
    rng = np.random.default_rng(3)
    for shape in ((7, 3), (1000, 48), (61776, 48)):
        ok = rng.uniform(size=shape) < 0.6
        bits = gsiv.pack_mask(ok)
        assert np.array_equal(cp.asnumpy(gsiv.unpack_mask_gpu(bits, shape, cp)), gsiv.unpack_mask(bits, shape))
    nrow, nchan = 500, 48
    ok = rng.uniform(size=(nrow, nchan)) < 0.6
    meta = dict(path="x", stem="s", time=1.0, tstart=1.0, nrow=nrow, nchan=nchan, flagfrac=0.4, zero_frac=0.0,
                telescope="OVRO_LWA", observer="", field_name="", pd=(0.0, 0.0), n=int(ok.sum()), ok_shape=[nrow, nchan])
    arrays = dict(uvw=rng.normal(scale=300, size=(nrow, 3)), freqs=np.linspace(50e6, 55e6, nchan),
                  chan_width=np.full(nchan, 1e5), natw=rng.uniform(size=nrow).astype(np.float32),
                  ok_bits=gsiv.pack_mask(ok))
    s = gsiv.LazySnap(meta, arrays, np.eye(3), None)
    monkeypatch.setenv("TTCALX_FAST_EXPAND", "1")
    for a, k in zip(s.expand_uvw(cp), "uvw"):
        b = s.expand(k)
        assert a.dtype == b.dtype and np.array_equal(cp.asnumpy(a), b), k
    assert np.array_equal(cp.asnumpy(s.expand("nw", cp)), s.expand("nw"))


def test_fast_ak_equals_interp(monkeypatch):
    """TTCALX_FAST_AK: a_k(w) from one shared searchsorted equals cp.interp's (values bit for bit), and the
    gridded / degridded results equal the default path."""
    rng = np.random.default_rng(7)
    N, sc = 96, 0.015
    u, v, w = _samples(20000, 20.0, 40.0, seed=5)
    svd = SvdWTerm(N, sc, np.abs(w).max() + 1e-3, tol=1e-4)
    S = SampleSet(u, v, w, rng.uniform(0.5, 1.5, u.size).astype(np.float32), N, sc, svd=svd, precompute=False)
    wd = S.w
    idx = svd.a_index(wd)
    for k in range(svd.K):
        a0, a1 = svd.a(k, wd), svd.a(k, wd, idx)
        assert a1.dtype == a0.dtype and bool((a0 == a1).all()), k
    vis = cp.asarray((rng.normal(size=u.size) + 1j * rng.normal(size=u.size)).astype(np.complex64))
    model = cp.zeros((N, N), cp.float32); model[30, 70] = 2.0; model[60, 20] = -0.7
    monkeypatch.setenv("TTCALX_FAST_AK", "0")
    g0, d0 = cp.asnumpy(S.grid(vis)), cp.asnumpy(S.degrid(model))
    monkeypatch.setenv("TTCALX_FAST_AK", "1")
    g1, d1 = cp.asnumpy(S.grid(vis)), cp.asnumpy(S.degrid(model))
    # cuFINUFFT's atomics make repeated gridding equal to rounding only; the inputs are the same
    assert np.abs(g1 - g0).max() <= 1e-5 * np.abs(g0).max() and np.abs(d1 - d0).max() <= 1e-5 * np.abs(d0).max()


def test_fit_window_same_beam(monkeypatch):
    """TTCALX_FIT_WINDOW: the beam fitted on the centred window equals the full-PSF fit (and a window
    smaller than the fitting box falls back to the full PSF)."""
    from ttcalx_imager.beam import fit_beam
    N = 1508
    y, x = np.mgrid[:N, :N].astype(np.float64)
    c = N // 2
    a = ((x - c) * math.cos(0.3) + (y - c) * math.sin(0.3)) / 2.1
    b = (-(x - c) * math.sin(0.3) + (y - c) * math.cos(0.3)) / 1.4
    rng = np.random.default_rng(2)
    psf = (np.exp(-0.5 * (a * a + b * b)) + 0.01 * rng.standard_normal((N, N))).astype(np.float32)
    psf[c, c] = 1.0
    ref = fit_beam(cp.asarray(psf), 0.0767, 2.0, window=0)
    assert fit_beam(cp.asarray(psf), 0.0767, 2.0, window=512) == ref
    assert fit_beam(cp.asarray(psf), 0.0767, 2.0, window=8) == ref


def test_fast_coords_bitwise(monkeypatch):
    """TTCALX_FAST_COORDS: the fused Reprojector.coords kernel gives the same bits as the CuPy expression."""
    from ttcalx_imager.reproject import Reprojector
    from ttcalx_imager.rotate import analytic_rotation
    for N, sc in ((256, 0.0076), (1508, math.radians(0.0767))):
        P = Reprojector(N, sc)
        for k, (d0, d1) in enumerate(((0.01, 0.02), (0.2, -0.1), (-0.4, 0.3))):
            R = analytic_rotation(1.0, 0.65, 1.0 + d0, 0.65 + d1)
            monkeypatch.setenv("TTCALX_FAST_COORDS", "0")
            a = P.coords(R)
            monkeypatch.setenv("TTCALX_FAST_COORDS", "1")
            b = P.coords(R)
            for x, y in zip(a, b):
                assert x.dtype == y.dtype and x.shape == y.shape and cp.asnumpy(x).tobytes() == cp.asnumpy(y).tobytes()


@pytest.mark.parametrize("N", [96, 250, 1508])
def test_fast_upsample_polyphase(N, monkeypatch):
    """TTCALX_FAST_UPSAMPLE: the 2x upsampling as four N-point inverse FFTs = the zero-padded 2N transform to
    float32 FFT rounding, with and without a taper."""
    from ttcalx_imager.reproject import fft_upsample
    rng = np.random.default_rng(11)
    img = cp.asarray(rng.normal(size=(N, N)), cp.float32)
    f = cp.fft.fftfreq(N)
    taper = cp.exp(-(f[:, None] ** 2 + f[None, :] ** 2) * 8.0).astype(cp.float32)
    for T in (None, taper):
        monkeypatch.setenv("TTCALX_FAST_UPSAMPLE", "0")
        a = fft_upsample(img, 2, T)
        monkeypatch.setenv("TTCALX_FAST_UPSAMPLE", "1")
        b = fft_upsample(img, 2, T)
        assert a.shape == b.shape == (2 * N, 2 * N) and a.dtype == b.dtype
        assert float(cp.abs(a - b).max()) <= 1e-5 * float(cp.abs(a).max())


@pytest.mark.parametrize("N", [96, 250, 3122])
def test_pruned_nufft_equals_cufinufft(N):
    """TTCALX_NUFFT_PRUNED: spread-only cuFINUFFT + pruned FFT = cuFINUFFT's own type 1 / type 2 to float32 rounding,
    for points that fill part of the fine grid (as at the all-sky geometries) and for the full grid."""
    import cufinufft
    from ttcalx_imager.pruned import PrunedPlan
    rng = np.random.default_rng(3)
    for frac in (0.6, 1.0):
        M = 4000
        x = cp.asarray(rng.uniform(-np.pi * frac, np.pi * frac * 0.999, M), cp.float32)
        y = cp.asarray(rng.uniform(-np.pi * frac, np.pi * frac * 0.999, M) * 0.8, cp.float32)
        c = cp.asarray(rng.normal(size=M) + 1j * rng.normal(size=M), cp.complex64)
        f = cp.asarray(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)), cp.complex64)
        R1 = cufinufft.Plan(1, (N, N), n_trans=1, eps=1e-4, isign=1, dtype="complex64"); R1.setpts(x, y)
        R2 = cufinufft.Plan(2, (N, N), n_trans=1, eps=1e-4, isign=-1, dtype="complex64"); R2.setpts(x, y)
        P1 = PrunedPlan(1, N, 1e-4, 1); P1.setpts(x, y)
        P2 = PrunedPlan(2, N, 1e-4, -1); P2.setpts(x, y)
        a, b = R1.execute(c), P1.execute(c)
        assert float(cp.abs(a - b).max() / cp.abs(a).max()) < 2e-6
        b2 = P1.execute(c)                                      # the fine grid is cleared between calls
        assert float(cp.abs(b2 - b).max() / cp.abs(b).max()) < 1e-6   # (spreading atomics: not bitwise)
        a, b = R2.execute(f), P2.execute(f)
        assert float(cp.abs(a - b).max() / cp.abs(a).max()) < 2e-6


@pytest.mark.parametrize("N", [96, 1508])
def test_pruned_nufft_edge_wrap(N):
    """TTCALX_NUFFT_PRUNED with points only near x = -pi (one-sided): cuFINUFFT's spreading wraps them into the
    last rows of the fine grid, which a band clamped at row 0 would drop; the plan keeps every row then."""
    import cufinufft
    from ttcalx_imager.pruned import PrunedPlan
    rng = np.random.default_rng(11)
    M = 3000
    x = cp.asarray(rng.uniform(-np.pi, -0.7 * np.pi, M), cp.float32)
    y = cp.asarray(rng.uniform(-0.5, 0.5, M), cp.float32)
    c = cp.asarray(rng.normal(size=M) + 1j * rng.normal(size=M), cp.complex64)
    f = cp.asarray(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)), cp.complex64)
    R1 = cufinufft.Plan(1, (N, N), n_trans=1, eps=1e-4, isign=1, dtype="complex64"); R1.setpts(x, y)
    R2 = cufinufft.Plan(2, (N, N), n_trans=1, eps=1e-4, isign=-1, dtype="complex64"); R2.setpts(x, y)
    P1 = PrunedPlan(1, N, 1e-4, 1); P1.setpts(x, y)
    P2 = PrunedPlan(2, N, 1e-4, -1); P2.setpts(x, y)
    assert P1.band == (0, P1.nf)
    a, b = R1.execute(c), P1.execute(c)
    assert float(cp.abs(a - b).max() / cp.abs(a).max()) < 2e-6
    a, b = R2.execute(f), P2.execute(f)
    assert float(cp.abs(a - b).max() / cp.abs(a).max()) < 2e-6


def test_hour_memos_dropped_after_call(monkeypatch):
    """image_hour_snaps drops the density memo and the snapshots' PSF memo after the call, also when it raises."""
    from ttcalx_imager import hour

    class S(dict):
        pass
    snaps = [S(stem="a"), S(stem="b")]
    shared = {("psf_vis", b"R"): 1, "uvmax": 2.0}
    for s in snaps:
        s._memo = shared

    def boom(*a, **k):
        hour._DENSITY_MEMO["k"] = "grid"
        raise RuntimeError("boom")
    monkeypatch.setattr(hour, "_image_hour_snaps", boom)
    with pytest.raises(RuntimeError):
        hour.image_hour_snaps(snaps, 55, "/nonexistent/x", 0.0, 0.0)
    assert hour._DENSITY_MEMO == {} and shared == {"uvmax": 2.0}


def test_pruned_switch_scopes(monkeypatch):
    from ttcalx_imager import gridder
    monkeypatch.setenv("TTCALX_NUFFT_PRUNED", "hour")
    assert gridder.pruned_on("hour") and not gridder.pruned_on("snap")
    monkeypatch.setenv("TTCALX_NUFFT_PRUNED", "1")
    assert gridder.pruned_on("snap") and gridder.pruned_on("hour")
    monkeypatch.delenv("TTCALX_NUFFT_PRUNED")
    assert not gridder.pruned_on("hour")


def test_fused_wacc_equals_acc_re(monkeypatch):
    """TTCALX_FUSED_WACC: SampleSet.grid with the w-term accumulated in the pruned transform's last gather = the
    gather + SvdWTerm.acc_re path (the same float operations)."""
    from ttcalx_imager import gridder
    rng = np.random.default_rng(7)
    N, sc = 512, math.radians(0.25)
    M = 20000
    u = rng.uniform(-60, 60, M); v = rng.uniform(-60, 60, M); w = rng.uniform(-8, 8, M)
    wt = np.ones(M, np.float32)
    vis = cp.asarray(rng.normal(size=M) + 1j * rng.normal(size=M), cp.complex64)
    monkeypatch.setenv("TTCALX_NUFFT_PRUNED", "1")
    gridder.clear_caches()
    svd = gridder.get_svd(N, sc, float(np.abs(w).max()), 1e-4, quantum=0.25, nw=600, pad=0.0)
    S = gridder.SampleSet(u, v, w, wt, N, sc, svd=svd)
    monkeypatch.setenv("TTCALX_FUSED_WACC", "0")
    a = S.grid(vis)
    monkeypatch.setenv("TTCALX_FUSED_WACC", "1")
    b = S.grid(vis)
    assert float(cp.abs(a - b).max() / cp.abs(a).max()) < 1e-6
    monkeypatch.delenv("TTCALX_FUSED_WACC")
    gridder.clear_caches()


def test_is_gpu_oom_cufinufft_messages():
    from ttcalx_imager.hour import _is_gpu_oom
    assert _is_gpu_oom(RuntimeError("Error setting non-uniform points."))
    assert _is_gpu_oom(RuntimeError("Error creating plan."))
    assert _is_gpu_oom(RuntimeError("cudaErrorMemoryAllocation"))
    assert not _is_gpu_oom(RuntimeError("an illegal memory access was encountered"))
    assert not _is_gpu_oom(ValueError("shape mismatch"))


def test_cache_device_env_switch(monkeypatch):
    """TTCALX_CACHE_DEVICE=0: image_hour_snaps starts every product with the device chunk cache off."""
    import inspect
    from ttcalx_imager import hour
    src = inspect.getsource(hour._image_hour_snaps)
    assert 'os.environ.get("TTCALX_CACHE_DEVICE", "1") != "0"' in src
