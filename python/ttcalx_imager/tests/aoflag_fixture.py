"""Deterministic synthetic band-hour inputs for the aoflag_gpu tests (Python 3.6 compatible, so
the same inputs can be fed to AOFlagger's Python API in the `development` env).

    python aoflag_fixture.py <out_dir> <name>     writes <out_dir>/<name>/{data,flag}.npy

The expected flags in tests/data/aoflag_ref_<name>.npz were made by AOFlagger 3.2.1 (Python
API, strategy LWA_opt_GH1.lua, per baseline exactly as gsi v3 aoflag_hour) from these inputs.
"""
import os
import sys

import numpy as np

CASES = {"rfi40": (40, 24, 48, 1), "short7_f192": (7, 10, 192, 2), "len1": (1, 12, 48, 3),
         "long600": (600, 6, 48, 4), "f256": (30, 6, 256, 5),
         "f1025": (16, 6, 1025, 6), "f2048": (16, 6, 2048, 7),        # > 32 mask words per column
         "t2049": (2049, 3, 8, 8), "t4100": (4100, 3, 4, 9)}          # long time axes (timestep median)


def make_inputs(name):
    nt, nb, nf, seed = CASES[name]
    rng = np.random.RandomState(seed)
    bp = (1 + 0.5 * np.sin(np.linspace(0, 3, nf)))[None, None, :, None]
    d = (rng.randn(nt, nb, nf, 4) + 1j * rng.randn(nt, nb, nf, 4)) * bp
    f = rng.rand(nt, nb, nf, 4) < 0.01
    d[:, :, nf // 5, :] += 30.0                       # persistent line
    d[:, : nb // 2, nf // 3, 0] += 5.0                # weaker line, XX, half the baselines
    d[nt // 2] += 12.0                                # broadband burst
    for t in range(nt):
        d[t, :, (t // 2) % nf, :] += 4.0              # drifting line
    d[rng.rand(nt, nb, nf, 4) < 0.002] = np.nan
    d[rng.rand(nt, nb, nf, 4) < 0.001] = np.inf
    d[:, 1] = 0                                       # dead baseline
    f[:, 2] = True                                    # flagged baseline
    f[:, :, 0, :] = True                              # flagged channel
    if nt > 1:
        f[0] = True                                   # flagged timestep
    if nf > 1024 and nb > 4:                          # long columns: a constant image and a huge
        d[:, 3] = 1.0 + 1.0j                          # dynamic range (many flags far down a column)
        a = np.exp(rng.uniform(np.log(1e-6), np.log(1e6), (nt, nf, 4)))
        d[:, 4] = d[:, 4] / np.abs(d[:, 4]) * a
    return d.astype(np.complex64), f


if __name__ == "__main__":
    out, name = sys.argv[1], sys.argv[2]
    d, f = make_inputs(name)
    os.makedirs(os.path.join(out, name), exist_ok=True)
    np.save(os.path.join(out, name, "data.npy"), d)
    np.save(os.path.join(out, name, "flag.npy"), f)
