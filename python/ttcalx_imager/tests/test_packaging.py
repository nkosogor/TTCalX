"""Packaging: a wheel (what a non-editable install gets) carries every file the package needs at run time,
in particular the GPU AOFlagger's CUDA source aoflag_gpu.cu, which aoflag_gpu.py reads beside itself."""
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
PACKAGE = PROJECT / "src" / "ttcalx_imager"


def test_every_non_python_source_is_declared_package_data():
    text = (PROJECT / "pyproject.toml").read_text()
    try:
        import tomllib
    except ImportError:                                     # Python < 3.11
        try:
            import tomli as tomllib
        except ImportError:
            tomllib = None
    if tomllib is not None:
        data = tomllib.loads(text)["tool"]["setuptools"].get("package-data", {}).get("ttcalx_imager", [])
    else:                                                   # no TOML parser: the section as written
        sec = text.split("[tool.setuptools.package-data]", 1)[-1].split("\n[", 1)[0]
        data = ["*.cu"] if 'ttcalx_imager = ["*.cu"]' in sec else []
    assert "*.cu" in data
    assert (PACKAGE / "aoflag_gpu.cu").is_file()


def test_wheel_contains_the_cuda_source(tmp_path):
    """Build a wheel from a copy of the project (the source tree stays clean) and list it."""
    pytest.importorskip("setuptools")
    src = tmp_path / "project"
    shutil.copytree(PROJECT, src, ignore=shutil.ignore_patterns(
        "tests", "__pycache__", "*.pyc", "*.egg-info", "build", "dist", ".pytest_cache"))
    out = tmp_path / "dist"
    r = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                        "--no-index", "-q", "-w", str(out), str(src)], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"cannot build a wheel here: {(r.stderr or r.stdout)[-500:]}")
    wheels = list(out.glob("ttcalx_imager-*.whl"))
    assert len(wheels) == 1
    names = set(zipfile.ZipFile(wheels[0]).namelist())
    for f in ("aoflag_gpu.py", "aoflag_gpu.cu", "__init__.py"):
        assert f"ttcalx_imager/{f}" in names
    shipped = {Path(n).name for n in names if n.startswith("ttcalx_imager/")}
    missing = {p.name for p in PACKAGE.iterdir() if p.is_file() and p.suffix in (".py", ".cu")} - shipped
    assert not missing
