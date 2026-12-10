"""The FastH3 compile-cache archive on Modal (modal_workers/app.py): restore, save, skip, failure handling."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def app():
    spec = importlib.util.spec_from_file_location("modal_app_under_test", ROOT / "modal_workers" / "app.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)  # defines the App and Functions; contacts nothing
    return module


def _fill(root: Path, name: str, size: int) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)


def test_archive_name_is_per_image_gpu_and_kind(app):
    a = app.compile_archive("t2v", image="ghcr.io/x/worker:0123456789abcdef", gpu="RTX-PRO-6000")
    assert a == app.COMPILE_ARCHIVES / "0123456789ab-RTX-PRO-6000-t2v.tar"
    assert app.compile_archive("omni") != app.compile_archive("t2v")


def test_cache_env_points_inside_the_local_cache(app):
    for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE"):
        assert app.COMPILE_ENV[key].startswith(str(app.COMPILE_CACHE))
    assert "CUDA_CACHE_PATH" not in app.COMPILE_ENV  # the driver's PTX JIT cache never hit across containers


def test_round_trip_between_containers(app, tmp_path):
    archive = tmp_path / "vol" / "img-GPU-t2v.tar"
    first, second = tmp_path / "c1", tmp_path / "c2"
    assert app.restore_compile_cache(archive, first) == 0  # no archive yet: empty cache, no error
    _fill(first, "triton/abc/kernel.cubin", 3 << 20)
    _fill(first, "inductor/fxgraph/entry", 1 << 20)
    _fill(first, "flashinfer/.cache/flashinfer_jit.log", 10)  # open on the worker: never archived
    commits = []
    saved = app.save_compile_cache(archive, 0, first, commit=lambda: commits.append(1))
    assert saved == 4 << 20 and archive.is_file() and commits == [1]
    assert not list(archive.parent.glob(".*.tmp"))

    assert app.restore_compile_cache(archive, second) == 4 << 20
    assert (second / "triton/abc/kernel.cubin").stat().st_size == 3 << 20
    assert not (second / "flashinfer/.cache/flashinfer_jit.log").exists()


def test_no_save_without_real_growth(app, tmp_path):
    archive, local = tmp_path / "a.tar", tmp_path / "c"
    _fill(local, "triton/k", 2 << 20)
    saved = app.save_compile_cache(archive, 0, local)
    _fill(local, "inductor/timing.json", 100)  # a few bytes: not worth rewriting the archive
    commits = []
    assert app.save_compile_cache(archive, saved, local, commit=lambda: commits.append(1)) == saved
    assert commits == []


def test_failures_never_raise(app, tmp_path):
    bad = tmp_path / "bad.tar"
    bad.write_bytes(b"not a tar")
    assert app.restore_compile_cache(bad, tmp_path / "c") == 0
    local = tmp_path / "c"
    _fill(local, "triton/k", 2 << 20)

    def boom():
        raise RuntimeError("volume busy")

    assert app.save_compile_cache(tmp_path / "a.tar", 7, local, commit=boom) == 7  # unchanged: retried next job
