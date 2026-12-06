from __future__ import annotations

import hashlib
import io
from pathlib import Path
import tarfile

import pytest

from dkx.validation import data_fetch


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def test_external_data_manifest_lists_release_fixtures() -> None:
    manifest = data_fetch.external_data_manifest()

    assert manifest["release_tag"] == "dkx-data-v1"
    assert manifest["archive_sha256"]
    names = {Path(item["path"]).name for item in manifest["files"]}
    assert {"wout_w7x_standardConfig.nc", "hsx3free.bc"} <= names
    for item in manifest["files"]:
        assert Path(item["path"]).name
        assert int(item["size"]) > 0
        assert len(item["sha256"]) == 64


def test_unknown_external_equilibrium_does_not_fetch() -> None:
    assert data_fetch.resolve_external_equilibrium("not_a_known_fixture.nc", fetch=False) is None


def test_external_data_cache_root_honors_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DKX_DATA_DIR", str(tmp_path / "explicit"))
    assert data_fetch.data_cache_root() == tmp_path / "explicit"

    monkeypatch.delenv("DKX_DATA_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert data_fetch.data_cache_root() == tmp_path / "xdg" / "dkx" / "data"


def test_external_data_archive_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        info = tarfile.TarInfo("../escape.txt")
        payload = b"unsafe"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    with tarfile.open(archive, "r:gz") as tf:
        try:
            data_fetch._safe_extract(tf, tmp_path / "target")
        except RuntimeError as exc:
            assert "Unsafe path" in str(exc)
        else:  # pragma: no cover - defensive assertion branch
            raise AssertionError("unsafe archive member should be rejected")


def test_external_data_download_rejects_checksum_mismatch(tmp_path: Path) -> None:
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    archive = release_dir / "payload.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        info = tarfile.TarInfo("payload.txt")
        payload = b"payload"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    destination = tmp_path / "cache" / "payload.tar.gz"
    manifest = {
        "release_url": release_dir.as_uri(),
        "asset": archive.name,
        "archive_sha256": "0" * 64,
    }

    try:
        data_fetch._download_archive(manifest, destination)
    except RuntimeError as exc:
        assert "Checksum mismatch" in str(exc)
    else:  # pragma: no cover - defensive assertion branch
        raise AssertionError("checksum mismatch should fail")
    assert not destination.with_suffix(destination.suffix + ".tmp").exists()


def test_external_equilibrium_download_extract_and_resolve(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("DKX_OFFLINE", raising=False)
    payload = b"small release-hosted fixture\n"
    rel_path = Path("dkx/data/equilibria/tiny.bc")
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    archive_path = release_dir / "tiny-data.tar.gz"

    with tarfile.open(archive_path, "w:gz") as tf:
        info = tarfile.TarInfo(rel_path.as_posix())
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    manifest = {
        "version": "test-v1",
        "release_tag": "test-data",
        "release_url": release_dir.as_uri(),
        "asset": archive_path.name,
        "archive_sha256": data_fetch._sha256(archive_path),
        "files": [
            {
                "path": rel_path.as_posix(),
                "size": len(payload),
                "sha256": _sha256_bytes(payload),
            }
        ],
    }

    monkeypatch.setenv("DKX_DATA_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(data_fetch, "_load_manifest", lambda: manifest)

    target = data_fetch.ensure_external_equilibrium_data(quiet=True)
    resolved = data_fetch.resolve_external_equilibrium("tiny.bc", fetch=False)

    assert target == tmp_path / "cache" / "test-v1"
    assert resolved == target / rel_path
    assert resolved.read_bytes() == payload
    assert (target / ".complete").read_text(encoding="ascii") == "ok\n"


def test_external_equilibrium_download_reports_source_when_not_quiet(
    tmp_path: Path,
    monkeypatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("DKX_OFFLINE", raising=False)
    payload = b"small release-hosted fixture\n"
    rel_path = Path("dkx/data/equilibria/tiny_verbose.bc")
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    archive_path = release_dir / "tiny-verbose-data.tar.gz"

    with tarfile.open(archive_path, "w:gz") as tf:
        info = tarfile.TarInfo(rel_path.as_posix())
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    manifest = {
        "version": "test-v1",
        "release_tag": "test-data",
        "release_url": release_dir.as_uri(),
        "asset": archive_path.name,
        "archive_sha256": data_fetch._sha256(archive_path),
        "files": [
            {
                "path": rel_path.as_posix(),
                "size": len(payload),
                "sha256": _sha256_bytes(payload),
            }
        ],
    }

    monkeypatch.setenv("DKX_DATA_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(data_fetch, "_load_manifest", lambda: manifest)

    assert data_fetch.ensure_external_equilibrium_data(quiet=False) == tmp_path / "cache" / "test-v1"
    assert "Downloading DKX external equilibrium data" in capsys.readouterr().out


def test_external_equilibrium_extract_rejects_failed_file_verification(tmp_path: Path, monkeypatch) -> None:
    payload = b"corrupt extracted fixture\n"
    expected_payload = b"expected extracted fixture\n"
    rel_path = Path("dkx/data/equilibria/tiny_corrupt_after_extract.bc")
    cache_root = tmp_path / "cache"
    archive_path = cache_root / "tiny-corrupt-data.tar.gz"
    archive_path.parent.mkdir(parents=True)

    with tarfile.open(archive_path, "w:gz") as tf:
        info = tarfile.TarInfo(rel_path.as_posix())
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    manifest = {
        "version": "test-v1",
        "release_tag": "test-data",
        "release_url": "https://example.invalid/release",
        "asset": archive_path.name,
        "archive_sha256": data_fetch._sha256(archive_path),
        "files": [
            {
                "path": rel_path.as_posix(),
                "size": len(expected_payload),
                "sha256": _sha256_bytes(expected_payload),
            }
        ],
    }

    monkeypatch.setenv("DKX_DATA_DIR", str(cache_root))
    monkeypatch.setattr(data_fetch, "_load_manifest", lambda: manifest)

    with pytest.raises(RuntimeError, match="verification failed after extraction"):
        data_fetch.ensure_external_equilibrium_data(quiet=True)


def test_external_equilibrium_cached_data_short_circuits_download(tmp_path: Path, monkeypatch) -> None:
    payload = b"already cached\n"
    rel_path = Path("dkx/data/equilibria/tiny_cached.bc")
    target = tmp_path / "cache" / "test-v1"
    cached = target / rel_path
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(payload)
    (target / ".complete").write_text("ok\n", encoding="ascii")
    manifest = {
        "version": "test-v1",
        "release_tag": "test-data",
        "release_url": "https://example.invalid/release",
        "asset": "missing.tar.gz",
        "archive_sha256": "0" * 64,
        "files": [
            {
                "path": rel_path.as_posix(),
                "size": len(payload),
                "sha256": _sha256_bytes(payload),
            }
        ],
    }

    monkeypatch.setenv("DKX_DATA_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("DKX_OFFLINE", "1")
    monkeypatch.setattr(data_fetch, "_load_manifest", lambda: manifest)

    assert data_fetch.ensure_external_equilibrium_data(quiet=True) == target
    assert data_fetch.resolve_external_equilibrium("'tiny_cached.bc'", fetch=True) == cached


def test_external_equilibrium_resolver_fetches_known_basename_on_cache_miss(
    tmp_path: Path,
    monkeypatch,
) -> None:
    payload = b"created by fake fetch\n"
    rel_path = Path("dkx/data/equilibria/tiny_fetch.nc")
    manifest = {
        "version": "test-v1",
        "release_tag": "test-data",
        "release_url": "https://example.invalid/release",
        "asset": "missing.tar.gz",
        "archive_sha256": "0" * 64,
        "files": [
            {
                "path": rel_path.as_posix(),
                "size": len(payload),
                "sha256": _sha256_bytes(payload),
            }
        ],
    }
    cache_root = tmp_path / "cache"
    target = cache_root / "test-v1"
    calls: list[str] = []

    def _fake_fetch() -> Path:
        calls.append("fetch")
        fixture = target / rel_path
        fixture.parent.mkdir(parents=True, exist_ok=True)
        fixture.write_bytes(payload)
        return target

    monkeypatch.setenv("DKX_DATA_DIR", str(cache_root))
    monkeypatch.setattr(data_fetch, "_load_manifest", lambda: manifest)
    monkeypatch.setattr(data_fetch, "ensure_external_equilibrium_data", _fake_fetch)

    assert data_fetch.resolve_external_equilibrium('"tiny_fetch.nc"', fetch=True) == target / rel_path
    assert calls == ["fetch"]


def test_external_equilibrium_resolver_rejects_corrupt_cached_file_without_fetch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    good_payload = b"expected fixture\n"
    bad_payload = b"wrong fixture\n"
    rel_path = Path("dkx/data/equilibria/tiny_corrupt.nc")
    target = tmp_path / "cache" / "test-v1"
    cached = target / rel_path
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(bad_payload)
    manifest = {
        "version": "test-v1",
        "release_tag": "test-data",
        "release_url": "https://example.invalid/release",
        "asset": "missing.tar.gz",
        "archive_sha256": "0" * 64,
        "files": [
            {
                "path": rel_path.as_posix(),
                "size": len(good_payload),
                "sha256": _sha256_bytes(good_payload),
            }
        ],
    }

    monkeypatch.setenv("DKX_DATA_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(data_fetch, "_load_manifest", lambda: manifest)

    assert data_fetch.resolve_external_equilibrium("tiny_corrupt.nc", fetch=False) is None


def test_external_equilibrium_resolver_returns_none_if_fetch_does_not_produce_file(
    tmp_path: Path,
    monkeypatch,
) -> None:
    rel_path = Path("dkx/data/equilibria/tiny_missing_after_fetch.nc")
    manifest = {
        "version": "test-v1",
        "release_tag": "test-data",
        "release_url": "https://example.invalid/release",
        "asset": "missing.tar.gz",
        "archive_sha256": "0" * 64,
        "files": [
            {
                "path": rel_path.as_posix(),
                "size": 7,
                "sha256": "1" * 64,
            }
        ],
    }
    calls: list[str] = []

    def _fake_fetch() -> Path:
        calls.append("fetch")
        return tmp_path / "cache" / "test-v1"

    monkeypatch.setenv("DKX_DATA_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(data_fetch, "_load_manifest", lambda: manifest)
    monkeypatch.setattr(data_fetch, "ensure_external_equilibrium_data", _fake_fetch)

    assert data_fetch.resolve_external_equilibrium("tiny_missing_after_fetch.nc", fetch=True) is None
    assert calls == ["fetch"]


def test_external_equilibrium_file_verification_checks_missing_size_and_hash(
    tmp_path: Path,
) -> None:
    rel_path = Path("dkx/data/equilibria/tiny_verify.bc")
    payload = b"reference fixture\n"
    manifest = {
        "files": [
            {
                "path": rel_path.as_posix(),
                "size": len(payload),
                "sha256": _sha256_bytes(payload),
            }
        ],
    }

    assert not data_fetch._verify_files(tmp_path, manifest)

    fixture = tmp_path / rel_path
    fixture.parent.mkdir(parents=True, exist_ok=True)
    fixture.write_bytes(payload + b"extra")
    assert not data_fetch._verify_files(tmp_path, manifest)

    fixture.write_bytes(b"wrong-length-ok!")
    bad_hash_manifest = {
        "files": [
            {
                "path": rel_path.as_posix(),
                "size": fixture.stat().st_size,
                "sha256": _sha256_bytes(payload),
            }
        ],
    }
    assert not data_fetch._verify_files(tmp_path, bad_hash_manifest)

    fixture.write_bytes(payload)
    assert data_fetch._verify_files(tmp_path, manifest)


def test_download_archive_accepts_matching_checksum_and_replaces_temp_file(tmp_path: Path) -> None:
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    archive = release_dir / "payload.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        info = tarfile.TarInfo("payload.txt")
        payload = b"payload"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    destination = tmp_path / "cache" / "payload.tar.gz"
    manifest = {
        "release_url": release_dir.as_uri() + "/",
        "asset": archive.name,
        "archive_sha256": data_fetch._sha256(archive),
    }

    data_fetch._download_archive(manifest, destination)

    assert destination.read_bytes() == archive.read_bytes()
    assert sorted(p.name for p in destination.parent.iterdir()) == [destination.name]


def test_concurrent_downloads_of_one_archive_do_not_collide(tmp_path: Path) -> None:
    """Tasks of one Slurm step fetch the archive together; a shared ``.tmp`` name made
    some of them fail with FileNotFoundError (2026-12-04, Perlmutter, 3 of 4 tasks)."""
    from concurrent.futures import ThreadPoolExecutor

    release_dir = tmp_path / "release"
    release_dir.mkdir()
    archive = release_dir / "payload.tar.gz"
    archive.write_bytes(b"x" * (8 << 20))  # several read chunks, so the writers interleave
    destination = tmp_path / "cache" / "payload.tar.gz"
    manifest = {"release_url": release_dir.as_uri() + "/", "asset": archive.name,
                "archive_sha256": data_fetch._sha256(archive)}
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: data_fetch._download_archive(manifest, destination), range(16)))
    assert destination.read_bytes() == archive.read_bytes()
    assert sorted(p.name for p in destination.parent.iterdir()) == [destination.name]


def test_interrupted_download_leaves_no_temporary_file(tmp_path: Path, monkeypatch) -> None:
    class Broken:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, size):
            raise ConnectionResetError("connection dropped")

    monkeypatch.setattr(data_fetch, "urlopen", lambda url, timeout: Broken())
    destination = tmp_path / "cache" / "payload.tar.gz"
    manifest = {"release_url": "https://example.invalid/", "asset": "payload.tar.gz", "archive_sha256": "0"}
    with pytest.raises(ConnectionResetError):
        data_fetch._download_archive(manifest, destination)
    assert list(destination.parent.iterdir()) == []


def test_external_equilibrium_offline_missing_cache_raises(tmp_path: Path, monkeypatch) -> None:
    manifest = {
        "version": "test-v1",
        "release_tag": "test-data",
        "release_url": "https://example.invalid/release",
        "asset": "missing.tar.gz",
        "archive_sha256": "0" * 64,
        "files": [],
    }

    monkeypatch.setenv("DKX_DATA_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("DKX_OFFLINE", "1")
    monkeypatch.setattr(data_fetch, "_load_manifest", lambda: manifest)

    with pytest.raises(FileNotFoundError, match="DKX_OFFLINE"):
        data_fetch.ensure_external_equilibrium_data(quiet=True)
