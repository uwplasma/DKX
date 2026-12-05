"""Fetch and verify release-hosted equilibrium fixtures for tests and examples."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

_MANIFEST_PATH = Path(__file__).with_name("equilibria_manifest.json")


def _load_manifest() -> dict:
    return json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))


def data_cache_root() -> Path:
    """Return the writable cache root used for optional external data files."""

    override = os.environ.get("DKX_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "dkx" / "data"


def external_data_version() -> str:
    return str(_load_manifest()["version"])


def external_data_dir() -> Path:
    return data_cache_root() / external_data_version()


def external_data_manifest() -> dict:
    """Return the embedded manifest for release-hosted equilibrium fixtures."""

    return _load_manifest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _release_asset_url(manifest: dict) -> str:
    return f"{manifest['release_url'].rstrip('/')}/{manifest['asset']}"


def _safe_extract(tf: tarfile.TarFile, target: Path) -> None:
    target_resolved = target.resolve()
    for member in tf.getmembers():
        member_target = (target / member.name).resolve()
        if os.path.commonpath((str(target_resolved), str(member_target))) != str(target_resolved):
            raise RuntimeError(f"Unsafe path in data archive: {member.name!r}")
    tf.extractall(target)


def _download_archive(manifest: dict, destination: Path) -> None:
    url = _release_asset_url(manifest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # One temporary file per process: tasks of one Slurm step that start together
    # shared a fixed ".tmp" name and replaced it from under each other.
    fd, name = tempfile.mkstemp(dir=destination.parent, prefix=destination.name + ".", suffix=".tmp")
    tmp = Path(name)
    try:
        with urlopen(url, timeout=120) as response, os.fdopen(fd, "wb") as f:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        digest = _sha256(tmp)
        if digest != manifest["archive_sha256"]:
            raise RuntimeError(
                f"Checksum mismatch for {url}: got {digest}, expected {manifest['archive_sha256']}"
            )
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)


def _file_records_by_basename(manifest: dict) -> dict[str, list[dict]]:
    records: dict[str, list[dict]] = {}
    for item in manifest["files"]:
        records.setdefault(Path(item["path"]).name, []).append(item)
    return records



def _verify_files(target: Path, manifest: dict) -> bool:
    for item in manifest["files"]:
        path = target / item["path"]
        if not path.exists() or path.stat().st_size != int(item["size"]):
            return False
        if _sha256(path) != item["sha256"]:
            return False
    return True


def ensure_external_equilibrium_data(*, quiet: bool = False) -> Path:
    """Download and verify release-hosted equilibrium fixtures if needed.

    The package intentionally does not ship multi-megabyte VMEC/Boozer fixtures.
    This function restores them into a user cache for tests, examples, and
    compatibility with upstream-style ``equilibriumFile`` namelist paths.
    """

    manifest = _load_manifest()
    target = external_data_dir()
    complete_marker = target / ".complete"
    if complete_marker.exists() and _verify_files(target, manifest):
        return target

    target.mkdir(parents=True, exist_ok=True)
    archive = data_cache_root() / manifest["asset"]
    if not archive.exists() or _sha256(archive) != manifest["archive_sha256"]:
        if os.environ.get("DKX_OFFLINE", "").strip() in {"1", "true", "True"}:
            raise FileNotFoundError(
                "External DKX equilibrium data is not cached and DKX_OFFLINE is set."
            )
        if not quiet:
            print(f"Downloading DKX external equilibrium data from {_release_asset_url(manifest)}")
        _download_archive(manifest, archive)

    with tempfile.TemporaryDirectory(prefix="dkx_data_", dir=str(data_cache_root())) as tmpdir:
        tmp_target = Path(tmpdir) / manifest["version"]
        tmp_target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tf:
            _safe_extract(tf, tmp_target)
        if not _verify_files(tmp_target, manifest):
            raise RuntimeError("External DKX equilibrium data verification failed after extraction.")
        for item in manifest["files"]:
            rel = Path(item["path"])
            dst = target / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            src = tmp_target / rel
            src.replace(dst)
    complete_marker.write_text("ok\n", encoding="ascii")
    return target


def resolve_external_equilibrium(path: str | Path, *, fetch: bool = True) -> Path | None:
    """Resolve a known external equilibrium path by basename from the cache."""

    manifest = _load_manifest()
    p = Path(str(path).strip().strip('"').strip("'"))
    records = _file_records_by_basename(manifest).get(p.name)
    if not records:
        return None
    target = external_data_dir()
    for item in records:
        candidate = target / item["path"]
        if candidate.exists() and candidate.stat().st_size == int(item["size"]):
            if _sha256(candidate) == item["sha256"]:
                return candidate
    if not fetch:
        return None
    ensure_external_equilibrium_data()
    for item in records:
        candidate = target / item["path"]
        if candidate.exists():
            return candidate
    return None


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for fetching release-hosted equilibrium data."""

    parser = argparse.ArgumentParser(description="Fetch release-hosted DKX equilibrium fixtures.")
    parser.add_argument("--quiet", action="store_true", help="Suppress download progress output.")
    args = parser.parse_args(argv)

    target = ensure_external_equilibrium_data(quiet=args.quiet)
    manifest = external_data_manifest()
    if not args.quiet:
        print(f"DKX external data {manifest['version']} ready in {target}")
        for item in manifest["files"]:
            print(f"  {item['path']} ({int(item['size']) / 1024 / 1024:.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
