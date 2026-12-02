from __future__ import annotations

import argparse
import configparser
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import Parser
from pathlib import Path

EXPECTED_CONSOLE_SCRIPTS = {
    "octosense": "octosense.cli.main:main",
}
EXPECTED_OPTIONAL_DEPENDENCIES = {"docs", "metadata", "notebooks"}
PLACEHOLDER_VERSIONS = {"0.0.0"}


def resolve_executable(name: str) -> str:
    resolved = shutil.which(name)
    if resolved is not None:
        return resolved
    common_candidates = (
        Path("/opt/homebrew/bin") / name,
        Path.home() / ".local" / "bin" / name,
    )
    for candidate in common_candidates:
        if candidate.exists():
            return str(candidate)
    raise SystemExit(f"{name} is required in PATH")


def run(cmd: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        cmd,
        cwd=cwd,
        check=False,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise SystemExit(
            f"command failed ({result.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    return result


def newest_wheel(dist_dir: Path) -> Path:
    wheels = sorted(dist_dir.glob("octosense-*.whl"))
    if not wheels:
        raise SystemExit(f"no wheel found under {dist_dir}")
    return wheels[-1]


def newest_sdist(dist_dir: Path) -> Path:
    sdists = sorted(dist_dir.glob("octosense-*.tar.gz"))
    if not sdists:
        raise SystemExit(f"no sdist found under {dist_dir}")
    return sdists[-1]


def metadata_from_wheel(path: Path) -> dict[str, str]:
    with zipfile.ZipFile(path) as archive:
        metadata_name = next(
            (name for name in archive.namelist() if name.endswith(".dist-info/METADATA")),
            None,
        )
        if metadata_name is None:
            raise SystemExit(f"wheel metadata missing in {path}")
        entry_points_name = next(
            (name for name in archive.namelist() if name.endswith(".dist-info/entry_points.txt")),
            None,
        )
        if entry_points_name is None:
            raise SystemExit(f"wheel entry_points.txt missing in {path}")
        metadata = Parser().parsestr(archive.read(metadata_name).decode("utf-8"))
        entry_points = archive.read(entry_points_name).decode("utf-8")
    return {
        "name": metadata.get("Name", ""),
        "version": metadata.get("Version", ""),
        "requires_python": metadata.get("Requires-Python", ""),
        "provides_extra": sorted(metadata.get_all("Provides-Extra", [])),
        "entry_points": entry_points,
    }


def metadata_from_sdist(path: Path) -> dict[str, str]:
    with tarfile.open(path, "r:gz") as archive:
        member = next(
            (item for item in archive.getmembers() if item.name.endswith("PKG-INFO")),
            None,
        )
        if member is None:
            raise SystemExit(f"sdist metadata missing in {path}")
        extracted = archive.extractfile(member)
        if extracted is None:
            raise SystemExit(f"failed to extract PKG-INFO from {path}")
        metadata = Parser().parsestr(extracted.read().decode("utf-8"))
    return {
        "name": metadata.get("Name", ""),
        "version": metadata.get("Version", ""),
        "requires_python": metadata.get("Requires-Python", ""),
        "provides_extra": sorted(metadata.get_all("Provides-Extra", [])),
    }


def normalize_tag(tag: str | None) -> str | None:
    if tag is None:
        return None
    normalized = tag.strip()
    if normalized.startswith("refs/tags/"):
        normalized = normalized.removeprefix("refs/tags/")
    if not normalized:
        raise SystemExit("expected tag must not be empty")
    if not normalized.startswith("v"):
        raise SystemExit(f"expected tag must start with 'v': {normalized}")
    return normalized


def version_from_tag(tag: str | None) -> str | None:
    normalized = normalize_tag(tag)
    if normalized is None:
        return None
    version = normalized[1:]
    if not version:
        raise SystemExit(f"expected tag must contain a version suffix: {normalized}")
    return version


def parse_console_scripts(entry_points: str) -> dict[str, str]:
    parser = configparser.ConfigParser()
    parser.read_string(entry_points)
    if not parser.has_section("console_scripts"):
        raise SystemExit("wheel entry_points.txt missing [console_scripts] section")
    return dict(parser.items("console_scripts"))


def artifact_versions(paths: list[Path]) -> set[str]:
    versions: set[str] = set()
    for path in paths:
        metadata = metadata_from_wheel(path) if path.suffix == ".whl" else metadata_from_sdist(path)
        versions.add(metadata["version"])
    return versions


def ensure_single_artifact_version(dist_dir: Path) -> None:
    package_artifacts = [*dist_dir.glob("octosense-*.whl"), *dist_dir.glob("octosense-*.tar.gz")]
    versions = artifact_versions(package_artifacts)
    if len(versions) > 1:
        joined_versions = ", ".join(sorted(versions))
        raise SystemExit(
            f"dist/ contains multiple octosense artifact versions ({joined_versions}); "
            "clean stale artifacts before verifying the package sub-gate"
        )


def ensure_non_placeholder_version(version: str, *, artifact_name: str) -> None:
    if version in PLACEHOLDER_VERSIONS:
        raise SystemExit(
            f"{artifact_name} uses placeholder version {version}; "
            "clean dist/ and rebuild from the current source contract"
        )


def ensure_expected_extras(metadata: dict[str, str | list[str]], *, artifact_name: str) -> None:
    raw_extras = metadata.get("provides_extra", [])
    if isinstance(raw_extras, str):
        extras = {raw_extras}
    else:
        extras = set(raw_extras)
    if extras != EXPECTED_OPTIONAL_DEPENDENCIES:
        raise SystemExit(
            f"{artifact_name} optional dependency surface mismatch: "
            f"expected {sorted(EXPECTED_OPTIONAL_DEPENDENCIES)}, got {sorted(extras)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build and validate the package/release-facing OctoSense distribution artifacts. "
            "This rejects legacy package public-surface leftovers and placeholder release "
            "artifacts."
        )
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Reuse the newest wheel/sdist in dist/ instead of rebuilding first.",
    )
    parser.add_argument(
        "--expected-name",
        default="octosense",
        help="Expected package name inside wheel/sdist metadata.",
    )
    parser.add_argument(
        "--expected-version",
        help="Expected package version inside wheel/sdist metadata.",
    )
    parser.add_argument(
        "--expected-tag",
        help=(
            "Expected release tag; if set it must match the package version (for example `v0.1.0`)."
        ),
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    uv = resolve_executable("uv")

    if not args.skip_build:
        print("==> Building wheel and sdist with uv build")
        build = run([uv, "build", "--clear"], cwd=repo_root)
        sys.stdout.write(build.stdout)
        sys.stderr.write(build.stderr)

    dist_dir = repo_root / "dist"
    ensure_single_artifact_version(dist_dir)
    wheel = newest_wheel(dist_dir)
    sdist = newest_sdist(dist_dir)
    wheel_metadata = metadata_from_wheel(wheel)
    sdist_metadata = metadata_from_sdist(sdist)

    print(f"==> Using wheel: {wheel}")
    print(f"==> Using sdist: {sdist}")

    expected_tag = normalize_tag(args.expected_tag)
    expected_version = args.expected_version or version_from_tag(expected_tag)

    for metadata, artifact_name in ((wheel_metadata, wheel.name), (sdist_metadata, sdist.name)):
        if metadata["name"] != args.expected_name:
            raise SystemExit(
                f"{artifact_name} package name mismatch: expected {args.expected_name}, "
                f"got {metadata['name']}"
            )
        if expected_version is not None and metadata["version"] != expected_version:
            raise SystemExit(
                f"{artifact_name} version mismatch: expected {expected_version}, "
                f"got {metadata['version']}"
            )
        if metadata["requires_python"] != ">=3.12":
            raise SystemExit(
                f"{artifact_name} requires-python mismatch: expected >=3.12, "
                f"got {metadata['requires_python']}"
            )
        ensure_non_placeholder_version(metadata["version"], artifact_name=artifact_name)
        ensure_expected_extras(metadata, artifact_name=artifact_name)

    if wheel_metadata["version"] != sdist_metadata["version"]:
        raise SystemExit(
            f"wheel/sdist version mismatch: {wheel_metadata['version']} vs "
            f"{sdist_metadata['version']}"
        )
    console_scripts = parse_console_scripts(wheel_metadata["entry_points"])
    if console_scripts != EXPECTED_CONSOLE_SCRIPTS:
        raise SystemExit(
            "wheel console script surface mismatch: "
            f"expected {EXPECTED_CONSOLE_SCRIPTS}, got {console_scripts}"
        )

    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        venv_dir = tmpdir / "venv"
        python_bin = venv_dir / "bin" / "python"
        cli_bin = venv_dir / "bin" / "octosense"

        print("==> Creating temporary uv environment")
        create = run([uv, "venv", str(venv_dir)], cwd=repo_root)
        sys.stdout.write(create.stdout)
        sys.stderr.write(create.stderr)

        print("==> Installing built wheel into the temporary environment")
        install = run(
            [uv, "pip", "install", "--python", str(python_bin), str(wheel)],
            cwd=repo_root,
        )
        sys.stdout.write(install.stdout)
        sys.stderr.write(install.stderr)

        print("==> Verifying installed package metadata")
        imported = run(
            [
                str(python_bin),
                "-I",
                "-c",
                (
                    "import importlib.metadata as md; "
                    "import octosense; "
                    "print(md.version('octosense')); "
                    "print(octosense.__version__)"
                ),
            ],
            cwd=tmpdir,
        )
        sys.stdout.write(imported.stdout)
        installed_versions = [line.strip() for line in imported.stdout.splitlines() if line.strip()]
        if len(installed_versions) != 2 or installed_versions[0] != installed_versions[1]:
            raise SystemExit(
                "installed version mismatch between importlib.metadata and "
                f"octosense.__version__: {installed_versions}"
            )
        if expected_version is not None and installed_versions[0] != expected_version:
            raise SystemExit(
                f"installed package version mismatch: expected {expected_version}, "
                f"got {installed_versions[0]}"
            )

        print("==> Verifying packaged OctoSense CLI")
        if not cli_bin.exists():
            raise SystemExit(f"expected packaged CLI missing: {cli_bin}")
        cli_help = run([str(python_bin), "-I", str(cli_bin), "--help"], cwd=tmpdir)
        sys.stdout.write(cli_help.stdout)

        print("==> Verifying installed dataset cards and public loading entrypoint")
        datasets = run(
            [
                str(python_bin),
                "-I",
                "-c",
                "import octosense as octo\n"
                "from pathlib import Path\n"
                "from octosense.datasets.catalog import dataset_cards\n"
                "cards = dataset_cards()\n"
                "if not cards:\n"
                "    raise RuntimeError('Installed dataset catalog is empty')\n"
                "missing = Path.cwd() / 'missing-dataset'\n"
                "try:\n"
                "    octo.datasets.load('widar3', path=missing)\n"
                "except FileNotFoundError as exc:\n"
                "    if 'Widar3 official source directory not found' not in str(exc):\n"
                "        raise\n"
                "else:\n"
                "    raise RuntimeError('Missing dataset source unexpectedly loaded')\n"
                "print(f'{len(cards)} installed dataset cards and source diagnostics: PASS')\n",
            ],
            cwd=tmpdir,
        )
        sys.stdout.write(datasets.stdout)

    print("OctoSense uv package verification: PASS")


if __name__ == "__main__":
    main()
