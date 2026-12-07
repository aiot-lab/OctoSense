#!/usr/bin/env python3
"""Build lossless default-T4 input archives and verify every retained byte.

Run on S2, against the original published archive or its verified source tree.
The manifest records source paths and hashes. It is kept beside the archive.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PAIRS = ROOT / "release/artifact-evaluation/pairs"
NAMES = {name: f"{name}_t4_default_v1.tar.zst" for name in ("widar3", "xrf55", "hupr", "widargait")}
BLOCK = 1024 * 1024


def subset_policy():
    spec = importlib.util.spec_from_file_location("t4_pack_policy", PAIRS / "_neutral/t4_subset.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def protocol(name):
    return json.loads((PAIRS / "_neutral/protocol" / f"{name}.json").read_text())["split"]


class StrictZstdReader(io.RawIOBase):
    """Require complete frame checksums, including when tar stops at its end marker."""
    def __init__(self, source, zstandard):
        self.source = source
        self.zstandard = zstandard
        self.decoder = None
        self.pending = b""
        self.buffer = b""
        self.finished = False

    def readable(self):
        return True

    def readinto(self, target):
        while not self.buffer and not self.finished:
            data = self.pending or self.source.read(16 * 1024)
            self.pending = b""
            if not data:
                if self.decoder is not None and not self.decoder.eof:
                    raise ValueError("Truncated zstd frame")
                self.finished = True
                break
            if self.decoder is None or self.decoder.eof:
                self.decoder = self.zstandard.ZstdDecompressor().decompressobj()
            self.buffer = self.decoder.decompress(data)
            if self.decoder.eof:
                self.pending = self.decoder.unused_data
        size = min(len(target), len(self.buffer))
        target[:size] = self.buffer[:size]
        self.buffer = self.buffer[size:]
        return size


@contextlib.contextmanager
def decoded(path):
    try:
        import zstandard
    except ImportError:
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(["zstd", "-q", "-d", "-c", str(path)], stdout=subprocess.PIPE, stderr=errors)
            try:
                yield process.stdout
                while process.stdout.read(BLOCK):
                    pass
                if process.wait() != 0:
                    errors.seek(0)
                    raise ValueError(f"Cannot decode {path}: {errors.read().decode(errors='replace')}")
            finally:
                process.stdout.close()
                if process.poll() is None:
                    process.terminate()
                process.wait()
    else:
        with path.open("rb") as source, io.BufferedReader(StrictZstdReader(source, zstandard), buffer_size=BLOCK) as stream:
            yield stream
            while stream.read(BLOCK):
                pass


@contextlib.contextmanager
def encoded(path, level):
    try:
        import zstandard
    except ImportError:
        with path.open("wb") as target, tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(["zstd", "-q", f"-{level}", "-T2", "-c"], stdin=subprocess.PIPE, stdout=target, stderr=errors)
            try:
                yield process.stdin
                process.stdin.close()
                if process.wait() != 0:
                    errors.seek(0)
                    raise ValueError(f"Compression failed: {errors.read().decode(errors='replace')}")
            finally:
                if not process.stdin.closed:
                    process.stdin.close()
                if process.poll() is None:
                    process.terminate()
                process.wait()
    else:
        with path.open("wb") as target, zstandard.ZstdCompressor(level=level, threads=2, write_checksum=True).stream_writer(target) as stream:
            yield stream


def safe_name(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe source path: {name}")
    return path


def relative_name(dataset, name):
    parts = safe_name(name).parts
    markers = {"widar3": ("CSI",), "widargait": ("CSI",), "hupr": ("annotations", "radar_maps"),
               "xrf55": ("Scene1", "Scene1-part2", "Scene1_part2")}[dataset]
    positions = [i for i, part in enumerate(parts) if part in markers]
    if len(positions) > 1:
        raise ValueError(f"Ambiguous dataset path: {name}")
    if positions:
        rel = list(parts[positions[0]:])
        if rel[0] == "Scene1_part2":
            rel[0] = "Scene1-part2"
        return "/".join(rel)
    if dataset == "widar3" and parts and parts[-1] == "metas.csv":
        return "metas.csv"
    return None


def source_entries(source):
    """Yield path, size, regular-file flag, and an opener valid until next yield."""
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            if path.is_dir() and not path.is_symlink():
                continue
            yield path.relative_to(source).as_posix(), path.lstat().st_size, path.is_file() and not path.is_symlink(), lambda p=path: p.open("rb")
    else:
        with decoded(source) as stream, tarfile.open(fileobj=stream, mode="r|", bufsize=BLOCK) as archive:
            for entry in archive:
                safe_name(entry.name)
                if entry.isdir():
                    continue
                yield entry.name, entry.size, entry.isfile(), lambda e=entry: archive.extractfile(e)


def widar_metadata(source):
    found = []
    for name, size, regular, opener in source_entries(source):
        if relative_name("widar3", name) == "metas.csv":
            if not regular or size > 10 * BLOCK:
                raise ValueError("Invalid Widar3 metas.csv")
            with opener() as handle:
                found.append(handle.read())
    if len(found) != 1:
        raise ValueError(f"Expected one Widar3 metas.csv, found {len(found)}")
    mappings = {}
    for row in csv.DictReader(io.StringIO(found[0].decode("utf-8")), delimiter="|"):
        row = {k.strip(): v.strip() for k, v in row.items()}
        users = [int(value.strip().removeprefix("User")) for value in row["user"].split(",")]
        for item in row["gesture_list"].split(";"):
            if ":" not in item:
                continue
            gid, label = item.strip().split(":", 1)
            for uid in users:
                mappings[(row["file"], uid, int(gid))] = (int(row["room"]), label.strip())
    return mappings


class Selection:
    def __init__(self, dataset, source):
        self.dataset = dataset
        self.seen = set()
        self.identities = set()
        self.policy = subset_policy()
        if dataset == "widargait":
            from widargait_compact_selection import select
            split = protocol("widargait_stfnet")
            if any(protocol(key) != split for key in ("widargait_rfnet", "widargait_units")):
                raise ValueError("WidarGait pair split protocols differ")
            self.expected, self.records, self.compact_manifest = select(source, self.policy, split)
        elif dataset == "xrf55":
            self.expected = self.policy.xrf55_selected_keys()
        elif dataset == "hupr":
            captures = self.policy.hupr_capture_ids(protocol("hupr_resnet18")["file_indexes"], active=True)
            self.expected = {f"radar_maps/single_{i}.pkl" for ids in captures.values() for i in ids}
            self.expected.update(f"annotations/hrnet_annot_{split}.json" for split in ("train", "val", "test"))
        else:
            self.metadata = widar_metadata(source)
            self.split = protocol("widar3_rfnet")
            for name in ("widar3_stfnet", "widar3_units"):
                if protocol(name) != self.split:
                    raise ValueError("Widar3 pair split protocols differ")

    def wanted(self, rel, size):
        if not rel:
            return False
        if self.dataset in ("hupr", "widargait"):
            return rel in self.expected
        if self.dataset == "xrf55":
            match = re.fullmatch(r"(?:Scene1|Scene1-part2)/WiFi/(\d+)_(\d+)_(\d+)\.npy", rel)
            return bool(match and tuple(map(int, match.groups())) in self.expected)
        if rel == "metas.csv":
            return True
        parts = PurePosixPath(rel).parts
        if size == 0 or len(parts) != 4 or not re.fullmatch(r"\d{8}", parts[1]) or not parts[-1].endswith(".dat"):
            return False
        tokens = PurePosixPath(rel).stem.split("-")
        if len(tokens) not in (5, 6) or not tokens[0].startswith("user") or not tokens[-1].startswith("r"):
            return False
        try:
            user, gesture, rx = int(tokens[0][4:]), int(tokens[1]), int(tokens[-1][1:])
        except ValueError:
            return False
        if parts[2] != f"user{user}":
            return False
        meta = self.metadata.get((parts[1], user, gesture))
        if meta is None:
            return False
        room, label = meta
        return label in self.split["gestures"] and any(
            user in filt["users"] and room in filt["rooms"] and rx in filt["rx_ids"]
            for filt in (self.split["train_filter"], self.split["test_filter"]))

    def record(self, rel):
        if rel in self.seen:
            raise ValueError(f"Duplicate selected path: {rel}")
        self.seen.add(rel)
        if self.dataset == "xrf55":
            identity = tuple(map(int, PurePosixPath(rel).stem.split("_")))
            if identity in self.identities:
                raise ValueError(f"Duplicate XRF55 sample: {identity}")
            self.identities.add(identity)

    def validate(self):
        if self.dataset == "xrf55":
            missing = self.expected - self.identities
        elif self.dataset in ("hupr", "widargait"):
            missing = self.expected - self.seen
        else:
            missing = {"metas.csv"} - self.seen
            if len(self.seen) <= 1:
                raise ValueError("Widar3 selection contains no CSI records")
        if missing:
            raise ValueError(f"Missing selected inputs ({len(missing)}): {sorted(missing)[:10]}")


class HashedReader:
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()
        self.count = 0

    def read(self, size=-1):
        data = self.source.read(size)
        self.digest.update(data)
        self.count += len(data)
        return data


def file_sha256(path):
    with path.open("rb") as source:
        reader = HashedReader(source)
        while reader.read(BLOCK):
            pass
    return reader.digest.hexdigest()


def verify(archive, manifest):
    expected = {item["path"]: item for item in manifest["files"]}
    if len(expected) != len(manifest["files"]):
        raise ValueError("Duplicate manifest paths")
    seen = set()
    for name, size, regular, opener in source_entries(archive):
        if name not in expected or name in seen or not regular:
            raise ValueError(f"Unexpected archive member: {name}")
        with opener() as source:
            reader = HashedReader(source)
            while reader.read(BLOCK):
                pass
        if size != expected[name]["size"] or reader.count != size or reader.digest.hexdigest() != expected[name]["sha256"]:
            raise ValueError(f"Payload does not match source: {name}")
        seen.add(name)
    if seen != set(expected):
        raise ValueError(f"Missing archive members: {sorted(set(expected) - seen)[:10]}")
    if manifest.get("archive_sha256") and file_sha256(archive) != manifest["archive_sha256"]:
        raise ValueError("Compressed archive checksum differs")
    return {"verified_files": len(seen), "verified_bytes": sum(item["size"] for item in expected.values())}


def build(dataset, source, output_dir, level=3):
    source, output_dir = Path(source).resolve(), Path(output_dir).resolve()
    if source.is_dir() and (output_dir == source or source in output_dir.parents):
        raise ValueError("Output directory must be outside the source tree")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / NAMES[dataset]
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    if output.exists() or manifest_path.exists():
        raise FileExistsError(f"Refusing to replace existing output: {output}")
    selection = Selection(dataset, source)
    files = []
    fd, pending_name = tempfile.mkstemp(prefix=output.name + ".", suffix=".partial", dir=output_dir)
    os.close(fd)
    pending = Path(pending_name)
    try:
        with encoded(pending, level) as stream, tarfile.open(fileobj=stream, mode="w|", format=tarfile.PAX_FORMAT) as target:
            input_root = source / "CSI" if dataset == "widargait" else source
            for name, size, regular, opener in source_entries(input_root):
                if dataset == "widargait":
                    name = f"CSI/{name}"
                rel = relative_name(dataset, name)
                if not selection.wanted(rel, size):
                    continue
                if not regular or size <= 0:
                    raise ValueError(f"Selected input must be a nonempty regular file: {name}")
                selection.record(rel)
                destination = f"{dataset}/{rel}"
                entry = tarfile.TarInfo(destination)
                entry.size, entry.mode, entry.mtime = size, 0o644, 0
                with opener() as handle:
                    reader = HashedReader(handle)
                    target.addfile(entry, reader)
                if reader.count != size:
                    raise ValueError(f"Truncated source member: {name}")
                files.append({"path": destination, "source_path": name, "size": size, "sha256": reader.digest.hexdigest()})
                if len(files) % 100 == 0:
                    print(f"Packed {len(files)} files, {sum(item['size'] for item in files):,} source bytes", flush=True)
            if dataset == "widargait":
                compact = selection.compact_manifest
                compact["files"] = [dict(selection.records[item["source_path"]], size=item["size"], sha256=item["sha256"]) for item in files]
                data = (json.dumps(compact, sort_keys=True, indent=2) + "\n").encode()
                entry = tarfile.TarInfo("widargait/t4_subset.json")
                entry.size, entry.mode, entry.mtime = len(data), 0o644, 0
                target.addfile(entry, io.BytesIO(data))
                files.append({"path": entry.name, "source_path": None, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})

        selection.validate()
        manifest = {"version": 1, "dataset": dataset, "profile": "default_t4", "source": str(source),
                    "archive": output.name, "files": files, "policy_sha256": file_sha256(PAIRS / "_neutral/t4_subset.py"),
                    "candidate_population_preserved": dataset == "widar3"}
        manifest["verification"] = verify(pending, manifest)
        manifest["archive_size"] = pending.stat().st_size
        manifest["archive_sha256"] = file_sha256(pending)
        pending.replace(output)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps({"archive": str(output), "manifest": str(manifest_path), "archive_size": manifest["archive_size"], **manifest["verification"]}), flush=True)
        return manifest
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("build")
    pack.add_argument("--dataset", choices=NAMES, required=True)
    pack.add_argument("--source", type=Path, required=True)
    pack.add_argument("--output-dir", type=Path, required=True)
    pack.add_argument("--level", type=int, default=3)
    check = commands.add_parser("verify")
    check.add_argument("--archive", type=Path, required=True)
    check.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        build(args.dataset, args.source, args.output_dir, args.level)
    else:
        print(json.dumps(verify(args.archive, json.loads(args.manifest.read_text()))))


if __name__ == "__main__":
    main()
