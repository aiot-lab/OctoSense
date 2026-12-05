"""Bounded zstd streaming with compressed-byte progress and checked completion."""
from contextlib import contextmanager
from inspect import signature
from pathlib import Path
import subprocess
import tempfile
import threading
import time


@contextmanager
def decompress_zstd(archive, *, emit=None, label="Extracting archive", interval=0.5):
    """Yield decoded stdout; drain/check zstd before publishing the final byte count.

    Stderr uses a temporary file, so a verbose decoder cannot block either pipe.
    The feeder owns stdin; killing the decoder unblocks it on consumer failure.
    """
    if emit is None:
        from colab_events import emit
    archive = Path(archive)
    total = archive.stat().st_size
    if not total:
        raise ValueError(f"Empty compressed archive: {archive}")

    # Older standalone callers consume only (kind, text).
    try:
        signature(emit).bind("progress", label, completed=0, total=total, unit="bytes")
        structured = True
    except (TypeError, ValueError):
        structured = False

    def report(completed):
        message = f"{label} · {completed:,} / {total:,} compressed bytes"
        if structured:
            emit("progress", message, completed=completed, total=total, unit="bytes")
        else:
            emit("progress", message)

    report(0)
    failures = []
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(["zstd", "-dc"], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=errors)
        def feed():
            last = time.monotonic()
            completed = 0
            try:
                with archive.open("rb") as source:
                    while block := source.read(1024**2):
                        process.stdin.write(block)
                        completed += len(block)
                        now = time.monotonic()
                        if now - last >= interval:
                            # All input consumed is not proof of a valid checksum.
                            report(min(completed, total - 1))
                            last = now
                if completed != total:
                    raise OSError(f"Archive size changed while reading: {archive}")
            except BaseException as exc:
                failures.append(exc)
            finally:
                try:
                    process.stdin.close()
                except (BrokenPipeError, OSError):
                    pass

        feeder = threading.Thread(target=feed, name="archive-byte-reader", daemon=True)
        feeder.start()
        try:
            yield process.stdout
            # tar EOF can precede the decoder's checksum/trailing frame checks.
            while process.stdout.read(1024**2):
                pass
            code = process.wait()
            feeder.join()
            if code:
                errors.seek(0, 2)
                errors.seek(max(0, errors.tell() - 4096))
                raise OSError(f"Unable to decompress {archive.name} (zstd={code}): "
                              + errors.read().decode(errors="replace").strip())
            if failures:
                raise failures[0]
            report(total)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdout.close()
            feeder.join()
