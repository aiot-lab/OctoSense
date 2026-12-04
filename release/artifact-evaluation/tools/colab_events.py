"""Small, shared event and display helpers for the Colab notebooks."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from contextlib import contextmanager, nullcontext
from html import escape
from pathlib import Path
from threading import Event, Thread

EVENT_PATH = "OCTOSENSE_COLAB_EVENTS"
EVENT_STREAM = "OCTOSENSE_COLAB_EVENT_STREAM"
EVENT_PREFIX = "@@OCTOSENSE_COLAB_EVENT@@ "


def _meter(label, completed, total):
    counter = (
        f' max="{total}" value="{completed}"'
        if type(total) is int and total > 0 and type(completed) in (int, float)
        else ""
    )
    return (
        f'<progress aria-label="{escape(label)}"{counter} '
        'style="width:100%;height:12px;accent-color:#4f83f1"></progress>'
    )


def _active_meter(event):
    completed, total = event.get("completed"), event.get("total")
    epoch, batch, batches = event.get("epoch"), event.get("batch"), event.get("batch_total")
    if (
        type(epoch) is int and completed == epoch - 1
        and type(batch) is int and type(batches) is int and 0 <= batch <= batches and batches > 0
    ):
        completed += batch / batches
    return _meter("Current dataset progress", completed, total)


def render_batch(completed, total, label, detail=None):
    """Render the batch count and the active dataset in a single display."""
    overall = _meter("Notebooks processed", completed, total)
    active = ""
    if detail:
        elapsed = int(detail.get("elapsed", 0))
        stage = escape(event_label(detail))
        current = _active_meter(detail)
        active = (
            f'<div style="border-top:1px solid #8885;margin-top:10px;padding-top:8px">'
            f'<strong>Current dataset</strong><div>{stage} · '
            f'{elapsed // 60}m {elapsed % 60:02d}s elapsed</div>'
            f'{current}</div>'
        )
    return (
        '<div style="max-width:680px;border:1px solid #8885;border-radius:8px;padding:12px">'
        f'<strong>Batch progress · {completed}/{total} notebooks processed</strong>'
        f'<div>{escape(label)}</div>{overall}{active}</div>'
    )


def render_dataset(event):
    """Render metadata using the same accessible layout in both notebook views."""
    rows = "".join(
        '<tr><th scope="row" style="text-align:left;vertical-align:top;padding:4px 16px 4px 0">'
        f'{escape(str(key))}</th><td style="padding:4px 0">{escape(str(value))}</td></tr>'
        for key, value in event["rows"]
    )
    return (
        '<div style="max-width:680px;border:1px solid #8885;border-radius:8px;'
        'padding:12px;margin:8px 0">'
        f'<strong>{escape(event["label"])}</strong>'
        f'<table style="margin:4px 0 0">{rows}</table></div>'
    )


def log_event(event):
    """Show persistent status lines and metadata in Colab or a plain terminal."""
    if event["kind"] == "dataset":
        from IPython import get_ipython
        from IPython.display import HTML, display

        if get_ipython() is not None:
            display(HTML(render_dataset(event)))
            return
        rows = "\n".join(f"  {key}: {value}" for key, value in event["rows"])
        print(f'{event["label"]}\n{rows}', flush=True)
    else:
        print(event_label(event), flush=True)


def event_label(event):
    label = event["label"]
    context = event.get("context")
    return f"{context} · {label}" if context and context not in label else label


_standalone_display = None
_standalone_cell = None


def _deliver(event):
    global _standalone_cell, _standalone_display

    destination = os.environ.get(EVENT_PATH)
    if destination:
        with open(destination, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        if event["kind"] in {"line", "dataset"} and os.environ.get(EVENT_STREAM) != "1":
            log_event(event)
    elif os.environ.get(EVENT_STREAM) == "1":
        print(EVENT_PREFIX + json.dumps(event, ensure_ascii=False), flush=True)
    elif event["kind"] in {"phase", "progress"}:
        from IPython import get_ipython
        from IPython.display import HTML, display

        ipython = get_ipython()
        if ipython is None:
            log_event(event)
            return
        meter = _active_meter(event)
        html = HTML(f'<div style="max-width:680px">{escape(event_label(event))}{meter}</div>')
        cell = ipython.execution_count
        if _standalone_display is None or cell != _standalone_cell:
            _standalone_cell = cell
            _standalone_display = display(html, display_id=True)
        else:
            _standalone_display.update(html)
    else:
        log_event(event)


def emit(kind, label, *, completed=None, total=None, **fields):
    if "context" not in fields and (context := os.environ.get("OCTOSENSE_COLAB_CONTEXT")):
        fields["context"] = context
    _deliver(dict(fields, kind=kind, label=label, completed=completed, total=total))


@contextmanager
def follow_events(path, on_event, on_heartbeat, *, heartbeat_sec=4):
    """Drain a local JSONL file without blocking nbclient or the training process."""
    stop = Event()
    path.touch()
    warned = False

    def forward(line):
        nonlocal warned

        try:
            event = json.loads(line)
            if not isinstance(event, dict) or not isinstance(event.get("kind"), str):
                raise ValueError("Invalid progress event")
            on_event(event)
        except (ValueError, KeyError, TypeError) as exc:
            if not warned:
                print(
                    f"Could not display a Colab progress event: {exc}", file=sys.stderr, flush=True
                )
                warned = True

    def follow():
        with path.open(encoding="utf-8") as stream:
            partial = ""
            last_tick = time.monotonic()
            while True:
                partial += stream.read()
                while "\n" in partial:
                    line, partial = partial.split("\n", 1)
                    forward(line)
                if stop.wait(0.2):
                    for line in (partial + stream.read()).splitlines():
                        forward(line)
                    break
                now = time.monotonic()
                if now - last_tick >= heartbeat_sec:
                    on_heartbeat()
                    last_tick = now

    watcher = Thread(target=follow, name="colab-progress", daemon=True)
    watcher.start()
    try:
        yield
    finally:
        stop.set()
        watcher.join()


def run_logged(cmd, *, env=None, log_path=None):
    """Keep a raw subprocess log and relay structured events to a standalone cell."""
    child_env = dict(os.environ if env is None else env)
    child_env[EVENT_STREAM] = "1"
    if log_path is not None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
    tail = deque(maxlen=20)
    with subprocess.Popen(
        cmd, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    ) as process:
        try:
            log_context = (
                log_path.open("w", encoding="utf-8", buffering=1) if log_path else nullcontext()
            )
            with log_context as log:
                for line in process.stdout:
                    if log is not None:
                        log.write(line)
                    if line.startswith(EVENT_PREFIX):
                        _deliver(json.loads(line[len(EVENT_PREFIX):]))
                    else:
                        tail.append(line)
                        if log is None:
                            print(line, end="", flush=True)
            code = process.wait()
        except BaseException:
            process.terminate()
            raise
    if code:
        if log_path:
            emit("line", f"Subprocess log: {log_path}\n{''.join(tail).rstrip()}")
        raise subprocess.CalledProcessError(code, cmd)


def ensure_zstd(log_path):
    """Install zstd once, saving apt output and displaying errors on failure."""
    if shutil.which("zstd"):
        return
    emit("phase", "Installing zstd")
    command = ["apt-get", "-qq", "-o", "Dpkg::Use-Pty=0"]
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with log_path.open("w", encoding="utf-8") as log:
            for args in (["update"], ["install", "-y", "zstd"]):
                subprocess.run(
                    command + args, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
                )
    except subprocess.CalledProcessError as exc:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:])
        emit("line", f"zstd installation failed. Log: {log_path}\n{tail}")
        raise RuntimeError(f"Failed to install zstd. See {log_path}") from exc
    emit("line", "zstd ready")


def run_setup_logged(cmd, *, log_path, runner=None, **kwargs):
    """Keep preparation output on disk; surface only failed-command diagnostics.

    subprocess.run communicates stdin while draining child output to a file, so
    author scripts supplied through input cannot deadlock an output pipe.
    """
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    runner = subprocess.run if runner is None else runner
    try:
        with path.open("ab") as log:
            log.write(b"\n--- preparation command ---\n")
            log.flush()
            return runner(cmd, stdout=log, stderr=subprocess.STDOUT, **kwargs)
    except BaseException:
        with path.open("rb") as log:
            log.seek(0, os.SEEK_END)
            log.seek(max(0, log.tell() - 8192))
            tail = log.read().decode("utf-8", errors="replace").splitlines()[-20:]
        emit("line", f"Preparation failed · complete log: {path}\n" + "\n".join(tail))
        raise
