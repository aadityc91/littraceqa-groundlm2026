"""Immutable run-output versioning for result traceability."""
import datetime
import fcntl
import os
import subprocess
import tempfile

import config

_LOCKS = []  # keep fds alive for the process lifetime


def single_instance(stage: str):
    """Fail fast if another run of this stage is alive: two concurrent runs
    interleave writes to the same output files and each other's metrics (this
    happened; see docs/AUDIT.md concurrency findings)."""
    config.RUNS.mkdir(exist_ok=True)
    fd = os.open(config.RUNS / f".{stage}.lock", os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another {stage} run holds runs/.{stage}.lock — "
                         "refusing to double-run")
    _LOCKS.append(fd)


def atomic_write(path, text: str):
    """Temp file + os.replace: a killed run must never leave a torn file that
    later runs (or cache reads) trust as complete."""
    path = os.fspath(path)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".",
                               prefix=".tmp_", suffix=".w")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def version_stamp(stage: str):
    """runs/history/<stage>_<utc timestamp>_<git sha>[-dirty].jsonl

    -dirty marks runs produced by uncommitted code: a bare committed sha on
    such an artifact would claim provenance the tree cannot back."""
    hist = config.RUNS / "history"
    hist.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=config.ROOT, capture_output=True,
                             text=True).stdout.strip() or "nogit"
        porcelain = subprocess.run(["git", "status", "--porcelain", "src"],
                                   cwd=config.ROOT, capture_output=True,
                                   text=True).stdout.strip()
        if porcelain:
            sha += "-dirty"
    except Exception:
        sha = "nogit"
    path = hist / f"{stage}_{ts}_{sha}.jsonl"
    n = 1
    while True:  # O_EXCL claim: exists()-then-copy is a TOCTOU race between
        try:     # two same-second processes, silently overwriting a record
            os.close(os.open(path, os.O_CREAT | os.O_EXCL))
            return path
        except FileExistsError:
            path = hist / f"{stage}_{ts}_{sha}_{n}.jsonl"
            n += 1
