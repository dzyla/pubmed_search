#!/usr/bin/env python3
"""
Runs a weekly job, catching up after a missed or failed run.

Schedule it daily: the command starts only if it has not succeeded since the most
recent Sunday 00:00. A run missed because the machine was off, or one that failed
because a data provider was down, is therefore repeated the next day instead of the
next week, and late runs do not shift the Sunday rhythm.

    python run_weekly.py preprints -- python preprints_update.py

Success = exit code 0. The time of the last success is kept in
~/.local/state/mss/weekly/<name>.json (MSS_WEEKLY_STATE overrides the folder).
"""
import contextlib
import fcntl
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta

STATE_DIR = os.environ.get("MSS_WEEKLY_STATE") or os.path.expanduser("~/.local/state/mss/weekly")


def _path(name: str, state_dir: str, ext: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"bad job name {name!r}")
    return os.path.join(state_dir, name + ext)


def last_success(name: str, state_dir: str = STATE_DIR):
    try:
        with open(_path(name, state_dir, ".json")) as f:
            return datetime.fromisoformat(json.load(f)["last_success"])
    except (OSError, KeyError, json.JSONDecodeError):
        return None


def record_success(name: str, when: datetime, state_dir: str = STATE_DIR):
    path = _path(name, state_dir, ".json")
    os.makedirs(state_dir, exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump({"last_success": when.isoformat(timespec="seconds")}, f)
    os.replace(path + ".tmp", path)


def is_due(last, now: datetime) -> bool:
    sunday = (now - timedelta(days=(now.weekday() + 1) % 7)).replace(hour=0, minute=0, second=0, microsecond=0)
    return last is None or last < sunday


@contextlib.contextmanager
def lock(name: str, state_dir: str = STATE_DIR):
    """Yields False when another copy of the job is still running."""
    os.makedirs(state_dir, exist_ok=True)
    with open(_path(name, state_dir, ".lock"), "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


def run(name: str, command: list, state_dir: str = STATE_DIR, now: datetime = None) -> int:
    now = now or datetime.now()
    if not is_due(last_success(name, state_dir), now):
        return 0
    with lock(name, state_dir) as acquired:
        if not acquired:
            print(f"[{name}] previous run still in progress; skipped.", flush=True)
            return 0
        code = subprocess.run(command).returncode
        if code == 0:
            record_success(name, now, state_dir)
        else:
            print(f"[{name}] exit code {code}; will retry at the next daily start.", flush=True)
        return code


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[2] != "--":
        raise SystemExit(__doc__)
    raise SystemExit(run(sys.argv[1], sys.argv[3:]))
