"""Fetching a directory of a release so that an interrupted or concurrent fetch never leaves a partial one."""

import shutil
import uuid
from collections.abc import Callable
from pathlib import Path


def fetch_dir(target: str | Path, fill: Callable[[Path], None]) -> None:
    """Make ``target`` exist, complete: ``fill(tmp)`` writes its contents into a fresh sibling, renamed into place.

    A ``target`` already there is left alone, so its presence means a finished fetch. Several processes may fetch
    the same ``target`` at once (every host of a multi-host run does): each fills its own sibling, one rename wins and
    the others discard theirs. No lock, so it works on any filesystem.
    """
    target = Path(target)
    if target.is_dir():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{uuid.uuid4().hex}.partial"
    tmp.mkdir()
    try:
        fill(tmp)
        try:
            tmp.rename(target)
        except OSError:
            if not target.is_dir():  # not a lost race
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
