"""Fetching a release directory: complete or absent, whatever is interrupted or runs at the same time."""

import multiprocessing
import time
from pathlib import Path

import pytest

from md_dataloaders import quickstart
from md_dataloaders.sources.download import fetch_dir


def slow_fill(tmp: Path) -> None:
    (tmp / "a.txt").write_text("a")
    time.sleep(0.3)  # long enough for every process to be filling at once
    (tmp / "b.txt").write_text("b")


def fetch(target: str) -> None:
    fetch_dir(target, slow_fill)


def test_concurrent_fetches_leave_one_complete_directory(tmp_path):
    target = tmp_path / "release" / "pdbs"
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        pool.map(fetch, [str(target)] * 4)
    assert sorted(p.name for p in target.iterdir()) == ["a.txt", "b.txt"]
    assert sorted(p.name for p in target.parent.iterdir()) == ["pdbs"]  # no partial sibling left


def test_an_interrupted_fetch_leaves_nothing_and_a_finished_one_is_not_repeated(tmp_path):
    target, calls = tmp_path / "pdbs", []

    def broken(tmp):
        (tmp / "a.txt").write_text("a")
        raise OSError("connection lost")

    with pytest.raises(OSError, match="connection lost"):
        fetch_dir(target, broken)
    assert list(tmp_path.iterdir()) == []  # neither the target (it would pass for complete) nor a partial copy
    fetch_dir(target, lambda tmp: (calls.append(1), slow_fill(tmp)))
    fetch_dir(target, lambda tmp: calls.append(2))
    assert calls == [1]
    assert (target / "b.txt").read_text() == "b"


def test_quickstart_datasets_builds_once_then_returns_the_config(tmp_path, monkeypatch):
    """The subset is built by the build script's ``run`` if missing, into the builds root; then only returned."""
    pytest.importorskip("h5py")
    from md_dataloaders.sources.replixdb import build

    calls = []

    def fake_main(argv):
        calls.append(argv)
        out = Path(argv[3]) / quickstart.QUICKSTART_NAME
        out.mkdir(parents=True)
        (out / "simulations.json").write_text("{}")

    monkeypatch.setattr(build, "main", fake_main)
    monkeypatch.setenv("MD_DATALOADERS_ROOT", str(tmp_path))
    name = "replixdb-remd-small-burn0p1-tilt8-max2res-frames"
    assert quickstart.quickstart_datasets() == {name: {"source": "replixdb", "batch_size": 256, "num_streams": 8}}
    work = tmp_path / "builds" / f".{name}.work"
    assert calls == [
        ["run", build.HUB_ROOT, "small", str(tmp_path / "builds"), "--max-residues", "2"]
        + ["--work", str(work), "--keep-downloads", str(work / "downloads"), "--workers", "4"]
    ]
    assert quickstart.quickstart_datasets(batch_size=64, num_streams=4)[name]["batch_size"] == 64
    assert len(calls) == 1  # already there
    elsewhere = quickstart.quickstart_datasets(root=tmp_path / "other")
    assert elsewhere[name]["root"] == tmp_path / "other"
    assert len(calls) == 2

    def failing_main(argv):
        raise SystemExit("no simulations")

    monkeypatch.setattr(build, "main", failing_main)
    with pytest.raises(RuntimeError, match="no simulations"):
        quickstart.quickstart_datasets(root=tmp_path / "third")
