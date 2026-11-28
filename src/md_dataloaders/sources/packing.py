"""Packing a release into a build: what every source's build script shares.

A source's ``build.py`` describes its release as a :class:`Packing` (how to plan it, how to read one of its files) and
hands it to :func:`main`; everything else is here. The steps, each resumable::

    plan      read the release's headers and write WORK/plan.json: the simulations with their sample counts, the
              shard count B, the samples per shard K = N // B and the N mod B samples dropped (at random positions)
    scatter   one task of the plan: read its files and append every kept sample to its bucket's files in WORK
    pack      per bucket: load it, shuffle it, write OUT/BBBBB.npz (the shard format: md_dataloaders.format)
    finalize  write OUT/manifest.csv, OUT/plan.json and OUT/simulations.json (md_dataloaders.sources.simulations)
    check     compare random samples of the shards with the release, exactly
    run       all of the above into DST/<dataset name>, the tasks in a pool of processes

Samples are spread evenly over the buckets: sample ``i`` of simulation ``s`` has position ``offset_s + perm_s(i)``
(``offset_s``: the samples before ``s`` in plan order, ``perm_s`` seeded by ``(seed, s)``), and a kept position's rank
among the kept positions, modulo ``B``, is its bucket. So a simulation is spread over all buckets, every bucket gets
exactly ``K`` and each is then shuffled. The build is deterministic (:data:`SEED`) whatever the task split: a bucket
is sorted before its shuffle, and ``np.savez`` writes fixed zip timestamps, so a rebuild is byte-identical.

A release is a local directory or ``hf://datasets/<org>/<repo>``. From the Hub the plan pins the commit, and a file
is downloaded when a task needs it and deleted after, unless ``--keep-downloads DIR`` keeps the release's files there
(a rerun then downloads nothing).
"""

import argparse
import csv
import fcntl
import functools
import hashlib
import json
import math
import multiprocessing
import shutil
import sys
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np

MAX_BUCKETS = 100_000  # BBBBB
HUB = "hf://datasets/"  # ROOT = hf://datasets/<org>/<repo>: read the release from the Hub, never copying it whole
SEED = 42  # fixed for every build (no option): recorded in plan.json and build_params, so part of build_id
# The build's random streams, each keyed [SEED, tag, ...]. Tags start at 1: default_rng ignores trailing zeros
# (up to 4 words), so a 0 tag could collide with a shorter key. A source's own streams take tags from FIRST_FREE_TAG.
POSITION_TAG, BUCKET_TAG, DROP_TAG, FIRST_FREE_TAG = 1, 2, 3, 4
# Plan keys that do not change the output (where the release was read from, how the work was split): not in build_id
NOT_IN_BUILD_ID = ("root", "revision", "download_dir", "n_tasks", "build_id")


def no_constants(plan: dict) -> dict[str, np.ndarray]:
    """A :class:`Packing` without constant fields."""
    return {}


@dataclass(frozen=True)
class Packing:
    """A source's release, as the steps need it. Every callable is a module-level function (the tasks are pickled).

    Args:
        source: The source's name in :data:`md_dataloaders.sources.SOURCES`.
        meta: The record scatter writes per sample: ``fields`` and ``n_atoms``.
        fields: The per-sample fields of a shard, in its order.
        order: ``np.lexsort`` keys (the last is the primary) of a bucket's canonical order before its shuffle.
        build_params: The plan keys stored in every shard as ``build_params``: the settings that define the samples.
        file_key: The key of a plan simulation that names its file in the release.
        add_plan_args: Adds the source's ``plan`` arguments to a parser: its positionals (the release root first)
            and options.
        plan: ``(args) -> dict``: the source's part of the plan. ``root`` and ``revision``, its settings, and
            ``simulations``: one dict per simulation with ``simulation_id``, ``file_key``, ``n_atoms``, ``samples``
            and ``atoms``, in plan order. An optional ``note`` is printed with the summary and not stored.
        read: ``(plan, local file, its simulations) -> (simulation, positions (n, atoms, 3), meta (n,))`` for each
            of the file's simulations: its kept samples, in a fixed order.
        simulations: ``(plan) -> dict``: ``simulations.json`` without its ``build_id``.
        check: ``(plan, samples)``: assert that each ``(shard, i, simulation, field values, x)`` drawn from the
            shards is the release's.
        dataset_name: ``(args) -> str``: the build's directory name.
        constants: ``(plan) -> dict``: arrays stored once per shard (constant fields and ``constant_fields``).
    """

    source: str
    meta: np.dtype
    fields: tuple[str, ...]
    order: tuple[str, ...]
    build_params: tuple[str, ...]
    file_key: str
    add_plan_args: Callable[[argparse.ArgumentParser], None]
    plan: Callable[[argparse.Namespace], dict]
    read: Callable[[dict, Path, list[dict]], Iterator[tuple[dict, np.ndarray, np.ndarray]]]
    simulations: Callable[[dict], dict]
    check: Callable[[dict, list[tuple]], None]
    dataset_name: Callable[[argparse.Namespace], str]
    constants: Callable[[dict], dict[str, np.ndarray]] = no_constants


# ================================================================ the release: local or on the Hub
def is_hub(root: str | Path) -> bool:
    """Whether ``root`` names a Hub dataset (``hf://datasets/<org>/<repo>``)."""
    return str(root).startswith(HUB)


def repo_of(root: str | Path) -> str:
    """The ``<org>/<repo>`` of a Hub root."""
    return str(root)[len(HUB) :].strip("/")


def download(root: str | Path, path: str, revision: str | None, dest: str | Path) -> Path:
    """A Hub file downloaded into ``dest`` (the repo's layout under it), or found there for that commit."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_of(root), path, repo_type="dataset", revision=revision, local_dir=dest))


def local_file(root: str | Path, path: str, revision: str | None, download_dir: str | None) -> Path | None:
    """``path`` of the release as a local file: in a local root, or downloaded to ``download_dir``.

    None for a Hub root without a download directory (read it with :func:`open_remote`).
    """
    if not is_hub(root):
        return Path(root) / path
    return download(root, path, revision, download_dir) if download_dir else None


def open_remote(root: str | Path, path: str, revision: str | None, block_size: int = 1 << 20) -> Any:
    """``path`` of a Hub release at ``revision`` as a binary file read in ranges (nothing is stored)."""
    from huggingface_hub import HfFileSystem

    return HfFileSystem().open(f"datasets/{repo_of(root)}@{revision}/{path}", "rb", block_size=block_size)


def hub_files(root: str, revision: str | None, path_in_repo: str) -> tuple[str, list[str]]:
    """The pinned commit of a Hub root at ``revision`` (default main) and every file under ``path_in_repo``."""
    from huggingface_hub import HfApi

    repo, api = repo_of(root), HfApi()
    commit = api.dataset_info(repo, revision=revision).sha  # pinned: scatter and check read this commit
    tree = api.list_repo_tree(repo, path_in_repo=path_in_repo, repo_type="dataset", revision=commit, recursive=True)
    return commit, [f.path for f in tree]


def local_files(plan: dict, paths: Sequence[str], dest: Path, ahead: int = 2) -> Iterator[tuple[str, Path]]:
    """``(path, local file)`` for each release file in order.

    From the Hub: downloaded ``ahead`` files in advance (threads), into the plan's ``download_dir`` and kept, or
    without one into ``dest`` and deleted once the caller is done with it, so only about ``ahead + 1`` are on disk.
    """
    if not is_hub(plan["root"]):
        for path in paths:
            yield path, Path(plan["root"]) / path
        return
    keep = plan.get("download_dir")

    def get(path: str) -> Path:
        return download(plan["root"], path, plan["revision"], keep or dest)

    it = iter(paths)
    with ThreadPoolExecutor(ahead) as ex:
        futs = deque((path, ex.submit(get, path)) for path in islice(it, ahead))
        while futs:
            path, fut = futs.popleft()
            futs.extend((n, ex.submit(get, n)) for n in islice(it, 1))
            f = fut.result()
            try:
                yield path, f
            finally:
                if not keep:
                    f.unlink(missing_ok=True)


# ================================================================ plan
def load_plan(work: str | Path) -> dict:
    """``WORK/plan.json``."""
    return json.loads((Path(work) / "plan.json").read_text())


def build_id(plan: dict) -> str:
    """Hash of what determines the output: the plan without where it was read from or how the work was split.

    So the same build from another machine, a local copy or the Hub, or another task count has the same id.
    """
    keep = {k: v for k, v in plan.items() if k not in NOT_IN_BUILD_ID}
    keep["simulations"] = [{k: v for k, v in s.items() if k != "task"} for s in plan["simulations"]]
    payload = json.dumps(keep, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha1(payload, usedforsecurity=False).hexdigest()[:16]


def build_params(packing: Packing, plan: dict) -> str:
    """The settings that define the samples, as the JSON string stored in every shard (all part of build_id)."""
    return json.dumps({k: plan[k] for k in packing.build_params}, sort_keys=True)


def sample_drops(n_total: int, n_drop: int, seed: int) -> list[int]:
    """``n_drop`` distinct positions in ``[0, n_total)``, sorted, without materialising a permutation of them all."""
    rng, drops = np.random.default_rng([seed, DROP_TAG]), set()
    while len(drops) < n_drop:
        drops.update(rng.integers(n_total, size=n_drop - len(drops)).tolist())
    return sorted(drops)


def plan(packing: Packing, a: argparse.Namespace) -> None:
    """Write ``WORK/plan.json``; on an existing WORK a no-op if the plan is identical, refused if anything differs."""
    work = Path(a.work)
    keep = str(Path(a.keep_downloads).resolve()) if a.keep_downloads else None
    if keep and not is_hub(a.root):
        sys.exit("--keep-downloads is for a Hub ROOT (a local ROOT is read in place)")
    a.keep_downloads = keep
    p = packing.plan(a)
    note = p.pop("note", "")
    sims, offset = p["simulations"], 0
    for s in sims:
        s["offset"] = offset
        offset += s["samples"]
    total, n_samples = sum(s["atoms"] for s in sims), offset
    n_buckets = max(1, math.ceil(total * 12 / (a.bucket_gb * 1e9)))
    if n_buckets > MAX_BUCKETS:
        sys.exit(f"{n_buckets} buckets > {MAX_BUCKETS}: raise --bucket-gb")
    k = n_samples // n_buckets
    if k == 0:
        sys.exit(f"{n_samples} samples < {n_buckets} buckets: raise --bucket-gb")
    cum = np.cumsum([s["atoms"] for s in sims])  # contiguous runs of simulations of about equal size per task
    for s, c in zip(sims, cum, strict=True):
        s["task"] = min(a.tasks - 1, int((c - 1) * a.tasks // total))
    p.update(
        download_dir=keep,
        seed=SEED,
        n_buckets=n_buckets,
        samples_per_shard=k,
        n_tasks=a.tasks,
        total_atoms=int(total),
        total_samples=n_samples,
        drop_positions=sample_drops(n_samples, n_samples - k * n_buckets, SEED),
    )
    p = json.loads(json.dumps(p))  # as it reads back
    p["build_id"] = build_id(p)
    if (work / "plan.json").exists():
        old = load_plan(work)
        if old != p:
            diff = [key for key in sorted(set(old) | set(p)) if old.get(key) != p.get(key)]
            sys.exit(
                f"{work}/plan.json differs from this plan in {diff}: its scatter/pack outputs are for the old "
                f"plan; use a new WORK or delete {work}"
            )
        print(f"{work}/plan.json: unchanged")
        return
    work.mkdir(parents=True, exist_ok=True)
    (work / "plan.json.tmp").write_text(json.dumps(p))
    (work / "plan.json.tmp").replace(work / "plan.json")
    print(
        f"plan: {len(sims)} simulations, {n_samples} samples, {total} atoms ({total * 12 / 1e9:.1f} GB), "
        f"{n_buckets} npz shards of {k} samples (~{total * 12 / 1e9 / n_buckets:.2f} GB of positions each), "
        f"{len(p['drop_positions'])} samples dropped, {a.tasks} scatter tasks{note}"
    )


# ================================================================ scatter
def bucket_of(plan: dict, s: dict, n: int) -> np.ndarray:
    """Bucket of each of simulation ``s``'s ``n`` samples (in the order ``read`` gives them), -1 if dropped."""
    drops = np.asarray(plan["drop_positions"], dtype=np.int64)
    pos = s["offset"] + np.random.default_rng([plan["seed"], POSITION_TAG, s["simulation_id"]]).permutation(n)
    if len(drops) == 0:
        return pos % plan["n_buckets"]
    below = np.searchsorted(drops, pos)  # drops before each position
    dropped = (below < len(drops)) & (drops[np.minimum(below, len(drops) - 1)] == pos)
    return np.where(dropped, -1, (pos - below) % plan["n_buckets"])


def scatter(packing: Packing, work: str | Path, task: int, flush_gb: float = 2.0) -> None:
    """Append every kept sample of the task's simulations to ``WORK/scatter/tIIII/bBBBBB.{pos,meta}``."""
    work = Path(work)
    p = load_plan(work)
    B = p["n_buckets"]
    final = work / "scatter" / f"t{task:04d}"
    if final.exists():
        print(f"task {task}: done")
        return
    tmp = final.with_suffix(".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    sims = [s for s in p["simulations"] if s["task"] == task]
    by_file: dict[str, list[dict]] = {}
    for s in sims:
        by_file.setdefault(s[packing.file_key], []).append(s)
    fetch = work / "fetch" / f"t{task:04d}"  # Hub plan: this task's files, a few at a time
    shutil.rmtree(fetch, ignore_errors=True)
    pos_buf, meta_buf, buffered = [[] for _ in range(B)], [[] for _ in range(B)], 0

    def flush() -> None:
        for b in range(B):
            if meta_buf[b]:
                with open(tmp / f"b{b:05d}.pos", "ab") as f:
                    for x in pos_buf[b]:
                        f.write(x.tobytes())
                with open(tmp / f"b{b:05d}.meta", "ab") as f:
                    for x in meta_buf[b]:
                        f.write(x.tobytes())
                pos_buf[b].clear()
                meta_buf[b].clear()

    t0, i = time.time(), 0
    for path, local in local_files(p, list(by_file), fetch):
        for s, pos, meta in packing.read(p, local, by_file[path]):
            i += 1
            assert len(meta) == s["samples"], (path, s["simulation_id"], len(meta), s["samples"])
            bucket = bucket_of(p, s, len(meta))
            order = np.argsort(bucket, kind="stable")
            bounds = np.searchsorted(bucket[order], np.arange(B + 1))  # bucket -1 (dropped) sorts before bounds[0]
            for b in np.flatnonzero(np.diff(bounds)):
                idx = order[bounds[b] : bounds[b + 1]]
                pos_buf[b].append(pos[idx])
                meta_buf[b].append(meta[idx])
            buffered += pos.nbytes
            if buffered > flush_gb * 1e9:
                flush()
                buffered = 0
            if i % 200 == 0 or i == len(sims):
                print(f"task {task}: {i}/{len(sims)} simulations, {time.time() - t0:.0f} s", flush=True)
    flush()
    shutil.rmtree(fetch, ignore_errors=True)
    tmp.replace(final)
    print(f"task {task}: {len(sims)} simulations in {time.time() - t0:.0f} s")


# ================================================================ pack
def pack_bucket(packing: Packing, p: dict, work: Path, out: Path, b: int, compress: bool) -> dict:
    """Write bucket ``b`` as ``OUT/BBBBB.npz``; its manifest row."""
    metas, poss = [], []
    for t in range(p["n_tasks"]):
        m = work / "scatter" / f"t{t:04d}" / f"b{b:05d}.meta"
        if m.exists():
            metas.append(np.fromfile(m, packing.meta))
            poss.append(np.fromfile(m.with_suffix(".pos"), np.float32).reshape(-1, 3))
    meta = np.concatenate(metas) if metas else np.empty(0, packing.meta)
    pos = np.concatenate(poss) if poss else np.empty((0, 3), np.float32)
    assert pos.shape[0] == meta["n_atoms"].sum()
    assert len(meta) == p["samples_per_shard"], (b, len(meta), p["samples_per_shard"])
    start = np.concatenate([[0], np.cumsum(meta["n_atoms"], dtype=np.int64)])
    # canonical order (independent of the scatter split), then the bucket's shuffle
    order = np.lexsort(tuple(meta[key] for key in packing.order))
    order = order[np.random.default_rng([p["seed"], BUCKET_TAG, b]).permutation(len(order))]
    meta, starts = meta[order], start[:-1][order]
    n = meta["n_atoms"].astype(np.int64)
    offs = np.concatenate([[0], np.cumsum(n)])
    idx = np.repeat(starts - offs[:-1], n) + np.arange(offs[-1])
    npz_shard = f"{b:05d}.npz"
    with open(out / f"{npz_shard}.tmp", "wb") as fh:
        (np.savez_compressed if compress else np.savez)(
            fh,
            positions=pos[idx],
            frame_offsets=offs,
            **{f: np.ascontiguousarray(meta[f]) for f in packing.fields},
            **packing.constants(p),
            build_id=np.array(p["build_id"]),
            build_params=np.array(build_params(packing, p)),
            shard_index=np.int64(b),
            num_shards=np.int64(p["n_buckets"]),
        )
    (out / f"{npz_shard}.tmp").replace(out / npz_shard)
    return dict(npz_shard=npz_shard, n_samples=len(meta), n_atoms=int(n.sum()), bytes=(out / npz_shard).stat().st_size)


def pack(
    packing: Packing,
    work: str | Path,
    out: str | Path,
    task: str = "0/1",
    compress: bool = False,
    cleanup: bool = False,
) -> None:
    """Pack buckets ``i, i + n, ...`` (``task``: ``"i/n"``), each under a lock, so overlapping runs are safe."""
    work, out = Path(work), Path(out)
    p = load_plan(work)
    missing = [t for t in range(p["n_tasks"]) if not (work / "scatter" / f"t{t:04d}").exists()]
    if missing:
        sys.exit(f"scatter tasks not done: {missing[:10]}{'...' if len(missing) > 10 else ''}")
    i, n = map(int, task.split("/"))
    done_dir = work / "pack_done"
    done_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    mine = range(i, p["n_buckets"], n)
    for c, b in enumerate(mine):
        marker = done_dir / f"b{b:05d}.json"
        with open(done_dir / f"b{b:05d}.lock", "w") as lock:  # another pack run may hold this bucket: wait for it
            fcntl.flock(lock, fcntl.LOCK_EX)  # released on exit, also on a crash
            if not marker.exists():
                files = pack_bucket(packing, p, work, out, b, compress)
                marker.with_suffix(".tmp").write_text(json.dumps(files))
                marker.with_suffix(".tmp").replace(marker)
            if cleanup:
                for t in range(p["n_tasks"]):
                    for ext in ("pos", "meta"):
                        (work / "scatter" / f"t{t:04d}" / f"b{b:05d}.{ext}").unlink(missing_ok=True)
        print(f"pack {task}: {c + 1}/{len(mine)} buckets, {time.time() - t0:.0f} s", flush=True)


# ================================================================ finalize / check
def finalize(packing: Packing, work: str | Path, out: str | Path) -> None:
    """Write the build's ``manifest.csv``, ``plan.json`` and, last, ``simulations.json``: its presence marks a build."""
    work, out = Path(work), Path(out)
    p = load_plan(work)
    missing = [b for b in range(p["n_buckets"]) if not (work / "pack_done" / f"b{b:05d}.json").exists()]
    if missing:
        sys.exit(f"{len(missing)} buckets not packed, e.g. {missing[:10]}")
    files = [json.loads((work / "pack_done" / f"b{b:05d}.json").read_text()) for b in range(p["n_buckets"])]
    assert all(f["n_samples"] == p["samples_per_shard"] for f in files)
    samples, atoms = sum(f["n_samples"] for f in files), sum(f["n_atoms"] for f in files)
    assert samples == p["total_samples"] - len(p["drop_positions"]), (samples, p["total_samples"])
    with open(out / "manifest.csv.tmp", "w", newline="") as f:
        w = csv.DictWriter(f, ["npz_shard", "n_samples", "n_atoms", "bytes"])
        w.writeheader()
        w.writerows(files)
    (out / "manifest.csv.tmp").replace(out / "manifest.csv")
    shutil.copyfile(work / "plan.json", out / "plan.json.tmp")
    (out / "plan.json.tmp").replace(out / "plan.json")
    simulations = dict(build_id=p["build_id"], **packing.simulations(p))
    (out / "simulations.json.tmp").write_text(json.dumps(simulations))
    (out / "simulations.json.tmp").replace(out / "simulations.json")
    size = np.array([f["bytes"] for f in files]) / 1e9
    print(
        f"{len(files)} npz shards of {p['samples_per_shard']} samples ({np.median(size):.3f} GB median, "
        f"{size.min():.3f}-{size.max():.3f}), {samples} samples ({len(p['drop_positions'])} dropped), {atoms} atoms"
    )


def check(packing: Packing, work: str | Path, out: str | Path, n: int = 200, seed: int | None = None) -> None:
    """Compare ``n`` random samples of the shards with the release, exactly (seeded from the time unless ``seed``)."""
    work, out = Path(work), Path(out)
    p = load_plan(work)
    sims = {s["simulation_id"]: s for s in p["simulations"]}
    with open(out / "manifest.csv") as f:
        files = list(csv.DictReader(f))
    assert [f["npz_shard"] for f in files] == [f"{b:05d}.npz" for b in range(p["n_buckets"])]
    seed = seed if seed is not None else time.time_ns() % 2**32
    print(f"check: seed {seed}")
    rng = np.random.default_rng(seed)
    identity = (p["build_id"], build_params(packing, p))
    samples = []
    for _ in range(n):
        npz_shard = files[rng.integers(len(files))]["npz_shard"]
        with np.load(out / npz_shard) as z:
            o = z["frame_offsets"]
            assert len(o) == p["samples_per_shard"] + 1, npz_shard
            assert o[0] == 0, npz_shard
            assert o[-1] == len(z["positions"]), npz_shard
            assert (str(z["build_id"]), str(z["build_params"])) == identity, npz_shard
            assert (int(z["shard_index"]), int(z["num_shards"])) == (int(npz_shard[:5]), p["n_buckets"]), npz_shard
            for key, value in packing.constants(p).items():
                assert z[key].dtype == value.dtype, (npz_shard, key)
                assert np.array_equal(z[key], value), (npz_shard, key)
            i = rng.integers(len(o) - 1)
            x = z["positions"][o[i] : o[i + 1]].copy()  # a view would keep the whole shard's positions alive
            values = {field: z[field][i] for field in packing.fields}
        samples.append((npz_shard, i, sims[int(values["simulation_id"])], values, x))
    packing.check(p, samples)
    print(f"check: {n} random samples (seed {seed}) match the release exactly")


# ================================================================ run: every step
def _pack_and_clean(packing: Packing, work: Path, out: Path, task: str) -> None:
    pack(packing, work, out, task, cleanup=True)


def run(packing: Packing, a: argparse.Namespace) -> Path:
    """Build ``DST/<dataset name>`` in one call: plan, scatter and pack in ``--workers`` processes, finalize, check.

    Resumable: a rerun with the same arguments continues where the last stopped, and a finished build is left alone.
    The work directory (default ``DST/.<name>.work``) is removed at the end.
    """
    name = a.name or packing.dataset_name(a)
    out = Path(a.dst) / name
    if (out / "simulations.json").exists():
        print(f"{out}: already built")
        return out
    work = Path(a.work) if a.work else out.parent / f".{name}.work"
    if out.is_dir() and any(out.iterdir()) and not (work / "plan.json").exists():
        sys.exit(f"{out} is not empty and there is no {work} to resume from: move or delete it first")
    a.work, a.tasks = str(work), a.workers
    plan(packing, a)
    tasks = range(a.workers)
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(functools.partial(scatter, packing, work, flush_gb=a.flush_gb), tasks))
        list(pool.map(functools.partial(_pack_and_clean, packing, work, out), [f"{i}/{a.workers}" for i in tasks]))
    finalize(packing, work, out)
    check(packing, work, out, a.check_n)
    shutil.rmtree(work)
    if a.pdb_root:  # the preprocessing cache, which the first training run would otherwise fill
        from md_dataloaders.format.ragged_array import load_ragged_array_shards
        from md_dataloaders.sources import SOURCES, load_topology
        from md_dataloaders.sources.simulations import load_simulations

        shards = load_ragged_array_shards(out)
        load_topology(SOURCES[packing.source], shards, load_simulations(shards), a.pdb_root, workers=a.workers)
    print(f"{out}: built")
    return out


def main(packing: Packing, argv: Sequence[str] | None = None, description: str | None = None) -> None:
    """A source's build command line: ``plan``, ``scatter``, ``pack``, ``finalize``, ``check`` and ``run``."""
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for step in ("plan", "run"):
        q = sub.add_parser(step)
        packing.add_plan_args(q)
        if step == "plan":
            q.add_argument("work")
            q.add_argument("--tasks", type=int, default=8, help="scatter tasks")
        else:
            q.add_argument("dst", help="the directory holding the builds: the build goes to DST/<dataset name>")
            q.add_argument("--name", help="the build's directory name (default: the source's dataset name)")
            q.add_argument("--work", help="scratch space for one copy of what is kept (default: DST/.<name>.work)")
            q.add_argument("--workers", type=int, default=8, help="processes scattering and packing")
            q.add_argument("--flush-gb", type=float, default=2.0, help="positions each scatter task buffers")
            q.add_argument("--check-n", type=int, default=200, help="random samples compared with the release")
            q.add_argument(
                "--pdb-root",
                help="the release's root holding pdbs/ (downloaded there if missing): also fill the build's "
                "preprocessing cache (needs openmm); without it the first training run does",
            )
        q.add_argument(
            "--bucket-gb", type=float, default=0.25, help="positions per npz shard (pack holds about 2x in RAM)"
        )
        q.add_argument("--revision", help="Hub ROOT: branch/tag/commit (default main; the plan pins its commit)")
        q.add_argument("--jobs", type=int, default=16, help="workers reading the release's file headers")
        q.add_argument(
            "--keep-downloads",
            metavar="DIR",
            help="Hub ROOT: download the release's files here (the repo's layout) and keep them, so a rerun "
            "downloads nothing (default: each file is downloaded to WORK when needed and deleted after)",
        )
    q = sub.add_parser("scatter")
    q.add_argument("work")
    q.add_argument("--task", type=int, required=True)
    q.add_argument("--flush-gb", type=float, default=2.0, help="buffered positions before appending to buckets")
    q = sub.add_parser("pack")
    q.add_argument("work")
    q.add_argument("out")
    q.add_argument("--task", default="0/1", help="i/n: buckets i, i+n, ...")
    q.add_argument("--compress", action="store_true")
    q.add_argument("--cleanup", action="store_true", help="delete each bucket's scatter files once packed")
    for step in ("finalize", "check"):
        q = sub.add_parser(step)
        q.add_argument("work")
        q.add_argument("out")
        if step == "check":
            q.add_argument("--n", type=int, default=200)
            q.add_argument("--seed", type=int, help="default: from the time (printed)")
    a = ap.parse_args(argv)
    if a.step == "plan":
        plan(packing, a)
    elif a.step == "run":
        run(packing, a)
    elif a.step == "scatter":
        scatter(packing, a.work, a.task, a.flush_gb)
    elif a.step == "pack":
        pack(packing, a.work, a.out, a.task, a.compress, a.cleanup)
    elif a.step == "finalize":
        finalize(packing, a.work, a.out)
    else:
        check(packing, a.work, a.out, a.n, a.seed)
