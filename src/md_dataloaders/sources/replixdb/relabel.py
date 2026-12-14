"""Rewrite a finished ReplixDB build's simulation configurations to the current names, in place.

Builds finalized before the configurations were named ``replixdb-<forcefield>-<protocol>`` (:func:`simulation_cfg`)
store the bare ``index.csv`` forcefield (``gb99dms``) in ``plan.json`` and ``simulations.json``, which loading refuses.
The frames do not change, so this rewrites those two files only (``simulations.json`` last: its presence marks a
build). Idempotent::

    python -m md_dataloaders.sources.replixdb.relabel BUILD_DIR
"""

import argparse
import json
from pathlib import Path

from md_dataloaders.sources.replixdb import FORCEFIELDS, cfg_forcefield, simulation_cfg


def forcefield_of(cfg: str) -> str:
    """The ``index.csv`` forcefield of a configuration under its old (bare forcefield) or current name.

    Raises:
        ValueError: ``cfg`` is neither.
    """
    return cfg if cfg in FORCEFIELDS else cfg_forcefield(cfg)


def relabel(build_dir: Path) -> int:
    """Rename every simulation's configuration in ``build_dir``; returns how many changed."""
    changed = 0
    renamed = {}
    for name, key in (("plan.json", "group"), ("simulations.json", "sequence")):
        path = build_dir / name
        meta = json.loads(path.read_text())
        for s in meta["simulations"]:
            new = simulation_cfg(forcefield_of(s["simulation_cfg"]), s[key])
            if renamed.setdefault(s["simulation_id"], new) != new:
                raise ValueError(f"simulation {s['simulation_id']}: plan.json and simulations.json disagree")
            changed += new != s["simulation_cfg"]
            s["simulation_cfg"] = new
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta))
        tmp.replace(path)
    return changed


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build_dir", type=Path)
    a = parser.parse_args(argv)
    print(f"{a.build_dir}: {relabel(a.build_dir)} configuration entries renamed")


if __name__ == "__main__":
    main()
