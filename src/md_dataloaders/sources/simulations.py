"""A build's ``simulations.json`` (every source writes one) and the enrich hook that adds it to each sample.

The build's ``finalize`` writes ``simulations.json`` next to the shards::

    {"build_id": ..., <source-specific record, e.g. ReplixDB's "release_versions", ManyPeptidesMD's "revision">,
     "simulations": [{"simulation_id": 0, "sequence": "AK", "simulation_cfg": "replixdb-gb99dms-short", "com_r0_nm": null}, ...]}

per simulation: its ``sequence`` (ReplixDB's index.csv system; in every source :data:`CHAIN_SEPARATOR` joins a
multi-chain system's chains and appears in no chain's name), its simulation
configuration (a name in :data:`md_dataloaders.simulation_cfgs.SIMULATION_CFGS`) and a dimer's centre-of-mass restraint
radius in nm (null for a monomer).

:class:`SimulationsMetadata` is a step-stream ``enrich`` hook (:class:`md_dataloaders.streams.step_stream.Enrich`):
called on a decoded sample, it adds ``sequence`` (str), ``seq_idx`` (int32, into ``sequences``) and the sample's
``attributes``, the conditions it was simulated under: ``temperature`` (float32, K, the decoded field), ``frame``
(int32, the decoded field: the frame's index in its simulation's trajectory), ``simulation_cfg_idx`` (int16, into ``SIMULATION_CFGS``), ``com_r0_nm`` (float32, the centre-of-mass restraint radius;
0 without one) and ``num_chains`` (int32), all but ``temperature`` looked up by ``simulation_id``. Transforms add to
``attributes`` what they draw (``box_fallback``, ``noise_scale``).
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from md_dataloaders.format.ragged_array import RaggedArrayShards
from md_dataloaders.simulation_cfgs import SIMULATION_CFGS, simulation_cfg_idx

SIMULATIONS_FILE = "simulations.json"
ENTRY = ("simulation_id", "sequence", "simulation_cfg", "com_r0_nm")  # the keys of every simulation
CHAIN_SEPARATOR = "_"  # joins a multi-chain system's chains in its sequence (``Ac-AAAKH-NH2_Ac-CDPDP-NHMe``)


@dataclass(frozen=True)
class SimulationsMetadata:
    """Build ``build_id``'s ``simulations.json``, and the enrich hook that adds it to samples.

    ``sequences`` (sorted, unique) and, indexed by ``simulation_id``: ``sim_to_seq`` (index into ``sequences``, ``-1``
    for an id not in the build), ``sim_to_cfg`` (index into ``SIMULATION_CFGS``) and ``com_r0`` (nm, NaN without a
    restraint).
    ``record``: the file's other top-level keys (the source's, e.g. ``release_versions``).
    """

    requires: ClassVar[tuple[str, ...]] = ("simulation_id", "temperature", "frame")  # the fields enriching a sample reads

    build_id: str
    sequences: tuple[str, ...]
    sim_to_seq: np.ndarray = field(compare=False, repr=False)
    sim_to_cfg: np.ndarray = field(compare=False, repr=False)
    com_r0: np.ndarray = field(compare=False, repr=False)
    record: dict[str, Any] = field(default_factory=dict)

    def seq_index(self, simulation_id: int) -> int:
        """Index into ``sequences`` of ``simulation_id``'s sequence.

        Raises:
            KeyError: The id is not in ``simulations.json``.
        """
        i = int(self.sim_to_seq[simulation_id]) if 0 <= simulation_id < len(self.sim_to_seq) else -1
        if i < 0:
            raise KeyError(f"simulation_id {simulation_id} is not in {SIMULATIONS_FILE} of build {self.build_id}")
        return i

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Add ``sequence``, ``seq_idx`` and ``attributes`` to a decoded sample, in place."""
        sid = int(sample["simulation_id"])
        seq_idx = self.seq_index(sid)
        sequence = self.sequences[seq_idx]
        com_r0 = self.com_r0[sid]
        sample["sequence"] = sequence
        sample["seq_idx"] = np.asarray(seq_idx, dtype=np.int32)
        sample["attributes"] = {
            "temperature": np.asarray(sample["temperature"], np.float32),
            "frame": np.asarray(sample["frame"], np.int32),
            "simulation_cfg_idx": np.asarray(self.sim_to_cfg[sid], dtype=np.int16),
            "com_r0_nm": np.asarray(0.0 if np.isnan(com_r0) else com_r0, np.float32),
            "num_chains": np.asarray(len(sequence.split(CHAIN_SEPARATOR)), np.int32),
        }
        return sample

    def fingerprint(self) -> dict[str, str]:
        """The simulation table, to record with the step and compare on resume."""
        payload = "|".join(
            [
                "\n".join(self.sequences),
                ",".join(map(str, self.sim_to_seq.tolist())),
                ",".join(SIMULATION_CFGS[c] if c >= 0 else "" for c in self.sim_to_cfg.tolist()),
                ",".join(map(repr, self.com_r0.tolist())),
            ]
        )
        return {"ragged_array_simulations": hashlib.sha1(payload.encode(), usedforsecurity=False).hexdigest()[:16]}


def load_simulations(shards: RaggedArrayShards) -> SimulationsMetadata:
    """The ``simulations.json`` next to ``shards``.

    Raises:
        FileNotFoundError: There is none (rerun the build's ``finalize``).
        ValueError: It belongs to another build, names a simulation twice, or an entry lacks one of :data:`ENTRY`.
        KeyError: A simulation configuration is not in ``SIMULATION_CFGS``.
    """
    path = Path(shards.paths[0]).parent / SIMULATIONS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: rerun the build's finalize step")
    meta = json.loads(path.read_text())
    if meta["build_id"] != shards.build_id:
        raise ValueError(f"{path} is from build {meta['build_id']}, the shards from {shards.build_id}")
    sims = {}
    for entry in meta["simulations"]:
        if missing := [k for k in ENTRY if k not in entry]:
            raise ValueError(f"{path}: simulation {entry.get('simulation_id')} has no {missing}")
        sid = int(entry["simulation_id"])
        if sid in sims:
            raise ValueError(f"{path} names simulation {sid} twice")
        sims[sid] = entry
    sequences = tuple(sorted({e["sequence"] for e in sims.values()}))
    index = {s: i for i, s in enumerate(sequences)}
    n = max(sims) + 1
    sim_to_seq, sim_to_cfg = np.full(n, -1, np.int32), np.full(n, -1, np.int16)
    com_r0 = np.full(n, np.nan, np.float64)
    for sid, e in sims.items():
        sim_to_seq[sid] = index[e["sequence"]]
        sim_to_cfg[sid] = simulation_cfg_idx(e["simulation_cfg"])
        if e["com_r0_nm"] is not None:
            com_r0[sid] = float(e["com_r0_nm"])
    record = {k: v for k, v in meta.items() if k not in ("build_id", "simulations")}
    return SimulationsMetadata(shards.build_id, sequences, sim_to_seq, sim_to_cfg, com_r0, record)
