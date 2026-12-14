"""One index of simulation configurations for every source, so ``simulation_cfg_idx`` means the same in any build.

A configuration is everything about how a trajectory was simulated besides the system (force field, solvent model,
thermostat, ...). A build's ``simulations.json`` names each simulation's configuration, and the enrich hook
(:mod:`md_dataloaders.sources.simulations`) adds its index here to each sample as ``simulation_cfg_idx`` (int16),
looked up by ``simulation_id``. Append only: an entry's index is fixed once a build has used it.
"""

SIMULATION_CFGS = (
    "manypeptides",  # ManyPeptidesMD: OpenMM amber14-all.xml + implicit/obc1.xml, Langevin 310 K
    "replixdb-ff14sbonlysc-short",  # ReplixDB, index.csv forcefield ff14sbonlysc, systems of up to 24 residues
    "replixdb-gb99dms-short",  # ReplixDB, index.csv forcefield gb99dms, up to 24 residues
    "replixdb-ff14sbonlysc-long",  # ReplixDB ff14sbonlysc, long protocol: over 24 residues, 2x the run, frames half as often
    "replixdb-gb99dms-long",  # ReplixDB gb99dms, long protocol
)

# Each configuration's potential as replix recreates it (md_dataloaders.energy): the replix force field and whether its
# runs carried replix's chirality and omega restraints (replix's default flat-bottom widths and spring constants). A
# two-chain system adds the flat-bottom COM restraint at its simulation's com_r0_nm with spring constant COM_K.
ENERGY_CFGS = {
    "manypeptides": ("ff14sb-obc1", False),
    "replixdb-ff14sbonlysc-short": ("ff14sbonlysc", True),
    "replixdb-gb99dms-short": ("gb99dms", True),
    "replixdb-ff14sbonlysc-long": ("ff14sbonlysc", True),  # the long protocol changes the trajectory, not the potential
    "replixdb-gb99dms-long": ("gb99dms", True),
}
COM_K = 1000.0  # kJ/mol/nm^2, replix build.add_com_restraint's default


def simulation_cfg_idx(name: str) -> int:
    """The index of simulation configuration ``name`` in :data:`SIMULATION_CFGS`.

    Raises:
        KeyError: It is not there (append it).
    """
    if name not in SIMULATION_CFGS:
        raise KeyError(
            f"simulation configuration {name!r} is not in {SIMULATION_CFGS} (md_dataloaders.simulation_cfgs)"
        )
    return SIMULATION_CFGS.index(name)
