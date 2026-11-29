"""replix energies and forces of training samples and held-out systems.

A simulation configuration's potential is a replix force field, with or without replix's chirality and omega
restraints (:data:`md_dataloaders.simulation_cfgs.ENERGY_CFGS`), plus for a two-chain system the flat-bottom COM
restraint at its simulation's ``com_r0_nm``. The System has no distance constraints: the X-H bond terms are in the
energy, so any conformation has one, not only a constrained one.

Parameters are per chain, in replix's table-builder form (``rx.table_parts``: per atom and per term, nothing per
pair, torsions already grouped), a type of the build's preprocessing cache like the others (``energy_<cfg>.npz``, one
row per chain, filled from the release's PDBs the first time it is asked for). A system's tables are its chains' joined
in the order a sample presents them, atom and term indices offset, plus the COM restraint (``rx.join_table_parts``),
then padded to the stream's spec (``rx.make_atom_tables``, numpy; :mod:`.params`).

The package does not evaluate anything: it hands replix what replix takes. A training stream made with
``energy_tables`` carries, per sample, the replix per-atom tables of its system (built in the loader's workers, numpy)
for one spec of the whole stream (``stream.energy_spec``: the padding's atom count, every other size the stream's
largest), so ``rx.make_energy_and_force_fn(spec)(rx.pair_tables(spec, batch["energy_tables"]), positions)`` evaluates
any batch
with one compilation;
the force field is in the tables, so ReplixDB's two configurations share it (ManyPeptidesMD's OBC1 cannot join them:
the stream refuses the mix). A held-out system carries its ``rx.TableParts`` for ``rx.make_spec`` /
``rx.make_atom_tables``. Positions are nm,
whatever the padding atoms hold (replix's force functions place them as ghosts); energies kJ/mol, forces kJ/mol/nm.
"""
