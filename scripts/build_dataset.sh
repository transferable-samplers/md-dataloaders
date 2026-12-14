#!/usr/bin/env bash
# Pack one source's release into a build: shuffled, equal-size npz shards under $DST/<dataset name>/.
#
#   SOURCE=replixdb SET=small scripts/build_dataset.sh
#   SOURCE=replixdb SET=small MAX_RESIDUES=2 scripts/build_dataset.sh     # the quickstart subset
#   SOURCE=manypeptides scripts/build_dataset.sh
#
# The release is downloaded from the Hugging Face Hub into DOWNLOAD_DIR and kept there, so a rerun or another build of
# the same release downloads nothing; delete it yourself once done. A rerun continues where the last one stopped, and
# a finished build is left alone. Under Slurm: sbatch --wrap, or srun.
#
#   SOURCE          replixdb or manypeptides
#   DST             the directory holding the builds (default $MD_DATALOADERS_ROOT/builds)
#   WORKERS         processes (default 8); each holds about 2 GB
#   WORK            scratch space, about the size of the build (default $DST/.<dataset name>.work)
#   DOWNLOAD_DIR    where the release is downloaded and kept (default $MD_DATALOADERS_ROOT/releases/$SOURCE, which
#                   also holds its pdbs/)
#   SRC             the release: a Hub dataset (the default) or a local copy of it, read in place
#   PDB_ROOT        the release's root holding pdbs/: also fill the build's preprocessing cache (needs openmm)
#   PYTHON          the python to run (default python), with md-dataloaders[preprocessing] installed
#
# ReplixDB only (each is part of the dataset name; see docs/building-datasets.md):
#   SET             small, medium or large
#   BURN_IN         fraction of every replica's frames dropped from its start (default 0.1)
#   TILT            subsamples the hotter temperatures: the hottest keeps 1/TILT of its frames (default 8; 1: all; inf: the coldest
#                   rung only)
#   FORCEFIELD      only this force field (default both)
#   MAX_RESIDUES    only the systems of at most this many amino acids (default all)
set -euo pipefail
: "${SOURCE:?replixdb or manypeptides}"
: "${DST:=${MD_DATALOADERS_ROOT:?set DST or MD_DATALOADERS_ROOT}/builds}"

case "$SOURCE" in
replixdb)
    args=("${SRC:-hf://datasets/transferable-samplers/ReplixDB}" "${SET:?small, medium or large}" "$DST")
    args+=(--burn-in "${BURN_IN:-0.1}" --tilt "${TILT:-8}")
    [ -n "${FORCEFIELD:-}" ] && args+=(--forcefield "$FORCEFIELD")
    [ -n "${MAX_RESIDUES:-}" ] && args+=(--max-residues "$MAX_RESIDUES")
    ;;
manypeptides)
    args=("${SRC:-hf://datasets/transferable-samplers/many-peptides-md}" "$DST")
    ;;
*)
    echo "SOURCE=$SOURCE: not replixdb or manypeptides" >&2
    exit 1
    ;;
esac
args+=(--workers "${WORKERS:-8}")
[ -n "${WORK:-}" ] && args+=(--work "$WORK")
[ -n "${DOWNLOAD_DIR:-}" ] && args+=(--download-dir "$DOWNLOAD_DIR")
[ -n "${PDB_ROOT:-}" ] && args+=(--pdb-root "$PDB_ROOT")

exec "${PYTHON:-python}" -m "md_dataloaders.sources.$SOURCE.build" run "${args[@]}"
