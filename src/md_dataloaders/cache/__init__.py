"""A build's preprocessing cache: what is static per chain, computed once from the release's PDBs.

:mod:`.store` is the files (one npz per :class:`.store.CacheType`, with its header) and knows nothing of what a type
holds. The types are declared where they are computed: :mod:`md_dataloaders.encodings`,
:mod:`md_dataloaders.permutations` and :mod:`md_dataloaders.energy`. :mod:`.topology` loads the types computed from a
topology into a :class:`.topology.BuildTopology`; ``python -m md_dataloaders.cache`` fills a build's cache.
"""
