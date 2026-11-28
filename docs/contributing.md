# Contributing Guide

Thank you for your interest in contributing!

We welcome bug reports, pull requests, and improvements of all kinds.

## Development Setup

Clone the repository and install in editable mode:

```bash
git clone https://github.com/transferable-samplers/md-dataloaders.git
cd md-dataloaders
uv venv .venv --python=3.12
source .venv/bin/activate
uv pip install -e '.[dev,test,energy]'
```

### Enable pre-commit hooks

```bash
pre-commit install
```

Hooks will now run automatically on every `git commit`. The pre-commit configuration enforces ruff formatting/linting.

## Running Tools Manually

**Format + lint (auto-fix):**

```bash
pre-commit run ruff --all-files
pre-commit run ruff-format --all-files
```

**Type checking (Pyrefly):**

```bash
pre-commit run pyrefly-check --all-files --hook-stage manual
```

**Run all pre-commit hooks on the entire repo:**

```bash
pre-commit run --all-files
```

## Running Tests

```bash
pytest
```

The tests build small synthetic datasets, so they need no downloads. Those of the energy tables need the `energy` extra.

## Adding a Source

A new source is one subpackage of `md_dataloaders/sources/` and one entry in `md_dataloaders.sources.SOURCES`. The subpackage provides:

- how to open one of its builds,
- how a system's name splits into chains, and where the PDBs of a build's systems are,
- a `build.py` describing its release to the shared packing steps (`md_dataloaders/sources/packing.py`).

The two existing sources (`replixdb`, `manypeptides`) are the reference. See [Design](design.md#sources) for how the rest of the library reads a source.
