# PROJECT.md — Polyagent Inference

> Product scope and prerequisites: [README.md](README.md)
> Governance: [base guide](AGENTS.md) and the [project rule](.claude/rules/project/polyagent-inference.md). Clients that do not load `.claude/rules/project/` should read the project rule directly.
> Commands: [REFERENCE.md](REFERENCE.md)

## Overview

Version: [project.version in pyproject.toml](pyproject.toml).

The repository is an initial skeleton. The service design is not written yet.

## Layout

- `src/polyagent_inference/`: the Python package. It holds only `__version__`.
- `tests/`: the package test and the base lock test.
- `.devcontainer/`: the development container from the base, with product names.
- `scripts/update_devcontainer_base.py` and `devcontainer-base.lock.json`: the base pin. See [DEVCONTAINER-BASE.md](DEVCONTAINER-BASE.md).

## Distribution

- **GitHub** (origin): `mememade-github/polyagent-inference`
- **Attribution**: [README.md § License & attribution](README.md#license--attribution)
