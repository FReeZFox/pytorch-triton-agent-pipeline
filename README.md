# PyTorch + Triton Matrix Multiplication (Agent Pipeline)

This repository contains a small matrix-multiplication operator implemented in:
- `src/ops/matmul.py` — PyTorch reference implementation (`pytorch_matmul`)
- `src/ops/matmul_triton.py` — Triton GPU kernel implementation (`triton_matmul`)

Tests live in `tests/test_matmul.py` and are driven by `tests/manifest.json`.

## Dependency files

- `requirements.txt` — local/CPU test dependencies (PyTorch + pytest + pytest-cov). Pinned versions were selected by compatibility analysis of the project imports and test needs; they were **not** verified by running installs in this session.
- `requirements-gpu.txt` — GPU test dependencies for running the Triton tests (adds `triton`, keeps torch/pytest/pytest-cov). Pinned versions were selected by compatibility analysis (PyTorch 2.4.x pairs with Triton 3.0.x); they were **not** verified by running installs in this session.

> Note: The Triton implementation requires a CUDA-capable GPU and a compatible CUDA-enabled PyTorch build. CPU-only environments can still run the CPU/PyTorch tests; GPU/Triton tests are skipped automatically when Triton or CUDA is unavailable.

## Install (local / CPU)

Create and activate a virtual environment, then install:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Run CPU tests (local)

Runs the PyTorch reference tests. Triton/GPU tests will be skipped when CUDA/Triton is not available.

```bash
pytest -q
```

Optional coverage run (CPU scope):

```bash
pytest --cov=src --cov-report=term-missing -q
```

## Run GPU tests (Google Colab)

1. Open a Colab notebook and enable a GPU runtime: **Runtime → Change runtime type → GPU**.
2. Upload/clone this project into the Colab session and `cd` into the project root.
3. Install GPU dependencies (Colab often has PyTorch preinstalled; installing from `requirements-gpu.txt` ensures `triton`/`pytest`/`pytest-cov` are present. If Colab's preinstalled torch conflicts, install in a clean venv or adjust the torch build to match the Colab CUDA runtime):

```bash
pip install -r requirements-gpu.txt
```

4. Run the tests (GPU tests will execute when Triton + CUDA are available):

```bash
pytest -q
```

Optional coverage run (GPU):

```bash
pytest --cov=src --cov-report=term-missing --cov-report=xml:coverage_gpu.xml -q
```

## Notes

- Source code under `src/` and tests under `tests/` are not modified by this environment setup.
- No Dockerfile or Triton Inference Server configuration is included.
