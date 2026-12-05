# PyTorch + Triton Matrix Multiplication (Agent Pipeline)

This repository contains a small matrix-multiplication operator:

- `src/ops/matmul.py` — PyTorch reference implementation (`pytorch_matmul`).
- `src/ops/matmul_triton.py` — Triton GPU kernel implementation (`triton_matmul`).

Tests live in `tests/test_matmul.py` and are described by `tests/manifest.json`.
The manifest declares `torch`, `pytest`, `triton` as dependencies and
`gpu_required: true`.

Because the Triton kernel needs a CUDA device, the suite is split into:

- **CPU tests** — the PyTorch reference implementation; run anywhere with `torch`.
- **GPU tests** — the Triton kernel; run only when Triton and CUDA are available,
  otherwise they are skipped automatically. A skipped GPU test does **not** mean
  the Triton kernel was validated.

## Dependency files

| File | Purpose | Contents |
| --- | --- | --- |
| `requirements.txt` | Local / CPU testing (no Triton, no CUDA) | `torch`, `pytest`, `pytest-cov` |
| `requirements-gpu.txt` | GPU testing with Triton on CUDA | `torch`, `triton`, `pytest`, `pytest-cov` |

Current pins:

- `requirements.txt`: `torch==2.7.1`, `pytest==8.4.2`, `pytest-cov==7.1.0`
- `requirements-gpu.txt`: `torch==2.7.1`, `triton==3.3.1`, `pytest==8.4.2`, `pytest-cov==7.1.0`

### Version selection basis

- `torch==2.7.1` publishes wheels for Python 3.9–3.13. On Linux x86_64 it is
  matched with `triton==3.3.1`, so the GPU file pins the two together instead of
  choosing a Triton version independently.
- `pytest==8.4.2` and `pytest-cov==7.1.0` support Python 3.9–3.14 and match the
  versions recorded in the GPU run log (`logs/last_run_gpu.log`).
- Triton wheels are distributed for Linux x86_64; run GPU tests on Linux/Colab.
  Windows is not covered by these GPU pins.

These pins were chosen from published package metadata and the project's run
logs. They were **not** validated by running a fresh `pip install` in this
session. Python 3.9+ is required; the GPU run log was produced on Python 3.13.

## Install local (CPU) dependencies

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

For a CPU-only PyTorch wheel (avoids pulling CUDA libraries):

```bash
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Run CPU tests (local)

Runs the PyTorch reference tests; Triton/GPU tests are skipped when Triton or
CUDA is unavailable.

```bash
pytest -q tests/test_matmul.py
```

Optional coverage run (CPU scope):

```bash
pytest --cov=src --cov-report=term-missing -q
```

## Run GPU tests (Google Colab)

1. Open a Colab notebook and enable a GPU runtime:
   **Runtime → Change runtime type → GPU**.
2. Clone/upload this project into the Colab session and `cd` into the project root.
3. Install the GPU dependencies:

   ```bash
   pip install -r requirements-gpu.txt
   ```

4. Run the tests (GPU tests execute when Triton + CUDA are available):

   ```bash
   pytest -q tests/test_matmul.py
   ```

   Optional coverage run (GPU):

   ```bash
   pytest --cov=src --cov-report=term-missing --cov-report=xml:coverage_gpu.xml -q
   ```

If Colab's preinstalled PyTorch/Triton pair differs from the pins, either install
the pinned `torch==2.7.1` / `triton==3.3.1` pair as above or consistently use
Colab's matching pair instead of mixing versions.

## Notes

- Source code under `src/` and tests under `tests/` are not modified by this
  environment setup.
- No Dockerfile and no Triton Inference Server configuration are included.
