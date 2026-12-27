# Supported reproducible environments

The modernized educational cases use a pinned Linux x86_64 CPU environment
with Python 3.11 or 3.12. The complete **Python 3.12** core and optional neural
locks were installed in clean environments during the foundation update. Python
3.11 locks are resolved separately and are covered by CI; do not infer verified
macOS, Windows, Apple Silicon or GPU support from these locks. TensorFlow CPU
has platform-specific wheel availability. For these other platforms, validate a
separate lock before claiming reproducibility.

## Core (CPU, no framework or dataset download required for smoke tests)

From the repository root:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes -r requirements/core-py312-linux.txt
python -m unittest discover -s tests -v
python scripts/run_notebooks.py --group core
```

Use `requirements/core-py311-linux.txt` with Python 3.11. The `.in` files
list direct pinned dependencies; the generated `.txt` files include exact
transitive versions and hashes. The local Jupyter kernel runs the same Python
interpreter as the runner. Kernel startup and cell execution errors fail the run.
No external model weights or datasets are fetched by the smoke runner.

## Optional neural stage

Use a separate environment because the neural stack is large:

```sh
python3.12 -m venv .venv-neural
. .venv-neural/bin/activate
python -m pip install --require-hashes -r requirements/neural-py312-linux.txt
python -c 'import tensorflow, keras; print(tensorflow.__version__, keras.__version__)'
python -m unittest discover -s tests -v
# After a modernized neural notebook has opted in via its metadata:
python scripts/run_notebooks.py --group neural
```

TensorFlow CPU 2.17.1 and Keras 3.6.0 are the neural dependencies. A separate
Python 3.11 lock is also provided for optional use but neural CI currently tests
3.12. This setup does not validate any model accuracy or training benchmark.

## Run a selected case

```sh
python scripts/run_notebooks.py --notebook '09. NumPy Implementation of Recurrent Neural Network Forward Pass.ipynb'
```

Modern notebooks opt in to CI with metadata `ml_case_studies.smoke` equal to
`core` (minimal environment) or `neural` (neural environment). The runner sets
`ML_CASE_MODE=smoke`, performs actual notebook execution with NBClient, and
writes executed notebooks into ignored `artifacts/notebooks/` without changing
source notebooks. Failures are not suppressed; the legacy notebooks are not
silently treated as passing. CI prints a clear notice until a neural notebook
opts in. A selected real-data workflow is opt-in only:

```sh
python scripts/run_notebooks.py --notebook '<modernized notebook>.ipynb' --mode benchmark --timeout 1200
```

This is not a blanket authorization to download or redistribute input data.
Read the case-specific data instructions and rights information before running
real experiments. Heavyweight training and held-out benchmarks are not CI jobs.

## Regenerate a lock (maintainers)

Run `uv pip compile --python-version 3.12 --generate-hashes requirements/core.in
-o requirements/core-py312-linux.txt` as one command; similarly compile neural.in
and the Python 3.11 locks. Verify a clean install, `pip check`, unit tests and
notebook execution on the targeted platform before accepting lock changes.
