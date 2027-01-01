# Regression and vision study reproducibility

This update retains the original notebook paths for links and replaces stale implementations with tested, reusable code. See [the recorded result manifest](vision-regression-results.json) for source-file SHA-256, versions, split and data hashes, counts, and metrics. The source hashes identify the exact implementation tested even if GitHub later squash-merges the PR. No raw image data or trained model weights are committed.

## Run from the repository root

Use the supported core or neural environment coordinated in issues #7 and #19 (Python 3.11/3.12; local verification used 3.12.16; NumPy 1.26.4, scikit-learn 1.5.2, Keras 3.6.0 and TensorFlow CPU 2.17.1). Install the repository's pinned dependency manifests once the shared environment PR is merged. The neural cases additionally require the optional TensorFlow CPU stack. For the vision notebook cache and constrained CPU tests:

```sh
export KERAS_BACKEND=tensorflow
export KERAS_HOME="$PWD/artifacts/keras"
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
export CUDA_VISIBLE_DEVICES=-1 MPLBACKEND=Agg
export ML_CASE_MODE=smoke
python -m unittest discover -s tests -p 'test_vision_regression.py' -v
```

Run the notebooks in the installed environment, from the repository root. CI can execute the tagged smoke notebooks with NBClient:

```python
import nbformat
from nbclient import NotebookClient
from pathlib import Path

path = Path('04. MNIST Digit Classification.ipynb')
notebook = nbformat.read(path, as_version=4)
NotebookClient(notebook, timeout=600, kernel_name='python3',
               resources={'metadata': {'path': str(Path.cwd())}}).execute()
```

Do not commit notebook outputs or data/weight artifacts. In a sandbox that blocks Jupyter's local kernel sockets, the code cells can be tested sequentially in one Python namespace; that is an in-process cell execution, not a hosted notebook-run result. NBClient execution remains the authoritative CI gate.

## Cases and data

| Study | Source and policy | Evaluation |
|---|---|---|
| `03. Boston House Price Prediction.ipynb` (legacy path, new synthetic regression) | Deterministic `sklearn.datasets.make_regression`; no external data, no actual housing prices. The earlier Boston Housing data were deprecated by scikit-learn due to ethical problems ([dataset notice](https://scikit-learn.org/1.0/modules/generated/sklearn.datasets.load_boston.html)). | 640 development / 160 held-out observations; train-only fivefold CV scaling & alpha selection; median baseline; MAE and RMSE in arbitrary units. |
| `04. MNIST Digit Classification.ipynb` | [Keras MNIST](https://keras.io/api/datasets/mnist/), Yann LeCun and Corinna Cortes, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/); data are loaded through Keras only in explicit full mode. The tested canonical archive hash is in the manifest. No alternate Kaggle CSVs or data redistribution. | 48,000 train / 12,000 validation from the official training pool; 10,000 official held-out images; validation-loss-selected CNN checkpoint; training-only majority baseline; accuracy, macro-F1, cross-entropy and confusion matrix; retain any row-level error analysis outside tracked release inputs. |
| `23. MiniVGGNet from Scratch on CIFAR-10 with BN.ipynb` | [CIFAR-10 provider](https://cave.cs.toronto.edu/kriz/cifar.html), Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images* (2009), [verified official binary ingestion protocol](cifar10-benchmark.md). Provider requests citation; blanket redistribution rights for images have not been independently established. No dataset or image copies bundled. | In smoke: generated ten-pattern images (96 train / 24 validation / 40 independent held-out), not CIFAR-10. In full: 40,000 train / 10,000 validation from official training pool, 10,000 official held-out; the same fixed protocol and class-level metrics as MNIST. The architecture diagram is an original implementation-derived drawing. |

Both vision notebooks default to `smoke`, which performs one epoch using generated ten-class pattern fixtures and verifies model, split, checkpoint selection and metrics. Full MNIST mode uses `ML_CASE_MODE=full`, downloads through the checksum-verifying Keras loader if not cached, and trains up to eight epochs. Full CIFAR notebook mode requires an independently confirmed permitted use and explicit `ML_CASE_CIFAR10_TERMS_ACK=yes`, `ML_CASE_CIFAR10_ARCHIVE` (the hash-verified official binary archive), and `ML_CASE_MODE=full`; do not set the flag without reviewing the source terms. Choose a predeclared 3- or 40-epoch budget via `ML_CASE_CIFAR10_EPOCHS` before training. The notebook and benchmark CLI use the binary format rather than the historical Keras Python archive path. A failed download or rights gate is surfaced, not silently replaced with synthetic data.

## Actual validation evidence (2026-12-27)

- Core: 5 tests passed; the 3 neural-only tests were skipped (optional framework absent by design).
- Neural CPU: all 8 tests passed, including shape/parameter checks (MNIST 105,866; MiniVGGNet 2,170,474), one training epoch per synthetic case, split checks and validation history.
- All three notebook code-cell sequences executed from start to finish in their pinned environments. Notebook files passed nbformat validation. Local NBClient kernel launch was blocked by the executor's ZeroMQ/loopback permissions; no successful Jupyter-kernel run is claimed. The code-cell run and tests actually executed.
- Synthetic regression: seed 42, evaluation on 160 generated held-out observations. Median baseline MAE 101.461 / RMSE 125.227; Ridge MAE 17.064 / RMSE 22.063 (simulated units). Fivefold validation selected alpha 0.01. This is a pipeline example, not a housing benchmark.
- **MNIST full:** seed 42; eight epochs, validation-loss-selected epoch 7; separate official held-out inference on all 10,000 images. CNN accuracy **98.99%**, macro-F1 **0.98986**, cross-entropy **0.03286**; train-majority baseline accuracy **11.35%**, macro-F1 **0.02039**. Model size 105,866 parameters. Recorded elapsed time about 42 seconds for loading, training and metric computation on the local Linux CPU runner; wall-time is environment-specific. See manifest for actual per-class support, confusion counts and validation history. The owner-approved aggregate-only update removes the original row-level error records without changing any other receipt fields; no original image or held-out row data is copied. This is one run, not a multi-seed or external comparative benchmark.
- **CIFAR-10 full (28 December 2026):** actual seed-42, predeclared three-epoch CPU-budgeted run; 40,000 training / 10,000 development / 10,000 official test images; epoch 3 selected by minimum validation loss. Held-out accuracy **65.95%**, macro-F1 **0.659509**, cross-entropy **0.954799**, majority baseline 10.00%. Exact pixel overlap across partitions was zero; near-duplicates not audited. Total elapsed 525.1 s. The [verified binary protocol and aggregate receipt](cifar10-benchmark.md) document source, limitations and reproducibility. No 40-epoch or convergence result is claimed.

The original historical train/validation outputs are not current benchmark evidence. Test-set data are not used in development fitting/checkpoint selection; subsequent model changes require a new frozen protocol rather than tuning against these results. These educational studies are not intended for deployment or real-world decisions.
