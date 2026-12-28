# Reuters newswire reproducible topic classification

This study uses the Keras-encoded subset of Reuters-21578, **only for research**. Acknowledge **Reuters-21578 Distribution 1.0**, distributed by David D. Lewis, and Reuters Ltd.; see [original collection and copyright terms](https://daviddlewis.com/resources/testcollections/reuters21578/) and [Keras dataset documentation](https://keras.io/api/datasets/reuters/). Keras no longer packages the original preprocessing code. This is the seeded Keras partition, **not** the original ModApte benchmark, and does not establish equivalence to results using that protocol. Word IDs are opaque and supplied by Keras, not a vocabulary fitted here. No source data, token files, model weights or per-document predictions are distributed.

## Frozen protocol

- [Pinned Keras 3.6.0 loader](https://github.com/keras-team/keras/blob/v3.6.0/keras/src/datasets/reuters.py), [archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/reuters.npz), SHA-256 `d6586e694ee56d7a4e65172e12b3e987c03096cb01eab99753921ef915959916`.
- 11,228 encoded newswires, 46 integer classes (0–45). Default seed-113 random split yields 8,982 source training and 2,246 source test rows. Take stratified 20% validation from the source training pool with seed 42. A fixed token upper limit of 2³¹ avoids deriving a vocabulary bound from held-out text; remove reserved padding/start/unknown IDs, with no decoding.
- Exact-content contamination guard: keep every original test row. Exclude validation rows that match test token fingerprints; then exclude fitting rows matching retained validation or test. Use only token fingerprints, not held-out labels, for exclusion; preserve original row IDs and never move evaluation examples into fitting. Retain and count within-fold duplicates. This is not a near-duplicate detector. Record raw and final fold size, overlapping fingerprints before and after, duplicate rows and each split's content and label hash. A fold with no training example for a class fails.
- Fit majority dummy, TF-IDF/logistic regression (C ∈ {0.1, 1, 10}) and binary-presence MLP (hidden size ∈ {8, 32}, fixed ten-iteration budget). Fit vectorizers solely on the final fitting partition. Select candidates by validation macro F1, ties to smaller parameter, then score each frozen model once on the same untouched packaged test. Report unweighted macro F1 (all mapped labels), support-weighted F1, accuracy, per-class recall, class support, and confusion rows=true/columns=predicted in sorted class order. Preserve optimization warnings and do not infer convergence from a stopped iteration limit.
- Publish aggregate counts, metrics, source/split/environment digests, and top confusion pairs only. No scientific generalization beyond this fixed split; class imbalance and potential remaining near-duplicates limit conclusions.

## Reproduction

Use the activated repository's pinned neural CPU environment from the repository root. Start in a fresh isolated checkout (output is exclusive-create to prevent accidentally overwriting a completed receipt). After reviewing upstream research-only terms:

```bash
unset ML_CASE_MODE
export ML_CASE_STUDIES_DATA=keras ML_CASE_STUDIES_DATA_APPROVED=1
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=-1 KERAS_BACKEND=tensorflow
python -m unittest discover -s tests -p test_reuters_benchmark.py -v
python - <<'PY'
import json
from pathlib import Path
namespace = {"__name__": "__main__"}
for i, cell in enumerate(json.loads(Path("02. Reuters Newswire classification.ipynb").read_text())["cells"]):
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), f"reuters cell {i}", "exec"), namespace)
PY
```

The notebook writes its execution receipt to the ignored path `artifacts/text/reuters/keras-corpus.json`. The source cells remain output-free. The offline synthetic fixture remains available without downloading corpus data; synthetic scores are not Reuters results.

## Executed research benchmark — December 28, 2026

The pinned archive was downloaded locally and its SHA-256 verified before loading. The actual initial fitting/validation/test counts were 7,185 / 1,797 / 2,246. Preflight found 168 distinct exact-sequence hashes crossing fitting/validation, 204 crossing fitting/test, and 36 crossing validation/test. The predeclared exclusion removed 423 fitting and 38 validation rows, leaving **6,762 fitting / 1,759 validation / 2,246 untouched test**; all 46 integer labels remain in all folds. All three cross-fold exact fingerprint intersections are zero. Within-fold duplicate rows remain 275 / 21 / 32. See the [complete aggregate receipt](reuters-2026-12-28.json) for per-class attrition, support, split hashes, source hashes and full confusion matrices.

Every executable notebook source cell completed in order using the exact hash-locked Python 3.12 environment (NumPy 1.26.4, SciPy 1.17.1, scikit-learn 1.5.2, Keras 3.6.0, TensorFlow CPU 2.17.1); the local Jupyter kernel could not start because of socket permissions, so this is source-cell execution, not a local kernel-run claim. The executed local source commit and byte-identical GitHub source tree are recorded in the aggregate receipt. Notebook and model candidates were frozen before execution. Hosted notebook CI remains the separate offline kernel gate.

| Model | Validation selection | Validation macro F1 | Test accuracy | Test macro F1 | Test weighted F1 |
|---|---:|---:|---:|---:|---:|
| Majority | Most frequent class | 1.14% | 36.20% | 1.16% | 19.24% |
| TF-IDF + logistic regression | C=10 | 68.36% | 82.50% | 63.60% | 81.39% |
| Binary-presence MLP | 32 hidden units | 55.24% | 80.68% | 55.75% | 79.34% |

Every model evaluated all 2,246 packaged test documents exactly once after validation selection. The MLP reached its fixed 10-iteration cap without convergence for both candidates; this warning is retained. The highest-support test labels (integer IDs 3 and 4) have 813 and 474 documents. Logistic confused 32 true class-3 examples with class 4, and 17 in the opposite direction; 3 out of 46 labels have zero recall for that estimator. The MLP has zero recall for 4 labels. Consequently the macro F1 is substantially below the accuracy; accuracy alone would overstate minority-class performance. Independently recomputed accuracy and macro/weighted F1 from the 46-by-46 confusion matrices agree to 1e-12 for all three models on both validation and test. No test tuning, topic-name guessing, raw corpora, source documents, per-document predictions or model weights were published.
