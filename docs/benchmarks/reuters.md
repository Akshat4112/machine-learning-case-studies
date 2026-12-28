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
