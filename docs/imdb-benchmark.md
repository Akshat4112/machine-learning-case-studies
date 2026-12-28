# Official IMDB sentiment benchmark — 2026-12-28

The official Keras-packaged IMDB integer-token archive was retrieved locally for research, verified against the SHA-256 pinned by Keras v3.6.0 (`69664113be75683a8fe16e3ed0ab59fda8886cb3cd7ada244f7d9544e4676b9f`), and used without distributing any review text, encoded archive, word-index dictionary, or weights. Cite Maas et al. (2011), *Learning Word Vectors for Sentiment Analysis*, [original research dataset](https://ai.stanford.edu/~amaas/data/sentiment/). See [Keras distribution](https://keras.io/api/datasets/imdb/) and [data provenance](asset-provenance.md). A research use statement is not a blanket redistribution license.

## Full corpus verification

Both classical benchmark runs executed all code cells in notebook 01 in order on the hash-locked Linux x86_64 Python 3.12.16 environment (NumPy 1.26.4, scikit-learn 1.5.2, Keras 3.6.0, TensorFlow CPU 2.17.1). Local Jupyter network/socket permissions prevented kernel startup; direct sequential source-cell execution completed without an exception. Hosted notebook CI performs the separate offline Jupyter-kernel check. Error examples (first five mismatched ordinal IDs per model) are preserved in local ignored receipts but not published; aggregate confusion counts can be independently re-computed from the JSON below.

The original supplied training pool contained 25,000 reviews, stratified 20% internal validation (seed 42) after the provided Keras shuffling (seed 113). The token cap at load is fixed (`2**31`) rather than inferred using the combined train/test data. Model vocabularies and IDF are fitted on train only; upstream token IDs are not claimed as our own tokenizer. Official heldout remains the same 25,000 reviews (12,500/class) for both runs.

**Canonical diagnostic:** ID disjointness alone did not establish exact content independence. The canonical fixed split had 30 shared unique sequences across train/validation (31 rows each), 105 across train/test (105 rows each), and 18 across validation/test. These are counts of identical opaque encoded-token sequences, not raw text. Do not interpret the first result as a leakage-free benchmark.

**Exact-sequence-screened repeat:** Before fitting the second run, freeze the protocol: preserve every official test row; remove validation rows whose exact opaque sequence equals a test sequence, then remove training rows equal to any test or retained validation sequence. The screen makes no use of target labels, model outcomes or scores. Counts become 19,864 train (9,900 negative / 9,964 positive), 4,982 validation (2,483 / 2,499), and 25,000 test (12,500 / 12,500), with all exact content overlap across partitions zero. Within-partition repeats remain (61 train, 6 validation, 199 test); semantic or near-duplicate overlap is untested. The exact test split fingerprint remains `9ccada528985303a6d3b6b81f47557689d4c023ed61dbc35beb1144d90c459c4`. No test label is used for model selection.

The second run is a separately disclosed sensitivity repeat after the first canonical result was obtained, **not an untouched new blind test**. The first run's only model-selection criterion was validation macro F1 (logistic C among 0.1, 1, 10; binary MLP width among 8, 32; smaller ties). The chosen C=10 and width=8 were frozen for the second fit; no retuning from observed held-out scores. The MLP's fixed 10-iteration budget reaches the maximum without convergence in both runs. The selected logistic had no recorded convergence warning.

| Model | Canonical accuracy | Screened accuracy | Screened macro F1 | Screened errors |
|---|---:|---:|---:|---:|
| Majority | 50.000% | 50.000% | 0.333333 | 12,500 |
| TF-IDF + logistic regression | 87.848% | 87.740% | 0.877399 | 3,065 |
| Binary-presence MLP | 87.016% | 87.088% | 0.870879 | 3,228 |

The screened logistic confusion matrix (rows true/columns predicted, 0 negative/1 positive) is `[[11007,1493],[1572,10928]]`; MLP is `[[10859,1641],[1587,10913]]`. Accuracy and macro/weighted F1 were independently recomputed from all confusion cells. Timing is execution-specific, not a standardized speed benchmark. The MLP does not outperform logistic here.

Receipts: [canonical](imdb-benchmark-classic-canonical.json) (105.014 seconds, includes overlap warning) and [screened](imdb-benchmark-classic-screened.json) (64.047 seconds) contain archive and transformed split hashes, per-class support, confusion matrices, validation candidate scores, selected settings, exact source file and lockfile hashes, package versions, and metric definitions. These are actual completed runs, not synthetic claims. The local execution commits and corresponding remote source commits are identified in the receipts, with source-file hashes preserved across integration.

## Recurrent comparison

The existing two-architecture synthetic unit test actually trains SimpleRNN/LSTM on the tiny original fixture and verifies separate finite histories and held-out reports; plot assertions independently test correct validation loss and distinct histories. Full screened corpus recurrent run is a separate task, using a fixed 5 epochs, 300 tokens, 4000-word vocabulary, 8-wide embeddings and hidden layers, batch size 16, validation-loss checkpoint restoration and threshold 0.5. Parameter counts differ. The canonical recurrent attempt was intentionally stopped before held-out scoring to prioritize the screened experiment. The full screened sequential notebook attempt was terminated with exit 137 after approximately 26 minutes while training under shared CPU/memory conditions. No complete histories, trained model receipts, or held-out scores were produced; do not infer real recurrent performance. A tested [process-isolated recovery runner](imdb-recurrent-recovery.md) now preserves completed model checkpoints locally and refuses to score heldout until both training receipts pass the frozen protocol gate.

## Reproduce

After research-use terms review and locked Linux neural environment install, set explicit opt-in and use a private Keras cache. The default real IMDB protocol is screened. Set `ML_CASE_STUDIES_IMDB_SPLIT_POLICY=canonical` only to reproduce the diagnostic (not a leakage-free headline). Use the exact source version and byte hashes in the receipt. Jupyter is the standard execution route where local socket binding is supported:

```bash
export ML_CASE_STUDIES_DATA=keras ML_CASE_STUDIES_DATA_APPROVED=1
export ML_CASE_STUDIES_IMDB_SPLIT_POLICY=screened
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 CUDA_VISIBLE_DEVICES=-1
python scripts/run_notebooks.py --mode benchmark --notebook '01. Movie review sentiment analysis.ipynb' --timeout 3600
## For full recurrent work use separate processes as documented in\n## docs/imdb-recurrent-recovery.md; avoid keeping both graphs in memory.
```

All generated notebook outputs and raw artifacts stay under ignored local paths. Never publish raw input rows, review strings, integer-token archives, index mappings, or trained weights.
