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

## Recurrent comparison — completed 2027-01-01

The earlier canonical recurrent attempt was intentionally stopped before held-out scoring; the earlier screened notebook attempt was terminated with exit 137 after approximately 26 minutes. Neither yielded complete real-model results. The newly completed, process-isolated run is distinct from those attempts and from the original tiny synthetic engineering checks. It used the unchanged runner from `72c6b2ecdd4fbe72de181d5f6fa1ca20674b3e23`, with all bound source/lock bytes identical to `f2c4a7d0f56c4a1bbe8ecf7dc6f93fb4afa6d461`.

Both architectures were fit on the same screened split (19,864 train / 4,982 validation / 25,000 official test; 12,500 test rows/class), with train-only vocabulary and identical fixed budgets: seed 42, five epochs, 300 tokens, 4000-word vocabulary, 8-wide embeddings and hidden layers, batch size 16, Adam/binary cross-entropy, minimum-validation-loss checkpoint restoration and threshold 0.5. Both selected checkpoints were complete and hash-verified before any held-out scoring. Test-label-driven selection or retuning was not performed. The source and exact encoded split fingerprints match the previous screened classical benchmark; no near-duplicate/semantic-independence claim is made. The official test had already been used for the classical study, so it is held out from these recurrent fits, not a new blinded test.

| Model | Parameters | Selected dev epoch | Held-out accuracy | Macro F1 | Errors |
|---|---:|---:|---:|---:|---:|
| SimpleRNN | 32,145 | 4 | 78.996% | 0.789879 | 5,251 |
| LSTM | 32,553 | 5 | 85.900% | 0.858764 | 3,525 |

The held-out confusion matrices (true rows, predicted columns, classes 0/1) are SimpleRNN `[[9629,2871],[2380,10120]]` and LSTM `[[10227,2273],[1252,11248]]`. The false-positive/false-negative counts are 2,871/2,380 and 2,273/1,252 respectively. Five local ordinal errors per architecture are retained privately in the run receipts; no individual row IDs, review strings, integer-token arrays, item-level predictions or weight bytes are exported. The LSTM exceeded SimpleRNN by 6.904 percentage points in this single fixed-seed run; the earlier screened TF-IDF/logistic result (87.740%) remains higher in accuracy. The architecture parameter counts differ, and this one seed/budget does not establish statistical superiority, a tuned best model, or a standardized speed comparison.

[Aggregate-only verified receipt](imdb-benchmark-recurrent-screened.json) includes the complete separate five-epoch training/validation histories, confusion counts, metrics, selected epochs, model/checkpoint digests, exact source and split bindings, and fit/score times. Re-running the standard-library receipt auditor with `--checkout .` against the local frozen source returned byte-identical aggregate output (SHA-256 `7619f04ded7b51e9472bbabc7f2d5227a0b9cfd53da803a873c2597be15de7fc`). The payload is a receipt-consistency audit, not a second model experiment. The [recovery and execution record](imdb-recurrent-recovery.md#completed-real-execution-2027-01-01) records the exact preflight and resource receipts. This research result is separate from rights/release approval.

## Reproduce

An independent candidate rerun of the frozen screened **classical** study
completed 1 January 2027 from actual clean Git checkout
`f2c4a7d0f56c4a1bbe8ecf7dc6f93fb4afa6d461`. The standard local NBClient
kernel died before executing any cells, so all four exact original code cells
were then executed sequentially in one shared Python namespace with the
canonical neural lock. The 19,864/4,982/25,000 screened partition digests,
confusion matrices, candidate choices and metrics exactly reproduce the
historical screened receipt; elapsed 24.772 s. The MLP's ten-iteration
nonconvergence warning remains. The [aggregate-only candidate receipt](benchmarks/imdb-classical-2027-01-01.json)
separates this actual repeat from the earlier components and excludes all
individual error IDs, reviews, tokens, weights and predictions. This is not
a new blind test or final release approval.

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
