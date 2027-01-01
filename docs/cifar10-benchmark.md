# CIFAR-10 MiniVGGNet: verified full-corpus benchmark

## Rights and source

Use the original CIFAR-10 binary archive for local research only. Alex Krizhevsky's [provider page](https://cave.cs.toronto.edu/kriz/cifar.html) requests citation of *Learning Multiple Layers of Features from Tiny Images* (2009). The underlying photographs do not have a verified blanket redistribution grant: neither the dataset nor example photographs, checkpoints, weights, raw predictions, or per-row outputs should be published in this repository. Only aggregate metrics and an original implementation diagram are included. The [TensorFlow Datasets checksum manifest](https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/url_checksums/cifar10.txt) independently supplies the archive SHA-256.

| Source identity | Value |
|---|---|
| Official binary archive | `https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz` |
| Size | 170,052,171 bytes |
| Provider MD5 | `c32a1d4ab5d03f1284b67883e8d87530` |
| TFDS SHA-256 | `c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd` |

The runner checks the size and pinned SHA-256 before parsing. It reads only the known six binary batches in the official order; it does not use pickle or extract files to the filesystem. Each record is one label byte followed by the red, green and blue 32×32 pixel planes. The parser verifies record sizes, labels, and per-class counts.

## Frozen protocol

- Architecture: the existing MiniVGGNet-BN, two 32/64-filter convolutional blocks with batch normalization, ReLU, max-pooling and dropout, then a 512-unit dense head and ten-way softmax. Parameter count: 2,170,474.
- Seed: 42, stratified 80/20 split of the 50,000 official training rows only (40,000 training, 10,000 validation); 10,000 official test rows remain in their original order.
- Transform: channels-last RGB, fixed uint8 to float32 / 255; no learned normalization or augmentation.
- SGD, learning rate 0.01, momentum 0.9 and Nesterov correction; batch size 64. One seed, single selected checkpoint.
- Choose one budget **before** training: `3` maximum epochs for the CPU-budgeted full-corpus case study, or `40` maximum epochs for the extended notebook protocol. Development loss selects the checkpoint, with patience 3 and restored best weights. The bounded result is not a converged-model claim; do not select a budget by reviewing test scores.
- Test data is never provided to model fitting or callbacks. After model selection the original test rows receive one prediction pass, followed by accuracy, macro-F1, cross-entropy, class support, confusion counts, and a training-majority baseline. The exact-pixel-overlap audit is descriptive; the canonical splits are not changed. Exact hashing does not detect near-duplicates.
- The aggregate receipt binds the dataset bytes, ordered split IDs, training configuration, actual checkpoint's weight digest, selected epoch, history, source/lock hashes, framework versions, runtimes and confusion totals. No test tuning, cross-budget selection, or statistical superiority claim.

## Reproduce

On Linux x86_64 with Python 3.12, install the repository's hash-locked environment (see [environments](environments.md)); this operation does not require the dataset. After confirming the permitted research use yourself, place the publisher's binary archive in an authorized local data directory (not Git). Verify the SHA-256 above before training.

```sh
python -m pip install --require-hashes -r requirements/neural-py312-linux.txt

# The original provider archive should already exist locally.
export ML_CASE_CIFAR10_TERMS_ACK=yes
export KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=-1
export TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=2
python -m ml_case_studies.cifar_benchmark \
  --archive /path/to/cifar-10-binary.tar.gz \
  --epochs 3 --out /path/to/aggregate-receipt.json
```

The optional extended protocol uses `--epochs 40`; it takes more compute. A failure is an error, not a synthetic fallback; the receipt is not emitted until the complete held-out evaluation succeeds, and an existing receipt is never overwritten.

Offline parser, layout, label, rights gate, repeatable split and overlap checks:

```sh
python -m unittest discover -s tests -p test_cifar_benchmark.py -v
python -m unittest discover -s tests -p test_vision_regression.py -v
```

Notebook 23 defaults to one epoch of generated pattern data and is deliberately separate from real CIFAR-10. To execute the real notebook, set `ML_CASE_MODE=full`, `ML_CASE_CIFAR10_TERMS_ACK=yes`, `ML_CASE_CIFAR10_ARCHIVE=/path/to/cifar-10-binary.tar.gz`, and optionally `ML_CASE_CIFAR10_EPOCHS=3` (default 40). A notebook run does not supersede a prior frozen receipt automatically.

## Evidence status

**Actual bounded full-corpus run completed 28 December 2026** in the exact locked Python 3.12.16 / TensorFlow CPU 2.17.1 / Keras 3.6.0 / NumPy 1.26.4 / scikit-learn 1.5.2 environment. Source commit `2b7a7abaf153e7d00e2b6bad2c88fcb0f2d9f070` (tree `e38c0892a46d83e1b9f2e8d4d9fec9539ca133e7`). The locally generated [aggregate receipt](cifar10-benchmark-results.json) has SHA-256 `3c54870e795ca65baa9609b42435def227e8c4c9c9066776cfa5194299e0c8b4`, contains no image, weight or per-row prediction, and was independently checked against the source hashes, confusion counts, class counts, validation selection and lock versions.

| Metric | Actual held-out result |
|---|---:|
| Test coverage | 10,000 / 10,000 |
| Accuracy | 65.95% |
| Macro-F1 | 0.659509 |
| Cross-entropy | 0.954799 |
| Training-majority accuracy | 10.00% |
| Training-majority macro-F1 | 0.018182 |

Three complete epochs, 625 batches per epoch. Validation-only selection chose epoch 3 (validation accuracy 66.70%, validation loss 0.9443 rounded). Actual elapsed 525.1 s including acquisition check/ingestion, training and scoring; training 494.6 s, held-out inference 20.9 s. Hardware-specific wall time is not a comparative runtime claim. Independent recomputation from the 10×10 confusion matrix exactly reproduces accuracy and macro-F1 within floating-point tolerance. Most class-specific errors were dog predicted as cat (314), bird as cat (162), frog as cat (158), and deer as cat (143), which are aggregate error counts rather than image reviews. SHA-256 exact raw RGB byte overlap audit found zero validation rows matching training, and zero test rows matching the official training pool. This checks exact pixels, not near-duplicates or broader distribution shift.

This is a fixed, single-seed, **three-epoch CPU-budgeted** full-corpus study, not a converged-model or extended 40-epoch result. The synthetic training and shape checks remain separate engineering evidence. No model selection or iterative tuning was performed on the held-out results.

## Independent candidate repeat (1 January 2027)

The same fixed three-epoch CLI was executed from actual clean Git checkout
`f2c4a7d0f56c4a1bbe8ecf7dc6f93fb4afa6d461` in the canonical locked Python
3.12.16 environment. The original provider archive was retrieved again from
the official URL for local research, and its size, SHA-256 and provider MD5
were verified before parsing. No raw image, model, or per-row output is
included. See the [aggregate-only repeat receipt](benchmarks/cifar10-rerun-2027-01-01.json).

| Metric | Historical 3-epoch run | Independent 3-epoch repeat |
|---|---:|---:|
| Test coverage | 10,000 / 10,000 | 10,000 / 10,000 |
| Accuracy | 65.95% | 68.77% |
| Macro-F1 | 0.659509 | 0.684195 |
| Cross-entropy | 0.954799 | 0.886420 |
| Training-majority accuracy | 10.00% | 10.00% |

All three epochs completed and epoch 3 was selected by minimum validation
loss. Total elapsed time was 206.6 s (196.1 s training, 6.1 s test inference).
Independent recomputation from the confusion matrix reproduced the receipt's
accuracy and macro-F1. Archive, train/test data, ordered split and inspected
source/lock hashes match the historical run; the selected weight digest and
scores differ. The +2.82 percentage-point observed difference is not a model
improvement claim: the cause of non-bitwise repeatability has not been
isolated. Keep both observations and the fixed budget; no additional tuning
or subgroup experiment was conducted. The test set was already scored in the
earlier component study, not a new independent corpus. This is measured
candidate evidence, not final release approval.

## Known near-duplicate limitation and optional release sensitivity check

Barz and Denzler (2020), [Do We Train on Test Data? Purging CIFAR of Near-Duplicates](https://www.mdpi.com/2313-433x/6/6/41), §3.3, document near-duplicate and very similar images in the original CIFAR-10 benchmark. Their [published index metadata and conventions](https://github.com/cvjena/cifair/tree/master/meta) identify 286 distinct zero-based test IDs with matches in the original 50,000-row training pool (249 near-duplicate, 37 very similar). This does **not** contradict the exact-pixel hash audit above, and does not establish that all 286 matched our actual 40,000-row fitting partition: some matched training-pool rows may be in our validation split. The within-test list separately identifies 39 distinct TestID values (30 near-duplicate, nine very similar); 17 overlap the cross-split list, so the union of the two published TestID columns is 308 distinct indices. Counting the other endpoints of within-test pairs would use a different exclusion rule.

The 65.95% result remains the unchanged official 10,000-image score, with the published overlap limitation. No subgroup accuracy or alternative clean-test score has been measured, and the paper's results for other models cannot establish this model's sensitivity.

The independent candidate repeat above did not run a subgroup sensitivity analysis. If a separate future sensitivity study is approved, predeclare the following optional descriptive check before scoring:

1. Obtain only the two published index lists (review their terms); pin their exact Git blob IDs `21a98d6c7f35171a232041d167d39e5e56c3230f` and `995e6abd6ad555086d08f82d4a4e179725536e9e`. Verify original binary loader row-order correspondence, zero-based bounds, unique TestID values and type definitions before mapping. Do not fetch replacement photos.
2. Partition the cross-split pairs by whether TrainID is in the actual 40,000-row fitting or 10,000-row validation index set. Freeze a single subgroup rule before running: annotated fitting-match vs remaining test rows; **or**, as a separate predefined sensitivity convention, remove the 308 union TestIDs (9,692 remaining, only if ordering and counts are confirmed).
3. Reuse the same frozen held-out prediction pass and report aggregate group counts, per-class support, accuracy and macro-F1, alongside the official score. Do not call the complement duplicate-free: annotation is not exhaustive and case mix changes. No retuning, extra training, replacement benchmark, or publication of per-row predictions/indices. Do not select whichever convention yields the more attractive number.
