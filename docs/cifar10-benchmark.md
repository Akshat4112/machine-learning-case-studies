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

This document describes a frozen protocol, not a numerical result. See the [vision results record](vision-regression-results.json) for the actual status. A real benchmark receipt must include all 10,000 test rows and a genuine selected checkpoint before any result is reported. The synthetic training and shape checks are only engineering evidence.
