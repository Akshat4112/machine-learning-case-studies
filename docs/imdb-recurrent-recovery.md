# Process-isolated IMDB recurrent recovery (issue #15)

The real screened corpus attempt using notebook 10 started with the correct 19,864 training, 4,982 validation, and 25,000 official test rows, then exited with code 137 after approximately 26 minutes in the training cell under concurrently used cloud resources. The process did not emit a completed experiment receipt or held-out measurements. The earlier canonical recurrent attempt was stopped before held-out scoring. Neither attempt is a successful benchmark. The synthetic training and plot checks remain valid, but they do not establish full-corpus results.

The new runner preserves notebook 10's exact training semantics: SimpleRNN/LSTM, seed 42, learned 8-wide embeddings masked at PAD, 8-wide recurrent layer, sigmoid output, Adam/binary cross-entropy, 300 tokens, 4000-word vocabulary, batch 16, five epochs, minimum validation-loss checkpoint restored, and fixed threshold 0.5. It uses the same screened split and train-only vocabulary. Each architecture trains in a separate process, drops raw Python token lists after encoding train/validation tensors, logs epoch progress, and writes the selected local weights plus immutable training history receipt. This is an execution-only memory change; no alternative model or tuning budget. Process isolation allows later runs to skip a fully verified completed architecture; an interrupted *incomplete architecture* restarts from the beginning with a new isolated attempt rather than pretending to resume an exact optimizer/shuffle state.

The path must be an ignored local `artifacts/` run directory or a private directory outside the repository. Do not copy model weights, raw predictions, review strings, integer-token archives, index mappings, or local error IDs to Git. Keep a durable workspace and sufficient free CPU/RAM. The full screened run was **not rerun after the exit-137 event**. A follow-up check did not locate completed real receipts or a pre-existing, fully locked neural environment and approved archive on a confirmed durable isolated worker. The real result remains pending.

### Compute preflight

Before setting the data-approval flag or starting real training, check for both existing complete architecture receipts in the authorized private run directory. If present, audit them without retraining. Otherwise confirm native Linux x86_64 CPU with Python 3.12 and the exact hash-locked neural install described in [Supported reproducible environments](environments.md); the prior tested optional neural environment was TensorFlow CPU 2.17.1 and Keras 3.6.0. Do not silently substitute an aarch64 distribution or emulation and present it as the same measured environment. Use the already-authorized official archive, verify its digest via the existing runner, and keep both the archive and all resulting artifacts private.

Check the local environment and existing private archive before calling the training runner. This preflight reads the actual lock, compares every pinned package's installed metadata, checks the native Linux x86_64 / CPython 3.12 environment, and hashes the cache file without downloading or deserializing it. The supplied archive must be the same cached file the Keras runner will use:

```bash
python scripts/preflight_imdb_recurrent.py --archive /path/to/private/keras/datasets/imdb.npz
```

A successful `prerequisites_match` report is not a capacity, durability, package authenticity, rights, or measured-result claim. A blocked report exits 2 and identifies missing/mismatched packages or missing/mismatched cache without exposing paths. Install from the exact hash lock only on an authorized compatible worker; obtain the official cache through its approved acquisition workflow, then repeat preflight. Do not copy the archive into Git.

Reserve a durable writable output root, verify sufficient free disk and memory and continuity for the entire four-command sequence, and do not colocate a second training process. Record per-process peak RSS (for example via GNU `time -v` if available) and memory limit/events before and after the training process. If its own cgroup v2 exposes `memory.max`, `memory.peak` and `memory.events`, capture those locally; shared or inaccessible counters are not evidence of why a particular process exited. A return code of 137 alone does not establish an OOM kill. Keep these records local and report only sanitized aggregate evidence. An interrupted architecture must repeat the same protocol; do not lower epochs, batch or sample budget to treat a failed run as complete.

## Reproduce the exact real comparison (run sequentially)

Use the hash-locked Linux neural environment, official research archive and approved use. Use an existing *durable and writable* output directory and private Keras cache. Restart the same command/root after an interruption; completed model receipts are validated and skipped. If the code/requirements/data/protocol hashes differ, create a separately identified run rather than reusing checkpoints.

```bash
export ML_CASE_STUDIES_DATA_APPROVED=1
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 CUDA_VISIBLE_DEVICES=-1
RUN=/path/to/private/durable/imdb-recurrent-screened

# Use separate Python processes, not parallel training.
python scripts/run_imdb_recurrent.py --mode keras --root "$RUN" --phase train --architecture SimpleRNN
python scripts/run_imdb_recurrent.py --mode keras --root "$RUN" --phase train --architecture LSTM

# These commands fail before inference unless both completed selected
# checkpoints, their history length/minimum validation loss, data/source hashes
# and weight bytes match the immutable frozen protocol.
python scripts/run_imdb_recurrent.py --mode keras --root "$RUN" --phase score --architecture SimpleRNN
python scripts/run_imdb_recurrent.py --mode keras --root "$RUN" --phase score --architecture LSTM
```

Receipts: `protocol.json` records screened partition content and source hashes, input archive/source, training configuration, exact source file and lock digests, package versions, vocabulary hash and thread settings. Each architecture's `training.json` records distinct history, selected dev epoch, parameter count and weight SHA-256. A successful two-checkpoint gate creates `heldout-gate.json` binding both training receipts. The `test.json` per architecture records the fixed-gate test coverage, accuracy/macro and weighted F1, confusion matrix, support, runtime and local ordinal error examples. No scoring is done before the gate. Completed test receipts are not silently rerun. Interrupted attempts stay under `attempts/`; they do not count as completion.

## Engineering verification only

In the exact pinned Python 3.12.16 / TensorFlow CPU 2.17.1 / Keras 3.6.0 environment, the isolated synthetic runner passed end-to-end: rejected score before any training, separately trained SimpleRNN and LSTM for the original synthetic 2-epoch budget, selected epoch 2 for both, then verified and scored all 16 synthetic heldout examples each. Re-running SimpleRNN train and score verified existing receipts and skipped both. Both checkpoint loads emitted an expected Keras warning for unused optimizer slots when loading weights for inference; no further optimization was performed. The unit test also rejected partial cohorts, changed protocol, weight tampering, and overwriting a receipt. These are engineering checks on an original toy fixture, not real IMDB performance. The scientifically acceptable full-corpus result remains pending durable compute.

## Aggregate-only receipt audit (no retraining)

After both training and held-out jobs have completed, independently check the full set of frozen receipt bindings, weight hashes, the minimum-validation-loss choices, expected split coverage, and confusion-derived metrics:

```bash
python scripts/summarize_imdb_recurrent.py --mode keras --root "$RUN" --checkout . > /path/to/private/aggregate-report.json
```

The standard-library summary utility reads only local JSON metadata and weight bytes for hashing; it does not load a model, acquire data, or infer again. It requires the complete two-model held-out gate, validates the expected original screened split fingerprints and archive hash for real-mode receipts, recomputes accuracy and macro/weighted F1 from the confusion totals, and emits a fixed allowlist of aggregate fields. Interrupted/missing or inconsistent receipts fail closed without a report. It excludes local error IDs, local directory names, raw predictions, source data and checkpoints from output. For the original toy pipeline use `--mode synthetic`; its result remains clearly marked synthetic and cannot be translated into a real-corpus measurement.

The `--checkout` argument additionally matches the bytes of all five required source/lock files in the exact run checkout and compares all five reported package versions against the verified lock pins. It rejects missing or altered files, version mismatches, and duplicate tracked pins, without printing checkout paths. The report's `checkout_binding` field is `local_source_and_lock_match` only when these checks pass. Without `--checkout`, it reports `not_checked`; that mode is useful for receipt diagnosis but does not establish source/lock agreement for release review. Use the exact run checkout rather than assuming the latest branch is the one used. The check compares recorded versions to the lock, not the actual wheel bytes or proof of the installed environment.

This is a local receipt integrity/consistency check, not an independent experiment, model/source-authenticity proof, authorization to rehost assets, or a release candidate approval. Review the bound source hashes and authorized aggregate report against the exact run evidence before publication. No new full IMDB recurrent measurements are claimed.
