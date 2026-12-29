# Dataset and evaluation protocol registry

The [machine-readable registry](data-manifests.json) declares all nine curated notebooks, the
input schema, split protocol, fixed seeds, training-only transformations, baseline metric definitions
and evidence limitations. It is not a record of measured scores. Original historical artifacts are
not part of this retained registry. See [asset provenance](asset-provenance.md), the
[case-study template](case-study-template.md), and the [release checklist](release-checklist.md).

## Acquire inputs only after verifying their provenance

The default notebook suite uses local generated fixtures. Do not fetch any external dataset for
the offline preflight. The source entries distinguish the exact archive from its originating corpus:
the published SHA-256 values for the Keras archive are from the pinned v3.6.0 source code;
the official CIFAR binary archive uses the published TensorFlow Datasets checksum. These are
expected bytes, not proof a download occurred. Neither a published checksum nor a loader establishes
redistribution rights. Read the upstream terms first, record permitted use and attribution, and
keep the local cache outside Git. The source verifier intentionally has no network or archive
extraction path.

```bash
python -m ml_case_studies.data_protocol registry
python -m ml_case_studies.data_protocol verify-source imdb /path/to/authorized/imdb.npz --acknowledge-source-terms
python -m unittest discover -s tests -p test_data_protocol.py -v
python -m unittest discover -s tests -p test_evaluation.py -v
```

A source receipt confirms exact local byte identity and the caller's acknowledgement only.
It is not a legal opinion. No path, source records, embeddings or model files are included in this receipt.

The existing mode-specific dataset loaders remain explicit opt-in; before using a third-party
serialized archive, verify the expected published hash against the actual bytes. Never load a
substitute/sideloaded file, unreviewed archive or arbitrary serialized object. If a rights or byte
check fails, stop and log the cause; an offline smoke test cannot substitute for a full benchmark.

## Freeze partitions and prevent leakage

- Preserve original provider partitions where supplied. Keras IMDB shuffles each supplied partition
  with fixed loader seed 113; Keras Reuters uses a deterministic package-specific shuffled split,
  not original Reuters ModApte. Avoid an upstream threshold derived from combined train/test
  vocabulary: explicitly pin token-ID ceiling independently of the data. Treat upstream opaque
  word IDs as inputs; never imply they were learned from our internal train split.
- Derive validation exclusively from the supplied training pool with a documented seed. Use stable
  namespaced IDs for actual experimental units, not labels, feature arrays or local filesystem paths.
- Apply predeclared exact-content/group leakage checks before training. Namespaced IDs alone do
  not detect duplicated source content. When needed, remove development members sharing exact
  content with the preserved held-out partition using a fixed policy independent of held-out labels
  or scores. Document exclusions and post-filter sample/label counts. Near-duplicate or semantic
  leakage requires a separately justified audit; do not claim exact-digest checks prove absence.
- `partition_receipt` validates ID uniqueness, complete original training-pool membership including
  declared exclusions, held-out membership/order, expected counts, and optionally group/content
  disjointness. It returns only counts, hashes and check flags.
- Fit every learned transform with training samples only (inside each CV fold where relevant).
  Select candidates via validation, freeze, then infer on held-out data once per planned comparator.
  Never choose a different model after viewing its held-out score. Explicitly record trial failures.
- Numerical reference exercises (word encoding and NumPy recurrence) have no model selection;
  there is no fabricated validation split. Synthetic regression uses fivefold development CV rather
  than one validation set; document the folds and use its dedicated manifest, not the three-part
  classification helper.

## Write trustworthy result receipts

`make_run_receipt` binds an existing verified partition record, explicit metric definitions,
actual lockfile SHA-256, exact clean source commit, seed, runtime package versions and verified
external source identity. The caller must attest clean tree and command in its experiment report,
execute the protocol, and separately record measured outputs only when successful. The helper
does not run training or infer performance. Result files must contain actual coverage, metrics,
selection/validation history, limitations and failures/skips. Keep raw source text, per-example
arrays/images, weights and local cache files out of Git. Where comparable, include aggregate class
counts and confusion matrices. For optional pretrained vectors the separate file-specific terms,
dimension and exact local checksum check remains a mandatory gate.

The prior MNIST and synthetic regression receipts remain unchanged. Current aggregate records are
linked from the [vision/regression result manifest](vision-regression-results.json),
[IMDB benchmark](imdb-benchmark.md), [Reuters benchmark](benchmarks/reuters.md), and
[CIFAR-10 benchmark](cifar10-benchmark.md). The default IMDB and recurrent `full` declarations
now use the measured exact-content-screened training/development memberships (19,864 train /
4,982 validation / 25,000 fixed test); `full_canonical_diagnostic` separately records the
original contaminated membership (20,000 / 5,000 / 25,000), not the headline protocol. No
held-out labels or model scores were used in screening. The screened classical result is a disclosed sensitivity repeat on the same previously scored test set; no retuning from observed scores was performed. Exact fingerprint disjointness
claims require the explicit content-check flag from `partition_receipt`; within-partition
duplicates and near-duplicates remain limitations. The measured Reuters screened counts are
6,762 / 1,759 / 2,246. CIFAR preserves all official test rows, uses 40,000 / 10,000 /
10,000 membership, and records the actual bounded three-epoch run separately from its unrun
extended 40-epoch option. Registry declarations are not benchmark receipts or independent
reruns of the integrated commit.
