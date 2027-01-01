# Curated portfolio release gate

**Blocked, not a release.** This is the acceptance procedure for issue #21.
A green PR is not an independent experiment or a rights clearance. The
[versioned evidence baseline and receipt template](release-evidence-v1.json)
records known historical evidence without claiming future candidate checks.

## Required

- [ ] Rights assessment complete (#6, #16, #18). Check current tree and
  historical/ref disposition separately. The owner approved normal
  current-tree removal of exactly the legacy face notebook and unknown H5 on
  31 December 2026; the candidate removes their paths and blob identities.
  Verify the merged default branch, review historical/public copies and
  retention obligations separately, and do not infer source archive or
  publication approval. The existing MNIST aggregate-only receipt sanitation and
  pin update are complete for the current tree. Historical/public-ref
  reconciliation and actual source-archive review remain separate blockers.
- [ ] Use the exact reviewed candidate commit and Linux x86_64 CPU locks (#7).
  Both core and neural clean installs, `pip check`, their unit/smoke runs and
  the candidate hosted CI must pass (#19). Record explicit optional skips.
- [ ] Frozen data manifests/split/evaluation protocol (#8); authorization,
  source identity/checksum, no held-out tuning, no raw data in Git.
- [ ] Independent reruns on exact candidate: NumPy RNN, IMDB sentiment,
  synthetic regression, and MiniVGGNet/CIFAR-10. Preserve actual commands,
  independent closed test evidence and summary metrics. No synthetic fixtures
  disguised as real-benchmark scores.
- [ ] Reuters, MNIST, embedding and recurrent examples have actual evidence
  or accurate explicit scope/optional limitations for further runs; resolve
  outstanding required acceptance criteria before declaring release ready.
- [ ] All retained modern notebooks are cleared in source (no saved
  outputs/counts); use local executed copies for verification only.
- [ ] README catalogue, installation steps, relative links, license notice,
  accessible original visuals, metadata proposal and external citations
  verified (#20).
- [ ] Independently review actual candidate source archives (ZIP and TAR),
  not just a manually attached release artifact. Do not generate a new
  distributable archive containing legacy excluded objects. Confirm the
  archive members and intended retained license notices before publication.
- [ ] Maintainer explicitly approves release after verifying the evidence.

## Executable preflight and independent reruns

From the exact intended clean checkout:

```sh
python scripts/check_release_readiness.py --ref HEAD
python scripts/check_release_rights.py --ref HEAD
```

The first command validates local README relative links, curated notebook
groups and cleared source outputs without reading the excluded H5 or legacy
notebook bytes. It reports blockers even if structure is valid. The second
rights audit is supplied by the rights workstream (#6) in the integration;
run it after that workstream is present.

Choose the [locked environments](environments.md) and do not invent support
for a platform that was not tested. Example core command sequence:

```sh
python3.12 -m venv .venv-review
. .venv-review/bin/activate
python -m pip install --require-hashes -r requirements/core-py312-linux.txt
python -m pip check
python -m unittest discover -s tests -v
python scripts/run_notebooks.py --group core
python scripts/run_notebooks.py --notebook '09. NumPy Implementation of Recurrent Neural Network Forward Pass.ipynb'
python scripts/run_notebooks.py --notebook '03. Boston House Price Prediction.ipynb' --mode benchmark
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m ml_case_studies.release_core_receipt
```

The aggregate core receipt command independently reruns the NumPy recurrence
against a scalar oracle and the synthetic regression experiment. It requires a
clean Linux x86_64 CPython 3.12 checkout and checks every core lock pin's
installed version. The canonical hosted core job records the receipt after a
hash-locked install, `pip check`, unit tests and notebook smoke execution.
The receipt includes the actual checkout commit, lock and source hashes,
seed, sample counts/shape, split digests, metric definitions, results and runtime.
It does not certify external corpus results, rights, complete release readiness
or owner approval. For PR runs, bind the evidence to the actual checked-out
merge candidate; rerun on the final release commit before acceptance.

The regression notebook uses synthetic data even in benchmark mode. The
IMDB full study needs authorized real data and the frozen acquisition rules.
Use the actual integrated benchmark commands from the [text study
protocol](text-case-studies.md); do not infer full training from CI.

In the separate neural environment from [the environment instructions](environments.md):

```sh
python -m pip check
python -m unittest discover -s tests -v
python scripts/run_notebooks.py --group neural
```

The [independent screened classical IMDB receipt](benchmarks/imdb-classical-2027-01-01.json)
records all four original notebook code cells on the actual reviewed candidate
`f2c4a7d` with canonical neural lock: the local kernel failed before executing
cells, then the exact source-cell fallback completed. Historical screened
metrics were replicated exactly on the same already scored official set.
The [independent CIFAR-10 receipt](benchmarks/cifar10-rerun-2027-01-01.json)
records the actual frozen three-epoch CLI rerun on that same candidate,
using the [checksum-pinned binary benchmark](cifar10-benchmark.md). Its 68.77%
accuracy differs from the earlier 65.95% component result despite matching
inspected source, lock, input and split hashes; both results are retained.
This does not establish a model improvement or isolate the source of variability.
The later recurrent-receipt documentation merge `d32502d` preserves those
inspected source/lock blob identities. Neither execution claims that a later
commit was run; independently reconcile the final candidate and CI before
acceptance. No repeated test-driven tuning. Retain the published CIFAR-10 near-duplicate limitation; any optional subgroup sensitivity must predeclare its index mapping and rule, then reuse the same frozen prediction pass (see the [protocol caveat](cifar10-benchmark.md#known-near-duplicate-limitation-and-optional-release-sensitivity-check)). Preserve local receipts and publish only aggregate authorized output.

Copy the template into an **ignored** local path, set `candidate_commit` to
the full exact Git commit and fill reviewed evidence in each check only
after actual validation. For example, each check has
`{"status":"pass","evidence":"verified receipt or check URL"}`. Retain
commands, exact source/data hashes, split IDs/digests, dataset and model
config, packages/lock, seed, architecture, metric definitions, actual sample
coverage, timestamps/runtime and limitations. The template's historical
receipts are not proof for a new candidate. Don't publish private notes or
raw data.

```sh
python scripts/check_release_readiness.py --ref HEAD \
  --receipt artifacts/release-evidence-reviewed.json --release
```

The strict mode refuses structural or policy blockers, requires the complete
candidate-bound receipt, requires an exact clean checkout, and runs the
integrated release-rights check. It cannot certify the authenticity of
manually supplied evidence, grant rights, or authorize publication; an
independent reviewer must inspect each linked receipt. These commands do not
generate archives, tag or publish.

## Proposed repository metadata and release notes

Suggested short description: **Curated and reproducible machine learning
case studies: classical ML, NLP, neural networks and computer vision.**

Suggested topics: `machine-learning`, `deep-learning`, `nlp`,
`computer-vision`, `jupyter-notebook`, `reproducibility`,
`educational-resource`. This is a proposal, not a live metadata change.

Draft release notes (do not publish while blocked):

- Curated source notebooks and tested Linux CPU setup, with reproducible
  split and evaluation helpers.
- Recorded previous official MNIST, Reuters and generated regression cases; actual
  screened classical IMDB candidate rerun (identical metrics), actual bounded
  CIFAR-10 candidate repeat (both scores retained), and full screened five-epoch
  SimpleRNN/LSTM study. See the linked aggregate receipts. These are not a
  completed final release audit or a new independent held-out dataset.
- Original diagrams, offline fixtures and artifact guard; no new
  source-derived image examples or unverified binary assets intended.
- Known limitations: one-seed historical results, optional neural/data
  dependencies, unresolved rights and history retention assessment.
- No claim of production readiness, state of the art or broad platform
  compatibility. No release version or date is assigned yet.

See [artifact policy](artifact-policy.md) for audit findings and
[dependency compatibility](dependency-compatibility.md) for the blocked
protobuf update.
