# Machine Learning Foundations & Experiments

[![Reproducibility checks](https://github.com/Akshat4112/machine-learning-case-studies/actions/workflows/reproducibility.yml/badge.svg?branch=master)](https://github.com/Akshat4112/machine-learning-case-studies/actions/workflows/reproducibility.yml)

**Classical ML · NLP · neural networks · computer vision**

A collection of hands-on machine learning projects, originally developed as
learning experiments. The repository is being modernized into curated,
reproducible case studies with explicit evaluation protocols, meaningful
baselines and clear limitations. It is not a production model library.

![Train-only preprocessing, validation selection and one held-out evaluation](docs/assets/experiment-workflow.svg)

## Evidence at a glance

![Two separate seeded experiments: regression held-out MAE and MNIST official test accuracy](docs/assets/verified-result-examples.svg)

The visual summarizes the published aggregate receipt from 27 December 2026;
it is not a fresh run of the current commit. The two panels use distinct
metrics, scales and datasets. No original dataset imagery is included.

## Case-study catalogue

| Study | Domain | Evidence and scope |
| --- | --- | --- |
| [NumPy RNN forward pass](09.%20NumPy%20Implementation%20of%20Recurrent%20Neural%20Network%20Forward%20Pass.ipynb) | Sequence modeling | Seeded numerical reference, notebook CI verified |
| [IMDB sentiment](01.%20Movie%20review%20sentiment%20analysis.ipynb) | NLP classification | Screened packaged IMDB, fixed 25,000 test: logistic 87.74% accuracy / 0.87740 macro-F1; MLP 87.09% (candidate rerun reproduced historical scores) |
| [Reuters topic classification](02.%20Reuters%20Newswire%20classification.ipynb) | NLP classification | Screened packaged Reuters, fixed 2,246 test: TF-IDF/logistic 82.50% accuracy / 0.6360 macro-F1; MLP 80.68% (46 classes) |
| [Synthetic regression](03.%20Boston%20House%20Price%20Prediction.ipynb) | Classical ML | Synthetic held-out MAE 17.06 vs 101.46 median baseline; arbitrary simulated units, not housing data |
| [MNIST](04.%20MNIST%20Digit%20Classification.ipynb) | Computer vision | One official held-out run, seed 42: 98.99% accuracy vs 11.35% majority baseline (10,000 images) |
| [Word embeddings](08.%20Create%20Word%20Embeddings.ipynb) | NLP representation | Deterministic local text fixture |
| [RNN vs LSTM](10.%20Recurrent%20Neural%20Networks%20in%20Keras.ipynb) | Deep learning | Full screened IMDB, fixed 25,000 test: SimpleRNN 79.00% accuracy / 0.78988 macro-F1; LSTM 85.90% / 0.85876 (one five-epoch study) |
| [MiniVGGNet / CIFAR-10](23.%20MiniVGGNet%20from%20Scratch%20on%20CIFAR-10%20with%20BN.ipynb) | Computer vision | Official CIFAR-10, fixed 10,000 test: 65.95% accuracy / 0.65951 macro-F1 historically; candidate repeat 68.77% / 0.68420 (same 3-epoch CPU budget; both retained) |
| [Synthetic object classification](24.%20Synthetic%20Object%20Classification.ipynb) | Computer vision | Generated, non-personal geometric objects |

See the [vision/regression result manifest](docs/vision-regression-results.json),
[vision/regression protocol](docs/vision-regression.md), and
[text study protocol](docs/text-case-studies.md), [screened IMDB receipt](docs/imdb-benchmark.md), [Reuters receipt](docs/benchmarks/reuters.md), and [CIFAR-10 receipt](docs/cifar10-benchmark.md), the [candidate classical IMDB repeat](docs/benchmarks/imdb-classical-2027-01-01.json),
[screened recurrent study](docs/imdb-benchmark-recurrent-screened.json) and
[candidate CIFAR-10 repeat](docs/benchmarks/cifar10-rerun-2027-01-01.json) for precise provenance, metrics,
recorded run scope and limitations. Full-corpus experiments use one seed, not multi-seed leaderboard claims. The two
CIFAR-10 executions retain different scores despite matching inspected source,
lock, data and split hashes; the difference is not a measured model improvement
and its cause has not been isolated. Exact-content screening leaves original test membership frozen; near-duplicate leakage remains untested by our runs. Published CIFAR-10 near-duplicate metadata identifies matches to the original training pool, not necessarily our fitting partition; see the [specific limitation](docs/cifar10-benchmark.md#known-near-duplicate-limitation-and-optional-release-sensitivity-check). The unscreened IMDB result is a separate contamination diagnostic; the screened classical run is a sensitivity repeat on the already scored fixed test set, not a new blind evaluation. No result from synthetic data is presented as a
real corpus score. The owner-approved current-tree retirement removes the legacy face-attribute
notebook and unused, unverified model from this source tree. Historical
remediation remains in [the retirement plan](docs/retirement-plan.md); old
Git objects and external copies are not erased by this removal.

## Reproducible setup and evaluation

The supported Linux x86_64 CPU setup uses separate [hash-locked environments](docs/environments.md). From the repository root:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes -r requirements/core-py312-linux.txt
python -m unittest discover -s tests -v
python scripts/run_notebooks.py --group core
```

For optional neural notebooks, use a separate Python 3.12 environment:

```sh
python3.12 -m venv .venv-neural
. .venv-neural/bin/activate
python -m pip install --require-hashes -r requirements/neural-py312-linux.txt
python -m pip check
python -m unittest discover -s tests -v
python scripts/run_notebooks.py --group neural
```

The core runner executes six curated notebooks; the neural group executes
three. Both write executed copies under ignored `artifacts/notebooks/`.
The tracked notebook sources contain cleared outputs and execution counts;
run outputs must not be blindly committed. Python/platform support is
limited to the verified configuration; CPU smoke tests do not establish
full-training results. Real corpus runs require legitimate dataset acquisition
and any optional neural dependencies. Hosted notebook CI must pass before
advertising the suite as reproducible.

Every curated study should record data source and terms, frozen split and seed,
train-only preprocessing, baseline/model config, actual metric outputs and
limitations. Validation is used for model selection, not the held-out test.
Synthetic data exercises are labeled as pipeline/functionality demonstrations,
not dataset leaderboard benchmarks. See the [data protocol registry](docs/data-protocol.md), [asset-rights ledger](docs/asset-rights.json), and [release checklist](docs/release-checklist.md).

## Research reproducibility and release status

A CI badge demonstrates tested installation and smoke execution on the
supported platform only. It is not proof of full-corpus training, release
rights clearance, or statistical reliability. Before release, review the
[acceptance gates](docs/release-checklist.md) and
[artifact audit](docs/artifact-policy.md), including exact candidate-commit
checks, dataset provenance, run records and source archive exclusions.
The intended release is **not approved**: historical uncertain assets and
public-copy disposition remain unresolved despite current-tree removal, and
final-candidate release evidence and source-archive review remain outstanding.

## Repository and contribution

Each study begins with a Jupyter notebook. Shared code, dependency manifests,
CPU regression tests and an offline notebook runner support the curated cases. The [improvement backlog](https://github.com/Akshat4112/machine-learning-case-studies/issues) tracks implementation and review.
For a contribution, include the related issue, exact execution command, actual
results/errors and any limitations. Keep generated models, arrays, datasets,
notebook outputs and training logs in ignored local paths. README paths use
original notebook names to preserve existing links; the catalogue organizes
cases by domain without relocating historical files. Preserve the original teaching intent where
possible; do not make unsupported accuracy or reproducibility claims.

## License and data rights

Repository code is licensed under [MIT](LICENSE). Third-party datasets,
pretrained models, embedded outputs and other assets are subject to their own
terms; MIT does not grant their redistribution rights. See the [rights audit](https://github.com/Akshat4112/machine-learning-case-studies/issues/6)
and [artifact storage audit](https://github.com/Akshat4112/machine-learning-case-studies/issues/18). Do not add datasets, credentials,
large generated weights or personal imagery to new commits unless rights and
scope are established. Use original diagrams or appropriately licensed assets.
