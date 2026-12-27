# Machine Learning Foundations & Experiments

**Classical ML · NLP · neural networks · computer vision**

A collection of hands-on machine learning projects, originally developed as
learning experiments. The repository is being modernized into curated,
reproducible case studies with explicit evaluation protocols, meaningful
baselines and clear limitations. It is not a production model library.

![Train-only preprocessing, validation selection and one held-out evaluation](docs/assets/experiment-workflow.svg)

## Case-study catalogue

| Study | Domain | Evidence and scope |
| --- | --- | --- |
| [NumPy RNN forward pass](09.%20NumPy%20Implementation%20of%20Recurrent%20Neural%20Network%20Forward%20Pass.ipynb) | Sequence modeling | Seeded numerical reference, notebook CI verified |
| [IMDB sentiment](01.%20Movie%20review%20sentiment%20analysis.ipynb) | NLP classification | Offline fixture, full corpus pending |
| [Reuters topic classification](02.%20Reuters%20Newswire%20classification.ipynb) | NLP classification | Offline fixture, full corpus pending |
| [Synthetic regression](03.%20Boston%20House%20Price%20Prediction.ipynb) | Classical ML | Synthetic held-out experiment; not housing data |
| [MNIST](04.%20MNIST%20Digit%20Classification.ipynb) | Computer vision | One full held-out run: 98.99% accuracy (10,000 images) |
| [Word embeddings](08.%20Create%20Word%20Embeddings.ipynb) | NLP representation | Deterministic local text fixture |
| [RNN vs LSTM](10.%20Recurrent%20Neural%20Networks%20in%20Keras.ipynb) | Deep learning | Synthetic training; full corpus pending |
| [MiniVGGNet / CIFAR-10](23.%20MiniVGGNet%20from%20Scratch%20on%20CIFAR-10%20with%20BN.ipynb) | Computer vision | Synthetic image smoke; full CIFAR-10 benchmark pending |
| [Synthetic object classification](24.%20Synthetic%20Object%20Classification.ipynb) | Computer vision | Generated, non-personal geometric objects |

See the [vision/regression result manifest](docs/vision-regression-results.json),
[vision/regression protocol](docs/vision-regression.md), and
[text study protocol](docs/text-case-studies.md) for precise provenance, metrics,
recorded run scope and limitations. MNIST is a single seeded experiment, not a
multi-seed leaderboard claim. No result from synthetic data is presented as a
real corpus score. The original face-attribute example is excluded from the
curated suite; historical remediation remains in [the retirement plan](docs/retirement-plan.md).
The unexplained historical model is not needed for this suite and is not loaded.

## Reproducible setup and evaluation

The supported Linux x86_64 CPU setup uses separate [hash-locked environments](docs/environments.md). From the repository root:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes -r requirements/core-py312-linux.txt
python -m unittest discover -s tests -v
python scripts/run_notebooks.py --group core
```

For optional neural notebooks, use a separate Python 3.12 environment and
`requirements/neural-py312-linux.txt` with `--require-hashes`, then run
`python scripts/run_notebooks.py --group neural`. Python/platform support is
limited to the verified configuration; CPU smoke tests do not establish
full-training results. Real corpus runs require legitimate dataset acquisition
and any optional neural dependencies. Hosted notebook CI must pass before
advertising the suite as reproducible.

Every curated study should record data source and terms, frozen split and seed,
train-only preprocessing, baseline/model config, actual metric outputs and
limitations. Validation is used for model selection, not the held-out test.
Synthetic data exercises are labeled as pipeline/functionality demonstrations,
not dataset leaderboard benchmarks. See [data/evaluation work](https://github.com/Akshat4112/machine-learning-case-studies/issues/8)
and the [release checklist](docs/release-checklist.md).

## Repository and contribution

Each study begins with a Jupyter notebook. Shared code, dependency manifests,
CPU regression tests and an offline notebook runner support the curated cases. The [improvement backlog](https://github.com/Akshat4112/machine-learning-case-studies/issues) tracks implementation and review.
For a contribution, include the related issue, exact execution command, actual
results/errors and any limitations. Preserve the original teaching intent where
possible; do not make unsupported accuracy or reproducibility claims.

## License and data rights

Repository code is licensed under [MIT](LICENSE). Third-party datasets,
pretrained models, embedded outputs and other assets are subject to their own
terms; MIT does not grant their redistribution rights. See the [rights audit](https://github.com/Akshat4112/machine-learning-case-studies/issues/6)
and [artifact storage audit](https://github.com/Akshat4112/machine-learning-case-studies/issues/18). Do not add datasets, credentials,
large generated weights or personal imagery to new commits unless rights and
scope are established. Use original diagrams or appropriately licensed assets.
