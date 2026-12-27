# Machine Learning Foundations & Experiments

**Classical ML · NLP · neural networks · computer vision**

A collection of hands-on machine learning projects, originally developed as
learning experiments. The repository is being modernized into curated,
reproducible case studies with explicit evaluation protocols, meaningful
baselines and clear limitations. It is not a production model library.

![Train-only preprocessing, validation selection and one held-out evaluation](docs/assets/experiment-workflow.svg)

## Case-study catalogue

| Study | Domain | Modernization status |
| --- | --- | --- |
| [NumPy RNN forward pass](https://github.com/Akshat4112/machine-learning-case-studies/issues/9) | Sequence modeling | Offline reference and shape checks |
| [IMDB sentiment](https://github.com/Akshat4112/machine-learning-case-studies/issues/10) | NLP classification | Leakage-safe text baseline, held-out evaluation |
| [Reuters topic classification](https://github.com/Akshat4112/machine-learning-case-studies/issues/11) | NLP classification | Multiclass metrics and encoding |
| [Regression](https://github.com/Akshat4112/machine-learning-case-studies/issues/12) | Classical ML | Replace legacy Boston data and repair CV |
| [MNIST](https://github.com/Akshat4112/machine-learning-case-studies/issues/13) | Computer vision | Consolidate dataset pipeline and CNN |
| [Word embeddings](https://github.com/Akshat4112/machine-learning-case-studies/issues/14) | NLP representation | Deterministic tokenization and embedding fixture |
| [RNN vs LSTM](https://github.com/Akshat4112/machine-learning-case-studies/issues/15) | Deep learning | Separate histories and fair comparison |
| [MiniVGGNet / CIFAR-10](https://github.com/Akshat4112/machine-learning-case-studies/issues/17) | Computer vision | Clean model, validation and held-out test |

These are tracked implementation goals, not verified accuracy claims. Older
notebook outputs may be incomplete or depend on legacy packages. The original
face-attribute example is not part of the curated experimental suite; its
publication/provenance and a non-personal vision replacement are tracked in
[#16](https://github.com/Akshat4112/machine-learning-case-studies/issues/16). No pre-trained binary is required for the proposed
network-free learning workflow.

## Reproducible setup and evaluation

After the [environment and offline-runner PR #23](https://github.com/Akshat4112/machine-learning-case-studies/pull/23)
is integrated, the intended Linux CPU setup is:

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
CPU regression tests and an offline notebook runner are being added in focused
PRs. The [improvement backlog](https://github.com/Akshat4112/machine-learning-case-studies/issues) tracks implementation and review.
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
