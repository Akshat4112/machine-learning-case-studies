# Data, asset and model provenance

**Status: review inventory, not blanket permission to redistribute.** This
inventory describes the repository snapshot at
`3a0879a6aa83a936761bf0cd3485c6fdaccf285f` (master, 2023-12-08) and the
proposed maintenance direction. The code's MIT license does not automatically
license third-party datasets, rendered notebook outputs, images, pretrained
models, or code copied from tutorials.

No third-party data or model has been downloaded for this audit. Current Git
tree metadata and notebook source/metadata identify inputs; the original
provider's terms or documentation are linked below. Existing saved results
are historical, not newly reproduced. Do not copy data, sample images,
checkpoints or archived outputs into a new release. At experiment time record
the version, exact source URL, date, checksum, licence/terms and attribution
of each external input locally. Prefer opt-in loading through an authorised
source. If the terms cannot be established, use a synthetic fixture rather
than running or publishing uncertain inputs.

## Current notebook inventory

| Original study | Input or other asset referenced in source | Source/terms evidence | Disposition for a new release |
|---|---|---|---|
| 01 Movie review sentiment analysis | Keras IMDB integer-token dataset; two saved image outputs | [Keras IMDB API](https://keras.io/api/datasets/imdb/) and [Large Movie Review Dataset, Maas et al.](https://ai.stanford.edu/~amaas/data/sentiment/). Provider documents benchmark use and citation, not a blanket right to redistribute scraped review text. | Use authorised loader locally, cite Maas et al. (2011), publish independently regenerated aggregate metrics/plots; do not embed review text or rehost dataset. |
| 02 Reuters Newswire classification | Keras Reuters integer-token dataset | [Keras Reuters API](https://keras.io/api/datasets/reuters/); [Reuters-21578 origin and UCI listing](https://archive.ics.uci.edu/dataset/137/reuters), which lists CC BY 4.0 on the UCI record. The original source documents Reuters newswire origins. | Record exact release and applicable terms for the actual Keras artifact; maintain attribution; no raw articles or unclear token archives in Git. |
| 03 Boston House Price Prediction | Deprecated Keras Boston housing benchmark | [scikit-learn ethical caution](https://scikit-learn.org/1.0/modules/generated/sklearn.datasets.load_boston.html). | Replace with explicitly synthetic or separately reviewed regression data; do not present old metrics as verified. |
| 04 MNIST Digit Classification | Keras MNIST; missing local `datasets/mnist/train.csv` and `test.csv` | [Keras MNIST API](https://keras.io/api/datasets/mnist/) documents the dataset copyright (Yann LeCun and Corinna Cortes) and CC BY-SA 3.0. Exact Kaggle CSV origin and terms are not verified. | Use official authorised loader locally; cite dataset and terms. Omit the unverified second CSV route from the canonical run; no dataset files or derived image copies committed without licence compliance. |
| 08 Create Word Embeddings | Keras IMDB, missing ACLIMDB and GloVe 6B 100d files, missing locally trained weights; four saved image outputs | [Stanford sentiment data](https://ai.stanford.edu/~amaas/data/sentiment/), [Stanford GloVe project](https://nlp.stanford.edu/projects/glove/). GloVe project states a licence for its code, which is not sufficient to establish rights for the exact downloaded vectors or underlying text. No original weight manifest is present. | Network-free tiny text fixture for the default run. External vectors/data are optional and require verified terms/checksums. Recreate any plots; never rehost reviews, weights, vectors or samples under an assumed MIT licence. |
| 09 NumPy recurrent forward pass | Random numerical arrays; no external dataset identified | Generated arrays (repository code), numerical/reference implementation attribution to be reviewed separately. | Seeded local arrays and independent numerical verification; no pretrained artifact. |
| 10 Recurrent Neural Networks in Keras | Keras IMDB; four saved image outputs | [Keras IMDB API](https://keras.io/api/datasets/imdb/) and [Maas et al.](https://ai.stanford.edu/~amaas/data/sentiment/). | Same acquisition, attribution and no-rehosting requirements as 01; replace old plots with actual runs. |
| 16 Legacy face-attribute example | CelebA-linked local image, attribute, and split files; eight image output records, missing model | [CelebA agreement](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) limits use to noncommercial research and prohibits further copying/publication/distribution of dataset material. A separate mirror is not authority to waive the original terms. | **Excluded from new demonstrations, notebook execution and releases.** Do not reuse model, labels, images or original saved outputs; proposed owner-approved retirement in [retirement plan](retirement-plan.md). |
| 23 MiniVGGNet from Scratch on CIFAR-10 with BN | Keras CIFAR-10; external architecture illustration linked from a ResearchGate publication | [CIFAR-10 provider](https://cave.cs.toronto.edu/kriz/cifar.html) documents source, distribution and citation; no blanket redistribution grant established here for the underlying images. Illustration's rights-holder permission not established. | Authorised provider retrieval only, cite dataset, do not rehost data/sample photographs. Replace external illustration with an original architecture diagram that reflects actual code. |
| 24 Synthetic Object Classification (proposed) | Seeded original procedural circle/square/cross pixel arrays; no external images or weights | Generator in repository source; no third-party input. Third-party Python dependencies retain their own licences. | Default offline demonstration. Generated visual examples are non-personal, and should not be represented as real-world performance. |

Notebook outputs were counted as output records carrying image MIME types; the
count does not imply all contain people or all are original plots. The face
notebook is not re-rendered or republished during remediation.

## Artifact inventory and status

Current complete recursive tree has 12 tracked files and one directory.
The binary `models/cats_and_dogs_small.h5` is a 27,664,944-byte Git blob
(`64ea4b02287c8d3b87d485e79f43427d1ecb2b78`). There is no matching
cat/dog notebook or supported model consumer in the current snapshot.
A historical notebook name suggests its possible origin, but the training
inputs, checkpoint provenance, version, architecture, permitted distribution
and intended use remain unverified. It was not opened, loaded or executed.
Do not include it in new release assets.

Legacy face notebook is a 3,000,997-byte file containing saved outputs;
master's old Git object history also includes substantial retired datasets
and checkpoints. See [retirement plan](retirement-plan.md) and
[artifact policy](artifact-policy.md). Public availability is not legal
permission.

## Release requirements

- Track source, version, hash algorithm/checksum, licence or terms link,
  author and redistribution decision for **every** dataset, image, model,
  figure, and relevant third-party code source.
- Ship source and synthetic examples by default. Generate real data-derived
  outputs in local ignored paths; publish only rights-cleared results with
  the required acknowledgments.
- Explicitly exclude unverified/restricted artifacts from all new release
  materials. Clear stale notebook outputs and remote image references while
  updating, with owner consent for destructive changes to existing assets.
- Before tagging a release, verify its generated source archives—not just manually attached assets—do not bundle legacy excluded material. Verify archived material and all public refs separately before marking the
  repository rights audit complete. No repository-wide licence change is
  implied.

This is a technical inventory and proposed process, not a legal opinion.
