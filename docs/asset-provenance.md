# Data, asset and model provenance

**Status: review inventory, not blanket permission to redistribute.** This
inventory retains the original historical snapshot at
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

## Historical notebook inventory

| Original study | Input or other asset referenced in source | Source/terms evidence | Disposition for a new release |
|---|---|---|---|
| 01 Movie review sentiment analysis | Keras IMDB integer-token dataset; two saved image outputs | [Keras IMDB API](https://keras.io/api/datasets/imdb/) and [Large Movie Review Dataset, Maas et al.](https://ai.stanford.edu/~amaas/data/sentiment/). Provider documents benchmark use and citation, not a blanket right to redistribute scraped review text. | Use authorised loader locally, cite Maas et al. (2011), publish independently regenerated aggregate metrics/plots; do not embed review text or rehost dataset. |
| 02 Reuters Newswire classification | Keras Reuters integer-token dataset | [Keras Reuters API](https://keras.io/api/datasets/reuters/); [original Reuters-21578 distribution README, section II](https://kdd.ics.uci.edu/databases/reuters21578/README.txt) specifies Reuters copyright and research-only distribution permission. The [UCI catalogue](https://archive.ics.uci.edu/dataset/137/reuters) now labels its record CC BY 4.0; do not infer that this overrides the older rights-holder terms. | Record exact Keras artifact version/hash, distinguish its encoded subset from original benchmark protocol, acknowledge Reuters-21578, Distribution 1.0 and source location; local research and aggregate results only. No raw articles/token archives in Git. |
| 03 Boston House Price Prediction | Deprecated Keras Boston housing benchmark | [scikit-learn ethical caution](https://scikit-learn.org/1.0/modules/generated/sklearn.datasets.load_boston.html). | Replace with explicitly synthetic or separately reviewed regression data; do not present old metrics as verified. |
| 04 MNIST Digit Classification | Keras MNIST; missing local `datasets/mnist/train.csv` and `test.csv` | [Keras MNIST API](https://keras.io/api/datasets/mnist/) documents the dataset copyright (Yann LeCun and Corinna Cortes) and CC BY-SA 3.0. Exact Kaggle CSV origin and terms are not verified. | Use official authorised loader locally; cite dataset and terms. Omit the unverified second CSV route from the canonical run; no dataset files or derived image copies committed without licence compliance. |
| 08 Create Word Embeddings | Keras IMDB, missing ACLIMDB and GloVe 6B 100d files, missing locally trained weights; four saved image outputs | [Stanford sentiment data](https://ai.stanford.edu/~amaas/data/sentiment/), [Stanford GloVe project](https://nlp.stanford.edu/projects/glove/). The [official code repository](https://github.com/stanfordnlp/GloVe/blob/master/README.md) lists released pretrained vectors under PDDL 1.0, separately from Apache-2.0 code. The exact local vectors and underlying text rights remain unverified. No original weight manifest is present. | Network-free tiny text fixture for the default run. External vectors/data are optional and require verified terms/checksums. Recreate any plots; never rehost reviews, weights, vectors or samples under an assumed MIT licence. |
| 09 NumPy recurrent forward pass | Random numerical arrays; no external dataset identified | Generated arrays (repository code), numerical/reference implementation attribution to be reviewed separately. | Seeded local arrays and independent numerical verification; no pretrained artifact. |
| 10 Recurrent Neural Networks in Keras | Keras IMDB; four saved image outputs | [Keras IMDB API](https://keras.io/api/datasets/imdb/) and [Maas et al.](https://ai.stanford.edu/~amaas/data/sentiment/). | Same acquisition, attribution and no-rehosting requirements as 01; replace old plots with actual runs. |
| 16 Legacy face-attribute example | CelebA-linked local image, attribute, and split files; eight image output records, missing model | [CelebA agreement](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) limits use to noncommercial research and prohibits further copying/publication/distribution of dataset material. A separate mirror is not authority to waive the original terms. | **Excluded from new demonstrations, notebook execution and releases.** Do not reuse model, labels, images or original saved outputs; normal current-tree retirement approved by the owner on 31 December 2026 in [retirement plan](retirement-plan.md). Historical rights remain unresolved. |
| 23 MiniVGGNet from Scratch on CIFAR-10 with BN | Keras CIFAR-10; external architecture illustration linked from a ResearchGate publication | [CIFAR-10 provider](https://cave.cs.toronto.edu/kriz/cifar.html) documents source, distribution and citation; no blanket redistribution grant established here for the underlying images. Illustration's rights-holder permission not established. | Authorised provider retrieval only, cite dataset, do not rehost data/sample photographs. Replace external illustration with an original architecture diagram that reflects actual code. |
| 24 Synthetic Object Classification (proposed) | Seeded original procedural circle/square/cross pixel arrays; no external images or weights | Generator in repository source; no third-party input. Third-party Python dependencies retain their own licences. | Default offline demonstration. Generated visual examples are non-personal, and should not be represented as real-world performance. |

Notebook outputs were counted as output records carrying image MIME types; the
count does not imply all contain people or all are original plots. The face
notebook is not re-rendered or republished during remediation.

## Artifact inventory and status

The historical baseline complete recursive tree had 12 tracked files and one directory.
At the inspected pre-removal baseline, the binary `models/cats_and_dogs_small.h5` was a 27,664,944-byte Git blob
(`64ea4b02287c8d3b87d485e79f43427d1ecb2b78`). There is no matching
cat/dog notebook or supported model consumer in the current snapshot.
A historical notebook name suggests its possible origin, but the training
inputs, checkpoint provenance, version, architecture, permitted distribution
and intended use remain unverified. It was not opened, loaded or executed.
Do not include it in new release assets.

The historical legacy face notebook was a 3,000,997-byte tracked file containing saved outputs;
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

## Updated audit (2026-12-28)

The machine-readable [asset rights ledger](asset-rights.json) records all identified external inputs, source and terms evidence, allowed local research use, attribution, per-run identity requirements, retirement decisions, and the two exact blocked legacy Git blobs. Audit baseline: `244d667beff9898af8b106fbbc725dd4da475d1d` (master at inspection). This tree has 47 tracked regular blobs (31,307,666 bytes of uncompressed content). The two pre-existing excluded assets remain: the 3,000,997-byte legacy notebook, Git blob `7b9c62865cf93a3ce3fae99d49cf1e9d0bc73c70`, and the 27,664,944-byte orphan model, Git blob `64ea4b02287c8d3b87d485e79f43427d1ecb2b78`. Their byte content was not downloaded, rendered, or opened for this review. A prior metadata-only history review records historical dataset and checkpoint presence; current-tree changes alone cannot erase those objects.

The nine curated notebook sources were read as JSON and verified to have zero saved output records or attachments, no execution state and no detected remote image markup. The two existing illustrated SVGs are original, local vector diagrams, not externally linked photographs: their reviewed exact blob identities are recorded. The retained MNIST aggregate result is a separate verified research run; the dataset is CC BY-SA 3.0 and is not included in the repository. Any new SVG or other asset must be reviewed individually and recorded before release; any real benchmark artifact must carry its specific source, archive hash, license/terms and attribution.

**Scoped input decisions:** research benchmark use is documented by the original IMDB authors (who list the Keras derivative), Reuters original distribution README (research only; acknowledge use, dataset name and source), and CIFAR-10 original distributor (citation requested). These decisions permit local research experimentation in this educational project with source acknowledgments and only sanitized aggregate evidence. No claim is made that review text, articles, token sequences, scraped photos, image samples, pretrained weights or model files may be redistributed, and no commercial-use authorization is inferred. Exact acquisition receipts remain the responsibility of each measured run. Optional GloVe vector input remains blocked until an exact canonical file, source, applicable terms and hash are verified; upstream PDDL 1.0 terms for official pretrained vectors are distinct from the Apache-2.0 code licence. CelebA's original agreement prohibits further publication or distribution of dataset portions; the legacy personal-image example is not an allowed input, is not executed, and must not be re-exported.

Run the tree-level audit from a candidate checkout:

```bash
python scripts/check_release_rights.py --ref HEAD
python -m unittest discover -s tests -p test_release_rights.py -v
python scripts/check_release_rights.py --ref HEAD --release
```

The audit reads Git metadata, the exact versioned ledger, and only the nine explicitly curated output-free notebook blobs. It rejects unexpected assets, changed reviewed visual blobs, saved notebook output and non-regular objects. It never reads the excluded legacy notebook or serialized model. Audit mode may succeed despite the expected known exclusions, but `--release` must exit nonzero while any excluded asset, unreviewed content or mandatory human release gate remains. This checker does **not** prove rights clearance, review all source text, certify historical refs, inspect release archives, create or publish a release, or infer that an owner has approved deletion. The three release booleans are manual decisions and must not be automatically set by CI.

**Actual verification:** Five new metadata-policy unit tests passed using Python 3.12.16 on the available read-only environment. An in-memory implementation run on the pinned tree's complete metadata and nine gathered curated notebook blobs verified 9/9 output-free curated notebooks and 2/2 unchanged SVGs, reported both excluded objects and zero unexpected assets, and correctly returned `release_ready: false`. No excluded asset was fetched. The Git CLI integration is intended for the candidate checkout; no local checkout write or release was performed here.

The original non-personal substitute also passed all four synthetic-shapes unit tests using the available Python 3.12.16 / NumPy 2.3.5 / scikit-learn 1.8.0 environment (distinct from the project's published lock). A repeat engineering smoke on 360 train / 120 validation / 120 held-out synthetic shapes used independent seeds, selected logistic regression C=10 using validation macro-F1, and evaluated 115/120 synthetic test examples correctly vs. 40/120 for the training-majority baseline. This is a contrived non-photographic example, not a real-world benchmark, and the numbers should not be advertised as a canonical locked-environment result. Reproduce in the supported pinned environment and keep outputs local.

## Post-benchmark rights audit (2026-12-29)

Exact inspected master: `beecb8c4d459796dac367d69a8c2b2fdadcb12f5` (tree `7e5d179f15bc0c95603e7dc7b6093feb0bcb27ad`). This completes a receipt-level extension of the earlier metadata audit; it is **not** release clearance. The Git tree contains 77 tracked blobs and the two previously excluded large objects are unchanged. The asset ledger pins three individually reviewed original SVGs and nine curated notebook paths. Do not fetch the excluded legacy notebook or unknown model, even to determine their contents.

### Provider and terms readback

The following primary provider information was rechecked on December 29:

- [Stanford IMDB benchmark](https://ai.stanford.edu/~amaas/data/sentiment/) identifies the research corpus, the Keras integration, and the original paper for acknowledgment; no blanket grant to republish review contents or token data was established.
- The [Reuters original distribution README, section II](https://kdd.ics.uci.edu/databases/reuters21578/README.txt) specifies research-only terms and names Reuters as copyright holder. [The later UCI catalogue entry](https://archive.ics.uci.edu/dataset/137/reuters) states CC BY 4.0, but that is not treated as overriding original terms. Retain the original distribution name and source attribution. The [Keras Reuters source description](https://keras.io/api/datasets/reuters/) says the processed derivative's preprocessing code is no longer packaged, so preserve the encoded archive identity and evaluation split limitations.
- [Keras MNIST documentation](https://keras.io/api/datasets/mnist/) identifies CC BY-SA 3.0. Keep attribution and the license link; this project is not re-exporting images or dataset files.
- [Official CIFAR-10 distributor](https://cave.cs.toronto.edu/kriz/cifar.html) lists distinct Python and binary archives, and requests paper citation. The actual recorded run used the binary archive, not the historical pickle format; no underlying image rights conclusion is made.
- The [official GloVe README](https://github.com/stanfordnlp/GloVe/blob/master/README.md) now clearly distinguishes released vector files under [PDDL v1.0](https://opendatacommons.org/licenses/pddl/1-0/) from the Apache-2.0 implementation, including the 2014 Wikipedia/Gigaword 6B distribution. This improves the evidence record but does not establish the identity of the historically missing 100d local asset, its provenance or rights in underlying source material. Keep the optional local file blocked pending exact canonical archive/member SHA-256, source and terms record. No download performed.
- The [CelebA original agreement](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) still restricts use to noncommercial research and prohibits further publication or distribution of dataset portions. Exclusion is unchanged; do not load or re-execute the legacy notebook. The active substitute uses synthetic non-personal objects.

These are deliberately conservative project decisions, not legal opinions. Public download availability and an archive hash do not imply permission to rehost assets.

### Exact result receipt review

Read only the five already-committed external-data result JSONs and the versioned protocol registry. The exact archive digests reported for both IMDB classic runs, Reuters, CIFAR-10 binary and MNIST match the respective protocol registry records. Four receipts also report the expected source URL; the MNIST receipt records archive digest and attribution but not an explicit acquisition URL, so its URL is linked from the protocol registry, not claimed as independently observed. The mixed vision/regression receipt separately binds its CIFAR-10 summary to the same binary archive and references the full receipt. This is a readback of committed records, not independent retrieval, license permission, or a fresh benchmark.

| Result receipt | Content reviewed | Disposition before any new release |
|---|---|---|
| `docs/imdb-benchmark-classic-canonical.json` | Aggregate counts, confusion matrices, scores, versions and hashes | Candidate aggregate evidence, preserve diagnostic limitations |
| `docs/imdb-benchmark-classic-screened.json` | Aggregate counts and scores after exact-sequence screen | Candidate aggregate evidence, preserve frozen-choice sensitivity scope |
| `docs/benchmarks/reuters-2026-12-28.json` | Aggregate class-level metrics, counts, confusion matrices and hashes | Candidate aggregate evidence, preserve research-only source acknowledgment |
| `docs/cifar10-benchmark-results.json` | Class-level metrics, training history, archive/split/weight digests; no weights or samples | Candidate aggregate evidence, preserve fixed 3-epoch single-seed scope and near-duplicate caveat |
| `docs/vision-regression-results.json` | MNIST aggregate metrics plus 10 held-out row-index/label tuples; synthetic regression and a CIFAR summary | **Sanitize before export**: do not copy row tuples into a new aggregate-only release. Existing receipt is retained for audit; no image bytes or external examples were copied. |

No direct sample-identifying values are reproduced in this audit. The ledger records exact Git blob identity, size, source registry reference, archive hash and export disposition, which prevents unchanged labels being applied silently to changed receipt bytes. A new approved aggregate-only release candidate must explicitly remove or sanitize the held receipt content, re-review and pin the resulting bytes (and reconcile all existing references). Do not clear the export hold by editing the disposition alone. Newly created results or other ordinary-source paths still require individual normal content and rights review; the five pins are not a complete future result-file allowlist.

The existing `check_release_rights.py` metadata gate now reports verified result receipt identities and pending export holds, rejects changed or missing pinned receipts, and will not mark the release ready while the sanitize-before-export hold remains. It does not read result receipt bytes or excluded artifacts; this content review preceded pinning. In the attached Python 3.12.16 environment, all seven targeted metadata-policy tests passed. An in-memory execution of the same audit implementation against the exact 77-blob master metadata and nine independently Git-hashed curated notebook sources verified all nine notebooks, three SVG identities and five result receipt identities; it reported two exact legacy exclusions, one receipt export hold, three manual gates and no unreviewed paths. This run deliberately fetched no legacy artifact and did not execute a notebook. Existing audit mode still checks the curated source without asserting release permission. At that inspected baseline, the manual current-tree remediation, historical refs and actual-release-archive gates were all false.

### Owner-approved current-tree removal and remaining decisions

- The owner approved deletion of exactly the two blocked legacy paths from the current source tree on 31 December 2026. The candidate removes the two paths using tree metadata, without opening their bytes. Both historical exact Git identities remain in the ledger to prevent aliases and future reuse. This does not authorize an archive of their contents, history rewriting, visibility changes or publication.
- Historical/distribution remediation and any retention obligations remain separate owner decisions. The rights ledger records current-tree approval only; historical-public-ref and actual source-archive gates remain false. Verify the merged default-branch tree before considering the approved removal implemented there.
- Review source, figure and dependency licenses and exact aggregate candidate before any new publication. The repository code license is not an asset grant. Recheck all applicable terms and links at the approved release time.
- Review a separately prepared clean archive using its actual contents/manifest. Existing public repository/history availability is not an authorization to copy these materials into another public release. Do not mark the manual rights gates true until the evidence and owner action actually exist.



## Aggregate-only receipt candidate (2027-01-01)

The repository owner separately authorized current-branch sanitation and preparation of a historical cleanup plan. The exact pre-change receipt identity was Git blob `4c2522d38bae361713cb26f6333b750f9063ae18` (10,242 bytes), pinned in the prior ledger. The candidate removes the complete ten-record MNIST error-row field and does not recreate, print or otherwise re-export its values. A structured comparison after field removal verified equality of every remaining field; the 9,271-byte candidate is Git blob `d7e0cd0975e1ea2304b050f660aa2615aabead50`. The current ledger records the new exact identity and `aggregate_candidate` disposition. The old identity is now denied regardless of path by both shared metadata guards. The candidate preserves the historical measurements, source/attribution, per-class confusion counts, aggregate metrics, training history, archive/split/source digests, CIFAR reference and synthetic regression. This is not a new experiment or blanket rights clearance.

The previous post-benchmark audit above is retained as a historical snapshot; it describes the superseded receipt, not the current candidate. Current-tree sanitation does not remove any prior commits, public branch heads, forks or caches. No actual source archive has been generated or reviewed. Both manual historical/public-ref and actual release-archive gates remain false, and every full benchmark or release requirement remains separate. See [retirement plan](retirement-plan.md) for the updated scoped historical-remediation proposal.


## Independent aggregate candidate receipt review (1 January 2027)

The original Stanford IMDB benchmark and CIFAR-10 distributor were reviewed
for local research use and attribution (Maas et al. 2011; Krizhevsky 2009), not
for blanket redistribution permission. The canonical IMDB archive and official
CIFAR-10 binary archive were checksum verified before use. The independently
rerun classical IMDB and three-epoch CIFAR-10 aggregate candidates are
[listed here](benchmarks/imdb-classical-2027-01-01.json) and
[here](benchmarks/cifar10-rerun-2027-01-01.json). Their exact Git blob identities
and sizes are pinned in the asset ledger. The classical receipt is explicitly
filtered to aggregate validation/test metrics, confusion counts, split and
source digests and execution provenance; the complete per-row error examples
are retained only locally. The CIFAR receipt is class-level metrics, histories,
counts, source/lock/checkpoint digests and comparison limitations; no images,
individual rows, weights or prediction arrays. Both were generated and
reviewed from actual candidate executions, keeping the prior aggregate
receipts and source attribution. The recurrent aggregate receipt is a separate
reviewed record. No release authorization, public-history cleanup or actual
source-archive review is implied; the pending gates remain unchanged.
