# Text classification and sequence modeling case studies

Four legacy instructional notebooks are rewritten in place so their original URL paths remain stable. The old saved exceptions, outdated metrics and incomplete outputs are intentionally not retained as evidence.

| Notebook | Offline check | Optional work |
| --- | --- | --- |
| 01 Movie review sentiment | Binary multi-hot regression; majority, TF-IDF/logistic, binary-feature MLP | Full Keras packaged IMDB |
| 02 Reuters newswire topic classification | Three-class toy fixture; same classical / neural baselines and multiclass metrics | Full Keras packaged Reuters |
| 08 Word embeddings | Word/character indexes, unknown/padding, deterministic SHA-256 buckets, random lookup dimensions and token coverage | Rights-cleared local text embedding file; report coverage only |
| 10 Recurrent models in Keras | Tiny SimpleRNN vs LSTM actually trains with CPU Keras, separate history and held-out results | Full Keras packaged IMDB run |

## Run

Use the repository's supported core environment for notebooks 01, 02, and 08, and optional Keras/TensorFlow CPU environment for 10. Run from the repository root with these environments activated. The test module also runs from the core environment, skipping only the optional real neural training test when not installed.

```bash
export ML_CASE_MODE=smoke
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 CUDA_VISIBLE_DEVICES=-1
python -m unittest discover -s tests -p test_text_case_studies.py -v
```

Open the respective notebooks using the activated environment's Jupyter kernel and run all cells in order. With the optional neural environment, notebook 10 trains both models on the toy fixture; core-only users get an explicit skipped-training message. The repository notebook smoke runner discovers opted-in notebooks through their `ml_case_studies.smoke` metadata. It executes only synthetic smoke examples by default.

All outputs written by the notebooks go under `artifacts/text/`, not versioned dataset or weight files. Source notebooks remain output-free. Reports include class support, exact split fingerprints, validation candidates, held-out accuracy and macro/weighted F1, confusion matrices, misclassification IDs, runtime and software versions. The recurrent report also includes per-model training/validation histories and chosen epoch. Numerical results from tiny contrived examples are not comparable to benchmark datasets. A full benchmark requires a provenance-reviewed run on a frozen commit and environment; do not make tuning decisions from held-out scores.

MLP candidates use a deliberately fixed small iteration budget. The implementation reports convergence warnings; nonconvergence is not a successful convergence claim. Model selection uses validation macro F1 (important for imbalanced labels) and records weighted F1 and per-class support so minority classes are not obscured. Reuters labels are integer class IDs from the supplied data; no guessed topic-name mapping is applied.

## Optional genuine data and vector files

Default code runs on original synthetic documents and does not download data. Access to an upstream loader does **not** establish redistribution permission. The optional Keras datasets are not included in the repository. Review the upstream source, the applicable corpus terms, retrieval version and permitted use before obtaining data. Whole-corpus results remain pending this data/provenance review and a genuine run:

- [Keras IMDB sentiment classification dataset](https://keras.io/api/datasets/imdb/) (upstream: [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/)).
- [Keras Reuters newswire topic classification dataset](https://keras.io/api/datasets/reuters/). Verify the Reuters corpus and Keras packaged derivative's rights; do not assume MIT covers them.

After confirming access and use rights (this is not granted by the project), unset the smoke setting and explicitly opt in:

```bash
unset ML_CASE_MODE
export ML_CASE_STUDIES_DATA=keras
export ML_CASE_STUDIES_DATA_APPROVED=1
```

Run the desired notebook in the optional neural environment. The loader uses Keras's packaged default train/test split and a fixed loader seed of 113, then makes stratified validation from the supplied training pool with seed 42. Represent integer word IDs as opaque strings, skip reserved padding/start/unknown IDs, and fit frequency/IDF/vocabulary solely on the internal training partition (not the supplied test set). Published reports must record the upstream data revision/checksum, split boundaries, commit and exact command; the notebook report provides the transformed split fingerprints. The upstream integer IDs themselves are supplied by Keras, not a tokenizer trained here. No corpus text is printed or copied into the repo.

For pretrained vectors, supply a local authorized, whitespace-delimited vector file and record its specific source, revision/license and expected SHA-256 (e.g. [GloVe project](https://nlp.stanford.edu/projects/glove/), subject to appropriate input-use rights). The test suite verifies parsing with a generated local file. Keep downloaded files private, out of Git:

```bash
unset ML_CASE_MODE
export ML_CASE_STUDIES_DATA_APPROVED=1
export ML_CASE_STUDIES_VECTOR_PATH=/path/to/authorized/vectors.txt
export ML_CASE_STUDIES_VECTOR_SHA256=<recorded-sha256>
export ML_CASE_STUDIES_VECTOR_DIM=100
```

The optional notebook 08 path streams only matching vocabulary rows after verifying the file hash and reports matched rows/coverage; it does not claim pretrained embeddings improve downstream accuracy. The tiny learned embedding in 10 is trained only from the training split.

## Verification scope

Local source-cell execution on Python 3.12 using the repository-compatible locked environments verified all four notebooks (using the synthetic fixture) without a cell exception. The optional recurrent notebook actually fit both architectures for two epochs and evaluated the frozen checkpoints on 16 toy test documents. Notebook 01 evaluates 16 and 02 evaluates 24 toy held-out documents; notebook 08's lookup and hashing checks use original local toy strings. The unit test covers nine core cases plus a real one-epoch optional neural comparison. The sandbox blocks Jupyter kernel socket binding; actual Jupyter-kernel validation is delegated to the hosted notebook CI gate and is not claimed complete here. No genuine dataset was downloaded, no external pretrained vectors loaded, and no new full-corpus metric is claimed.
