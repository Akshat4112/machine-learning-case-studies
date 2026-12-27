# Case-study and evaluation template

Use this outline for each retained notebook. The repo historically documented
examples rather than a verified uniform benchmark; distinguish executed
modernized cases from optional or historical notebooks. Do not mix smoke data
and corpus-level results in a single score table.

1. **Problem and scope.** Define the task, intended learning objective, target
   variable, intended use and limitations. State whether code is a learning
   example or a research experiment.
2. **Data manifest.** Name each source, exact version/revision, authorized
   acquisition URL, applicable terms/license, whether redistribution is allowed,
   exact schema and local checksum/size of actual inputs. For generated fixtures,
   document generation code path, seed, shape and parameters instead. Use ignored
   `datasets/`/`artifacts/`; never commit restricted samples or unexplained weights.
   See the repository's asset/provenance audit before using legacy materials.
3. **Protocol.** Preserve official train/development/test partitions where known.
   Otherwise record exact seeded split IDs, counts, class balance and grouping
   constraints. Guard against duplicate/group leakage, fit vocabulary/normalizer
   and other preprocessing on training only (separately inside each CV fold).
   Do not tune against the held-out test set. Describe how validation selects the
   frozen configuration or checkpoint and evaluate test only after selection.
4. **Baseline and model.** Report a simple baseline, model architecture and
   training configuration; explicitly identify seeds, dimensions, loss and
   optimizer. Compare on identical splits. Include only original/authorized
   architecture figures, ideally derived from implemented code.
5. **Metrics.** State exact definitions, averaging convention, class support
   and sample counts (e.g. macro-F1 for multiclass; MAE/RMSE for regression).
   For every score, say if it comes from a generated fixture, validation or final
   held-out set. Provide relevant errors/limitations, never inferred scores.
6. **Reproduce.** Provide exact environment lock, repository revision, run
   command, configuration and observed evidence. Keep logs/results under ignored
   `artifacts/`; aggregate authorized metrics and run manifest can be included in
   a reviewed result release. Preserve immutable benchmark inputs and report
   runtime/platform and failures/skips separately.

## Example input manifest for an offline synthetic fixture

```json
{
  "name": "generated regression fixture",
  "source": "ml_case_studies/evaluation.py:synthetic_regression_fixture",
  "version": "v1",
  "license": "project code (MIT)",
  "seed": 42,
  "schema": "80 rows, 4 numerical features; continuous target"
}
```

For externally acquired data, include an approved source and its terms, version,
file hashes and sample schema without copying the data into this repository.
Do not confuse code licensing with third-party input rights.

The shared `ml_case_studies.evaluation` helpers check exact train/validation/test
IDs for duplicate/overlap, provide a reproducible synthetic fixture, compute
local SHA-256 checksums, and produce a run manifest with exact code revision,
environment, split hashes/counts, seed, dataset metadata and metric definitions.
Pass stable IDs for the actual experimental unit; disjoint file-row IDs are not
sufficient by themselves when samples share people, documents or other groups.
Use a sklearn pipeline (or equivalent separately fitted transforms) to avoid
preprocessing leakage; the unit tests illustrate this with a held-out distribution
shift. Record actual metrics separately only after a successful run. Retaining
these helpers is not evidence that every legacy case satisfies the protocol.
