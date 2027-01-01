# Legacy personal-image example: retirement plan

**Normal current-tree removal approved on 31 December 2026.** The owner
approved removal of the older face-attribute notebook and unverified orphan
model only, without rewriting history or changing repository visibility. The
historical notebook had image outputs derived from external material. CelebA's [original agreement](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
restricts usage to noncommercial research and disallows further copying,
publication and distribution of dataset portions. Do not interpret the
repository MIT notice as permission to publish images or perform inference
on people's attributes.

The active educational substitute is
[24. Synthetic Object Classification.ipynb](../24.%20Synthetic%20Object%20Classification.ipynb),
which uses procedural geometric objects, a seeded offline workflow, a
baseline, separate validation/test splits, and original generated visuals.
It contains no biometric or personal data, and no new face inference or
download is needed. It is not a benchmark of photographic vision tasks.

### Verified replacement evidence

Run from the documented core environment with:

```sh
python -m ml_case_studies.synthetic_shapes
python -m unittest discover -s tests -p 'test_synthetic_shapes.py' -v
```

The [aggregate receipt](synthetic-shapes-retirement-receipt.json) records
the executed source SHA-256, dependency versions, split fingerprints and
metrics from a bounded test on 29 December 2026. Its actual local CPU
versions differ from the supported core lock; it is not a canonical
pinned-environment receipt. The exact entry-point and six focused tests
executed in-memory because local writes were unavailable. Hosted
reproducibility checks separately exercise the locked notebook/test
workflow. On Python 3.12 core CI, the explicit synthetic-shapes entry-point
step now emits the checkout identity, lock/source/test SHA-256, runtime and
installed dependency versions, and the complete aggregate result. The [canonical CPU receipt](synthetic-shapes-canonical-receipt.json)
records the successful 31 December 2026 run on the exact tested PR merge
tree, with a hash-lock install and `pip check`. It reproduces the earlier
local receipt completely (all split fingerprints, validation scores and
aggregate metrics match); the earlier local receipt is unchanged. This
is not an independent release-candidate rerun or a rights/remediation approval.

The generated circle/square/cross data use independent seeds 123, 456,
789 and 360/120/120 balanced train/validation/test samples. Integrity
checks enforce declared split identity, label counts/ranges, exact
ordered IDs and exact pixel-byte disjointness. Images/labels are
represented in the receipt solely by aggregate SHA-256 digests of
ordered little-endian float32/int64 arrays; no arrays or per-image records
are exported. The validation macro-F1 selected C=10.0 from the
predeclared grid. The held-out 120 generated samples scored 95.83%
accuracy (115/120) and macro-F1 0.95817 versus 33.33% accuracy and
macro-F1 0.16667 for the majority-class baseline. The documented weighted
F1 is now recorded alongside macro-F1; both agree here because the
generated test classes are balanced. Error counts show five circles
predicted as crosses. This is a fixed-seed synthetic demonstration: the
same underlying generator and handcrafted geometric features are shared
across splits, and exact pixel disjointness does not rule out similar
shapes. Repeats of the same seeds are reproducibility checks, not new
independent tests or evidence of real-world generalization.

### Current-tree decision worksheet

At the reviewed pre-removal base, the legacy personal-image example was one
tracked notebook (3,000,997 bytes, verified by tree metadata only). Its
content, saved imagery and historical image blobs were not retrieved,
rendered or executed during this review. A prior audit identified
uncertain redistribution rights; this is not a rights clearance.

- The owner has approved normal current-tree removal of the entire legacy
  notebook and orphan H5. The candidate removes exactly these two tracked
  paths. No legacy byte contents, images or weights were read or copied.
  This decision does not establish retention or redistribution rights.
- Keep the already active synthetic substitute. Review complete tree metadata
  for the two path and exact blob-ID exclusions; future actual archive
  contents require separate review after rights gates are met.
- Decide separately what to do about reachable history and public copies.
  Any history/visibility changes, archival, deletion, or removal request
  require separate explicit authorization and careful rights review.
- Keep the retirement issue open until the approved disposition is merged
  and remaining package/rights checks are verified. No further cleanup or
  publication approval is implied by a green educational-experiment PR.

## Current tree vs. history

A metadata-only review of the historical master commit listing (28 commits,
26 distinct trees) found retired image datasets and model artifacts still
represented in Git history, even though their paths are absent from the
current tree. In six older complete recursive tree responses alone there
are 16,250 distinct blob IDs totalling 327,162,098 bytes uncompressed
(~312 MiB). This is a conservative lower bound over these six snapshots,
not a measurement of packed clone size, all refs, forks or caches. In those
six trees, historical face/smile dataset directory metadata accounts for
13,171 unique blobs (45,028,815 bytes; includes auxiliary files and
archives), while an animal-image dataset directory accounts for 3,000 blobs
(197,097,694 bytes). Exact rights, origins, and consent of this historical
material have not been established. No historical image or model blob was
retrieved, executed, or reproduced for this audit. Paths and direct links
to historical personal images are intentionally not published here.

## Owner decision and sequence

1. Stop featuring or re-executing the legacy example; exclude it and all
   uncertain outputs from portfolio and release packages. Do not tag a release before reviewing the generated source archives;
   manually excluding an asset from uploads does not remove it from source
   archives. Do not depend on it in CI. Keep the synthetic substitute as the active teaching
   example. Do not upload personal-image replacements.
2. The owner has explicitly approved current-tree removal of the legacy
   notebook and orphan H5. The candidate tree excludes both paths and their
   historical blob identities. Any retention obligation or non-public archival
   still requires separate rights review and authorization; no archival copy
   is created here.
3. Review historical refs and downstream copies with the owner. Deleting a
   notebook from the current branch does **not** remove old commits, tags,
   branches, caches, releases, or other people's forks. Because changing
   Git history can disrupt collaborators, agree scope and communications
   before any destructive cleanup or visibility change. If removal of
   sensitive or unlicensed content is necessary, coordinate with GitHub
   support and qualified counsel as appropriate. Do not move unclear
   imagery into another public repository or link to a historical location.
4. Verify the approved remediation against intended public refs, artifact
   listings and the actual release package. Record unresolved downstream
   copies or permissions. Do not assert complete eradication where forks,
   caches or third-party copies are outside maintainer control.

This candidate removes only the two approved current-tree legacy paths, not
historical Git objects. It does not copy saved outputs, change the code
licence, rewrite Git history, create archives, publish a release or change
repository visibility. The rights and retirement issues remain open until
the merged disposition and outstanding rights/package gates are verified.


## Verified default branch and historical-remediation proposal (2027-01-01)

**Current-tree removal is merged. Historical cleanup has not been authorized.**
The complete recursive metadata read of master commit
`72c6b2ecdd4fbe72de181d5f6fa1ca20674b3e23` contained 81 tracked blobs; neither
excluded path nor either exact blocked legacy asset identity was present. The
canonical locked synthetic replacement evidence remains unchanged. This check
did not retrieve any legacy notebook, image or model bytes.

The repository API reported public visibility and six forks. The then-listed
20 branch heads were all inspected via complete recursive Git tree metadata;
18 of those 20 still contained both historical excluded asset identities.
This is a tip snapshot, not an exhaustive graph of reachable objects. The
release list returned zero entries; the current connector could not enumerate
tags, so tag absence is not confirmed. Closed PR refs, hidden refs, forks,
clones, caches, links, externally retained copies and historical dataset/model
blobs are not reconciled by this review. A normal current-branch change
does not purge them.

Separately, the owner authorized aggregate-only MNIST receipt sanitation and
preparation of this cleanup plan. The candidate removes the held-out
row-level field, preserves every remaining receipt field, re-pins the
result, and denies the original receipt identity in both shared artifact and
rights guards. No original row values are recreated, printed or included in
the new receipt. The existing public Git history still includes the old
receipt; normal removal does not erase it. No archive or release is created.

### Proposed sequence (approval required before any remediation)

1. Freeze publishing and avoid creating new mirrors, history-bearing archives
   or refs based on uncleared historical content. A source-only release
   candidate produced from the remediated current tree is a separate scope;
   its contents may be safe to review, but cannot prove that public history,
   forks or downstream copies have been reconciled. The current strict
   release policy therefore remains blocked.
2. With the owner, confirm rights and retention requirements with qualified
   advice where necessary. Decide whether historical retention is permitted
   or whether removal from reachable public history is necessary. Inventory
   all actual branches/tags/PR refs, collaborators, releases, forks and
   downstream copies using authorized metadata access. Avoid fetching
   uncertain legacy assets merely to populate an inventory. Record remaining
   unknowns and responsible parties. Do not select or delete branches,
   change visibility, rewrite history, or request third-party action yet.
3. If coordinated history removal is selected, first obtain explicit
   authorization for exact refs, retention requirements, affected
   collaborators, proposed rewrite and external communications. Simulate
   the rewrite in a disposable, wholly synthetic repository first. Use
   maintainer-controlled procedures under approved access, verify resulting
   ref identities and exact path/blob exclusions without exporting legacy
   content, and prepare collaborator recovery instructions. A history rewrite
   changes commit IDs, can disrupt open pull requests and clones, invalidates
   old commit links, and may leave remote PR refs, forks or caches intact;
   ordinary deletion of branch tips is not a history-erasure guarantee.
   Do not create a backup or mirror of restricted material unless separately
   permitted. If needed, agree with the owner on a hosting-support request
   and appropriate counsel before contacting anyone.
4. If documented retention/exclusion is instead selected, first establish a
   defensible rights basis and permitted disposition for existing public
   objects; a decision to exclude them from future packages alone is not a
   rights assessment of existing copies. Record residual risks and actual
   independently reviewed evidence. Do not mark the historical-public-ref
   gate complete merely because removal is inconvenient.
5. After approved historical disposition and independently reviewed release
   gates, inspect actual source ZIP/TAR members and licensing notices at the
   exact clean candidate. Confirm all blocked identities/paths and raw-data
   fields are excluded; retain aggregate evidence and required attribution.
   Record the exact archive verification, but do not tag or publish without
   a separate explicit release decision.

The current proposal authorizes no deletion, force push, repository
visibility change, new public archive, cache-removal request or external
communication. Issues #6 and #16 remain open pending the owner's rights and
historical disposition; issue #21 has its separate release requirements.
