# Repository artifact policy and historical size review

Metadata-only audit refreshed at `beecb8c4d459796dac367d69a8c2b2fdadcb12f5`
(master), after the receipt-validator merge. The repository API described the
repository as public at this inspection; this proposal does not change
visibility. No unattributed H5, personal-image
notebook, dataset, or historical binary blob was downloaded, rendered or
deserialized. Git object IDs identify bytes; they are not evidence of
ownership, safety or redistribution permission.

## Current large artifacts

The recursive inspected tree has 77 tracked blobs (31,601,865 bytes uncompressed). Its only blobs exceeding
1 MiB are listed here.

| Artifact | Exact bytes | Git blob SHA | Current decision |
|---|---:|---|---|
| `models/cats_and_dogs_small.h5` | 27,664,944 | `64ea4b02287c8d3b87d485e79f43427d1ecb2b78` | Unverified HDF5-named artifact, not loaded. No supported current consumer. Excluded from future release; owner-approved removal pending. |
| Legacy face notebook | 3,000,997 | `7b9c62865cf93a3ce3fae99d49cf1e9d0bc73c70` | Rights/output review unresolved. Not loaded or executed. Exclude from future source archive. |

The default branch's old cat/dog notebook filename suggests a possible
origin, but cannot establish that it generated the exact H5 object.
A historical alias of the identical H5 blob is `cats_and_dogs_small.h5`.
An H5 filename does not prove a valid Keras model or identify framework,
training dataset, original author, consent, or license. Needing no
external weights is a design property of the curated replacement suite.
A verified reimplementation would train from source and permitted data, not
reuse this object.

## Historical storage findings

The repository API reported 300,985 KiB (~293.9 MiB) including
objects/history; this differs from sums of uncompressed Git blobs. A
metadata-only scan of 40 default-branch commits (35 distinct root trees)
returned 29 complete recursive trees. Across those 29 trees, 3,176 unique
blob IDs accounted for 267,055,562 uncompressed bytes (~254.7 MiB); six
tree queries exceeded or failed the connector response boundary and were
not counted. Four distinct serialized-model/array blob identities in this
partial history accounted for 63,353,912 bytes. This is a conservative lower
bound, not a full history audit or clone size. The earlier, independently
reported six-tree audit in the [retirement plan](retirement-plan.md) found
16,250 distinct blobs (~312 MiB), including retired face/smile and animal
datasets. Do not add these two partly overlapping totals.

The inspected named-ref/PR-tip inventory covered 16 branch tip entries
and 20 pull-request head entries (21 distinct commits, 20 distinct trees;
18 complete recursive trees, two failed). All 16 branch tips and all 18
completely inspected PR head entries still contained both current excluded
blob identities. No tags or GitHub Releases were listed at the check.
These are bounded tip metadata observations, not an assertion about all
reachable objects, forks, caches, or owner rights. This makes an isolated
current-tree removal insufficient for historical remediation.

| Larger historical training artifact (metadata only) | Exact bytes | Git blob SHA | Disposition |
|---|---:|---|---|
| Neural Networks from Scratch improvement checkpoint 001 | 17,436,792 | `2217a364acf1b19daa8fe1b23886079875e217f5` | Historical; no current consumer or verified provenance |
| Improvement checkpoint 002 | 17,436,792 | `ad878a9a5363d4a4534e430dd90ff38a42ba1edb` | Historical; no current consumer or verified provenance |
| Shallownet weights | 815,384 | `5bf48288201144bf0589a5837ebb71d9ff10af40` | Historical; no current consumer or verified provenance |

No direct link to historical personal data is included. The historical walk is confined to default-branch history and the listed
tip inventory; it excludes unenumerated refs, forks, caches and release artifacts; a more complete retention
and legal review is necessary before any history rewriting or publication.
A normal removal commit would reduce the current tree by 30,665,941 bytes
(~29.25 MiB) if both large files were removed. It would not remove their
historical objects or guarantee a smaller full clone.

## New contributions and CI

Use source, configuration, commands and checksums, not generated model
weights or datasets. `.gitignore` now covers local models, checkpoints,
generated files and common binary formats. Existing tracked files do not
become untracked merely because they are ignored.

The [changed-artifact guard](../scripts/check_artifacts.py) examines names
and sizes **before reading content**. It rejects new/modified generated
directories, common model/serialized array formats, the excluded legacy
face notebook, blobs over 10 MiB, credential-like content and any saved
outputs/execution counts in curated notebooks. Exact previously recorded legacy blob identities are also denied for
new/modified aliases before content reads. The legacy H5 and notebook
are not read by this changed-artifact check if unmodified; their existence
is not compliance. A byte-different copy may still require separate rights
review; passing this guard is not a licence. The full-tree rights and
release-readiness audits also reject previously blocked Git blob identities
under alternate names (including curated notebook and README aliases)
using tree metadata, before opening their bytes. This closes the gap between
a changed-file guard and an independent exact-candidate release audit. The
rights checker additionally rejects excluded identities from the ledger under
any name; these alias findings fail its regular CI audit as well as release mode.

The previous group runner and neural CI pre-check discovered candidates by
parsing every top-level notebook, which unnecessarily opened the excluded
legacy notebook. Group selection now uses the curated source allowlist
*before* any notebook parse. Explicit execution is restricted to that list;
the runner rejects unknown, nonregular/symlink, missing and oversized
paths, and then validates the selected notebook's assigned smoke group.
Both core and neural CI call that same entry point directly. This does not
prevent a normal Git checkout from materializing tracked files; the
uncleared files still exist and are not cleared by the smoke tests.

The [Git attributes](../.gitattributes) mark the two excluded current paths
`export-ignore` in local Git archives. A unit test creates an entirely
synthetic repository with inert placeholder contents at the two names and
checks the actual TAR member list from `git archive`. This is a reversible
defence-in-depth measure, not removal from the public tree/history or an
assurance about hosted ZIP/TAR archive generation. Do not generate or
distribute the real release archives before owner/rights gates are met.
Run the guard with:

```sh
python scripts/check_artifacts.py --base BASE_COMMIT --head CANDIDATE_COMMIT
```

For a future genuinely necessary, independently reproducible and authorised
model artifact, document source/data terms, permitted distribution, creating
command, framework, format, SHA-256, intended consumer and safe loading
procedure. Use separately approved artifact storage; LFS is storage, not a
license. Never migrate unverified material into a release, LFS, a mirror or
a new public branch.

## Remediation decision gate

1. Request explicit owner approval for a normal current-tree removal of the
   orphan H5 and excluded notebook. Do not load either; a source-backed
   alternative can be rebuilt separately if educationally valuable.
2. After approval, remove the approved paths in a reviewed commit; validate
   the actual generated ZIP/TAR source archives do not include excluded
   objects. A reversible Git commit does not erase historical blobs.
3. Separately obtain an agreed retention/history-remediation decision.
   Assess public refs, forks, caches, collaborators and applicable rights.
   Coordinate with hosting support and qualified counsel where necessary.
   Do not undertake a destructive history rewrite or visibility change
   without explicit approval.
4. Only after rights and exact source/archive checks pass consider an
   approved release. Do not claim historical erasure or downstream removal.

See [asset provenance](asset-provenance.md), the [retirement plan](retirement-plan.md)
and [release checklist](release-checklist.md).

## Independent release preflight (#21)

At the inspected tree the two excluded blob identities remain and both the
rights and strict release check must remain blocked. The current-tree
uncompressed reduction from approved removal would be 30,665,941 bytes
(97.04% of the inspected tree's uncompressed tracked bytes), but neither
history nor the public archive/fork/cache state would thereby be resolved.
The separate release work needs an independently reviewed candidate, exact
clean-install/smoke checks and complete, candidate-bound experimental
receipts; component receipts and this metadata scan cannot stand in for
full recurrent training, rights clearance or independent reruns. Continue
to use the [release checklist](release-checklist.md) and its strict receipt
gate. No tag, release, upload, deletion or history rewrite is proposed
here.
