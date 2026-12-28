# Repository artifact policy and historical size review

Metadata-only audit, 2026-12-28. The inspected default branch was
`244d667beff9898af8b106fbbc725dd4da475d1d` (master). No unattributed H5, personal-image
notebook, dataset, or historical binary blob was downloaded, rendered or
deserialized. Git object IDs identify bytes; they are not evidence of
ownership, safety or redistribution permission.

## Current large artifacts

The recursive current tree has 47 tracked blobs. Its only blobs exceeding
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

The repository API reported 300,717 KiB (~293.7 MiB) including objects/history;
this differs from sums of uncompressed Git blobs. A fresh metadata-only scan
of 35 default-branch commits (32 distinct root trees) successfully returned
26 complete recursive trees. Across those 26 trees,
3,125 unique blob IDs accounted for 266,638,375 uncompressed bytes
(~254.3 MiB); 6 tree queries exceeded or failed the connector's
response boundary and were not counted. This is a conservative lower bound,
not a new full history audit or clone size. The earlier, independently
reported six-tree audit in the [retirement plan](retirement-plan.md) found
16,250 distinct blobs (~312 MiB), including retired face/smile and animal
datasets. Do not add these two partly overlapping totals.

| Larger historical training artifact (metadata only) | Exact bytes | Git blob SHA | Disposition |
|---|---:|---|---|
| Neural Networks from Scratch improvement checkpoint 001 | 17,436,792 | `2217a364acf1b19daa8fe1b23886079875e217f5` | Historical; no current consumer or verified provenance |
| Improvement checkpoint 002 | 17,436,792 | `ad878a9a5363d4a4534e430dd90ff38a42ba1edb` | Historical; no current consumer or verified provenance |
| Shallownet weights | 815,384 | `5bf48288201144bf0589a5837ebb71d9ff10af40` | Historical; no current consumer or verified provenance |

No direct link to historical personal data is included. This scan excludes
other branches, tags, forks, caches and releases; a more complete retention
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
outputs/execution counts in curated notebooks. The legacy H5 and notebook
are not read by this check if unmodified; their existence is not compliance.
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
