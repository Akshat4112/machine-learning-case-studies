# Repository artifact policy and historical size review

## Baseline metadata (master at 3a0879a)

| Artifact | Size | Git blob SHA | Current decision |
|---|---:|---|---|
| `models/cats_and_dogs_small.h5` | 27,664,944 B (~26.38 MiB) | `64ea4b02287c8d3b87d485e79f43427d1ecb2b78` | Still tracked; excluded from new publication/use; ownership, training provenance, format, licence and current consumer not established. No model load performed. |
| Legacy face notebook | 3,000,997 B (~2.86 MiB) | Not a new release artifact | Exclude from release/execution; owner-approved removal pending. |

The complete current tree contains 12 tracked files; the GitHub repository
metadata reported 300,273 KiB (~293 MiB), including history. That size is
not the same measurement as uncompressed object sizes. Older snapshots
include at least two historical training checkpoints of 17,436,792 bytes
each and a further 15,062,752-byte output model; other large archived
material includes a dataset archive. The history figures and their scope
are documented in [retirement plan](retirement-plan.md).

No current code consumer of the cat/dog H5 is identified. There is a
historical cat/dog notebook path, which suggests an origin but is not
proof that it generated this exact blob. Do not inspect or run serialized
weights with an unverified origin.

## New contributions

- Prefer source, configuration, checksums and commands over binary weights.
- Keep caches, local data, generated notebooks/plots, checkpoints and
  training logs untracked. Git ignore patterns do not retroactively
  untrack an existing file.
- Review new additions over 10 MiB before merging. New binaries require
  explicit approval, individual licence/provenance, intended consumer,
  checksum, creation command and purpose. CI should enforce the limit for
  newly changed blobs without pretending the pre-existing legacy file is
  compliant.
- For an independently reproducible, authorised model artifact that is
  genuinely necessary, use release artifact storage or approved external
  storage and provide a manifest with cryptographic checksum, formats,
  dependencies, dataset/source terms, and safe loading instructions.
  Git LFS is storage, not evidence of rights or safety.
- Do not silently relocate uncertain or restricted material to releases,
  LFS, a new public branch/repository, or a public download mirror.

## Proposed cleanup

Exclude legacy weights and personal-image example from any new
portfolio promotion or release. Request owner approval to remove the
unneeded current weight from Git and to reconcile the historical objects.
Before any approved history remediation, assess affected refs and
collaborators and record expected consequences; confirm maintenance
strategy and verification independently. A smaller present-day working
tree does not establish a smaller clone or elimination of old datasets.
No destructive action is part of this PR.

Maintain `docs/asset-provenance.md` alongside the code and check the
rights and artifact gate on every new release.
