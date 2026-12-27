# Legacy personal-image example: retirement plan

**Decision pending repository owner approval.** The current repository
contains an older face-attribute notebook with image outputs derived from
external material. CelebA's [original agreement](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
restricts usage to noncommercial research and disallows further copying,
publication and distribution of dataset portions. Do not interpret the
repository MIT notice as permission to publish images or perform inference
on people's attributes.

The proposed educational substitute is
[24. Synthetic Object Classification.ipynb](../24.%20Synthetic%20Object%20Classification.ipynb),
which uses procedural geometric objects, a seeded offline workflow, a
baseline, separate validation/test splits, and original generated visuals.
It contains no biometric or personal data, and no new face inference or
download is needed. It is not a benchmark of photographic vision tasks.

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
2. Seek explicit permission for current-tree removal of the legacy
   notebook/output and any remaining unverified files. Review each
   artifact's acquisition rights, image rights, and consent as applicable.
   If a record is legally required, store it only where authorised, with
   appropriate access controls.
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

This pull request does not delete the original notebook, copy its saved
outputs, change the code licence, alter Git history, or change repository
visibility. The rights and retirement issues remain open until the owner
approves and the approved remediation is verified.
