# Curated portfolio release gate

Status: pending. This checklist is preparation for issue #21; it is not itself
an executable benchmark, a release, or evidence that all cases work.

## Required

- [ ] Rights and provenance assessment complete (issues #6, #16, #18).
  Keep unverified third-party data, images and weights out of new outputs;
  historical-material remediation requires explicit maintainer approval.
- [ ] Supported environments and hashes recorded (#7); clean install from
  documented lock works on the stated platform.
- [ ] Shared data/split/evaluation conventions applied (#8).
- [ ] Prioritized cases: NumPy RNN (#9), IMDB (#10), regression (#12),
  CIFAR-10 (#17); remaining retained notebooks (#11, #13–15) pass their stated
  acceptance checks or are accurately labeled as legacy/optional.
- [ ] PR CI and clean offline notebook execution passed (#19), with failure
  on execution error. Verify exact candidate commit; skipped tests recorded.
- [ ] Notebook outputs either freshly generated with evidence or cleared;
  historical outputs are never treated as current results.
- [ ] README catalogue, installation steps, links, license notice, and visual
  descriptions checked (#20). CI badge only after workflow actually runs.
- [ ] Release notes state what works, what needs external data/compute and
  which evaluations remain unexecuted. Do not mix synthetic smoke metrics
  with held-out benchmark results. Include exact command and artifacts for
  every published result.
- [ ] Review all code and data/asset/model licenses separately; preserve
  authorship and citation; maintainer explicitly approves any public release.

## Suggested result manifest

Record study, exact Git commit, dataset source/version and SHA-256, license,
train/validation/test protocol and hashes or IDs, environment/lock, random
seed, command, model/baseline config, timestamp, hardware/runtime, metric
name/definition, sample coverage, status and known limitations. For optional
full training, store weights/predictions outside Git and share only after
provenance and redistribution review. A failed or unexecuted run is not a
verified benchmark.
