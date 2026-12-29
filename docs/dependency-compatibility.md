# Dependency compatibility decision record: Dependabot PR #28

Decision: **do not merge the standalone protobuf 5.29.6 update**. On the exact
head `5402194ce8363704a083225e15848db613693a3c`, the neural Python 3.12
hash-locked clean install failed in [hosted job 161203012366](https://github.com/Akshat4112/machine-learning-case-studies/actions/runs/52132688977/job/161203012366)
with dependency resolution failure. The project currently pins
tensorflow-cpu 2.17.1 and Keras 3.6.0; pip's package metadata constrains
TensorFlow's protobuf dependency below 5.0.0dev (with additional excluded
4.21 versions). The proposed 5.29.6 cannot satisfy that constraint.

This is a demonstrated compatibility blocker, **not** a claim that the
current protobuf is secure or that a specific vulnerability is exploitable.
Do not bypass dependency resolution, hand-edit hashes, suppress checks or use
`--no-deps` to force the update.

## Safe resolution

1. Confirm the Dependabot advisory/target and current TensorFlow/Keras/Python
   compatibility from primary package metadata and release documentation.
2. Select a supported TensorFlow/Keras combination accepting a compatible
   protobuf version, considering Python 3.11 and 3.12 CPU wheels and all
   current direct dependencies. If a security fix exists in the supported
   protobuf range, evaluate that smaller change independently.
3. Edit direct dependency manifests (not generated hashes manually);
   regenerate **both** platform-specific neural locks using the documented
   resolver, including exact transitive constraints and hashes. Verify
   whether core locks also need coordinated updates.
4. In independent clean Python 3.11 and 3.12 Linux x86_64 CPU environments,
   install with `--require-hashes`, run `python -m pip check`, import
   TensorFlow/Keras, run the complete unit and notebook smoke suites, and
   revalidate any training/model-loading behavior related to the upgrade.
   Hosted CI must pass exact proposed head; compare relevant manifest and
   baseline metrics before claiming compatibility.
5. Open one coordinated dependency PR and supersede the incompatible
   standalone PR only after reviewed integration. Leave PR #28 unmerged
   while this work is pending.

No dependency versions or lockfiles are changed by this decision record.
