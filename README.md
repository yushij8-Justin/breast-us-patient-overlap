# Online Resource 2

Paired analysis of patient overlap after duplicate screening in breast ultrasound classification with ResNet-18 features

## Reproduce the study

See [reproduction/README.md](reproduction/README.md) for source links, file checksums, pinned versions and the full command. The analysis requires the BUS-BRA and SMC-LUD archives and the specified ResNet-18 weights. Obtain each under its own terms. This archive contains no images, masks, model weights, case lists or subject-level predictions.

The primary analysis compares the source of a single added training image, keeping the test image, training size and diagnostic class fixed. Use the BUS-BRA primary row of contrasts.csv for the paired effect and its conditional confidence interval. The separate liver experiment fits new models and has a different endpoint. The bootstrap conditions on the selected background, pairing, images, representation and diagnostic mix.

A local CPU run with the documented macOS arm64 environment reconstructed the original results from the three input files. All 12 aggregate tables matched the reference files byte for byte. The R cross-check passed. Exact binary agreement on other hardware has not been evaluated. The reference files in reproduction/expected contain aggregate results only. The code compares them after estimation.

## Check a new partition

See [split_audit/README.md](split_audit/README.md) and the final page of Online Resource 1. This is a separate teaching example. It takes coded memberships and externally screened flags as input and has no role in calculating study outcomes. Report counts without sharing the underlying keys. Place summary counts for each pair of partitions into the blank split_audit/report_template.csv if desired.

## Quick verification without study data

From the extracted directory, use Python 3.12 with the dependencies listed in reproduction/requirements.txt. The second command also works with the Python standard library alone.

```sh
python -B reproduction/run.py --self-test
python -B split_audit/test_audit.py
```

The two checks exercise synthetic examples. Full reproduction separately requires the source files. SHA256SUMS.txt records the contents of this resource. OpenAI Codex assisted with coding and testing. No publication, code license or reuse rights for third-party inputs are implied by this copy.
