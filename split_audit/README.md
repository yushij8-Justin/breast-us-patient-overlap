# Checking a partition before model fitting

This optional example accompanies the checklist in Online Resource 1. It does not generate any of the study results. The example records are invented. The tool reports only aggregates and does not read images, determine identity, compute hashes or classify lesions.

Use one manifest per split, fold or fitted model. Use locally coded keys only. Freeze the membership, resolve aliases across sites and verify the key type before running the audit. Do not pool folds. Each image needs one unique image_key, a unit_key representing the chosen grouping and an exact partition name (train, validation or test). Use a common namespace across partitions. Keep missing unit keys blank. The tool treats common missing-value strings such as NA and unknown as missing. It compares all other strings exactly and rejects surrounding whitespace. The example contains an intentionally unresolved key.

Each optional pair in the flags file must refer to two images in different partitions. Pass only flags from the same split. Unordered repeats count once. The input does not establish whether screening was comprehensive. Use --screen-complete only when every cross-partition pair in this manifest was screened and the file includes all flags. A completed screen with no flags requires an explicit header-only file. If no file is supplied, the match count is null. For partial screens counts are lower bounds. The count of shared keys lacking a same-key flag is null unless completeness is explicitly declared.

## Run offline

Use Python 3.10 or later in this directory. Only the standard library is required.

```sh
python -B test_audit.py
python -B audit_split.py synthetic_split.csv --key-type case --flags synthetic_flags.csv --screen-complete
```

Compare with expected.json. For training versus testing, one known key occurs on both sides without a same-key flag. A different pair triggers a flag across two different keys. An unlinked image prevents complete identity assessment. Each finding requires its own action. Keep the same patient in one partition for a new-patient evaluation. Resolve flagged images against their source. Document unresolved links and rerun the audit after exclusions or regrouping.

The output separates distinct keys, unique flagged pairs and affected images on the right side of each comparison. These counts cannot be added. A case key, folder name or locally assigned pseudonym cannot on its own establish patient identity. Even a valid run with zero intersections is conditional on the supplied mapping. Keep local files, especially keys and image-level flags, out of shared results. Review small counts before release.
