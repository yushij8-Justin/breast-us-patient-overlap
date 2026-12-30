# Reproducing the paired ultrasound experiment

This directory contains a complete analysis for the two specified ultrasound releases. It rebuilds the cohorts and training sets from the original ZIP files, extracts image features, fits the models and generates 12 aggregate CSV tables. No project checkout, private cohort lists, saved predictions, network connection or pretrained model download is needed during the run. The original ZIP files and pretrained weights must be acquired separately.

The primary comparison changes one training image. Each breast test image is fixed. The alternative donors are a companion image of that test patient and an image of a different patient with the same biopsy diagnosis. Both conditions use the known test diagnosis to select training data. The contrast measures a change in apparent probability error under this controlled intervention. It cannot estimate performance on new patients or the bias of an arbitrary train–test split.

## Obtain the inputs

Use the original, unmodified ZIP files. File names on disk may differ. The program checks archive sizes, SHA-256 sums and ZIP integrity before processing the images. It checks the full weight digest before loading the model.

| Input | Source | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| BUS-BRA 1.0 | [Zenodo record 8231412](https://zenodo.org/records/8231412) | 133917740 | `ba3e6ed19cc37c682d8d39e25435bbf8a555a12cb7e641b5f2117685c95580ff` |
| SMC-LUD version 3 | [Figshare release](https://doi.org/10.6084/m9.figshare.31112716.v3) | 1328048074 | `754b629f2b98e22b4b8466ec01831a932183ca836de4bc377daee9aa678f9d70` |
| TorchVision ResNet18_Weights.IMAGENET1K_V1 | [PyTorch weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) | 46830571 | `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec` |

Credit BUS-BRA to Gómez-Flores, Gregorio-Calas and Coelho de Albuquerque Pereira (UFRJ PEB/COPPE). See the [dataset article](https://doi.org/10.1002/mp.16812) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The analysis orders the source records, computes image fingerprints, and converts and resizes images. The crop branch also removes borders. Credit SMC-LUD to Tak and colleagues. Follow the noncommercial research restriction in the [source article](https://doi.org/10.1038/s41597-026-07023-7). Respect each release's access and reuse terms. No source data or trained weights are distributed here.

## Set up and run

The reference environment used Python 3.12.16 on macOS arm64 with a CPU. The direct Python dependencies are pinned in `requirements.txt`. The optional second-language audit used base R 4.6.1. Each worker uses a single computational thread. At most three feature workers or four fitting workers run concurrently. Work on a private volume with space for the inputs, temporary files, extracted features and predictions.

In a fresh Python environment, run the following commands from this directory. Set the input paths and choose a new output directory outside the code folder. The output parent must already exist. The example paths are relative to this directory.

```sh
python -m pip install -r requirements.txt
python -B run.py --self-test
python -B run.py \
  --bus ../inputs/BUSBRA.zip \
  --liver ../inputs/SMC-LUD-v3.zip \
  --weights ../inputs/resnet18-f37072fd.pth \
  --out ../private-run \
  --r-check
```

The self-test uses generated data only. It checks solver repeatability, reciprocal arm reconstruction and two independent implementations of the paired bootstrap calculation. Omit `--r-check` if R is unavailable. Keep Python assertions enabled. For a repeat run, select a different output directory. All runs are offline after dependency installation and input acquisition. The software does not extract archive folders to disk.

## Locate the study results

Look in `../private-run/model/outputs/` for all 12 regenerated tables. The first row of `contrasts.csv` with `lib=BUS-BRA` and `branch=primary` is the sole primary comparison. For each test patient, subtract the squared probability error with their own companion from the error with the matched donor. The patient-weighted mean is `delta`. The 95% interval in `lo` and `hi` uses 19,999 bootstrap draws of intact pairs within diagnosis. It conditions on the background, assignment of images, pairing, class composition and fixed feature extraction.

| CSV files | What to check |
| --- | --- |
| `contrasts`, `strata` | Pooled and within-diagnosis estimates. `brier0` denotes the other donor, `brier1` the same patient or directory, and `brier_bg` the training background alone. The AUROCs are descriptive across pair-specific fits. |
| `replicates`, `stability` | Each dataset contributes one image swap, 20 rematchings, 50 smaller backgrounds and 20 rounds of pair-level artificial labels. The artificial-label rounds reuse the same patients and do not form a null distribution. |
| `patient_flow`, `eligibility`, `prior_overlap` | Selection by diagnosis, duplicate alarms, and overlap with an earlier contour study. For prior eligibility the code reconstructs two category-4 selection rules using only the original masks and records. The classifier never receives masks or prior scores. |
| `original_geometry`, `geometry_sizes` | Image dimensions and file properties. Liver directories are case proxies. The image-shape confounding limits this analysis to technical replication. |
| `fit_log`, `controls`, `verification` | Fit counts, repeated identical inputs, zero controls and a separate recalculation from the saved predictions. |

The `primary` analysis uses pretrained convolutional features with the standard screen. The `strict`, `crop` and `hog` branches change the duplicate screen, remove borders or use histograms of oriented gradients, respectively. The breast-only `old300` and `old391` branches exclude previously eligible cases before re-pairing. The latter also changes the training background.

## Verify the run

Only after estimation does the program compare the outputs with the aggregate reference tables in `expected/`. These reference tables never enter cohort construction, fitting or statistical estimation. The optional R script also uses only freshly generated tables. The file `../private-run/audit.json` reports the SHA-256 sum, row count and exact agreement for each table. Numerical differences are also reported when record structure agrees. A nonzero exit signals a failed check. Different CPU or numerical library builds may change rounding even under the pinned versions. Check the specific discrepancy before claiming exact replication.

`prepare.py` and the selection modules recreate the analysis cohorts. `v4_features.py` implements the image transforms and feature extraction. `solver.py` and `v4_fit.py` implement the penalized regression and paired replacements. `v4_stats.py`, `v4_verify.py` and `v4_collect.py` calculate and check the summaries. The optional `check_aggregates.R` recomputes aggregate identities independently.

## Protect the generated files

Do not post the output directory publicly. `private_v3/` contains reproducible, potentially linkable study codes, file fingerprints and case assignments. `model/features/` and `model/predictions/` contain individual derived measurements. Keep these directories, temporary files and logs under local access controls. Review any aggregate outputs before sharing. This package does not create accounts, contact a repository, publish results or authorize redistribution.

OpenAI Codex assisted with design, implementation, analysis, checking and documentation. Computational agreement alone does not establish data independence or clinical validity.
