# PoplarSeed-VIS

We provide 2,426 single-seed RGB images, their automatic masks and 92 visible trait measurements from seven recorded sources in four provinces. The identifier links an image to its mask, its harvest, the extracted traits and the evaluation splits.

## Dataset composition

| Region | Material | Images | Harvest batches |
|---|---|---:|---:|
| North China | SHANXI QZ | 378 | 2 |
| North China | SHANXI XY | 390 | 2 |
| Central China | HENAN ZL | 388 | 2 |
| East China | NJFU 895 | 781 | 4 |
| Northeast China | LIAON LHY | 192 | 1 |
| Northeast China | LIAON MZHY | 150 | 1 |
| Northeast China | LIAON XQY | 147 | 1 |
| Total | 7 materials | 2,426 | 13 |

The 230 × 230-pixel TIFFs are standardized at 20 μm per pixel. The image-only download date.zip and the images folder in S1 contain the same 2,426 TIFFs.

We organize the images by region, material and harvest batch. Folder suffixes distinguish seed harvest dates within a source. The four NJFU 895 folders are harvest batches of the same source. For materials with multiple batches, harvests were separated by several days; `-1` denotes an earlier harvest. Exact dates and numerical day intervals are not supplied. Both `date.zip` and Supplementary Data S1 assign Shanxi to North China and Henan to Central China, with the same material and harvest-batch folders. In `data/image_manifest.csv`, `archive_relative_path` gives the current path in `date.zip`, and `image_path` gives the path in Supplementary Data S1. The `source_relative_path` and `legacy_region` fields record the original archive for provenance.

## Files and records

- `images/`: 2,426 original TIFF images under the canonical region folders.
- `masks/`: 2,426 automatically generated binary PNG foreground masks, one per TIFF image.
- `data/batch_metadata.csv`: harvest-batch definitions and available relative timing.
- `data/image_manifest.csv`: image identifiers, material, harvest batch, region, paths, SHA256 hashes and training/test membership.
- `data/seed_features.csv`: per-image phenotype measurements, including all 92 classification descriptors.
- `data/feature_dictionary.csv`: descriptor definitions and units.
- `data/feature_groups.json` and `data/analysis_feature_sets.json`: input columns for individual, combined and reduced descriptor groups.
- `data/tuning_cv_fold_manifest.csv`: five validation folds drawn exclusively from the training set.
- `data/training_cv_folds.csv` and `data/fixed_training_cv_predictions.csv`: archived fixed-benchmark fold membership and out-of-fold predictions. These folds are distinct from the parameter-selection folds.
- `data/primary_predictions.csv` and `data/batch_context_predictions.csv.gz`: image-level predictions.
- `tables/`: descriptive statistics, resampling intervals, parameter-search results, retraining comparisons and harvest-batch outcomes.
- `figures/Figure_15.tiff`: classification accuracies for the full and reduced descriptor sets, paired macro-F1 changes and permutation sensitivity.
- `code/`: executable image processing, statistical analysis, SVM classification and plotting scripts.
- `reference/tables/`: saved fixed-model benchmark tables for checking numerical reproduction.
- [Image archive inventory](audit/repository_archive_inventory.csv): the path, file type, byte size and SHA256 for every TIFF in `date.zip`.
- `SHA256SUMS.txt`: SHA256 hashes for the package files.

We calculated all 92 descriptors for PoplarSeed-VIS directly from the single-seed TIFF images.

## Phenotypes and image processing

We extracted 11 morphological descriptors, 57 HSV color descriptors and 24 texture descriptors. We measured length and width from the minimum-area rectangle fitted to each segmented seed outline, with a correction for pixel extent. We also measured projected area, perimeter and shape. We computed color and texture from the foreground pixels, using HSV summaries and normalized histograms for color and grey-level co-occurrence matrices and local binary patterns for texture.

Foreground selection uses a maximum-channel difference greater than 8 from the estimated grey background. Border-connected and small components are excluded; the largest remaining component is retained and enclosed holes are filled. The exact settings and measurement definitions are supplied in the code and feature dictionary.

## Reproduce the analysis

We reproduced the analysis with Python 3.12.7, NumPy 1.26.4 and the headless OpenCV 4.11.0.86 wheel. In a fresh Python 3.12 environment, unpack the complete package, open its directory and run:

```
python -m pip install -r requirements.txt
python code/extract_features.py
python code/cluster_analysis.py
python code/classification_revision.py
python code/make_revision_figures.py
```

The seven-source allocation contains 1,940 training images and 486 test images. Fixed RBF SVMs use `C=50` and `gamma='scale'`. We reproduce fixed-benchmark cross-validation on its archived folds and provide the metrics and individual predictions. Parameter selection uses a separate allocation of five training-only folds, with standardization refitted within each fold and macro-F1 as the selection criterion. The saved test set is shared by the fixed, tuned and reduced-feature comparisons. Parameter tuning applies to the seven-material comparisons; the paired four-material harvest-batch benchmark retains fixed SVM settings.

We supply 2,000 hierarchical resamples and 1,000 block permutations per descriptor group. Resampling selects harvest batches within each material, followed by images within the selected groups. We also evaluate the four materials with multiple harvest batches using 32 overlapping holdout configurations and summarize the ten distinct held-out groups separately.

## Interpretation of the records

We collected open-pollinated capsules. The recorded source describes the plant material from which the capsules were collected. The fields named variety and material share this meaning. The class does not establish the genetic identity of the offspring. The suffix identifies the harvest. Each source was sampled in one province. The three LIAON sources have one observed harvest each. We cannot link individual images to mother trees or to the original camera frames. Image IDs identify observations and cannot certify unique physical seeds. The 32 holdout configurations reuse harvests, and both earlier and later harvests were tested.

## Version and use

We provide these files for academic and non-commercial research use under the conditions in `LICENSE.txt`.

- Unified release: agronomy-4776384-v2
- Image archive commit: `251a829552fe6355f43dd64492392c67f257d9a5`.
- Image archive (`date.zip`) SHA256: `d6a230f2b854b53de4042442461653109ad906c772e79c56808b84a8ef749530`.
- The complete package SHA256 is provided in `Supplementary_Data_S1.sha256` alongside the ZIP.

We verified the SHA256 of every TIFF against its entry in the image manifest.
