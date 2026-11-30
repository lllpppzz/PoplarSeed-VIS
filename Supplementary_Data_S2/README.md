# Supplementary Data S2

## PoplarSeed-VIS segmentation, measurement and classification

We provide code and results for three analyses: varying the segmentation threshold on all 2,426 seed images, measuring digital ellipses of known size, and comparing three classifiers on the same seven-material train/test split. The scripts read the images, masks, measurements and data splits from [Supplementary Data S1, version 10](https://github.com/lllpppzz/PoplarSeed-VIS/tree/revision-2026-11-27-v10). S2 contains the additional results without duplicating the original images. The digital ellipses are generated in memory and are separate from the seed collection.

## Reproduction

Download and extract [Supplementary Data S1](https://raw.githubusercontent.com/lllpppzz/PoplarSeed-VIS/647a407d8dc7f95d1c257f1144b38ea31f20d8ed/Supplementary_Data_S1.zip) and obtain this `Supplementary_Data_S2` folder from repository tag `revision-2026-11-30-v11`. Run the commands below from the directory containing the two folders. `Supplementary_Data_S1` should contain `images/`, `masks/`, `data/`, `code/` and `requirements.txt`. We used the Python 3.12 environment and pinned dependencies specified in S1. The commands save new results in `reproduced/`.

```text
python -m pip install -r Supplementary_Data_S1/requirements.txt
python Supplementary_Data_S2/verify_package.py
python Supplementary_Data_S2/segmentation/threshold_sensitivity.py Supplementary_Data_S1 reproduced/segmentation --workers 4
python Supplementary_Data_S2/segmentation/ellipse_phantoms.py Supplementary_Data_S1 reproduced/segmentation --samples 64
python Supplementary_Data_S2/segmentation/ellipse_phantoms.py Supplementary_Data_S1 reproduced/segmentation --samples 32
python Supplementary_Data_S2/segmentation/verify_ellipse.py reproduced/segmentation
python Supplementary_Data_S2/classification/compare_classifiers.py Supplementary_Data_S1 reproduced/classification --jobs 4
```

The `--workers` and `--jobs` settings control parallel execution. To verify the deposited S2 files without rerunning the experiments, run `verify_package.py` with any standard Python 3 installation. It checks the files listed in `SHA256SUMS.txt`.

## Seed images and thresholds

We reapplied the S1 procedure to each seed at foreground thresholds of 4, 6, 8, 10 and 12 on the 8-bit RGB scale. The reference was the archived automatic mask generated at threshold 8. We compared each alternative mask with that reference and recalculated all 92 descriptors. IoU is the intersection area divided by the union area. Dice is twice the intersection area divided by the sum of the two areas. Descriptor changes are alternative minus reference, in the units defined in the S1 feature dictionary. These paired quantities describe sensitivity to the threshold. No independently traced outline or physical measurement was available for the individual archived seeds.

In `segmentation/results/`:

- `baseline_validation.json` reports the archive checks for the 2,426 reference masks and 92 descriptors per image.
- `threshold_seed_comparisons.csv` gives the two mask areas, changed pixel counts, IoU, Dice and selected morphology changes for each seed and each alternative threshold.
- `threshold_descriptor_changes.csv.gz` gives signed changes in all 92 descriptors for every seed and alternative threshold.
- `threshold_summary_by_material.csv` summarizes overlap and dimensional changes overall and for each material. Percentiles describe the observed distribution across seeds.
- `threshold_92_descriptor_summary.csv` summarizes the signed and absolute changes in each descriptor overall and by material. The `changed` count uses a numerical tolerance of 10⁻¹².

## Digital ellipses with known dimensions

We rendered eight pairs of major and minor axis lengths, six orientations and four centre offsets at each of two foreground colours, giving 384 images. Each image used a neutral grey background, a 230 × 230 grid and 0.020 mm pixels. The input lengths spanned 1.60–4.00 mm and widths spanned 0.35–1.60 mm. We averaged 64 × 64 samples within each pixel to obtain its intensity, then applied the original threshold of 8. For overlap calculations we compared the result with the mask defined by the pixel centres falling inside the analytic ellipse. For measurement error we used the continuous axis lengths and ellipse area. These known references apply to the digital shapes. A second run used 32 × 32 samples per pixel to check the effect of rendering resolution.

In `segmentation/results/`:

- `ellipse_cases_64.csv` gives the input geometry, foreground colour, reference and estimated areas in pixels, IoU, Dice, measured dimensions and signed errors for each case.
- `ellipse_summary_64.csv` reports errors and overlap statistics overall and at each foreground contrast.
- `ellipse_cases_32.csv` and `ellipse_summary_32.csv` give the same quantities at the lower rendering resolution.
- `ellipse_validation.json` records independent checks of geometric pixel counts, areas, overlap calculations and agreement between rendering resolutions.

## Seven-material classifier comparison

We compared an RBF support vector machine, random forest and histogram gradient boosting for morphology (11 descriptors), colour (57), texture (24) and their combination (92). The S1 split contains 1,940 training seeds and 486 test seeds. Each of the 13 harvests contributes seeds to both sets. These results describe classification of held-out seeds from represented harvests. The whole-harvest evaluation is reported separately in S1.

For each tree model and descriptor set, we evaluated 30 parameter combinations on the five training folds recorded in S1. We chose the combination with the highest mean validation macro-F1, with ties resolved by candidate order. For the SVM we reused the settings selected on the same folds in S1, refitted the scaler and model on the training seeds, and checked the predictions against the archived tuned-SVM predictions. All three families were evaluated on the same 486 test seeds.

In `classification/results/`:

- `tree_training_grid.csv` contains 240 rows, one per tree model, descriptor set and candidate combination, with macro-F1 for each of the five validation folds and their mean.
- `classifier_results.csv` contains one row for each of the 12 fitted models, including selected settings, training-fold score, test counts, accuracy, macro-F1 and balanced accuracy. Scores are expressed as proportions.
- `classifier_predictions.csv` contains one row per test seed and fitted model (5,832 predictions). The seed ID links each record to its image, harvest and descriptors in S1.

The terms in the repository [LICENSE.txt](../LICENSE.txt) apply to these data and scripts.
