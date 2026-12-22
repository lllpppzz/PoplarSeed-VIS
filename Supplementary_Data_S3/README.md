# PoplarSeed-VIS • Supplementary Data S3

We link our additional measurements and predictions to the original RGB crops by `seed_id`. Start with the [release guide](../README.md). Unpack `Supplementary_Data_S1.zip` next to the S2 and S3 folders. The values in the manuscript come from the archived `results` files. The scripts write to a separate `reproduced` directory by default.

## Execution

Use Python 3.12 and the packages in `Supplementary_Data_S1/requirements.txt`. Install PyTorch 2.11.0 and torchvision 0.26.0 from the official PyTorch distribution for your hardware. We used an NVIDIA GeForce RTX 4080 for the frozen backbone. A CPU can also be used. Run the following commands from the repository root. The first vision run obtains the ImageNet-1K checkpoint from PyTorch if it is absent from the Torch cache. Its SHA-256 is checked before it is loaded. We do not distribute third-party model weights.

```text
python Supplementary_Data_S3/code/audit_images.py
python Supplementary_Data_S3/code/traits.py
python Supplementary_Data_S3/code/vision.py
python Supplementary_Data_S3/code/cross.py
python Supplementary_Data_S3/code/similarity.py
python Supplementary_Data_S3/code/thin.py
python Supplementary_Data_S3/code/verify.py
python Supplementary_Data_S3/code/figures.py
```

We set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. Run the timing script separately from other analyses. The eight-worker benchmark reads TIFFs, segments the foreground, extracts 92 descriptors and writes the individual masks and the descriptor file in a temporary directory. Only passes 1–5 enter the summary. It excludes seed handling, acquisition, original cropping, human review and model fitting. Throughput depends on hardware, file storage and operating conditions.

## Finding the evidence

- Figure 1. We show one image for each harvest at a common scale. We chose the seed closest to the median projected area within that harvest, breaking ties by row order in the feature file. The specimen IDs are in `figure_image_ids.csv`. The highlighted record, SHANXI QZ-1-153, supplies the mask, minimum-area rectangle, measurements, saturation histogram and texture example. The scale bar applies to the top row. The 16 saturation bins show fractions of foreground pixels. The mean symmetric gray-level co-occurrence matrix is shown on a logarithmic color scale (light to dark, probabilities from 0.00001 to 0.1, clipped at either end). The axes are gray levels 0–31. We averaged the four directional entropies in bits at lattice step 1.
- Table S1 and Figure S4. `icc_intervals.csv`, `icc_simulation.csv.gz` and `icc_leave_source_out.csv` contain restricted likelihood estimates, simulated estimates and leave-one-source-out checks. The bootstrap simulates the Gaussian batch means and within-batch sum of squares using their exact distributions at the original group sizes. Five thousand simulated datasets were fitted per trait. Model-based intervals are conditional on four sources, ten harvests and shared variance components.
- Figure S1 and Table S6. The timings are in `offline_timing.csv` and `timing_platform.json`. Threshold sensitivity on actual images and known-geometry errors on digital ellipses are in S2.
- Figure S2 and Table S8. The original, nonzero-saturation and saturation-weighted hue proportions are in `hue_by_seed.csv.gz` and `hue_summary.csv`. A hue band is counted within each image first. The suffix on a per-image histogram field is its zero-based 20-degree bin. For the weighted variant we divide the sum of saturation values in each bin by the total saturation in that foreground.
- Figure S3 and Table S9. See `spearman_by_harvest.csv` and `spearman_summary.csv`. Value denotes the mean HSV value of one foreground. The texture association uses entropy at lattice step 1.
- Figures 17 and S7, Tables S5 and S10. The five fixed pipelines share each of 32 whole-harvest and 32 matched random splits. `cross_predictions.csv.gz` records every prediction. Split IDs 0–31 correspond to configuration labels 1–32 in Figure 17. Each held-out harvest occurs in multiple configurations. `paired_contrasts_pp.csv` reports descriptive differences in percentage points. `SVM68` uses shape, size and color. `SVM92` adds texture. The kernel rule is fixed and the numerical gamma depends on the training matrix. The three seven-source tree/SVM benchmarks in S2 used training-only tuning.
- Figure S6 and Table S7. `vision_scores.csv`, `vision_settings.json` and `vision_predictions.csv` distinguish the ResNet-18 linear head from the SVM on the frozen feature vector. We used 42 as the first initialization for validation, refitted the head with seeds 42, 43 and 44 and report all three. The SVM is deterministic. The feature matrix includes an aligned array of image identifiers. Encoder features may vary slightly across processors.
- Figure 18, Figures S8–S9 and Table S11. Predictions are averaged over 16 configurations within each QZ harvest. `qz_seed_frequencies.csv` records each image once. Distances to training source means use six descriptive traits scaled by the training standard deviation. These distances and rank correlations describe errors without assigning their causes.
- Figure S5 and Table S12. Image similarity uses the larger cosine after comparing the original orientation and a half-turn, on 48 × 48 foreground RGB arrays relative to gray 128. Links define connected components. Retrospective removal of linked training images is label-blind and uses test-image appearance. Thirty random removals per cutoff match the number removed per training harvest. `thin.py` retains the lexicographically first ID per component at cutoffs where components are nested within harvests. These groups are proxies. They do not identify original frames or repeated physical seeds.

The source codes correspond to open-pollinated collections. See [source designations](../source_records.csv). The archived columns `material` and `variety` identify recorded collection sources. Each TIFF represents one image observation. Acquisition sessions and parent frames cannot be reconstructed from these identifiers. Masks are algorithmic. We provide all results, including lower performance on withheld harvests. Access is governed by the repository license.
