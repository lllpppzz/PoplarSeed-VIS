# PoplarSeed-VIS

We collected open-pollinated poplar seeds from seven recorded sources in four Chinese provinces. We provide 2,426 single-seed TIFF images from 13 harvests. Each image is linked to a foreground mask, a harvest identifier, a source record and 92 visible descriptors. The former column name 'variety' denotes the recorded source of a seed sample. Pollen parents may differ within each collection.

## One version for all analyses

[Download the complete release](https://github.com/lllpppzz/PoplarSeed-VIS/archive/refs/tags/agronomy-4776384-v2.zip) or [browse the fixed version](https://github.com/lllpppzz/PoplarSeed-VIS/tree/agronomy-4776384-v2). Unpack the download and then extract Supplementary_Data_S1.zip into the same root directory. This creates three sibling folders. Use a short local path on Windows. The identification task uses the [recorded source](source_records.csv) of each open-pollinated collection.

- **[S1](Supplementary_Data_S1.zip)** contains the images, matching masks, measurements, metadata, splits, benchmark predictions and code. The [reanalysis folder](reanalysis) also provides browsable code and tables. The image-only archive [date.zip](date.zip) duplicates the TIFFs for users who need only the images.
- **[S2](Supplementary_Data_S2/README.md)** contains threshold perturbations, digital shapes with known dimensions and the three-classifier comparison for the seven-source split.
- **[S3](Supplementary_Data_S3/README.md)** contains the statistical sensitivity analyses, frozen image features, comparisons across harvests, source-specific errors, image-similarity checks, timings and figures. Each section of the guide identifies the input and output files.

## Reading and reproducing the results

We used Python 3.12.7. Install the pinned dependencies in S1 and follow the three component guides. The archived evaluations and S3 calculations can be inspected without retraining. For a local integrity check before running any analyses, run:

~~~text
python verify_release.py
~~~

The fixed seven-source split contains 1,940 training and 486 test images from the same 13 harvests. The four-source analysis uses 1,937 images from ten harvests and 32 overlapping configurations. In each, a complete harvest per source is withheld. Its matched random comparison preserves the number of training and test images per source. We report variation across configurations descriptively. We retained the original image identifiers to preserve reproducibility.

Seeds were screened for intact appearance. The program screened segmented regions by area, and the selections were visually reviewed. The archive contains accepted images. It lacks reliable pre-screening totals, original frame and session identifiers and repeated physical-seed identifiers. The image scale is 20 μm per pixel. White balance and camera gain were locked. We do not have a session-linked sequence of color standards. Users should assess color consistency before comparing separate collections.

Use [SHA256SUMS.txt](SHA256SUMS.txt) for file verification. The archive is distributed for academic and non-commercial research under the [license](LICENSE.txt). The ResNet-18 weights are obtained from PyTorch separately and verified by checksum.
