Place MachineLearningCSV.zip here, or leave it in your Downloads directory.

Source and dataset citation: https://www.unb.ca/cic/datasets/ids-2017.html

The notebook reads all eight CSV files directly from the ZIP. Do not add raw data to Git.

The additional `PhiUSIIL.zip` archive comes from UCI dataset 967:
https://archive.ics.uci.edu/dataset/967/phiusil+phishing+url+dataset

Authors: Arvind Prasad and Shalini Chandra (2024). License: CC BY 4.0.
The phishing notebook reads its CSV directly from the ZIP and downloads the archive if absent.

## UNSW-NB15

Get the official prepared partitions from https://research.unsw.edu.au/projects/unsw-nb15-dataset and place them in `data/raw/unsw/`:

- `UNSW_NB15_training-set.csv`: 175,341 rows.
- `UNSW_NB15_testing-set.csv`: 82,332 rows.

Do not swap or combine these partitions. The Team 2 handoff supplied both files for local use. The loader verifies schema, counts and label consistency; hashes are recorded in `results/unsw/phase1/manifest.json`. The transfer experiment uses these same files and caches its CIC test sample in `data/cross_dataset/`. Raw datasets, extracted handoff files and cached measurements remain ignored by Git.

Original download/provenance notes are preserved in `docs/handoff/`; the source publications are listed in `docs/handoff/SOURCES.md`.
