# UNSW-NB15 to CIC-IDS2017

## Design fixed before target evaluation

A Random Forest is fitted on all 175,341 official UNSW training rows. Three-fold stratified grouped CV selects maximum depth (12 or unlimited) and minimum leaf size (1 or 5), with 100 trees and balanced class weights. Equal shared predictor vectors remain together in CV. The primary metric is attack-positive F1. The decision rule stays at the classifier's default threshold; CIC scores do not choose hyperparameters, thresholds, preprocessing or features.

Both predefined feature variants are fitted before the CIC sample is loaded. Each fitted pipeline is then evaluated unchanged on the 82,332-row official UNSW test and the same 100,000-row CIC holdout reconstructed from the existing CIC notebook. No model is trained on CIC for this experiment. The earlier within-CIC Random Forest score is not the source benchmark for computing transfer loss: the comparison uses the SAME shared-feature model on both tests.

## Feature mapping

| Common feature | UNSW | CIC | Treatment |
|---|---|---|---|
| Duration, seconds | `dur` | `Flow Duration / 1,000,000` | Used in both variants. |
| Total packets | `spkts + dpkts` | `Total Fwd Packets + Total Backward Packets` | Bidirectional sum avoids an assumed source/forward orientation match. |
| Packets/second | Total packets / duration | Same formula | Recomputed on both; existing rate columns are not equated. |
| Byte total proxy | `sbytes + dbytes` | `Total Length of Fwd Packets + Total Length of Bwd Packets` | Sensitivity only; byte-count equivalence is not established. |
| Bytes/second proxy | Byte proxy / duration | Same formula | Sensitivity only. |

**Primary:** duration, total packets and recomputed packet rate. **Sensitivity:** the same features plus both byte proxies. The primary is specified by measurement compatibility, not by which target score looks better. Rates for zero-duration flows become missing, not infinity or an arbitrary large constant. Negative/nonfinite mapped measurements become missing. Each UNSW training fold fits median imputation, log(1+x), scaling and the classifier. Test data never fits those transforms.

CICFlowMeter's publisher describes first-packet-oriented bidirectional flows and configurable flow termination. Its implementation uses microsecond timestamps, divides duration by 1,000,000 for rates, and accumulates TCP/UDP payload lengths. UNSW uses different extraction tools. Consequently byte fields are approximate, and even duration/packet aggregates may differ because flows are segmented differently. Correcting units alone cannot remove extractor or network shift. This is an observational benchmark-transfer experiment, not a controlled estimate of network shift alone.

## Target sampling and audit

The CIC loader reproduces the existing notebook's invalid-value, duplicate and conflicting-label removal across all original features. It streams the input and uses canonical numeric row hashes to reduce memory; exact cleaning totals and held-out class counts must match the existing audit. Hash collisions are theoretically possible. The original archive order, category-stratified 70/15/15 split, cap procedure and seed 42 determine the same 100,000 held-out rows. Source filename, source row position, clean row position, archive SHA-256 and cached-sample SHA-256 are recorded. Raw measurements stay in ignored `data/`; the repository retains sample positions and output scores.

This CIC sample was previously evaluated in the within-CIC project, so it is not a newly blinded target benchmark. No prior target results are used to select the transfer setup. The official UNSW test also has known predictor overlap; overlap is re-audited in the much smaller shared representation. Matching shared vectors can arise from coarse features and do not necessarily identify the same physical flow. Supplementary unmatched-vector F1 is reported without altering either test partition.

## Outputs and interpretation

For both datasets and variants: precision, recall, F1, false-positive rate, ROC-AUC, accuracy, balanced accuracy, class prevalence, confusion matrices, prediction time, source CV mean/std and fitted settings. Per-category binary detection, feature-shift summaries and predictions support the interpretation. Positive performance drop means source score minus target score; an FPR increase uses target minus source. Different attack prevalence also changes precision and F1, so recall, FPR and ROC-AUC must accompany them.

## Primary sources

- [UNSW publisher: partitions and extraction tools](https://research.unsw.edu.au/projects/unsw-nb15-dataset).
- [UNB: CICFlowMeter flow orientation and termination](https://www.unb.ca/cic/research/applications.html).
- [CICFlowMeter BasicFlow.java: duration, packet sums and rate calculation](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/BasicFlow.java).
- [CICFlowMeter PacketReader.java: microsecond timestamps and payload-length extraction](https://github.com/ahlashkari/CICFlowMeter/blob/master/src/main/java/cic/cs/unb/ca/jnetpcap/PacketReader.java).

These sources were inspected November 25, 2026. Current extractor code supports interpretation but does not establish the exact extractor build used for every supplied 2017 row.
