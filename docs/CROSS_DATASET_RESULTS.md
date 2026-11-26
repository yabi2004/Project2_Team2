# Cross-dataset findings

The experiment was run in Anaconda/Jupyter after the UNSW handoff review. Random Forest tuning and preprocessing used only the 175,341-row UNSW training partition. Both feature sets were fixed before target evaluation. The same fitted model within each variant was evaluated on both tests.

| Variant / test | Precision | Recall | F1 | False-positive rate | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Primary: UNSW official test | 0.7440 | 0.9495 | 0.8343 | 0.4003 | 0.8554 |
| Primary: CIC 100,000-row holdout | 0.1573 | 0.6018 | 0.2494 | 0.6541 | 0.4298 |
| Byte-proxy sensitivity: UNSW official test | 0.8478 | 0.9509 | 0.8964 | 0.2091 | 0.9708 |
| Byte-proxy sensitivity: CIC holdout | 0.1788 | 0.7600 | 0.2896 | 0.7079 | 0.5578 |

Primary F1 drops **58.49 percentage points**. It flags 54,378 of the 83,134 benign CIC flows, while missing 6,716 of 16,866 attacks. Its CIC ROC-AUC is below 0.5; no score inversion or target-based threshold adjustment was made. The source-majority baseline always predicts attack and achieves CIC F1 **0.2886**, with a 100% false-positive rate. The primary model is below even that baseline in F1; the byte-proxy variant is only slightly above it. Neither transfer model is a usable detector in this setting.

The primary feature set uses duration, bidirectional packet counts and a recomputed packet rate. The sensitivity adds byte totals and rates, whose measurement equivalence is not established across extractors. This sensitivity is not a causal ablation: its source-CV-selected tree depth also differs. Both show poor transfer. Packet-rate median changes from about 4,193/s in UNSW training to 67/s in CIC; 15.7% of CIC durations exceed the source training range. These observed shifts, different attack populations, extractor differences and loss of full-feature information are plausible contributors, not separately identified causes.

The UNSW test attack prevalence is 55.06%, versus 16.87% in CIC. Consequently precision/F1 changes cannot be attributed solely to model discrimination. Recall, false-positive rate, ROC-AUC and balanced accuracy accompany them. Shared-feature-vector overlap is reported separately; with only a few aggregates, a match does not establish the same physical flow. Some rare CIC categories have just one test observation and cannot support reliable population conclusions.

The CIC sample exactly matches the earlier cleaning totals and category allocation and is disjoint from that notebook's training/validation partitions. It was already used for the within-CIC benchmark, so this is not a newly blinded target evaluation. No target outcomes chose transfer settings. Prediction tables, positions, source/target hashes, full CV results and timing are saved under `results/cross_dataset/`. All 364,664 exported prediction rows across the four evaluations were checked against the original labels; 62 metric/drop checks passed. The complete pipeline/mapping suite has 11 passing tests.

See [protocol and primary sources](CROSS_DATASET_PROTOCOL.md), [verification results](verification/cross_dataset_checks.json) and [the executed notebook](../notebooks/Project2_CrossDataset.ipynb).
