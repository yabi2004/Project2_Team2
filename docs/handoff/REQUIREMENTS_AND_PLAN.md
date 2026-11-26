# Assignment traceability and incremental plan

Authority: Project2_Cybersecurity.pdf. December 1 is the user's functioning-project target; the PDF's date is blank. The earlier conversation's suggested later report date is not confirmed by the instructor.

| Requirement | PDF | Checkpoint status / next action |
|---|---|---|
| Sizes, counts, distributions for all 3 datasets | p2 Phase 1 | UNSW run completed. CIC and PhiUSIIL outputs must be integrated from teammate. |
| Six interpreted EDA plots | p2/p4 | Six UNSW plots and measured captions completed. |
| IDs removed, categorical encoding, scaling in Pipeline | p2 | Implemented; strict 42-predictor allowlist excludes id and both targets. |
| Official train/test; SVM/kNN <=50k | p2–3 | Implemented; default SVM/kNN sample 10k, exact positions recorded. |
| Eight classifiers, CV, tuning, training and prediction time | p2–3 | All eight UNSW final searches and official-test evaluations completed; see `results/models/final/` and `results/test/comparison.csv`. |
| 10-class target; balanced weights, undersampling, SMOTE | p3 Phase 3 | Complete on official UNSW files. Same RF family across strategies; fold-local imputation, resampling and encoding; macro-F1 selection, per-class metrics and normalized matrix. SMOTENC acts before one-hot encoding. Both targets excluded from X. Class weighting won training CV (0.5903 macro F1), with 0.4626 macro F1 on official test. Rare Analysis/Backdoor performance is weak. |
| PCA 2/10/20 components | p3 Phase 4 | Complete on official training rows; cumulative explained variance 35.7%, 78.6%, 94.2%; two-component training plot saved. |
| kMeans normal-only, 99th percentile training distance | p3 Phase 4 | Complete; preprocessing, centroids and threshold fitted on 56,000 normal training flows. Official-test recall 0.0239, F1 0.0459: weak anomaly detector. |
| Linear/Ridge/Lasso/polynomial dbytes regression | p3 Phase 4 | Complete on official files. Normal-only grouped training CV on log(1+dbytes), explicit source/context predictor allowlist excludes dbytes and response-derived fields. Polynomial expansion restricted to ten source numeric fields. Official normal-test byte/log errors and full-test residual anomaly signal saved. Polynomial won training CV (log MAE 0.3174); normal-test log MAE 0.3047 and byte R² 0.169. Residual threshold uses fitted training residuals and may be optimistic. |
| UNSW→CIC 100k-flow transfer | p3 Phase 5 | Pending with teammate: validate shared feature meanings/units; train a separate shared-feature model on UNSW; compare on UNSW test and reserved CIC sample using the SAME model. Never fit scaler on CIC. |
| All phishing classifiers, stratified 80/20 | p3 Phase 5 | Teammate reports taking all PhiUSIIL work; verify artifacts and shared split during integration. |
| RF ranking, top-10 retraining, single-feature leakage check | p3 Phase 5 | Pending: select features on training folds, choose model via CV; held-out comparison after choices frozen. |
| Comparison table, ROC, per-class recall, accuracy/time | p3–4 | Binary comparison/ROC/time and multiclass per-class recall chart saved. |
| One notebook in nine-section order | p3–4 | Notebook skeleton uses all nine sections. Incomplete sections are explicitly marked. |
| IEEE 8–12 page report; >=4 references; contribution table | p4 | Pending. Do not invent abstract/results. |
| 10–12 slides, 12 min + 3 Q&A, demo | p4 | Pending; both teammates present. Poster is user's additional goal. |
| GitHub repository, pinned requirements, no raw data | p4–6 | Folder layout/pins/gitignore supplied; GitHub publication and clean-cloud execution pending. |

## Working schedule (target, not a runtime guarantee)

- Nov 23–24: obtain files, run Phase 1, inspect audit and plots, agree PhiUSIIL allocation and shared split with teammate.
- Nov 24–25: debug small Phase 2 searches, then run final grids incrementally; retain warnings and actual timings.
- Nov 26: multiclass imbalance strategies and per-class evaluation.
- Nov 27: PCA, kMeans and four regression exercises.
- Nov 28–29: PhiUSIIL half-model work; teammate merge; verify cross-dataset mapping and run transfer.
- Nov 30: clean notebook run, frozen comparison table, prediction demo and poster figures; address failures before polishing.
- Dec 1: functioning project/demo checkpoint. Confirm instructor's actual report/slides deadlines.

This is a compressed schedule relative to the PDF's six weeks. Data access, slow SVM/kNN searches, rare-class handling and integrating two people's splits are the main uncertainties. Do not omit required models to meet the date; start small and expand only after working runs.

## Handoff agreement to record

Owner names; model assignments for PhiUSIIL; data hashes; positive-class convention; row-position arrays; seed; feature exclusions; package versions; tuned search spaces; metric/timing definitions; cross-dataset unit conversions. Share code and output tables, not only screenshots. Ask your teammate for their current implementation before changing their work.
