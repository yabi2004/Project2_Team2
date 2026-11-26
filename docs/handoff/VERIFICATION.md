# Verification — 2026-11-23

Executed on native arm64, Python 3.12.14, in an isolated environment installed from the delivered requirements. Package dependency check passed; Python source compilation passed.

**Seven automated tests passed:**
1. Predictor allowlist excludes identifiers and both targets.
2. Unknown categories and infinite values are handled; validation values cannot change fitted training scaling statistics.
3. Identical predictors cannot cross development/validation groups; official-partition overlap is counted.
4. Loader rejects incorrect official row counts, unexpected schema and inconsistent labels.
5. All eight classifier pipelines fit and predict on a synthetic fixture.
6. A three-fold logistic-regression grid search and held-out evaluation create metrics, confusion/ROC/time plots and a comparison CSV; FPR calculation checked.
7. Development models cannot enter final test reporting; sample caps above 50,000 are rejected.

Notebook schema validation passed. The complete notebook ran top to bottom in two isolated copies: (a) no files, showing the expected download-needed status, and (b) synthetic Phase 1 input, producing six figures, audit files and the preprocessing diagnostic. Only the synthetic test copy bypassed official row counts; the delivered loader/notebook keeps strict validation enabled. Synthetic files, scores and plots were not placed in deliverables.

**Warnings observed:** the synthetic MLP fit reached 200 iterations without convergence. This is not evidence of convergence on UNSW; inspect training warnings and tune iteration limits with training CV before final evaluation. Plotting dependencies emitted deprecation warnings during tests; figure generation completed.

After the official 5,000-row development run showed the same MLP warning, its stopping settings were changed to `max_iter=500`, `tol=1e-3`, and `n_iter_no_change=15`. An isolated repeat of the five-fold development search finished with no convergence warnings and CV F1 0.95461. Jupyter must restart its kernel before it loads this source change; the saved notebook output may still show the earlier warning until rerun. Neither run is an official test result.

**At the initial scaffold checkpoint, these were not verified:** official CSV contents, real-data EDA findings, full-size training/runtime/memory, real held-out metrics, full grids for all eight models, later phases, or clean Colab/Kaggle execution. The later updates below record official-file runs. Clean Colab/Kaggle execution and Phase 4 remain unverified.

## Real-data Phase 1 update — 2026-11-23

The university OneDrive files loaded with the expected 175,341/82,332 row counts and 45 columns each. The notebook executed top to bottom with `RUN_MODELS=False` and saved six real-data EDA figures, manifest, audit and split positions. No supervised model or held-out test metrics were run. The official test rows were used only for a descriptive quality audit; the six EDA figures use training-only development rows.

The quality audit found 74,301 repeated predictor rows within training, 28,386 within test, and 8,541 test rows whose predictor vectors also occur in training. The official test partition remains intact; group-aware CV and supplementary overlap-free reporting are built into Phase 2. These counts depend on the chosen 42-predictor representation and are not counts of identical raw CSV rows.

## Real-data Phase 2 update — 2026-11-23

All eight binary classifiers completed final training searches on the official training partition. SVM and kNN used the documented 10,000-row stratified cap; the other models used all 175,341 training rows. Each final model was scored once on the 82,332-row official test partition. Gradient boosting had the highest training-CV F1 (0.9676) and official-test F1 0.8959; its false-positive rate was 0.2622. MLP had the highest *observed* test F1 (0.8998), but this was not the training-CV selection. All metrics, timing, confusion matrices, ROC curves, and overlap-free supplementary scores are saved under `results/test/`. The high false-positive rates and CV-to-test drop limit operational interpretation.

## Real-data Phase 3 update — 2026-11-23

The Phase 3 development search completed on 15,000 stratified official training rows with three grouped folds. The final search used all 175,341 training rows and five grouped folds. All three imbalance strategies ran with the same random-forest model family and two leaf-size settings. Sampling, imputation and encoding remained inside each training fold; grouped folds had all ten categories and no identical predictor vectors across training/validation. The official test was not supplied to the tuning function.

Final training-CV macro F1 was 0.5903 for class weighting, 0.5683 for SMOTENC and 0.5598 for undersampling, so class weighting was selected before test evaluation. One official-test pass on 82,332 rows gave macro F1 values of 0.4626, 0.4662 and 0.4468 respectively. The slightly higher observed test score for SMOTENC does not replace the CV-selected winner. Class-weighted recall was only 0.0428 for Analysis and 0.2985 for Backdoor. Saved per-class precision/recall/F1 and row-normalized confusion matrices document the failures; no deployment suitability is claimed. The official test retains known predictor overlap, with an overlap-free supplementary macro F1 in the results table.

The 34-cell notebook was re-executed from top to bottom with all expensive training and test switches off, reading the already saved Phase 2–3 results. All seven existing automated pipeline tests passed. The Phase 3 run used about 1.7 GB resident memory at one observed point on this machine; that spot check is not a guaranteed requirement for other systems.

## Real-data Phase 4 PCA/anomaly update — 2026-11-23

PCA fitted to all 175,341 official training rows after training-only preprocessing. The encoded representation had 194 features. Cumulative explained variance was 0.3567, 0.7862, and 0.9417 for 2, 10, and 20 components. A 10,000-row stratified training-only display sample produced the 2D plot.

An eight-cluster k-Means detector fitted on the 56,000 normal training rows, including its own normal-only preprocessing. The 99th-percentile normal-training distance threshold was 14.337. One evaluation on all 82,332 official test rows gave precision 0.5993, recall 0.02389, F1 0.04595, FPR 0.01957, with 1,083 true positives and 724 false positives. This is weak attack detection; no threshold was changed after viewing test outcomes.

## Real-data Phase 4 regression update — 2026-11-23

Linear, Ridge, Lasso and restricted degree-2 Polynomial models completed development and final three-fold grouped CV using normal training flows only. The predictor allowlist excludes `dbytes` and destination/response-derived fields; target is log(1+dbytes). The final search used all 56,000 normal training rows. Polynomial had the lowest training-CV log MAE (0.3174), so it was selected before the official test pass. On 37,000 normal test flows, it achieved log MAE 0.3047, byte MAE 12,607 and byte R² 0.169. Its residual anomaly signal achieved precision 0.970, recall 0.285 and F1 0.441 on all 82,332 test rows. The residual threshold came from fitted training residuals (99th percentile) and may be optimistic because those residuals were measured in-sample; do not interpret this as a validated deployment threshold. No threshold was adjusted after viewing test results.
