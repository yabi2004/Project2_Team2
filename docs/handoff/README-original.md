# Project 2 — Machine Learning in Cybersecurity

**Checkpoint: UNSW Phases 1–4 executed on official files; shared Phase 5 transfer and final integration pending.**
Built against `docs/Project2_Cybersecurity.pdf`. Erick's scope is UNSW-NB15. His teammate reported taking all PhiUSIIL work as well as CIC-IDS2017. The cross-dataset comparison and final integration require both members. The team number is 2; update the final notebook filename and add both names before submission.

## Run on your M2 Pro (16 GB)

Your Anaconda environment `cyber-project` already has Python 3.12 and the notebook dependencies. To resume it, open Terminal in this project folder and run:

```sh
conda activate cyber-project
python -m jupyter lab
```

For a fresh machine, create a Python 3.12 environment, install `requirements.txt`, and register its Jupyter kernel before opening the notebook.

1. Download the two official files following `data/README.md`.
2. Open `notebooks/Project2_TeamXX.ipynb` and select **Cybersecurity Project 2** as its kernel. Run All. By default it performs Phase 1; it does not launch expensive model searches.
3. Review the six plots and measured captions, manifest, quality audit and split sizes. Add your own observations after seeing the real figures.
4. In the configuration cell set `RUN_MODELS = True`, keep `MODE = "development"`, and start with `SELECTED_MODELS = ["logistic_regression", "naive_bayes", "decision_tree", "random_forest"]`. Run All. Development uses up to 5,000 stratified training rows and **does not score the official test set**.
5. Once code and search spaces are settled, use `MODE = "final"`, choose the required model names (all eight are listed), and run searches. Final mode uses the official training file, except SVM/kNN use the declared stratified cap. The default slow-model cap is 10,000 rows (within the assignment's maximum of 50,000); increase if measured runtime permits. No GPU setup is required.
6. After tuning is frozen, set `EVALUATE_TEST = True` to create held-out metrics and plots. Do not use these results to repeatedly retune. Run all eight final searches/evaluations for the Phase 2 comparison table.

**Phases 2–3 are already complete here.** Leave `RUN_MODELS=False`, `EVALUATE_TEST=False`, `RUN_MULTICLASS=False`, and `EVALUATE_MULTICLASS_TEST=False` for subsequent runs so the experiments are not repeated. Phase 3's three approaches were class weighting, random undersampling and SMOTENC. Its development run used 15,000 official training rows and three grouped folds; final used all training rows and five folds. Saved training CV and official-test results are under `results/multiclass/`.

Phase 4 PCA, normal-only k-Means, and all four normal-flow regression models are also complete. Leave `RUN_UNSUPERVISED=False`, `EVALUATE_UNSUPERVISED_TEST=False`, `RUN_REGRESSION=False`, and `EVALUATE_REGRESSION_TEST=False` to display saved results without rerunning. The k-Means detector's very low attack recall is a measured limitation, not a software error. Regression results and residual anomaly metrics are under `results/regression/`.

Search and model fitting use one worker and at most two numerical-library threads. Keep the Mac plugged in. SVM and kNN can remain slow even at the cap; use measured search/prediction timing rather than a promised runtime. An MLP convergence warning must be investigated on training CV (e.g. increase max_iter); warnings are deliberately not hidden.

## What this checkpoint does

- Strict official-file/schema checks; file-size, row-count, target and SHA-256 manifests.
- Training/validation grouping of identical predictor vectors; the official test remains separate.
- Six EDA plots on development-training rows, with data-derived captions.
- Identifiers and both targets excluded; median imputation, numeric scaling and categorical encoding fitted inside each model's training fold.
- Duplicate/missing/infinite-value and train/test overlap audit. Original official rows are retained; overlap-free supplementary test F1 is disclosed alongside full-test metrics.
- All eight binary classifiers with small, explicit tuning grids and five grouped stratified CV folds; saved CV results, sample positions and fitted pipelines.
- Official-test precision, recall, F1, FPR, ROC-AUC, confusion matrices, timing, ROC curves, accuracy/time scatter and comparison table. Attack=1 throughout UNSW evaluation.

The nine-section notebook is an **incremental checkpoint**, not a complete submission. Phase 2's official-test outputs are in `results/test/comparison.csv`; Phase 3's are in `results/multiclass/test/`; PCA/anomaly outputs are in `results/unsupervised/`; regression outputs are in `results/regression/`. The shared cross-dataset comparison, integrated results discussion, report and slides remain open; see `docs/REQUIREMENTS_AND_PLAN.md`. A completed assignment must include actual outputs, all required models/tasks, and interpretations. The final notebook keeps the handout's section order; that differs from its phase order (unsupervised analysis appears before supervised models).

## Files and verification

`src/` contains explained helpers; the notebook imports them. Open/run the project as a complete folder, not an isolated notebook. `results/phase1/` receives audit files; model artifacts go under `results/models/<mode>/`; test outputs go under `results/test/`. Model files can be large and are ignored by Git. Only load model files you generated.

The companion ZIP contains the notebook, code, plots and result tables, but excludes raw UNSW CSVs and large `.joblib` model artifacts. To run training from the ZIP on another computer, download the two official CSVs again and rerun the appropriate training cells.

Run checks after installation:
```sh
python -m unittest discover -s tests -v
```
See `docs/VERIFICATION.md` for what was actually tested. Synthetic fixtures are code tests only, never evidence of cybersecurity performance. Missing official files produce a visible download-needed status with model execution skipped. This is not a successful data experiment.

For Colab/Kaggle later, attach the project folder and exact official CSVs as input files, install `requirements.txt` before running, and record the input locations/hashes. Automated retrieval from the protected UNSW source is not implemented; clean-cloud execution with mounted inputs still requires final verification.

## Sources and integrity

Assignment: `docs/Project2_Cybersecurity.pdf`, especially pp. 2–4 and 6. Dataset source links and required author citations are listed in `docs/SOURCES.md`. Helper code was generated for this project with AI assistance: review, understand and disclose its use according to course policy. Both students must write code, appear in the commit history and present. This folder is ready to become a repository; it has not been published to GitHub.
