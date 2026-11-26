# Team 2 handoff review

Reviewed November 25, 2026 before beginning the cross-dataset experiment.

## Checks completed

- Strict loading confirmed 175,341 UNSW training rows and 82,332 test rows, the 45-column schema, binary/category label consistency, and file hashes matching the supplied manifest.
- 524 checks reconciled saved predictions with original row positions and labels, binary/multiclass/regression/anomaly metrics, overlap flags, selected CV settings, fold-score arithmetic, and sampling positions.
- All seven supplied automated tests passed in the Windows Anaconda environment.
- The original 39-cell notebook ran top to bottom in a separate copy with its training switches off. This checks the delivered default execution path, not every expensive search.
- All eight classifiers, three multiclass strategies, four regressions, PCA and K-Means were independently refitted using the delivered final settings. These were fresh fits, not a replay of every CV candidate. See [refit results](verification/handoff_refits.json).
- All supplied PNG files passed image-integrity checks. Source and notebook code passed syntax/schema checks.

## Findings and fixes

1. The binary comparison cell incorrectly displayed “evaluation pending” when saved results existed. The integrated notebook now displays the comparison table.
2. The original title omitted both names and used TeamXX. The integrated notebook identifies Team 2, Yabiel J Vazquez and Erick Reyes. Original handoff documents and notebook are retained in `docs/handoff/` for provenance.
3. The handoff README said raw CSVs were excluded, but the received archive contains both. They are stored locally under `data/raw/unsw/` and excluded from Git.
4. Some documentation described earlier checkpoints, such as Phase 4 being unverified or the notebook having 34 cells. Later saved outputs and this review supersede those statements; original historical documents are unchanged.
5. No trained model files were included. Fresh fits reproduced exact class predictions for k-NN, Naive Bayes, SVM, gradient boosting, MLP and K-Means. Logistic regression and tree-based predictions differed on some rows. Binary F1 differences were below 0.00073; the largest multiclass macro-F1 difference was 0.00838 for SMOTENC. These are observations across different runtime/library environments, not proof of a particular numerical cause. Original scores have not been replaced by better rerun scores.
6. The three-stage SMOTENC pipeline correctly resamples categorical values before one-hot encoding. Numeric distances are unscaled in that pipeline, so large-magnitude fields can dominate nearest-neighbor selection; retain this methodological limitation.

## Limits that remain

The supplied SHA-256 values establish consistency with the handoff, not authenticity against an author-published checksum. The official UNSW partition sizes agree with the [dataset publisher](https://research.unsw.edu.au/projects/unsw-nb15-dataset).

There are 8,541 official-test rows whose full predictor vectors also occur in training. The official partition is preserved, with overlap-free supplementary scores. Rare attack classes have weak recall, and the normal-only K-Means detector has very low attack recall. Regression anomaly thresholds use in-sample training residuals, so their calibration can be optimistic.

Historical training/prediction timings are machine-specific. Full search replay and clean Colab/Kaggle execution remain unverified. The final integrated notebook, report, slides, original-feature UNSW importance and full discussion are not supplied by this handoff. Its MLP is one neural architecture; the separate CIC and phishing notebooks contain the three photo-required architectures.

See [machine-readable checks](verification/handoff_checks.json) and [original-file hashes](verification/handoff_file_hashes.json). Erick's original work is preserved under his documented contribution; this integration commit does not impersonate a commit made by Erick.

## Repeat the verification

With the local datasets installed, run `python scripts/verify_unsw_results.py` to reconcile the integrated results and `python scripts/reproduce_unsw.py` for fresh fits at the saved settings. The latter writes separate comparisons under ignored `data/verification_refits/`, preserving the original tables. Run `python -m unittest discover -s tests -v` for the pipeline and transfer-mapping checks.
