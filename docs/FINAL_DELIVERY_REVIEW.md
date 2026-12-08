# Final notebook and report verification

Completed November 26, 2026, using local Anaconda Python.

- `notebooks/Project2_Team2.ipynb` completed a fresh top-to-bottom run: 36 code cells, nine ordered sections, 24 binary dataset/model combinations and 42 embedded plots. Recorded experiment time was 2,865.6 seconds (about 48 minutes).
- The run includes fresh UNSW searches, CIC and phishing classifiers, three neural architectures, multiclass rebalancing, PCA/K-Means, regression, source-only transfer searches and final interpretation. No code-cell errors or convergence warnings were recorded.
- `python -m unittest discover -s tests -v`: all 11 pipeline tests passed.
- `python scripts/verify_final_delivery.py`: all 453 checks passed. These reconcile the UNSW prediction exports, multiclass metrics, regression residuals, anomaly threshold, transfer predictions and performance drops, CV selection, notebook execution and report values.
- The audit reloads numeric prediction CSVs with `float_precision='round_trip'`. Default parsing slightly changed tied Random Forest scores and ROC-AUC; exact reloading reproduced the exported AUC without changing the model, predictions or acceptance tolerance.
- The final summary and explanatory text were refreshed after execution. The finalization script verifies that executable cell source remains unchanged. The operational table distinguishes URL records from flow records.
- `report/Project2_Team2_Report.pdf` has nine pages, a 166-word abstract, four numbered figures, nine linked references and a final contribution table. Every page was rendered and visually checked for clipping, table readability and heading placement. Representative notebook ROC, confusion, recall and prediction-cost plots were also inspected.
- Earlier handoff and dataset results remain separate. Fresh results are under `results/final/`; the report uses those new outputs.

Local execution does not establish a clean Colab/Kaggle run. CIC and phishing output metrics are checked for table consistency; their workflows do not retain individual prediction exports. Benchmark limitations, overlapping UNSW predictors, rare classes and cross-extractor differences remain documented in the report.

## Research-report revision, November 30, 2026

The current report supersedes the nine-page version described above. It has 11 pages in a two-column IEEE-style layout, five vector figures, ten numbered tables, and fourteen references. The preceding PDF and editable source are preserved in `report/fallback_before_research_revision/`.

The revision makes the empirical contribution and research questions explicit, strengthens the related-work discussion, adds per-class UNSW results and held-out confusion counts, and documents conditional Wilson intervals. A post-hoc prevalence sensitivity holds source recall and FPR fixed at the target prevalence: F1 becomes 0.4841, between observed source 0.8343 and target 0.2494. This is clearly identified as analytical accounting, not a new model evaluation or causal decomposition. No model was refitted and no threshold was retuned. The report abstract and all poster PDFs were left unchanged.

All 453 final-delivery checks pass against the revised report. Another 38 checks verify source hashes, the added calculations against SciPy's independent Wilson implementation, reference ordering, abstract preservation, and PDF structure. See `docs/verification/research_report_checks.json`. All 11 pages were rendered and visually inspected; the final render matches the inspected pages, and the PDF's Times New Roman fonts are embedded. The limitations of the original experiments remain explicit, including one seed, no independent temporal/domain holdout, and no controlled live deployment evaluation.
