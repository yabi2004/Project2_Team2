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
