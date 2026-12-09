# Project2_Team2 — Machine Learning in Cybersecurity

**Team 2 — Yabiel J Vazquez and Erick Reyes**

Network intrusion detection with UNSW-NB15 and CIC-IDS2017, cross-dataset transfer, and phishing detection with PhiUSIIL.

## Final notebook

- [Project2_Team2.ipynb](notebooks/Project2_Team2.ipynb): the complete nine-section notebook, with fresh model searches, saved outputs and separate model subsections.
- [Browser-readable notebook](notebooks/Project2_Team2.html): the same executed results without starting a kernel.
- The written report and poster are submitted separately and are not included in this repository. The team has completed the presentation.
- [Final results](results/final/) and [verification record](docs/verification/final_delivery_checks.json).

The full local Anaconda run completed in about 48 minutes. All 36 code cells, 453 delivery checks, 38 research-report checks and 11 pipeline tests passed; the report was reviewed page by page. See [the delivery review](docs/FINAL_DELIVERY_REVIEW.md).

The final notebook includes all three datasets and the frozen UNSW-to-CIC transfer experiment. The notebooks below retain the separate dataset analyses and the reviewed handoff.

## Notebooks

| Notebook | Task | Results |
|---|---|---|
| [UNSW-NB15](notebooks/Project2_UNSWNB15.ipynb) | Official-split binary/multiclass detection, PCA, K-Means and regression | [Tables](results/unsw/) · [Review](docs/HANDOFF_REVIEW.md) · [HTML](notebooks/Project2_UNSWNB15.html) |
| [Cross-dataset experiment](notebooks/Project2_CrossDataset.ipynb) | UNSW-only Random Forest transferred to 100,000 CIC test flows | [Tables](results/cross_dataset/) · [Protocol](docs/CROSS_DATASET_PROTOCOL.md) · [HTML](notebooks/Project2_CrossDataset.html) |
| [CIC-IDS2017](notebooks/Project2_CICIDS2017.ipynb) | Binary intrusion detection and attack-category classification | [Tables](results/) · [Figures](figures/) · [HTML](notebooks/Project2_CICIDS2017.html) |
| [PhiUSIIL](notebooks/Project2_PhiUSIIL.ipynb) | Phishing classification, feature selection and leakage checks | [Tables](phishing_results/) · [Figures](phishing_figures/) · [HTML](notebooks/Project2_PhiUSIIL.html) |

The CIC and phishing notebooks include SVM, Gaussian Naive Bayes, logistic regression, decision tree, random forest, a dense neural network, a residual neural network and a 1D CNN, plus PCA and K-Means. Their predictive models use three-fold cross-validation and hyperparameter tuning. Erick's UNSW work adds eight binary classifiers, three multiclass rebalancing strategies and four regressions, with grouped training CV. The separate transfer notebook evaluates two predefined shared-feature Random Forest variants.

## Setup

Install Anaconda or Miniconda. Clone this repository, open Anaconda Prompt in its folder, and run:

```text
conda env create -f environment.yml
conda activate cybersecurity-project
python -m notebook
```

Open `notebooks/Project2_Team2.ipynb` and run its cells from top to bottom. Saved outputs are included. The final notebook performs fresh searches and fits; allow substantial time for the full UNSW grids. Its results go to `results/final/`, preserving the earlier handoff. The separate UNSW notebook defaults to displaying existing results. For command-line execution in the activated environment:

```text
python run_notebook.py notebooks/Project2_Team2.ipynb
python run_notebook.py notebooks/Project2_CICIDS2017.ipynb
python run_notebook.py notebooks/Project2_PhiUSIIL.ipynb
python run_notebook.py notebooks/Project2_UNSWNB15.ipynb
python run_notebook.py notebooks/Project2_CrossDataset.ipynb
```

The Windows `.cmd` launchers use Anaconda at `%USERPROFILE%\anaconda3`; use the activated-environment commands above if your installation differs.

## Data

Follow [data/README.md](data/README.md). Raw datasets are not committed.

- Place `MachineLearningCSV.zip` inside `data/` or your Downloads folder.
- The phishing notebook downloads `PhiUSIIL.zip` from UCI into `data/` if missing.
- Place the official UNSW training and testing CSVs under `data/raw/unsw/`. They remain local and are not committed.

## Evaluation

The CIC and phishing notebooks use 30,000 training examples per binary model. Within-CIC evaluation uses 100,000 held-out flows. Phishing uses an outer 80/20 split and evaluates the complete cleaned test partition (46,913 websites). Phishing is recoded as the positive class. UNSW preserves the official 175,341/82,332 train/test split; SVM/k-NN use a declared 10,000-row training cap.

Random Forest was selected by CV F1 for CIC and PhiUSIIL. Recorded test F1 is approximately 0.9926 for within-CIC intrusion detection and 0.9999 for phishing. Random within-dataset splits, rare attack categories, shared domains and highly predictive derived features limit generalization. These are offline experiments, not production security tools.

The UNSW handoff passed an independent review of saved metrics, tests and fresh fits at selected settings. Original results and measured cross-environment differences are retained in [the review](docs/HANDOFF_REVIEW.md). Transfer performance must compare the same shared-feature UNSW-trained model on both test sets; it is separate from the earlier full-feature within-CIC benchmark.

The primary transfer model's F1 falls from **0.8343 on UNSW to 0.2494 on CIC**; false-positive rate rises from **40.0% to 65.4%**. The approximate byte-feature sensitivity also transfers poorly. See [the transfer findings](docs/CROSS_DATASET_RESULTS.md), including a source-majority baseline and limitations.

## Collaboration

1. Accept the repository invitation and clone it.
2. Create a branch for a specific task: `git switch -c feature/task-name`.
3. Avoid editing the same notebook simultaneously. Coordinate notebook ownership or work on separate deliverables.
4. Commit your own changes, push your branch, and open a pull request for your partner to review.
5. Keep datasets, credentials, installers and Jupyter runtime files out of commits.

## Repository requirements

See [the repository audit](REPOSITORY_REQUIREMENTS.md) for the handout requirements and current status. The final notebook is included; the report and poster are submitted separately. Presentation completion was confirmed by the team on December 8, 2026.

## Remaining work

See [PROJECT_CHECKLIST.md](PROJECT_CHECKLIST.md). Demo/rehearsal and submission/access checks remain unverified. A clean Colab/Kaggle execution remains unverified; the completed execution used local Anaconda with the documented input files.

Report-building and report-verification scripts require the separately retained local `report/` files. Saved verification records describe the completed checks before the documents were removed from the repository; those report checks cannot run from a clone without the separate report files.

## Sources

- [UNSW-NB15 — UNSW Canberra](https://research.unsw.edu.au/projects/unsw-nb15-dataset); original handoff sources are in [docs/handoff/SOURCES.md](docs/handoff/SOURCES.md).
- [CIC-IDS2017 — Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html).
- [PhiUSIIL — Prasad and Chandra (2024), UCI dataset 967](https://archive.ics.uci.edu/dataset/967/phiusil+phishing+url+dataset), CC BY 4.0.
- [scikit-learn](https://scikit-learn.org/stable/), [PyTorch](https://docs.pytorch.org/docs/stable/) and [imbalanced-learn](https://imbalanced-learn.org/stable/).
