# Machine Learning in Cybersecurity

**Yabiel J Vazquez and Erick Reyes**

Network intrusion detection with CIC-IDS2017 and phishing detection with PhiUSIIL.

## Notebooks

| Notebook | Task | Results |
|---|---|---|
| [CIC-IDS2017](notebooks/Project2_CICIDS2017.ipynb) | Binary intrusion detection and attack-category classification | [Tables](results/) · [Figures](figures/) · [HTML](notebooks/Project2_CICIDS2017.html) |
| [PhiUSIIL](notebooks/Project2_PhiUSIIL.ipynb) | Phishing classification, feature selection and leakage checks | [Tables](phishing_results/) · [Figures](phishing_figures/) · [HTML](notebooks/Project2_PhiUSIIL.html) |

Each notebook includes SVM, Gaussian Naive Bayes, logistic regression, decision tree, random forest, a dense neural network, a residual neural network and a 1D CNN, plus PCA and K-Means. Predictive models use three-fold cross-validation and hyperparameter tuning.

## Setup

Install Anaconda or Miniconda. Clone this repository, open Anaconda Prompt in its folder, and run:

```text
conda env create -f environment.yml
conda activate cybersecurity-project
python -m notebook
```

Open either notebook and run its cells from top to bottom. Saved outputs are already included. For command-line execution in the activated environment:

```text
python run_notebook.py notebooks/Project2_CICIDS2017.ipynb
python run_notebook.py notebooks/Project2_PhiUSIIL.ipynb
```

The Windows `.cmd` launchers use Anaconda at `%USERPROFILE%\anaconda3`; use the activated-environment commands above if your installation differs.

## Data

Follow [data/README.md](data/README.md). Raw datasets are not committed.

- Place `MachineLearningCSV.zip` inside `data/` or your Downloads folder.
- The phishing notebook downloads `PhiUSIIL.zip` from UCI into `data/` if missing.

## Evaluation

Both notebooks use 30,000 training examples per binary model. Intrusion evaluation uses 100,000 held-out flows. Phishing uses an outer 80/20 split and evaluates the complete cleaned test partition (46,913 websites). Phishing is recoded as the positive class.

Random Forest was selected by CV F1 for both datasets. Recorded test F1 is approximately 0.9926 for intrusion and 0.9999 for phishing. Random within-dataset splits, rare attack categories, shared domains and highly predictive derived features limit generalization. These are offline experiments, not production security tools.

## Collaboration

1. Accept the repository invitation and clone it.
2. Create a branch for a specific task: `git switch -c feature/task-name`.
3. Avoid editing the same notebook simultaneously. Coordinate notebook ownership or work on separate deliverables.
4. Commit your own changes, push your branch, and open a pull request for your partner to review.
5. Keep datasets, credentials, installers and Jupyter runtime files out of commits.

## Repository requirements

See [the repository audit](REPOSITORY_REQUIREMENTS.md) for the handout requirements and current status. This is a working repository; final submission deliverables are still pending.

## Remaining work

See [PROJECT_CHECKLIST.md](PROJECT_CHECKLIST.md). Report and presentation outputs will go in [report/](report/) and [slides/](slides/).

## Sources

- [CIC-IDS2017 — Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html).
- [PhiUSIIL — Prasad and Chandra (2024), UCI dataset 967](https://archive.ics.uci.edu/dataset/967/phiusil+phishing+url+dataset), CC BY 4.0.
- [scikit-learn](https://scikit-learn.org/stable/), [PyTorch](https://docs.pytorch.org/docs/stable/) and [imbalanced-learn](https://imbalanced-learn.org/stable/).
