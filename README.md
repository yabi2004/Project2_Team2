# Project2_Team2

**Yabiel J Vazquez and Erick Reyes**

Machine learning for intrusion detection on UNSW-NB15 and CIC-IDS2017, phishing detection on PhiUSIIL, and frozen-model transfer from UNSW to CIC.

## Submission

- [Final notebook](notebooks/Project2_Team2.ipynb) and [HTML view](notebooks/Project2_Team2.html), with saved results.
- [Written report](report/Project2_Team2_Report.pdf).
- [Presentation](slides/Project2_Team2_Presentation.pdf).
- Python helpers in `src/` and experiment figures in `figures/`.

## Run in Anaconda Jupyter Notebook

Open Anaconda Prompt in this folder:

```text
conda create -n project2-team2 python=3.13 -y
conda activate project2-team2
python -m pip install -r requirements.txt
python -m notebook
```

Follow [data/README.md](data/README.md) to obtain the datasets. Open `notebooks/Project2_Team2.ipynb` and run all cells from top to bottom. The recorded local run took about 48 minutes; runtime varies by computer. The notebook creates local `results/final/` files and updates `figures/final/`. Raw datasets and generated result files are excluded from Git.

## Evaluation

The notebook includes preprocessing, exploratory plots, cross-validation and tuning, supervised and deep learning models, PCA, K-Means, multiclass classification, regression and cross-dataset evaluation. Model selection uses training cross-validation; held-out tests measure final performance.

The primary transfer model's F1 falls from 0.8343 on UNSW to 0.2494 on CIC. Within-dataset scores do not establish performance on a new network. The report discusses false positives, rare classes, sampling and measurement differences.

Local Anaconda execution is verified. A clean Colab/Kaggle execution has not been verified.
