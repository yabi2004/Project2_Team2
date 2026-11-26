# GitHub requirements audit

Source: Project 2 handout, section 7 (D4 and final submission checklist), and section 11 (team rules). Checked November 26, 2026.

| Requirement | Repository evidence | Status |
|---|---|---|
| `ProjectX_Team##` repository name | Currently `cybersecurity-ml-project`; team number is 2 | Rename to `Project2_Team2` before submission. |
| README: summary, data access and run instructions | [README.md](README.md) | Present |
| Pinned dependencies | [requirements.txt](requirements.txt), [environment.yml](environment.yml) | Present |
| `notebooks/`: final notebook and optional drafts | [Project2_Team2.ipynb](notebooks/Project2_Team2.ipynb), HTML export and separate dataset notebooks | Present; final notebook contains all nine sections and fresh outputs. |
| `src/`: optional Python helpers | [src/](src/) contains verified UNSW helpers and transfer code | Present, with tests and verification scripts. |
| `data/README.md`: download instructions only | [data/README.md](data/README.md) | Present; raw datasets excluded from Git. |
| `figures/`: PNGs for report and slides | [Report charts](figures/report/), [final experiment figures](figures/final/) | Present; slide selections remain. |
| `report/`: final report PDF | [Project2_Team2_Report.pdf](report/Project2_Team2_Report.pdf) | Present; nine pages with references and final contribution table. |
| `slides/`: final slides PDF | [slides/](slides/) | Missing PDF. README is a placeholder, not the presentation. |
| Repository shared with instructor | Private repository | Instructor access must be confirmed before submission. |
| Both students write code and appear in history | Erick's handoff is integrated and attributed in [CONTRIBUTIONS.md](CONTRIBUTIONS.md) | Importing a ZIP does not create Erick's own commit history; both members need genuine commits. |
| Commit at least twice weekly | Repository created November 25, 2026 | Ongoing team responsibility. |

## Submission content still pending

The final nine-section notebook and nine-page report are complete. The presentation still needs 10–12 slides and a prediction demo; both students present. A clean Colab/Kaggle execution is also still unverified; the completed full run used local Anaconda with the documented local data.

All three datasets are represented. Erick's UNSW handoff was reviewed before integration; see [the review](docs/HANDOFF_REVIEW.md). The UNSW-to-CIC transfer experiment shows poor transfer, with its measurement limitations documented. The agreed photo-based models remain in CIC and phishing; the handoff additionally supplies k-NN, gradient boosting and regression on UNSW. See [final verification](docs/verification/final_delivery_checks.json) for execution and numerical checks.

See [PROJECT_CHECKLIST.md](PROJECT_CHECKLIST.md) for the remaining project work. The slides README remains a placeholder, not a completed presentation.
