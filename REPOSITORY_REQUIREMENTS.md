# GitHub requirements audit

Source: Project 2 handout, section 7 (D4 and final submission checklist), and section 11 (team rules). Updated December 8, 2026. The team will submit the report and poster separately; this differs from the handout's report-in-repository layout.

| Requirement | Repository evidence | Status |
|---|---|---|
| `ProjectX_Team##` repository name | [yabi2004/Project2_Team2](https://github.com/yabi2004/Project2_Team2); team number is 2 | Complete |
| README: summary, data access and run instructions | [README.md](README.md) | Present |
| Pinned dependencies | [requirements.txt](requirements.txt), [environment.yml](environment.yml) | Present |
| `notebooks/`: final notebook and optional drafts | [Project2_Team2.ipynb](notebooks/Project2_Team2.ipynb), HTML export and separate dataset notebooks | Present; final notebook contains all nine sections and fresh outputs. |
| `src/`: optional Python helpers | [src/](src/) contains verified UNSW helpers and transfer code | Present, with tests and verification scripts. |
| `data/README.md`: download instructions only | [data/README.md](data/README.md) | Present; raw datasets excluded from Git. |
| `figures/`: PNGs for report and slides | [Report charts](figures/report/), [final experiment figures](figures/final/) | Present |
| `report/`: final report PDF | Submitted separately by the team | Completed 11-page report; intentionally excluded from the current GitHub tree. |
| `slides/`: final slides PDF | [Presentation status](slides/README.md) | Team confirms presentation complete; file not included or reviewed here. |
| Repository shared with instructor | Private repository | Instructor access must be confirmed before submission. |
| Both students write code and appear in history | Erick's handoff is integrated and attributed in [CONTRIBUTIONS.md](CONTRIBUTIONS.md) | Importing a ZIP does not create Erick's own commit history; both members need genuine commits. |
| Commit at least twice weekly | Repository created November 25, 2026 | Ongoing team responsibility. |

## Submission content still pending

The final nine-section notebook and 11-page report are complete. The team confirms the presentation is complete. Demo and rehearsal completion remain unverified. A clean Colab/Kaggle execution is also still unverified; the completed full run used local Anaconda with the documented local data.

All three datasets are represented. Erick's UNSW handoff was reviewed before integration; see [the review](docs/HANDOFF_REVIEW.md). The UNSW-to-CIC transfer experiment shows poor transfer, with its measurement limitations documented. The agreed photo-based models remain in CIC and phishing; the handoff additionally supplies k-NN, gradient boosting and regression on UNSW. See [final verification](docs/verification/final_delivery_checks.json) for execution and numerical checks.

See [PROJECT_CHECKLIST.md](PROJECT_CHECKLIST.md) for the remaining submission and access checks.
