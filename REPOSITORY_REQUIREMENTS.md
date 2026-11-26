# GitHub requirements audit

Source: Project 2 handout, section 7 (D4 and final submission checklist), and section 11 (team rules). Checked November 25, 2026.

| Requirement | Repository evidence | Status |
|---|---|---|
| `ProjectX_Team##` repository name | Currently `cybersecurity-ml-project`; team number is 2 | Rename to `Project2_Team2` before submission. |
| README: summary, data access and run instructions | [README.md](README.md) | Present |
| Pinned dependencies | [requirements.txt](requirements.txt), [environment.yml](environment.yml) | Present |
| `notebooks/`: final notebook and optional drafts | [notebooks/](notebooks/) contains three dataset notebooks and a transfer notebook with outputs | Folder present; single final `Project2_Team2.ipynb` still pending. |
| `src/`: optional Python helpers | [src/](src/) contains verified UNSW helpers and transfer code | Present, with tests and verification scripts. |
| `data/README.md`: download instructions only | [data/README.md](data/README.md) | Present; raw datasets excluded from Git. |
| `figures/`: PNGs for report and slides | [figures/](figures/) and [phishing_figures/](phishing_figures/) | Present; final report/slide figure selections pending. |
| `report/`: final report PDF | [report/](report/) | Missing PDF. README is a placeholder, not the report. |
| `slides/`: final slides PDF | [slides/](slides/) | Missing PDF. README is a placeholder, not the presentation. |
| Repository shared with instructor | Private repository | Instructor access must be confirmed before submission. |
| Both students write code and appear in history | Erick's handoff is integrated and attributed in [CONTRIBUTIONS.md](CONTRIBUTIONS.md) | Importing a ZIP does not create Erick's own commit history; both members need genuine commits. |
| Commit at least twice weekly | Repository created November 25, 2026 | Ongoing team responsibility. |

## Submission content still pending

The dataset and transfer notebooks are working analyses, not the handout's final single nine-section notebook. The final report must be 8–12 pages in IEEE conference format with references and a contribution statement. The presentation must contain 10–12 slides and a prediction demo; both students present.

All three datasets are now represented. Erick's UNSW handoff was reviewed before integration; see [the review](docs/HANDOFF_REVIEW.md). The UNSW-to-CIC transfer experiment is complete and shows poor transfer, with its measurement limitations documented. The photo-based models remain in CIC and phishing; the handoff additionally supplies k-NN, gradient boosting and regression on UNSW. Confirm the final model scope with the instructor.

See [PROJECT_CHECKLIST.md](PROJECT_CHECKLIST.md) for the remaining project work. Do not treat this audit or the placeholder READMEs as completed deliverables.
