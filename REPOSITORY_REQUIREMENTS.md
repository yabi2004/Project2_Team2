# GitHub requirements audit

Source: Project 2 handout, section 7 (D4 and final submission checklist), and section 11 (team rules). Checked November 25, 2026.

| Requirement | Repository evidence | Status |
|---|---|---|
| `ProjectX_Team##` repository name | Currently `cybersecurity-ml-project` | Pending team number; rename to `Project2_Team##` before submission. |
| README: summary, data access and run instructions | [README.md](README.md) | Present |
| Pinned dependencies | [requirements.txt](requirements.txt), [environment.yml](environment.yml) | Present |
| `notebooks/`: final notebook and optional drafts | [notebooks/](notebooks/) contains two executed dataset notebooks | Folder present; single final `Project2_Team##.ipynb` still pending. |
| `src/`: optional Python helpers | Runner remains at repository root | Optional; no `src/` folder required. |
| `data/README.md`: download instructions only | [data/README.md](data/README.md) | Present; raw datasets excluded from Git. |
| `figures/`: PNGs for report and slides | [figures/](figures/) and [phishing_figures/](phishing_figures/) | Present; final report/slide figure selections pending. |
| `report/`: final report PDF | [report/](report/) | Missing PDF. README is a placeholder, not the report. |
| `slides/`: final slides PDF | [slides/](slides/) | Missing PDF. README is a placeholder, not the presentation. |
| Repository shared with instructor | Private repository | Instructor access must be confirmed before submission. |
| Both students write code and appear in history | Initial setup commit uses Yabiel's configured GitHub account | Erick must make his own code contributions and commits. |
| Commit at least twice weekly | Repository created November 25, 2026 | Ongoing team responsibility. |

## Submission content still pending

The two saved dataset notebooks are working analyses, not the handout's final single nine-section notebook. The final report must be 8–12 pages in IEEE conference format with references and a contribution statement. The presentation must contain 10–12 slides and a prediction demo; both students present.

The full handout also requires UNSW-NB15 and the UNSW-to-CIC cross-dataset experiment. Those are not in this repository: the working scope was changed to CIC-IDS2017 plus PhiUSIIL. The photo-based model list replaces the handout's extra classifiers and regression methods in the current implementation. Instructor acceptance of these scope changes has not been verified.

See [PROJECT_CHECKLIST.md](PROJECT_CHECKLIST.md) for the remaining project work. Do not treat this audit or the placeholder READMEs as completed deliverables.
