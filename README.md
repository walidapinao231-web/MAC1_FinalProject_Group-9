# IT Job Demand Prediction in India Using Machine Learning

**A Classification Approach by City, Job Role, and Required Experience**

MAC 1 Final Project | BSCS 3G | Kolehiyo ng Lungsod ng Lipa

## Links
- **GitHub repository:** https://github.com/walidapinao231-web/MAC1_FinalProject_Group-9
- **Overleaf paper:** see `LINKS.txt` (share link)

## Group Members
- Walid R. Apinao (Data Engineer)
- Aldwin B. Mina (Analyst)
- Marc Gabriel G. Bron (Machine Learning Engineer)
- Romel Ian M. Briones (Project & Documentation)

## Overview
This project predicts how much demand an IT-related LinkedIn job posting in India will attract. Demand is measured as `applicants_per_day` (`apps_num / max(posted_days, 1)`) and split into three tercile classes (**Low**, **Medium**, **High**; cut points `9` and `32` applicants/day). It includes:
- Full Python ML pipeline (`project_code.ipynb`) with 5-fold stratified CV, Grid Search, TF-IDF extension, and Stage 16 out-of-sample inference for unseen late-2026 / 2027 postings.
- Unified **2,914-row** Orange Data Mining workflow (`orange/Final_Mac_1_updated.ows`) combining EDA, modeling (`Random Forest` vs. `Logistic Regression`), `Test and Score`, `Confusion Matrix`, and live 2026/2027 `Predictions`.
- Updated IEEE Technical Paper (`paper/IEEE_Final_Paper_Updated.tex` & `paper/IT_Job_Demand_Prediction_in_India_Final_Paper.pdf`).

## Repository Structure
This GitHub repo keeps all files in one folder. The full project with sub-folders (`data/`, `models/`, `orange/`, `paper/`, `src/`, `docs/`) is in `BSCS 3G_GROUP9.zip` in this repo.
```text
project_code.ipynb                     # Main notebook (Stages 1-18)
dataset.csv                            # Raw Kaggle LinkedIn dataset (7,927 rows)
orange_modeling_data.csv               # Cleaned 2,914-row modeling dataset
new_postings_2026_2027.csv             # 8 unseen late-2026 / 2027 postings
predictions_2026_2027_results.csv      # Inference outputs
demand_model.joblib                    # Saved tuned Random Forest pipeline
Final_Mac_1_updated.ows                # Orange Data Mining workflow
IEEE_Final_Paper_Updated.tex           # Overleaf IEEEtran source
IT_Job_Demand_Prediction_in_India_Final_Paper.pdf
fig1 ... fig11 (.png/.jpg)             # Paper figures
export_orange_data.py, predict_new_postings.py
PROJECT_UPDATES_DOCUMENTATION.md
requirements.txt, README.md
```
**To run the notebook, download `BSCS 3G_GROUP9.zip` and unzip it.** The notebook expects the `data/` and `models/` folders from the zip.

## Quick Start
```bash
pip install -r requirements.txt

# (run these from the unzipped BSCS 3G_GROUP9 folder)
python src/export_orange_data.py
python src/predict_new_postings.py
```

### Live Notebook Run
Open `project_code.ipynb` (in the folder root) in VS Code or Jupyter, restart the kernel, and click **Run All** (Stages 1–18).

### Orange Data Mining
Open `orange/Final_Mac_1_updated.ows` in Orange Data Mining (all CSV paths and `demand_level` target are pre-configured).

## Dataset & License
- **Source:** [LinkedIn_job_data ("Analysis of Indian job market")](https://www.kaggle.com/datasets/shashankshukla123123/linkedin-job-data) by Shashank Shukla (retrieved Nov. 15, 2026).
- **License:** ODbL / DbCL v1.0. Personal hiring-person columns (`Hiring_person`, `hiring_person_link`) are dropped and never used in any model.
