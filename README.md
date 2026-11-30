# IT Job Demand Prediction in India Using Machine Learning

**A Classification Approach by City, Job Role, and Required Experience**

MAC 1 Final Project | BSCS 3G | Kolehiyo ng Lungsod ng Lipa

## Group members
- Walid R. Apinao
- Aldwin B. Mina
- Romel Ian Briones M.
- Marc Gabriel G. Bron

## Overview
This project predicts how much demand an IT-related LinkedIn job posting in India will get. Demand is measured as applicants per day and split into three classes: **Low**, **Medium**, and **High**. It is a multi-class classification task. A text (TF-IDF) extension is included.

## Dataset
| Item | Detail |
|---|---|
| Name | LinkedIn_job_data ("Analysis of Indian job market") |
| Author | Shashank Shukla (Kaggle: shashankshukla123123) |
| Link | https://www.kaggle.com/datasets/shashankshukla123123/linkedin-job-data |
| License | Database: ODbL. Contents: DbCL v1.0 |
| Date retrieved | November 15, 2026 |
| Size | 7,927 rows, 16 columns (raw `dataset.csv`) |

**Privacy and license note:** The postings were scraped from LinkedIn, so the data is used for coursework only, with credit to the author. `Hiring_person` and `hiring_person_link` contain real names and profile links. They are not used in any model, and they must be removed before any public release.

## Target variable
`demand_level` = Low / Medium / High, made with `pd.qcut` into 3 groups of applicants per day (`apps_num / max(posted_days, 1)`). A first version used total applicants, but that mostly measured posting age, so it was replaced.

## Method (notebook stages)
1. Load and inspect the data
2. Convert `no_of_application` to numbers (7,927 to 3,649 rows)
3. Remove duplicate `job_ID` rows (3,649 to 2,914 rows)
4. Drop empty columns and clean the `city` column
5. Feature engineering: `posted_days`, `employment_type`, `seniority`, `company_size`, `followers`, `alumni_count`, `experience_years`, `job_role`, `city_group`
6. Fix the target (applicants per day)
7. EDA charts with interpretations
8. Stratified 80/20 split (2,331 train / 583 test), `random_state=42`
9. Preprocessing pipeline: impute, one-hot encoding, log transform, scaling (fitted on train only)
10. Baseline models (Dummy, Logistic Regression, Random Forest) with 5-fold cross-validation
11. Grid Search tuning for Random Forest and Logistic Regression
12. Final evaluation, error analysis, permutation importance
13. NLP extension: TF-IDF on job descriptions

## Results (from the notebook outputs)
| Model | CV accuracy | Test accuracy |
|---|---|---|
| Dummy (most frequent) | 0.354 | 0.355 |
| Logistic Regression | 0.525 | 0.525 |
| Random Forest (baseline) | 0.555 | 0.590 |
| Random Forest (tuned) | 0.575 | 0.575 |

- **Final model:** tuned Random Forest without text (`max_depth=20`, `min_samples_leaf=5`, `n_estimators=300`), chosen by cross-validation. Test accuracy 0.575, macro F1 0.559.
- **Hardest class:** Medium (recall 0.330).
- **Most important features:** `job_role`, `seniority`, `posted_days`.
- **TF-IDF text:** added only a small, mixed change, so it is not in the final model.

## Known limitations
- The `qcut` cut points (about 9 and 32 applicants per day) were computed on all 2,914 rows before the train/test split, which is a small leakage risk.
- Tuning helped Random Forest only a little (CV +2.0 points, test -1.5 points).
- Some groups are small (for example Director/Executive, Ahmedabad), so their results are unreliable.
- Results show association, not cause.

## Project files
| File | Purpose |
|---|---|
| `project_code_cleaned.ipynb` | Main notebook (Stages 1 to 15). Run All from top to bottom |
| `dataset.csv` | Raw dataset. The notebook reads this file and does its own cleaning (2,914 rows) |
| `cleaned_data.csv` | Earlier cleaned export (2,532 rows). It is not read by the notebook |
| `demand_model.joblib` | Saved final model (created when the last notebook cell runs) |
| `requirements.txt` | Python packages |

## How to run
1. Install Python 3.13.
2. Install packages:
   ```
   pip install -r requirements.txt
   ```
3. Put `dataset.csv` in the same folder as the notebook.
4. Open the notebook in VS Code or Jupyter, then restart the kernel and **Run All**.
5. The last cell saves the model as `demand_model.joblib`.

To use the saved model:
```python
import joblib
model = joblib.load("demand_model.joblib")
# model.predict(new_df)  # new_df needs the same raw feature columns used in training
```
