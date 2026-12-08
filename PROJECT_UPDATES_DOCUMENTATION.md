# Project Revision Documentation & Changelog

**Project:** IT Job Demand Prediction in India Using Machine Learning  
**Course / Section:** MAC 1 Final Project | BSCS 3G | Kolehiyo ng Lungsod ng Lipa  
**Date:** December 2, 2026  

---

## 1. Purpose of Revisions

This revision addresses two specific additions requested by the professor:

1. **Future (Late-2026 / 2027) Predictions:** Because the LinkedIn dataset (`dataset.csv`) is a single cross-sectional snapshot without a calendar `Year` column for longitudinal time-series forecasting, forward applicability is demonstrated through **out-of-sample inference** (`.predict()` and `.predict_proba()`) using our saved tuned Random Forest pipeline (`demand_model.joblib`) on 8 realistic, unseen late-2026 / 2027 IT job postings.
2. **Expanded Orange Data Mining Dataset & Modeling Workflow:** Replaced the earlier 2,532-row EDA-only Orange workflow with a unified **2,914-row** dataset (`orange_modeling_data.csv`, using the `applicants_per_day` target) and expanded the Orange canvas to include **column role selection, 5-fold stratified cross-validation (`Random Forest` vs. `Logistic Regression`), confusion matrix evaluation, and live 2026/2027 predictions**.

---

## 2. Summary of Changes

### Newly Created Files
| File | Purpose |
|---|---|
| `export_orange_data.py` | Replicates the exact cleaning and feature-engineering pipeline from `project_code.ipynb` to export the full 2,914-row modeling dataset. |
| `orange_modeling_data.csv` | Full **2,914-row $\times$ 11-column** dataset (10 engineered input features + `demand_level` target) for Orange Data Mining. |
| `new_postings_2026_2027.csv` | 8 realistic, unseen late-2026 / 2027 IT job postings (10 features, no `demand_level` column) for both scikit-learn inference and Orange's `Predictions` widget. |
| `predict_new_postings.py` | Loads `demand_model.joblib`, runs `.predict()` and `.predict_proba()` on `new_postings_2026_2027.csv`, saves `predictions_2026_2027_results.csv`, and prints Markdown & LaTeX tables. |
| `predictions_2026_2027_results.csv` | Saved inference results containing all 8 unseen postings plus `predicted_demand`, `prob_Low`, `prob_Medium`, and `prob_High`. |
| `Final_Mac_1_updated.ows` | Updated, warning-free Orange Data Mining workflow unifying EDA, modeling (`Random Forest` & `Logistic Regression`), evaluation (`Test and Score`, `Confusion Matrix`), and 2026/2027 `Predictions`. |
| `PROJECT_UPDATES_DOCUMENTATION.md` | This documentation and changelog. |

### Modified Files
| File | What Changed |
|---|---|
| `project_code.ipynb` | Appended **Stage 16: Future Predictions on Unseen Late-2026 / 2027 Job Postings** (loads `demand_model.joblib` and `new_postings_2026_2027.csv`, displays the prediction & probability table, saves `predictions_2026_2027_results.csv`, and plots a stacked horizontal probability bar chart). All earlier stages (Stages 1–15) remain unchanged. |

### Unchanged Core Files
- `dataset.csv` (raw 7,927-row dataset)
- `demand_model.joblib` (trained tuned Random Forest pipeline)
- `requirements.txt`, `README.md`, and the compiled PDF paper

---

## 3. Full 2,914-Row Dataset Export (`orange_modeling_data.csv`)

- **Rows:** 2,914 unique job postings (after numeric `no_of_application` filtering and deduplicating by `job_ID`).
- **10 Engineered Features:** `job_role`, `city_group`, `work_type`, `employment_type`, `seniority`, `company_size`, `followers`, `alumni_count`, `posted_days`, `experience_years`.
- **Target Variable (`demand_level`):** Created via `pd.qcut(apps_per_day, q=3, labels=["Low", "Medium", "High"])` with exact cut points `[0.3333, 9.0, 32.0, 200.0]`:
  - `Low`: 1,033 postings
  - `Medium`: 925 postings
  - `High`: 956 postings

---

## 4. Unseen Late-2026 / 2027 Inference Results

Using `demand_model.joblib` (`RandomForestClassifier(max_depth=20, min_samples_leaf=5, n_estimators=300, random_state=42)` inside the preprocessing `Pipeline`), inference on `new_postings_2026_2027.csv` yields:

| # | Job Role | City | Work Type | Seniority | Posted Days | Exp (yrs) | Predicted | P(Low) | P(Medium) | P(High) |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|
| 1 | Data Scientist / ML | Bengaluru | Hybrid | Mid-Senior level | 2 | 5 | **High** | 0.055 | 0.279 | 0.666 |
| 2 | Data Analyst | Hyderabad | Remote | Associate | 3 | 2 | **High** | 0.060 | 0.111 | 0.829 |
| 3 | Developer / Software Eng | Pune | On-site | Mid-Senior level | 30 | 6 | **Medium** | 0.348 | 0.393 | 0.259 |
| 4 | Data Engineer | Gurugram | Hybrid | Mid-Senior level | 1 | 6 | **High** | 0.103 | 0.235 | 0.662 |
| 5 | Developer / Software Eng | Other | On-site | Not specified | 30 | 8 | **Low** | 0.556 | 0.341 | 0.103 |
| 6 | Data Analyst | Ahmedabad | On-site | Entry level | 28 | 1 | **High** | 0.243 | 0.343 | 0.414 |
| 7 | Data Scientist / ML | Chennai | Remote | Mid-Senior level | 14 | 4 | **High** | 0.261 | 0.336 | 0.403 |
| 8 | Data Engineer | Noida | On-site | Associate | 30 | 3 | **Medium** | 0.184 | 0.421 | 0.395 |

**Key Takeaway:** Fresh hybrid/remote postings in major Indian IT hubs (Bengaluru, Hyderabad, Gurugram) are predicted as **High** demand ($P(\text{High}) \ge 0.662$), while older 30-day on-site postings in smaller companies or non-hub cities shift toward **Medium** or **Low** demand ($P(\text{Low}) = 0.556$).

---

## 5. Expanded Orange Data Mining Workflow (`Final_Mac_1_updated.ows`)

### Architecture
- **Unified Input:** A single `File` widget (`Modeling Data (2,914)`) loads `orange_modeling_data.csv` and feeds **both** the original EDA branch (`Data Table`, `Distributions`, `Box Plot`, `Mosaic Display`, `Correlations`, `Scatter Plot`) and the new Modeling & Prediction branch.
- **Modeling & Evaluation Branch:**
  - `Modeling Data (2,914)` $\rightarrow$ `Select Columns` (10 features as **Features**, `demand_level` as **Target**)
  - `Select Columns` (`Data`) $\rightarrow$ `Test and Score` (5-fold stratified cross-validation) & `Random Forest` (`n_estimators=300`, `max_depth=20`, `min_samples_split=5`)
  - `Logistic Regression` (`Learner`) & `Random Forest` (`Learner`) $\rightarrow$ `Test and Score` $\rightarrow$ `Confusion Matrix`
- **2026/2027 Prediction Branch:**
  - `Random Forest` (`Model`) + `New Postings 2026/27` (`File`: `new_postings_2026_2027.csv`) $\rightarrow$ `Predictions (2026/27)`
  - `Predictions (2026/27)` (`Predictions`) $\rightarrow$ `2027 Predictions Table` (`Data Table`) & `2027 Demand Chart` (`Distributions`)

### Issues Resolved in Orange
1. **Missing `Select Columns` widget on load:** Fixed the Orange3 qualified class name to `Orange.widgets.data.owselectcolumns.OWSelectAttributes`.
2. **Yellow triangle warning (`!`) on `File`:** Removed the legacy 2,532-row `cleaned_data.csv` (which had >100 categories in a categorical column) and unified the canvas onto `orange_modeling_data.csv` (max 11 categories per column).
3. **Red `X` on `Logistic Regression`:** Removed the redundant direct `Data` connection into `Logistic Regression` so it acts cleanly as a `Learner` into `Test and Score`.
4. **Canvas layout:** Reorganized all nodes with zero crossed wires and clean labels.

---

## 6. How to Reproduce / Run

### Python Scripts
```bash
# 1. Re-export the 2,914-row Orange dataset
python src/export_orange_data.py

# 2. Run inference on the 8 unseen late-2026 / 2027 postings
python src/predict_new_postings.py
```

### Jupyter Notebook
1. Open `project_code.ipynb` in VS Code or Jupyter.
2. Click **Run All** to execute Stages 1–16 and render the Stage 16 2026/2027 prediction table and probability bar chart.

### Orange Data Mining
1. Open `Final_Mac_1_updated.ows` in Orange Data Mining.
2. Double-click **Modeling Data (2,914)** and select `orange_modeling_data.csv`.
3. Double-click **Select Columns** and verify `demand_level` is set as **Target**.
4. Double-click **New Postings 2026/27** and select `new_postings_2026_2027.csv`.
5. Inspect **Test and Score**, **Confusion Matrix**, **Predictions (2026/27)**, **2027 Predictions Table**, and **2027 Demand Chart**.
