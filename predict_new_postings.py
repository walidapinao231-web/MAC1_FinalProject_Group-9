from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"


def main():
    model = joblib.load(MODELS_DIR / "demand_model.joblib")
    new_df = pd.read_csv(DATA_DIR / "new_postings_2026_2027.csv")

    preds = model.predict(new_df)
    probs = model.predict_proba(new_df)
    classes = list(model.classes_)

    prob_df = pd.DataFrame(probs, columns=[f"prob_{c}" for c in classes])
    ordered_classes = ["Low", "Medium", "High"]
    out_df = new_df.copy()
    out_df["predicted_demand"] = preds
    for c in ordered_classes:
        out_df[f"prob_{c}"] = prob_df[f"prob_{c}"].round(4)

    out_path = DATA_DIR / "predictions_2026_2027_results.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {out_path}\n")

    print("### Markdown Table\n")
    print("| # | Job Role | City | Work Type | Seniority | Posted Days | Exp (yrs) | Predicted | P(Low) | P(Medium) | P(High) |")
    print("|---|---|---|---|---|---:|---:|---|---:|---:|---:|")
    for idx, row in out_df.iterrows():
        print(
            f"| {idx + 1} | {row['job_role']} | {row['city_group']} | {row['work_type']} | "
            f"{row['seniority']} | {row['posted_days']} | {row['experience_years']} | "
            f"**{row['predicted_demand']}** | {row['prob_Low']:.3f} | {row['prob_Medium']:.3f} | {row['prob_High']:.3f} |"
        )


if __name__ == "__main__":
    main()
