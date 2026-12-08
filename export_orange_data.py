import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def to_days(text):
    if pd.isna(text):
        return np.nan
    num, unit = str(text).split()[:2]
    num = float(num)
    if unit.startswith("minute"):
        return num / 1440
    if unit.startswith("hour"):
        return num / 24
    if unit.startswith("day"):
        return num
    if unit.startswith("week"):
        return num * 7
    if unit.startswith("month"):
        return num * 30
    return np.nan


def get_role(title):
    t = str(title).lower()
    if re.search(r"data scien|machine learning|\bml\b|\bai\b|\bnlp\b|deep learning", t):
        return "Data Scientist / ML"
    if re.search(r"data engineer|\betl\b|big data|databricks|spark|data warehouse|\bdba\b|database", t):
        return "Data Engineer"
    if re.search(r"analyst|analytics|power bi|tableau|\bbi\b|\bsql\b|business intelligence", t):
        return "Data Analyst"
    if re.search(r"software|developer|programmer|full.?stack|back.?end|front.?end|\bjava|python|\.net|react|node|\bsde\b|engineer", t):
        return "Developer / Software Eng"
    return "Other"


def main():
    df = pd.read_csv(DATA_DIR / "dataset.csv")
    df["apps_num"] = pd.to_numeric(df["no_of_application"], errors="coerce")
    df = df.dropna(subset=["apps_num"])
    df = df.sort_values("apps_num", kind="stable").drop_duplicates(subset=["job_ID"], keep="last")
    df = df.drop(columns=["company_id", "Column1"])

    df["city"] = df["location"].str.split(",").str[0].replace({
        "India": "Unspecified",
        "New Delhi": "Delhi",
        "Greater Bengaluru Area": "Bengaluru",
        "Bangalore Urban": "Bengaluru",
    })

    df["posted_days"] = df["posted_day_ago"].apply(to_days)

    ftr = df["full_time_remote"].fillna("")
    parts = ftr.str.split(" · ")
    first = parts.str[0]
    second = parts.str[1]

    emp_types = ["Full-time", "Contract", "Part-time", "Internship"]
    df["employment_type"] = first.where(first.isin(emp_types), "Other")

    levels = ["Entry level", "Associate", "Mid-Senior level", "Director", "Executive"]
    sen = second.fillna(first.where(first.isin(levels)))
    sen = sen.replace({"Director": "Director/Executive", "Executive": "Director/Executive"})
    keep = ["Entry level", "Associate", "Mid-Senior level", "Director/Executive"]
    df["seniority"] = sen.where(sen.isin(keep), "Not specified")

    df["company_size"] = (
        df["no_of_employ"].str.extract(r"^([\d,\+\-]+)\s+employees")[0].fillna("Unknown")
    )

    df["followers"] = pd.to_numeric(
        df["linkedin_followers"].str.extract(r"^([\d,]+)\s+followers")[0].str.replace(",", "", regex=False),
        errors="coerce",
    )
    df["alumni_count"] = pd.to_numeric(
        df["alumni"].str.extract(r"^([\d,]+)\s+company alumni")[0].str.replace(",", "", regex=False),
        errors="coerce",
    ).fillna(0)

    pattern = r"(\d{1,2})\s*(?:\+|-|–|to)?\s*(?:\d{1,2})?\s*\+?\s*(?:years?|yrs?)\b"
    exp = df["job_details"].str.extract(pattern, flags=re.IGNORECASE)[0].astype(float)
    df["experience_years"] = exp.where(exp <= 20)

    df["job_role"] = df["job"].apply(get_role)

    top_cities = df["city"].value_counts().head(10).index
    df["city_group"] = df["city"].where(df["city"].isin(top_cities), "Other")

    df["apps_per_day"] = df["apps_num"] / df["posted_days"].clip(lower=1)
    df["demand_level"], bins = pd.qcut(
        df["apps_per_day"], q=3, labels=["Low", "Medium", "High"], retbins=True
    )

    features = [
        "job_role",
        "city_group",
        "work_type",
        "employment_type",
        "seniority",
        "company_size",
        "followers",
        "alumni_count",
        "posted_days",
        "experience_years",
    ]
    out_cols = features + ["demand_level"]
    orange_df = df[out_cols].copy()
    orange_df.to_csv(DATA_DIR / "orange_modeling_data.csv", index=False)

    print("Saved orange_modeling_data.csv with shape:", orange_df.shape)
    print("qcut bins:", [round(float(b), 4) for b in bins])
    print("demand_level counts:\n", orange_df["demand_level"].value_counts())
    print("\nCategorical unique values:")
    for c in ["job_role", "city_group", "work_type", "employment_type", "seniority", "company_size"]:
        print(f"  {c}: {orange_df[c].value_counts(dropna=False).to_dict()}")


if __name__ == "__main__":
    main()
