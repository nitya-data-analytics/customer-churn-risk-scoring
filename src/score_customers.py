"""Train a churn model and export CRM-ready risk scores.

Usage
-----
    python src/score_customers.py
    python src/score_customers.py --data data/telco_churn.csv --outdir outputs
    python src/score_customers.py --mysql-url mysql+pymysql://user:pass@localhost/churn

Outputs
-------
outputs/customer_churn_risk_scores.csv   one row per customer with probability and tier
outputs/metrics.json                     model comparison metrics for the winning model
outputs/feature_importance.csv           top churn drivers from the winning model
outputs/churn_model.joblib               fitted pipeline, reused on subsequent runs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"
RANDOM_STATE = 42
LOW_RISK_CUTOFF = 0.35
HIGH_RISK_CUTOFF = 0.65

# Columns that must never be treated as model features.
NON_FEATURE_COLUMNS = {ID_COLUMN, TARGET_COLUMN, "churn_flag"}


def load_data(path: Path) -> pd.DataFrame:
    """Load the raw CSV and coerce the known dirty types."""
    df = pd.read_csv(path)
    if "TotalCharges" in df.columns:
        # The IBM file stores blanks for brand-new customers as " ".
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    if TARGET_COLUMN in df.columns:
        df["churn_flag"] = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})
        if df["churn_flag"].isna().any():
            raise ValueError("Churn column contains values other than Yes/No.")
    else:
        df["churn_flag"] = np.nan
    return df


def split_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return numeric and categorical feature column names."""
    features = [c for c in df.columns if c not in NON_FEATURE_COLUMNS]
    numeric = [
        c for c in features
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 2
    ]
    categorical = [c for c in features if c not in numeric]
    return numeric, categorical


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Scaling for numerics, one-hot for categoricals, safe on unseen levels."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="drop",
    )


def candidate_models(numeric: list[str], categorical: list[str]) -> dict[str, Pipeline]:
    """The two models compared in this project."""
    preprocessor = build_preprocessor(numeric, categorical)
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("prep", preprocessor),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                           random_state=RANDOM_STATE)),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("prep", build_preprocessor(numeric, categorical)),
                ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                               random_state=RANDOM_STATE, n_jobs=-1)),
            ]
        ),
    }


def evaluate(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Score a fitted model on the held-out split."""
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "recall": round(float(recall_score(y_test, predictions)), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test, predictions, target_names=["retained", "churned"], output_dict=True
        ),
    }


def extract_importance(model: Pipeline, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """Return feature importances or coefficients in a single tidy frame."""
    prep = model.named_steps["prep"]
    names = numeric + list(
        prep.named_transformers_["cat"].get_feature_names_out(categorical)
    )
    clf = model.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        weights = clf.feature_importances_
    else:
        weights = np.abs(clf.coef_[0])
    importance = pd.DataFrame({"feature": names, "importance": weights})
    return importance.sort_values("importance", ascending=False).reset_index(drop=True)


def assign_tier(probability: float) -> str:
    """Map a churn probability to a three-level risk tier."""
    if probability < LOW_RISK_CUTOFF:
        return "Low Risk"
    if probability <= HIGH_RISK_CUTOFF:
        return "Medium Risk"
    return "High Risk"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score customers for churn risk.")
    parser.add_argument("--data", default="data/telco_churn.csv", help="path to raw CSV")
    parser.add_argument("--outdir", default="outputs", help="directory for outputs")
    parser.add_argument("--mysql-url", default=None,
                        help="optional SQLAlchemy URL to also write scores to MySQL")
    args = parser.parse_args()

    data_path = Path(args.data)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    if df["churn_flag"].isna().any():
        raise ValueError("No Churn column found; cannot train a supervised model.")

    numeric, categorical = split_columns(df)
    X = df[numeric + categorical]
    y = df["churn_flag"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    results: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}
    for name, model in candidate_models(numeric, categorical).items():
        model.fit(X_train, y_train)
        results[name] = evaluate(model, X_test, y_test)
        fitted[name] = model
        print(f"{name}: ROC-AUC {results[name]['roc_auc']:.4f} "
              f"| Recall {results[name]['recall']:.4f}")

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = fitted[best_name]
    print(f"\nWinning model: {best_name}")

    importance = extract_importance(best_model, numeric, categorical)
    importance.to_csv(outdir / "feature_importance.csv", index=False)

    metrics = {
        "winning_model": best_name,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "churn_rate": round(float(y.mean()), 4),
        "models": results,
        "top_churn_drivers": importance.head(10).to_dict(orient="records"),
    }
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Score the full customer base, not just the test split, for the CRM export.
    probabilities = best_model.predict_proba(X)[:, 1]
    scored = pd.DataFrame({
        "customer_id": df[ID_COLUMN] if ID_COLUMN in df.columns else df.index.astype(str),
        "churn_probability": probabilities.round(4),
        "risk_tier": [assign_tier(p) for p in probabilities],
    })

    # Carry the attributes a retention team actually filters on.
    context_columns = [c for c in
                       ["tenure", "Contract", "MonthlyCharges", "TotalCharges",
                        "InternetService", "PaymentMethod", "TechSupport"]
                       if c in df.columns]
    for column in context_columns:
        scored[column] = df[column].values

    scored = scored.sort_values("churn_probability", ascending=False)
    csv_path = outdir / "customer_churn_risk_scores.csv"
    scored.to_csv(csv_path, index=False)
    print(f"Wrote {len(scored):,} scored customers to {csv_path}")

    tier_summary = (
        scored.groupby("risk_tier")
        .agg(customers=("customer_id", "count"),
             avg_churn_probability=("churn_probability", "mean"))
        .round(3)
        .reindex(["High Risk", "Medium Risk", "Low Risk"])
    )
    print("\nRisk tier summary:")
    print(tier_summary.to_string())

    if args.mysql_url:
        from sqlalchemy import create_engine

        engine = create_engine(args.mysql_url)
        scored.to_sql("customer_churn_risk_scores", engine, if_exists="replace", index=False)
        print("\nScores written to MySQL table customer_churn_risk_scores")

    try:
        import joblib

        joblib.dump(best_model, outdir / "churn_model.joblib")
        print(f"Saved winning model to {outdir / 'churn_model.joblib'}")
    except ImportError:
        print("joblib unavailable; model artifact not saved.")


if __name__ == "__main__":
    main()
