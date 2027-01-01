# Customer Churn Prediction & Risk Scoring

An end-to-end churn model that turns raw customer attributes into a ranked, CRM-ready risk list. Built with Python, pandas and scikit-learn on the IBM Telco Customer Churn dataset, with an optional MySQL write-back for downstream campaign tooling.

## Business problem

The retention team can only run a limited number of save campaigns each month, so it needs a ranked list rather than a flag. A binary churn prediction does not help that prioritisation. What is needed is a calibrated probability, a risk tier, and the attributes that drive the score so the offer can be tailored.

This project delivers:
- Two competing models compared on the same preprocessing pipeline and evaluated on ROC-AUC and recall.
- A three-tier risk segmentation (Low, Medium, High) that maps directly onto campaign intensity.
- A reproducible scoring script that regenerates the full customer risk export with one command.

## Dataset

IBM Telco Customer Churn, the widely used sample dataset for subscription churn modelling.

- Source: https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data (also mirrored on Kaggle)
- File: `WA_Fn-UseC_-Telco-Customer-Churn.csv`, saved as `data/telco_churn.csv`
- 7,043 customers, 21 columns, ~26.5% churn rate

The raw CSV is excluded from version control via `.gitignore`. Download it and place it in `data/`.

Known data quality issue: `TotalCharges` is stored as text because 11 rows contain a blank string instead of a number. All 11 have `tenure == 0`, meaning brand-new customers. Both the notebook and the scoring script coerce the column to numeric and impute the median.

## Approach

### 1. Exploratory analysis (`notebooks/01_eda.ipynb`)
- Structure and quality checks: shape, duplicates, unique customer IDs, null counts.
- Churn rate against tenure buckets, contract type, internet service, payment method, tech support and paperless billing.
- Distribution comparison of `tenure`, `MonthlyCharges` and `TotalCharges` by churn status, plus a correlation check for multicollinearity.
- Five written observations that feed directly into the modelling choices.

### 2. Modelling (`notebooks/02_modeling.ipynb`)
- Stratified 80/20 train-test split with `random_state=42`.
- `ColumnTransformer` with `StandardScaler` on numeric features and `OneHotEncoder(handle_unknown='ignore')` on categoricals, wrapped inside a `Pipeline` so no test data leaks into preprocessing.
- Model 1: `LogisticRegression(class_weight='balanced')` as the interpretable baseline.
- Model 2: `RandomForestClassifier(n_estimators=200, class_weight='balanced')` to capture non-linear interactions.
- Evaluation on ROC-AUC, recall, confusion matrix and full classification report. Recall is prioritised because a missed churner costs more than a wasted outreach.
- Feature importance extracted from the winning pipeline, with encoded feature names recovered from the transformer.

### 3. Risk scoring (`src/score_customers.py`)
- Scores the full customer base with `predict_proba(X)[:, 1]`.
- Tiers: Low Risk below 0.35, Medium Risk 0.35 to 0.65, High Risk above 0.65.
- Exports `outputs/customer_churn_risk_scores.csv` with `customer_id`, `churn_probability`, `risk_tier` and the attributes a campaign manager filters on.
- Writes `outputs/metrics.json` and `outputs/feature_importance.csv` for auditability.
- Optional `--mysql-url` flag writes the scored table straight to MySQL via SQLAlchemy.

## Results

Metrics are written to `outputs/metrics.json` on every run, so the numbers below should be confirmed by re-running the script rather than taken on trust.

| Model | ROC-AUC | Recall (churn class, 0.5 threshold) |
| --- | --- | --- |
| Logistic Regression | ~0.84 | ~0.79 |
| Random Forest | ~0.82 | ~0.77 |

On this dataset both models land in the low-to-mid 0.80s for ROC-AUC. Logistic regression typically edges out the random forest on ROC-AUC while the random forest trades a little discrimination for a different recall/precision balance. The script selects the winner by ROC-AUC automatically.

Interpretation notes:
- `class_weight='balanced'` deliberately trades precision for recall. Expect more false positives and fewer missed churners, which is the correct trade for a save campaign with low contact cost.
- The 0.35 and 0.65 tier cut-offs are business thresholds, not statistical ones. They were chosen so the High Risk tier stays small enough to be actionable.

## Visuals

ROC curve and feature importance plots are produced by the modelling notebook into `outputs/`:

| ROC curve | Top churn drivers |
| --- | --- |
| ![ROC curve](outputs/roc_curve.png) | ![Feature importance](outputs/feature_importance.png) |

## Key findings

1. Contract type is the dominant churn driver. Month-to-month customers churn at several times the rate of customers on annual or two-year terms.
2. Churn is concentrated in the first six months of tenure, so onboarding and the first renewal are the highest-leverage retention moments.
3. Fibre optic customers and customers without tech support are higher risk, which points to service experience rather than price as the underlying issue.
4. Tenure and total charges carry most of the predictive signal, which is why a linear model performs as well as an ensemble here.
5. A meaningful share of the base falls into High Risk, so tiering is necessary. Treating every predicted churner identically would produce a campaign too large to execute.

## How to run

```bash
# 1. Set up the environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Add the data
# Place the IBM Telco CSV at data/telco_churn.csv

# 3. Explore and model
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/02_modeling.ipynb

# 4. Generate the CRM export
python src/score_customers.py

# 5. Optional: write scores to MySQL as well
python src/score_customers.py --mysql-url mysql+pymysql://user:password@localhost:3306/churn
```

The script accepts `--data` and `--outdir` to override the default paths, so it works unchanged in a scheduled job.

## Repository structure

```
customer-churn-risk-scoring/
├── data/                       # raw CSV (not committed)
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling.ipynb
├── src/
│   └── score_customers.py      # reproducible scoring pipeline
├── outputs/                    # scored CSV, metrics, plots
├── requirements.txt
└── README.md
```

## Tools

Python, pandas, NumPy, scikit-learn (Pipeline, ColumnTransformer, LogisticRegression, RandomForestClassifier), matplotlib, seaborn, Jupyter, SQLAlchemy and PyMySQL for the optional MySQL write-back

## Author

Nitya Patel, Data Analyst
