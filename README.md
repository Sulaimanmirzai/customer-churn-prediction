# Customer Churn Prediction

This project predicts customer churn using IBM's Telco Customer Churn dataset. It follows a practical data science workflow from data cleaning and exploratory analysis to leak-safe preprocessing, baseline model comparison, and business-oriented interpretation.

## Project Objective

Customer churn can be costly because acquiring replacement customers often takes time and resources. The goal here is to identify patterns associated with churn and build baseline models that estimate churn risk, while keeping the results interpretable and avoiding causal claims.

## Dataset

The project uses the public IBM Telco Customer Churn dataset:

- 7,043 customer records
- 21 original columns
- Binary `Churn` target (`Yes` / `No`)
- Customer demographics, services, contract information, billing, and payment details

The raw data is downloaded programmatically from IBM's public repository and is not committed to version control.

## Project Workflow

`Data collection → Data cleaning → EDA → Feature engineering → Model training → Evaluation → Business recommendations`

## Models

- Logistic Regression
- Random Forest
- XGBoost

## Results

All results below use the same stratified 80/20 holdout split with `random_state=42` and the default 0.5 classification threshold.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8055 | 0.6572 | 0.5588 | 0.6040 | 0.8420 |
| Random Forest | 0.7878 | 0.6263 | 0.4973 | 0.5544 | 0.8248 |
| XGBoost | 0.8055 | 0.6701 | 0.5267 | 0.5898 | 0.8438 |

Logistic Regression has the highest recall and F1 score in this baseline comparison, while XGBoost has slightly higher precision and ROC-AUC. The results are from one held-out split, so they should be treated as baseline evidence rather than a final production-model selection.

## Selected Visuals

![Churn rate by contract type](reports/figures/churn_by_contract.png)

![ROC curve comparison](reports/figures/roc_curve_comparison.png)

## Key Findings

- Overall observed churn is 26.5%.
- Month-to-month customers have a 42.7% observed churn rate, compared with 11.3% for one-year and 2.8% for two-year contracts.
- Customers in their first 12 months have a 47.4% churn rate; the 49–72 month group has a 9.5% rate.
- Churned customers have higher median monthly charges (79.65 vs. 64.43).
- Fiber-optic service, electronic-check payment, no tech support, and no online security are associated with higher observed churn rates.

These findings are associations in a public sample dataset and do not establish causes of churn.

## Business Recommendations

The analysis suggests several areas to investigate:

- Monitor early-tenure customers with onboarding follow-ups, service checks, or satisfaction surveys.
- Investigate the month-to-month customer experience before testing targeted contract options or retention offers.
- Evaluate whether support and security education improves engagement among customers who do not use these services.
- Review higher-charge service bundles to understand customer value perception.
- Use model probabilities to prioritize retention capacity, then measure intervention outcomes through controlled evaluation where possible.

## Limitations

- The IBM dataset is a public sample, not live company data.
- The analysis is observational; model importance and associations are not causal evidence.
- Evaluation uses one holdout split and the default classification threshold.
- No cross-validation, tuning, class balancing, or cost-sensitive analysis was performed in the baseline comparison.
- Models should be validated on future or external data before operational use.

## Project Structure

```text
customer-churn-prediction/
├── data/
│   ├── raw/                 # Downloaded source data (ignored by Git)
│   └── processed/           # Cleaned data (ignored by Git)
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_business_recommendations.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   └── evaluate_model.py
├── models/                  # Generated model pipelines (ignored by Git)
├── reports/
│   ├── figures/
│   └── final_report.md
├── requirements.txt
└── README.md
```

## Technologies

- Python 3.12
- pandas and NumPy
- matplotlib and seaborn
- scikit-learn
- XGBoost
- Jupyter

## How to Run

1. Create and activate a Python 3.12 virtual environment:

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Download the IBM source data and create the cleaned dataset:

   ```bash
   python src/data_preprocessing.py --download --clean
   ```

4. Start Jupyter from the project root:

   ```bash
   jupyter notebook
   ```

5. Run the notebooks in numerical order, from `01_data_cleaning.ipynb` through `05_business_recommendations.ipynb`.

The trained `.pkl` pipelines are generated locally by `04_model_training.ipynb`. They are intentionally excluded from Git to keep the repository lightweight.
