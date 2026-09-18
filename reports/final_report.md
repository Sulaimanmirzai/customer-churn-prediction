# Customer Churn Prediction

## 1. Project Overview

This project examines customer churn in a telecommunications dataset and builds baseline classifiers to estimate churn risk. The focus is a transparent end-to-end workflow: cleaning the source data, exploring patterns, preparing leak-safe model inputs, comparing three models, and translating the findings into questions for a retention team to investigate.

## 2. Dataset

The project uses IBM's public Telco Customer Churn sample dataset. It contains 7,043 customer records, 21 original columns, and a binary `Churn` target. The fields cover demographics, services, account details, charges, contract type, and payment method.

## 3. Data Cleaning

`TotalCharges` was stored as text because 11 zero-tenure customers had blank cumulative charge values. These values were converted to numeric zero because no charges had accumulated. There were no exact duplicate records, and the cleaned dataset retained all 7,043 customers with no missing values.

## 4. Exploratory Data Analysis

The overall churn rate was 26.5%.

| Pattern | Observed result |
| --- | --- |
| Contract | Month-to-month: 42.7%; one-year: 11.3%; two-year: 2.8% |
| Contract test | χ² = 1184.60, p < 0.001 |
| Tenure | First 12 months: 47.4%; 49–72 months: 9.5% |
| Median tenure | Churned: 10 months; retained: 38 months |
| Monthly charges | Median: 79.65 for churned customers vs. 64.43 for retained customers |
| Charge test | Mann–Whitney U = 6,003,125.5, p < 0.001 |

Fiber-optic customers (41.9%), electronic-check customers (45.3%), customers without tech support (41.6%), and customers without online security (41.8%) also had higher observed churn rates. These are descriptive associations, not causal effects.

## 5. Feature Engineering

`Churn` was encoded as 1 for `Yes` and 0 for `No`. `customerID` was excluded because it is an identifier. The 19 remaining predictors comprised three numeric variables (`tenure`, `MonthlyCharges`, and `TotalCharges`) and 16 categorical variables; `SeniorCitizen` was treated as categorical.

The data was split into 5,634 training and 1,409 test observations with a 20% stratified split and `random_state=42`. Preprocessing was fitted only on training data. Categorical variables were one-hot encoded with unknown categories ignored. Numeric features were median-imputed as a safeguard and scaled for Logistic Regression; tree-based models used the same preprocessing without scaling.

## 6. Model Training

Three untuned baseline models were trained on the same training set:

- Logistic Regression (`max_iter=1000`)
- Random Forest (300 trees)
- XGBoost (200 trees, depth 4, learning rate 0.05)

The default 0.5 classification threshold was retained. No class weighting, resampling, hyperparameter search, or threshold optimization was used.

## 7. Model Evaluation

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.8055 | 0.6572 | 0.5588 | 0.6040 | 0.8420 |
| Random Forest | 0.7878 | 0.6263 | 0.4973 | 0.5544 | 0.8248 |
| XGBoost | 0.8055 | 0.6701 | 0.5267 | 0.5898 | 0.8438 |

Logistic Regression had the highest recall and F1 score at the default threshold. XGBoost had slightly higher precision and ROC-AUC. Random Forest was lower on the held-out metrics. Logistic Regression missed 165 of 374 churners, Random Forest missed 188, and XGBoost missed 177. The preferred trade-off depends on the cost of a missed churner relative to an unnecessary retention action.

## 8. Customer Risk Signals

Month-to-month contract, shorter tenure, higher monthly charges, fiber-optic service, electronic-check payment, and absence of tech support or online security are useful risk signals in this dataset. Random Forest emphasized `TotalCharges`, tenure, and `MonthlyCharges`; XGBoost gave particular importance to month-to-month contracts. Logistic Regression supplied coefficient-based conditional associations. These model outputs do not establish causal drivers.

## 9. Business Recommendations

1. Investigate targeted first-year onboarding, service checks, or satisfaction surveys for newer customers and measure their outcomes.
2. Investigate the experience of month-to-month customers before testing contract options or retention offers.
3. Evaluate whether support and security education or onboarding improves engagement for customers who do not use these services.
4. Review higher-charge service bundles to understand whether value perception, not simply price, may be relevant.
5. Use predicted churn probabilities to prioritize limited retention capacity, then measure intervention outcomes with a controlled evaluation where possible.

## 10. Limitations

- IBM's dataset is a public sample rather than live operational data.
- The analysis is observational and does not prove causal effects.
- Results use one held-out test set and a 0.5 threshold.
- The baselines were not cross-validated, tuned, or evaluated with cost-sensitive decisions.
- The models require validation on future or external data before operational use.

## 11. Conclusion

The project shows that churn can be approached as a supervised classification problem while keeping the analysis interpretable. Logistic Regression and XGBoost were competitive baseline models, and the descriptive analysis identified several customer segments worth further investigation.

## 12. Future Work

Potential next steps include cross-validation, calibration checks, threshold selection based on intervention cost, focused hyperparameter tuning, and validation on future customer data.
