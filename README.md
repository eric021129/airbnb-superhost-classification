# Airbnb Superhost Classification

Can listing and host information help predict whether an Airbnb host has Superhost status?

**Business Analytics II · Group 4**  
Team project · November–December 2026

[View Analysis Notebook](notebooks/superhost_classification.ipynb) · [Model Comparison](#model-comparison) · [Validation Results](#validation-results) · [Model Interpretation](#model-interpretation)

## Overview

We analysed 27,232 Airbnb listings in Istanbul, engineered 210 features and compared seven classification algorithms using five-fold cross-validation.

Random Forest achieved the highest mean cross-validation accuracy. On the validation set, it achieved **90.78% accuracy** and a **Superhost F1 score of 0.78**. It identified 75% of listings managed by Superhosts, and 82% of its positive predictions were correct.

## Dataset

We used the [Inside Airbnb](https://insideairbnb.com/) snapshot for Istanbul, Turkey, dated 25 September 2026. Each row represents a listing. The target variable, `host_is_superhost`, records whether the listing's host held Superhost status at the time of the snapshot.

| Host status | Listings | Share |
| --- | ---: | ---: |
| Non-Superhost | 21,257 | 78.1% |
| Superhost | 5,975 | 21.9% |
| **Total** | **27,232** | **100%** |

## Feature Engineering

We constructed 210 input features from listing attributes, host information, review scores and amenities.

| Feature type | Count |
| --- | ---: |
| Numerical features | 34 |
| One-hot encoded categorical features | 158 |
| Amenity indicators | 18 |
| **Total** | **210** |

We retained amenities that appeared in at least 50% of listings. We excluded identifiers, selected date fields, free-text descriptions, price and estimated revenue.

## Machine Learning Pipeline

We split the listings at random, using 70% for training and 30% for validation. We compared model configurations within the training set, then refitted the selected model on all 19,062 training listings.

```mermaid
flowchart TD
    A["27,232 Istanbul listings"] --> B["Feature engineering"]
    B --> C["70/30 random split"]
    C --> D["19,062 training listings"]
    C --> E["8,170 validation listings"]
    D --> F["Five-fold cross-validation"]
    F --> G["Compare 284 configurations"]
    G --> H["Select Random Forest"]
    H --> I["Refit on all training listings"]
    I --> J["Evaluate on validation listings"]
    E --> J
```

## Handling Class Imbalance

Superhosts managed 21.9% of the listings. We used random oversampling to give the minority class more weight during training. Applying it after each fold was split kept oversampled copies out of the scoring data.

Within each cross-validation fold, we followed these steps.

1. Calculate numerical medians from the training portion.
2. Use those medians to fill missing values in both the training and scoring portions.
3. Randomly oversample the minority class in the training portion.
4. Fit `StandardScaler` on the oversampled training data and use it to transform both portions.
5. Train the classifier and evaluate it on the scoring portion at its original class distribution.

## Model Comparison

We evaluated 284 configurations across seven classification algorithms. The table reports mean scores across five folds. Precision, recall and F1 refer to the Superhost class.

![Cross-validation results for the seven classification algorithms](figures/model_comparison.png)

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest** | **89.92%** | 79.90% | 72.23% | **75.86%** |
| SVM | 87.65% | **82.76%** | 55.15% | 66.17% |
| Decision Tree | 85.47% | 66.21% | 68.98% | 67.56% |
| Neural Network | 82.58% | 58.32% | 72.65% | 64.65% |
| KNN | 82.11% | 56.21% | 83.25% | 67.08% |
| Logistic Regression | 76.79% | 48.29% | 82.59% | 60.93% |
| Naive Bayes | 26.60% | 22.86% | **98.94%** | 37.14% |

SVM achieved the highest precision but identified only 55.15% of Superhost listings. Naive Bayes identified nearly all of them, yet only 22.86% of its positive predictions were correct. Random Forest achieved the highest F1 score, balancing precision and recall.

## Selected Model

We selected Random Forest based on its mean cross-validation accuracy of 89.92%. The selected configuration used 200 trees with a maximum depth of 35.

```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=35,
    random_state=0,
)
```

## Validation Results

We evaluated the refitted model on 8,170 listings without oversampling the validation set. The majority-class baseline predicted Non-Superhost for every listing.

| Metric | Result |
| --- | ---: |
| Majority-class baseline accuracy | 77.99% |
| **Random Forest accuracy** | **90.78%** |
| Superhost precision | 0.82 |
| Superhost recall | 0.75 |
| **Superhost F1 score** | **0.78** |

Random Forest improved validation accuracy by **12.79 percentage points** over the baseline. It still missed about one in four listings managed by Superhosts.

## Model Interpretation

We examined which features the Random Forest relied on most and how individual feature values influenced its predictions.

### Feature Importance

We used the Random Forest feature importance scores to rank the input variables by their contribution to the model's splits.

![Feature importance scores for the selected Random Forest model](figures/feature_importance.png)

### SHAP Analysis

We used SHAP values to examine the direction and magnitude of feature contributions across individual predictions.

![SHAP summary showing how feature values contributed to model predictions](figures/shap_summary.png)

The analysis highlighted overall review ratings, minimum-night requirements, host listing counts, recent review activity, cleanliness ratings and estimated occupancy. These associations do not establish that changing any one factor will cause a host to earn Superhost status.

## Business Implications

We proposed four actions for hosts and property managers to evaluate.

- Review guest feedback to identify recurring complaints.
- Use a consistent checklist for cleaning and facility inspections.
- Track review activity alongside guest experience indicators such as cleanliness ratings.
- Compare review scores and occupancy before and after operational changes.

## Limitations and Future Improvements

| Limitation | Proposed improvement |
| --- | --- |
| We defined features using the full dataset before splitting it. This allowed the validation data to influence which features we retained. | Learn feature selection rules within each training fold and apply them to the corresponding scoring fold. |
| We reviewed validation results during development, so the reported scores may be optimistic. | Reserve an independent test set for a single final evaluation. |
| Listings from the same host may appear in both splits. This makes it harder to estimate performance on previously unseen hosts. | Group listings by host ID for both the initial split and cross-validation. |

We would also compare random oversampling with alternative approaches to class imbalance, such as class weighting, using the same folds and evaluation metrics.

## Technologies

- **Data preparation** — Python, pandas, NumPy
- **Modelling and evaluation** — scikit-learn
- **Visualisation and interpretation** — Matplotlib, SHAP
- **Analysis environment** — Jupyter Notebook

## Contributions

This was a collaborative university project. I worked with my teammates on data preprocessing, model development, evaluation and interpretation.
