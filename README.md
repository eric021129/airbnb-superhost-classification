# Airbnb Superhost Classification

Predicting Airbnb Superhost status using machine learning
and exploring the factors associated with Superhost predictions.

Business Analytics II · Group 4  
November – December 2026  
Team Project

## Overview

What distinguishes Airbnb Superhosts from other hosts?

We analysed 27,232 Airbnb listings in Istanbul, engineered
210 features and compared seven classification algorithms.

Our selected Random Forest model achieved 90.78% validation
accuracy and a Superhost F1 score of 0.78.

## Dataset

Source: [Inside Airbnb](https://insideairbnb.com/)

- Location: Istanbul, Turkey
- Snapshot: September 25, 2026
- Target variable: `host_is_superhost`

| Class | Listings | Proportion |
| --- | ---: | ---: |
| Non-Superhost | 21,257 | 78.1% |
| Superhost | 5,975 | 21.9% |
| Total | 27,232 | 100% |

## Feature Engineering

We constructed 210 input features from listing attributes,
host information, review scores and amenities.

| Feature Type | Count |
| --- | ---: |
| Numerical features | 34 |
| One-hot encoded categorical features | 158 |
| Amenity indicators | 18 |
| Total | 210 |

Amenities appearing in at least 50% of listings were retained.

Identifiers, selected date fields, free-text descriptions,
price and estimated revenue were excluded.

## Machine Learning Pipeline

```mermaid
flowchart TD
    A[27,232 Airbnb Listings] --> B[Feature Engineering]
    B --> C[70/30 Random Split]
    C --> D[19,062 Training Listings]
    C --> E[8,170 Validation Listings]
    D --> F[5-Fold Cross-Validation]
    F --> G[Model Comparison and Tuning]
    G --> H[Random Forest Selection]
    H --> I[Refit on Training Data]
    I --> J[Validation Evaluation]
    E --> J
```

## Handling Class Imbalance

Superhost listings accounted for approximately 22% of the dataset.

To prevent duplicated observations from appearing in both
training and scoring portions of a fold, we applied random
oversampling exclusively within each training fold.

For every fold, we:

1. Calculated numerical medians using the training portion.
2. Applied median imputation to both portions.
3. Oversampled the minority class in the training portion.
4. Fitted StandardScaler on the oversampled training data.
5. Evaluated the model on the original scoring portion.

## Model Comparison

We evaluated 284 configurations across seven classification
algorithms using five-fold cross-validation.

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| **Random Forest** | **89.92%** | 79.90% | 72.23% | **75.86%** |
| SVM | 87.65% | 82.76% | 55.15% | 66.17% |
| Decision Tree | 85.47% | 66.21% | 68.98% | 67.56% |
| Neural Network | 82.58% | 58.32% | 72.65% | 64.65% |
| KNN | 82.11% | 56.21% | 83.25% | 67.08% |
| Logistic Regression | 76.79% | 48.29% | 82.59% | 60.93% |
| Naive Bayes | 26.60% | 22.86% | 98.94% | 37.14% |

Precision, recall and F1 are reported for the Superhost class.
All values are means across five folds.

## Selected Model

Random Forest achieved the highest mean cross-validation accuracy.

```python
RandomForestClassifier(
    n_estimators=200,
    max_depth=35,
    random_state=0
)
```

## Validation Results

The selected model was evaluated on 8,170 listings
without oversampling the validation data.

| Metric | Result |
| --- | ---: |
| Majority-class baseline accuracy | 77.99% |
| Validation accuracy | 90.78% |
| Superhost precision | 0.82 |
| Superhost recall | 0.75 |
| Superhost F1 score | 0.78 |

The model improved accuracy by approximately 12.79 percentage
points over the majority-class baseline.

## Model Interpretation

We used Random Forest feature importance and SHAP values
to investigate how features contributed to predictions.

Features associated with model predictions included:

- Overall review ratings
- Minimum-night requirements
- Host listing counts
- Recent review activity
- Cleanliness ratings
- Estimated occupancy

These relationships are predictive associations and do not
establish causality.

## Business Implications

Based on the model interpretation, we proposed:

- Monitoring recurring guest complaints.
- Establishing consistent cleaning and facility-check procedures.
- Tracking review activity alongside guest experience indicators.
- Evaluating operational improvements using review and
  occupancy metrics.

## Limitations and Future Improvements

- Feature definitions were derived from the full dataset
  before the train-validation split.
- Validation results were reviewed during development.
- Listings belonging to the same host may appear in both splits.

Future work would include:

- Fitting feature selection within training folds.
- Introducing host-level grouped cross-validation.
- Evaluating performance on an independent dataset.
- Comparing alternative class imbalance strategies.

## Technologies

- Python
- pandas
- NumPy
- scikit-learn
- Matplotlib
- SHAP
- Jupyter Notebook

## Contributions

This was a collaborative university project.
I participated in data preprocessing, model development,
evaluation and interpretation alongside my teammates.
