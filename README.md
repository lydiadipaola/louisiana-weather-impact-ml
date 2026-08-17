# louisiana-weather-impact-ml
Machine learning project using NOAA Storm Events data to predict high-impact weather events in Louisiana from 2020–2024.

# Louisiana Weather Impact Prediction

## Overview

This project uses machine learning to predict whether a weather event in Louisiana is likely to result in significant financial damage.

The analysis uses NOAA Storm Events data from 2020–2024 and classifies events as either **low-impact** or **high-impact** based on reported property/crop damage. A high-impact event is defined as one with at least **$15,000 in reported damage**.

The project compares Logistic Regression and Random Forest models and evaluates how well the models generalize to future events.

## Objectives

- Analyze five years of NOAA weather event data for Louisiana
- Identify weather events associated with significant financial damage
- Build and compare machine learning classification models
- Evaluate the importance of geographic and weather-related features
- Test model performance on a future year not used for training

## Dataset

**Source:** NOAA Storm Events Database  
**Location:** Louisiana, USA  
**Time period:** 2020–2024  
**Total events:** 5,984  
**High-impact threshold:** $15,000  
**High-impact events:** 602 (10.06%)

The dataset includes information such as:

- Event type
- Month
- Magnitude
- Geographic coordinates
- Geographic zone
- Tornado characteristics
- Event range and direction
- Reported damage

## Methods

The workflow included:

1. Data collection and filtering for Louisiana
2. Combining NOAA Storm Events data from 2020–2024
3. Creation of a binary high-impact damage target
4. Missing-value imputation
5. Categorical variable encoding
6. Feature standardization
7. Random train/test splitting
8. Logistic Regression modeling
9. Random Forest modeling
10. Feature importance analysis
11. Permutation feature importance
12. Geographic feature ablation
13. Temporal validation using 2024 as an unseen test year

## Model Results

### Random Stratified Test

The Random Forest model performed better than Logistic Regression.

| Model | Accuracy | ROC-AUC | High-Impact Precision | High-Impact Recall | High-Impact F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.842 | 0.925 | 0.369 | 0.808 | 0.507 |
| Random Forest | **0.941** | **0.962** | **0.699** | **0.717** | **0.708** |

The Random Forest model was selected as the primary model.

### Temporal Validation

To test whether the model could generalize to future events, the model was trained on **2020–2023** and tested on **2024**.

| Metric | Result |
|---|---:|
| Accuracy | 0.905 |
| ROC-AUC | 0.877 |
| High-Impact Precision | 0.562 |
| High-Impact Recall | 0.397 |
| High-Impact F1 | 0.466 |

Performance decreased when predicting events from a completely unseen year, demonstrating the importance of temporal validation.

A lower probability threshold of **0.30** improved high-impact recall and produced an F1 score of **0.519**.

## Feature Importance

The most influential features included:

1. Event Type
2. Month
3. Geographic Zone (CZ_FIPS)
4. Longitude
5. Magnitude

Permutation importance showed that **event type** was particularly influential in predicting high-impact events.

## Geographic Feature Analysis

A second Random Forest model was trained after removing geographic variables.

| Model | ROC-AUC | High-Impact F1 |
|---|---:|---:|
| With Geographic Features | **0.962** | **0.708** |
| Without Geographic Features | 0.922 | 0.582 |

The decrease in performance suggests that geographic information provides meaningful predictive information for weather-related financial impacts in Louisiana.

## Key Findings

- Random Forest substantially outperformed Logistic Regression on the random test set.
- Weather event type was the strongest overall predictor.
- Geographic information improved predictive performance.
- Model performance decreased when evaluated on a future year, highlighting the challenge of generalizing across time.
- Adjusting the prediction threshold can improve detection of high-impact events when missing an impactful event is more costly.

## Limitations

- Reported damage values depend on the quality and completeness of NOAA event reporting.
- High-impact events represent only about 10% of the dataset, creating class imbalance.
- Temporal validation showed that performance on future events was lower than performance on a random test split.
- The model identifies statistical patterns and should not be interpreted as a deterministic damage forecast.

## Tools & Technologies

- Python
- pandas
- NumPy
- scikit-learn
- matplotlib
- seaborn
- Google Colab
- NOAA Storm Events Database

## Repository Contents

```text
├── Louisiana_Weather_Impact_ML.ipynb
└── README.md
