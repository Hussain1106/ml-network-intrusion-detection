# Machine Learning-Based Multiclass Network Intrusion Detection with Uncertainty Estimation and Explainability

Final Year Project — BCS (Honours), Abdul Wali Khan University Mardan

**Group:** Muhammad Hussain, Sameer Gul, Zaid Ali
**Supervisor:** Dr. Rahim

**Live demo:** https://nids-hussain.streamlit.app — upload a flow CSV or try the sample data. The Streamlit app in `app/` runs the trained XGBoost model.

## Overview

This project detects and classifies network intrusions using machine learning on the
CICIDS2017 dataset. Five models are trained and compared on the same prepared data.
Monte Carlo Dropout adds uncertainty estimation to the Transformer, and DiCE
counterfactual explanations show *why* the best model flags traffic as an attack.

The system **detects and explains** attacks. It does not block traffic and is not
deployed on a live network.

## Dataset and preparation

- Dataset: CICIDS2017 (Kaggle: `chethuhn/network-intrusion-dataset`), 8 WorkingHours CSV files
- Merged: 2,830,743 rows x 79 columns, 15 labels
- Cleaning: label encoding fixed, 36-row Infiltration class dropped (14 classes remain),
  duplicates and missing/infinite values removed -> 2,520,762 rows
- 8 constant columns dropped -> 70 features
- Stratified 80/20 split (`random_state=42`): train 2,016,609 rows, test 504,153 rows
- Correlation filter (|r| > 0.95, fitted on training data only): 70 -> 47 features
- Random Forest feature importance (400,000-row training sample): top 40 features kept
- StandardScaler fitted on training data only (no test-data leakage)

## Models

| Model | Accuracy % | Weighted F1 % | Macro F1 | Training time (min) |
|---|---|---|---|---|
| Random Forest | 99.8487 | 99.8515 | 0.8637 | 6.09 |
| XGBoost | 99.8685 | 99.8724 | **0.9202** | 8.07 |
| LightGBM | **99.8738** | **99.8774** | 0.8355 | 4.32 |
| MLP | 97.4853 | 97.8097 | 0.7237 | 6.66 |
| Transformer | 97.3851 | 97.8877 | 0.6849 | 8.99 |

![Model comparison — Accuracy and Macro F1](model_comparison.png)

Tree models outperformed the neural models on this tabular dataset. XGBoost achieved
the best Macro F1, meaning it handled the rare attack classes best overall.

Rare classes remain the main weakness: Web Attack - XSS, Web Attack - Brute Force and
Bot have much lower F1 scores than the majority classes, and Heartbleed /
Web Attack - Sql Injection have only 2 and 4 test samples, so their scores are not
statistically meaningful.

## Uncertainty estimation (Monte Carlo Dropout)

The Transformer was run 30 times with dropout active on a 50,000-row test sample:

- MC accuracy: 0.97562
- Average confidence: 0.980
- Accuracy on the most confident 90% of predictions: 0.99989
- Accuracy on the most confident 80%: 1.00000
- Average confidence on correct predictions: 0.987, on wrong predictions: 0.708

The model knows when it is uncertain, so uncertain cases could be sent for human review.

## Explainability (DiCE)

DiCE counterfactual explanations were generated with the `dice-ml` library on the best
model (XGBoost). For DDoS, PortScan and DoS Hulk examples, DiCE found what would need
to change for the model to classify the traffic as BENIGN:

- 9/9 counterfactuals valid (100% validity)
- Average of only 2.33 of 40 features changed
- Under 1 second per query

DiCE explains why the model called traffic an attack; it does not prevent attacks.

## Key lessons

- Accuracy alone is misleading on imbalanced data; Macro F1 shows rare-class performance.
- For LightGBM, neither zero class weights nor extreme balanced weights worked;
  square-root-capped weights with clipped scaled features fixed it.
- Fitting preprocessing on training data only avoids test-data leakage.

## Training code

The full training pipeline is in [`training/train.py`](training/train.py): data cleaning, correlation filter, top-40 feature selection, scaling, all five models, Monte Carlo Dropout and DiCE. It was run on Kaggle with the `chethuhn/network-intrusion-dataset` CICIDS2017 dataset attached. Dependencies are in `training/requirements.txt`.

## References

- CICIDS2017 dataset: Canadian Institute for Cybersecurity
- Idea and reference implementation: Shahab Khan,
  https://github.com/shahabkhan9380900/Trustworthy-Multiclass-Network-Intrusion-Detection-ALL-Files-with-code
  (cited as reference [10] in the project proposal; all experiments here were run by
  the group on the standard Kaggle CICIDS2017 variant)
- DiCE: Mothilal et al., "Explaining Machine Learning Classifiers through Diverse
  Counterfactual Explanations"
