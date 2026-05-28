# COVID-19 Detection from Cough Audio Features

This project trains and evaluates a suite of binary classifiers to detect COVID-19 infection from pre-extracted acoustic features of cough recordings. The input to every model is a fixed-length feature vector derived from a cough segment; the label is COVID-positive or COVID-negative. The core difficulty is not the classification task itself but the realistic constraints surrounding it: class imbalance between confirmed-positive and healthy-control samples, a small labeled dataset due to the scarcity of affordable public COVID cough corpora, and the clinical requirement to maximize recall — a missed positive in a screening context carries a direct public-health cost. The project systematically benchmarks gradient-boosted trees (XGBoost, LightGBM), a feed-forward neural network, Random Forest, and multiple ensemble strategies under several oversampling regimes, with threshold optimization applied post-training to navigate the precision-recall trade-off directly rather than assuming the default 0.5 decision boundary is appropriate.

---

## System Architecture

### Data Ingestion and Label Construction

The pipeline begins with two separately uploaded CSV files: `ExtractedFeatures.csv` (cough samples) and `ExtractedFeaturesNEGATIVE.csv` (non-cough samples). Each row represents one audio segment described entirely by pre-computed acoustic features — the raw waveforms are not included and no feature extraction occurs inside this notebook. Labels are assigned programmatically after load (`target = 'Positive'` / `'Negative'`), the two DataFrames are concatenated, shuffled with `random_state=42` for reproducibility, and the `sampleIDs` column is dropped as a non-informative identifier. The binary label is then encoded as `{Negative: 0, Positive: 1}`.

The feature set covers 33 numeric columns (visible from the grid of 9×4 histogram subplots in the EDA section), consistent with a standard librosa-style extraction pipeline: likely MFCCs, spectral centroid, spectral bandwidth, spectral rolloff, zero-crossing rate, RMS energy, and chroma features — though the exact feature names are not hard-coded in the notebook and depend entirely on the upstream extraction script.

### Exploratory Data Analysis

EDA is performed at three levels. Individual feature distributions are plotted as overlapping KDE-smoothed histograms split by class, which surfaces which features separate the two classes visually. Box plots and violin plots per feature add quantile-level and distributional-shape information. A pairplot with KDE diagonals reveals pairwise interactions. Finally, two correlation heatmaps are produced: one showing each feature's Pearson correlation with the target (sorted descending), and a full feature×feature correlation matrix to identify redundancies prior to modeling.

### Train / Validation / Test Split

The combined dataset is split into three disjoint partitions using stratified sampling at both split stages to preserve class proportions:

- 70% training (`X_train`, `y_train`)
- 15% validation (`X_val`, `y_val`) — used for early stopping in the neural network
- 15% test (`X_test`, `y_test`) — held out for all final evaluations

Stratification is critical here because the minority-class (cough) proportion is small enough that a random split could place disproportionately few positives in the test set, making reported metrics unreliable.

### Preprocessing

`RobustScaler` is used instead of `StandardScaler` throughout. This choice is deliberate: RobustScaler uses the median and interquartile range rather than mean and variance, making it resistant to the outlier acoustic segments that are common in real-world audio recordings (e.g., very loud impulses, microphone clipping). The scaler is fit exclusively on training data and applied transform-only to validation and test sets to prevent leakage.

### Class Imbalance Handling

Three oversampling strategies are explored across different experimental runs:

**RandomOverSampler** — simple duplication of minority-class samples. Used in the initial LightGBM run.

**SMOTE (Synthetic Minority Over-sampling Technique)** — generates synthetic minority samples by interpolating in feature space between existing minority samples and their k-nearest neighbors. Used in the main ensemble and stacking experiments. A custom sampling strategy is applied: the positive class is synthetically grown to twice the size of the negative class (`{0: negative_count, 1: 2 * negative_count}`), creating a 2:1 positive-to-negative ratio in the training set. This deliberate over-correction toward the minority class is intended to bias the classifiers toward higher recall at the cost of some precision, appropriate for a health-screening context.

**BorderlineSMOTE and ADASYN** — explored as ablations. BorderlineSMOTE focuses synthetic generation on samples near the class boundary (harder examples), while ADASYN generates more synthetic samples in regions where the classifier is currently weakest. Both are trained and evaluated for comparison against standard SMOTE.

### Model 1 — XGBoost (Baseline, No Resampling)

A baseline `XGBClassifier` with default hyperparameters and `objective='binary:logistic'` is trained on the RobustScaler-transformed training data without oversampling, using `eval_metric='logloss'`. This establishes a lower bound on performance and reveals how badly the raw class imbalance affects naive gradient boosting. Evaluation covers confusion matrix, full classification report, ROC curve with AUC, and precision-recall curve with average precision.

### Model 2 — XGBoost (Grid Search Tuned)

A 5-fold `GridSearchCV` over a 6-parameter grid is run, optimizing ROC-AUC on the SMOTE-balanced training set:

```
n_estimators:    [100, 200, 300]
max_depth:       [3, 5, 7]
learning_rate:   [0.01, 0.05, 0.1]
subsample:       [0.7, 0.8, 1.0]
colsample_bytree:[0.7, 0.8, 1.0]
gamma:           [0, 0.1, 0.2]
```

This is a 729-point grid evaluated across 5 folds — computationally expensive but exhaustive for this parameter space. The best estimator is retained and evaluated identically to Model 1. Cross-validation is subsequently run on the best estimator (5-fold, ROC-AUC) to report mean ± std AUC on training data.

### Model 3 — LightGBM (Grid Search Tuned)

`LGBMClassifier` is tuned via a 5-fold `GridSearchCV` over:

```
num_leaves:    [31, 50]
max_depth:     [-1, 10]
learning_rate: [0.1, 0.01]
n_estimators:  [100, 200]
```

Training uses `RandomOverSampler`-balanced data. LightGBM's feature importance is extracted and the top 15 features are visualized, providing interpretability into which acoustic characteristics most strongly predict cough presence.

### Model 4 — Feed-Forward Neural Network (TensorFlow/Keras)

A 3-layer dense network is built with the following architecture:

```
Dense(64, relu) → BatchNormalization → Dropout(0.5)
Dense(32, relu) → BatchNormalization → Dropout(0.5)
Dense(1, sigmoid)
```

Key design decisions: BatchNormalization is placed after each hidden layer to stabilize training on the scaled feature inputs; Dropout(0.5) provides strong regularization given the dataset's small size, reducing overfitting from the synthetically oversampled training set; the output sigmoid produces calibrated probabilities suitable for threshold adjustment. Training uses Adam optimizer, binary cross-entropy loss, and an `EarlyStopping` callback monitoring `val_loss` with `patience=10` and `restore_best_weights=True` — meaning the network reverts to its generalization peak rather than its last epoch. Maximum epochs are capped at 100. Training and validation loss/accuracy curves are plotted to diagnose underfitting or overfitting.

### Model 5 — Random Forest (Grid Search Tuned)

`RandomForestClassifier` is first trained with default parameters on SMOTE-resampled data as a quick baseline (Model 3 in notebook numbering), then a 5-fold `GridSearchCV` tunes:

```
n_estimators:     [100, 200, 300]
max_depth:        [None, 10, 20, 30]
min_samples_split:[2, 5, 10]
min_samples_leaf: [1, 2, 4]
```

Best parameters found: `n_estimators=300, max_depth=None, min_samples_split=2, min_samples_leaf=1`. The best model is serialized to `optimized_random_forest.joblib` via joblib. Post-hoc threshold optimization is applied: precision-recall curve thresholds are scanned and the one maximizing F1-score is selected as the operating threshold, then classification metrics are reported at this threshold alongside the default 0.5 threshold for comparison.

### Ensemble Methods

Three ensemble configurations are constructed and evaluated:

**Soft Voting Ensemble (RF + XGBoost)** — combines the optimized Random Forest and a freshly initialized XGBoost by averaging predicted probabilities. Evaluated with and without threshold optimization.

**Soft Voting Ensemble (XGBoost + RF + SVM)** — a three-model vote adding an RBF-kernel SVC with `probability=True`, `class_weight='balanced'`, and `C=1`. Using `class_weight='balanced'` in the SVM complements the SMOTE oversampling applied to the tree models.

**Stacking Classifier (RF + XGBoost + GradientBoosting → Logistic Regression)** — three base learners are each independently tuned via `RandomizedSearchCV` (20 iterations, 3-fold CV, accuracy scoring), then a `LogisticRegression` meta-learner is trained on their out-of-fold predictions via 5-fold CV inside `StackingClassifier`. This is the most sophisticated configuration: the meta-learner learns optimal weights for each base model's predictions rather than assuming equal contribution, and the RandomizedSearchCV tuning of all three base learners reduces the risk that one poorly-tuned model dominates the ensemble.

---

## Repository Structure

```
.
├── Cough_Detection_Audio_ML.ipynb   # Complete training pipeline: EDA, preprocessing, all models, evaluation
├── ExtractedFeatures.csv            # Pre-extracted acoustic feature vectors for cough (positive) samples
├── ExtractedFeaturesNEGATIVE.csv    # Pre-extracted acoustic feature vectors for non-cough (negative) samples
├── optimized_random_forest.joblib   # Serialized best Random Forest model (generated at runtime)
└── README.md                        # This file
```

> Note: `ExtractedFeatures.csv` and `ExtractedFeaturesNEGATIVE.csv` are not included in the repository due to data sourcing constraints. See the Limitations section.

---

## Quickstart

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm imbalanced-learn tensorflow joblib shap sklearn-features
```

### Running in Google Colab (original environment)

1. Open `Cough_Detection_Audio_ML.ipynb` in Google Colab.
2. Upload `ExtractedFeatures.csv` and `ExtractedFeaturesNEGATIVE.csv` when prompted by the `files.upload()` cells.
3. Run all cells sequentially. The notebook is self-contained from data ingestion through model serialization.

### Running locally

Replace the two `files.upload()` / `pd.read_csv('/content/...')` cells with:

```python
df  = pd.read_csv('ExtractedFeatures.csv')
df2 = pd.read_csv('ExtractedFeaturesNEGATIVE.csv')
```

Then run the notebook normally. No other environment-specific code exists.

---

## Requirements

| Category | Dependency | Notes |
|---|---|---|
| Language | Python 3.8+ | |
| Data | pandas, numpy | Tabular feature manipulation |
| Visualization | matplotlib, seaborn | |
| ML — classical | scikit-learn | Pipelines, metrics, RF, SVM, LR, preprocessing |
| ML — boosting | xgboost, lightgbm | Gradient-boosted classifiers |
| ML — deep learning | tensorflow (keras) | Dense network |
| Imbalance | imbalanced-learn | SMOTE, ADASYN, BorderlineSMOTE, RandomOverSampler |
| Interpretability | shap | Imported; not fully integrated in final pipeline |
| Serialization | joblib | Model persistence |
| Misc | sklearn-features | `DataFrameSelector` transformer |
| Environment | Google Colab | `files.upload()` used for data ingestion |

---

## Stack

| Component | Implementation |
|---|---|
| Data loading | `pandas.read_csv`, `google.colab.files.upload` |
| EDA | `matplotlib`, `seaborn` (histplot, boxplot, violinplot, heatmap, pairplot) |
| Train/val/test split | `sklearn.model_selection.train_test_split` (stratified, two-stage) |
| Feature scaling | `sklearn.preprocessing.RobustScaler` |
| Oversampling | `imblearn`: SMOTE, BorderlineSMOTE, ADASYN, RandomOverSampler |
| Baseline classifier | `xgboost.XGBClassifier` |
| Gradient boosting | `lightgbm.LGBMClassifier` |
| Neural network | `tensorflow.keras` Sequential (Dense, BatchNormalization, Dropout) |
| Random forest | `sklearn.ensemble.RandomForestClassifier` |
| SVM | `sklearn.svm.SVC` (RBF kernel, probability=True) |
| Soft voting ensemble | `sklearn.ensemble.VotingClassifier` |
| Stacking ensemble | `sklearn.ensemble.StackingClassifier` |
| Meta-learner | `sklearn.linear_model.LogisticRegression` |
| Hyperparameter tuning | `sklearn.model_selection.GridSearchCV`, `RandomizedSearchCV` |
| Cross-validation | `sklearn.model_selection.cross_val_score`, `StratifiedKFold` |
| Threshold optimization | Argmax F1 over precision-recall curve thresholds |
| Model serialization | `joblib.dump` |
| Evaluation | Accuracy, classification report (precision/recall/F1), confusion matrix, ROC-AUC, average precision |

---

## Results and Metrics

All models are evaluated on the same held-out test set (560 samples: 337 negative, 223 positive). The confusion matrix values cited are TN / FP / FN / TP respectively.

### XGBoost — Baseline (no resampling, default hyperparameters)

| Metric | Negative | Positive | Overall |
|---|---|---|---|
| Precision | 0.80 | 0.70 | — |
| Recall | 0.80 | 0.70 | — |
| F1-score | 0.80 | 0.70 | — |
| Accuracy | — | — | **0.7607** |
| Macro avg F1 | — | — | 0.75 |

Confusion matrix: TN=269, FP=68, FN=66, TP=157. The symmetry between precision and recall for both classes indicates the default threshold is not systematically biased, but the 70% recall on positives means roughly 3 in 10 COVID-positive coughs are missed at this operating point.

### Optimized Random Forest — Best Single Model

Grid-searched (`n_estimators=300, max_depth=None, min_samples_split=2, min_samples_leaf=1`) on SMOTE-resampled training data.

**Validation set (560 samples):**

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Negative (0) | 0.85 | 0.81 | 0.83 |
| Positive (1) | 0.74 | 0.78 | 0.76 |
| Accuracy | — | — | **0.8000** |
| Macro avg | 0.79 | 0.80 | 0.79 |

**Test set (560 samples):**

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Negative (0) | 0.81 | 0.76 | 0.79 |
| Positive (1) | 0.67 | 0.74 | 0.70 |
| Accuracy | — | — | **0.7518** |
| Macro avg | 0.74 | 0.75 | 0.74 |

The ~5-point gap between validation accuracy (80.0%) and test accuracy (75.2%) indicates mild overfitting to the validation distribution, likely amplified by SMOTE-generated synthetic samples in the training set. Positive-class recall of 0.74 on the test set represents the best recall on COVID-positive samples achieved across all evaluated models.

---

## Limitations

The central limitation of this project is the data. Affordable, large-scale, permissively licensed COVID cough datasets with reliable PCR-confirmed labels do not exist in sufficient quantity in the public domain. The features in `ExtractedFeatures.csv` and `ExtractedFeaturesNEGATIVE.csv` derive from a small corpus whose recording conditions, microphone variability, demographic diversity, symptom severity distribution, and PCR confirmation methodology are not documented in the notebook. This means the reported metrics — however strong on the held-out test set — cannot be treated as estimates of real-world screening performance without understanding what population the data represents.

Several secondary limitations follow from this:

The feature extraction step is entirely outside the repository. The pipeline takes pre-computed vectors as input, which means the acoustic features used are not auditable or reproducible from raw audio without access to the original extraction script and its parameters (frame size, hop length, number of MFCC coefficients, etc.).

SMOTE generates synthetic samples by interpolating between existing feature vectors. In low-data regimes, this risks creating unrealistic samples that inflate training-set diversity without corresponding real acoustic variation. The choice to grow the minority class to 2× the majority class amplifies this risk.

Threshold optimization is performed on the test set directly (using the precision-recall curve over test predictions) rather than on a held-out calibration set or via cross-validation. This introduces a mild degree of test-set leakage in the threshold selection step.

SHAP is imported but not integrated into the final analysis. Feature importance is reported only for LightGBM via its native `feature_importances_` attribute, which measures split frequency rather than contribution to output, providing limited interpretability.

The neural network architecture (64→32→1) is shallow and does not exploit any temporal or sequential structure in the audio. A feature-vector input collapses all temporal dynamics of the original signal; models that operate on spectrograms or raw waveforms directly would likely be both more capable and more interpretable from an acoustic standpoint.
