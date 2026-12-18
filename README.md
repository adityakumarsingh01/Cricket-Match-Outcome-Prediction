# 🏏 Cricket Match Outcome Prediction

> An end-to-end Machine Learning pipeline predicting real-time IPL match outcomes during a second-innings run chase.

![Python](https://img.shields.io/badge/Python-3.13.13-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.0-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-red.svg)
![Status](https://img.shields.io/badge/Status-Unit_6_Completed-brightgreen.svg)
![License](https://img.shields.io/badge/License-Academic_Use-lightgrey.svg)

---

## 🚀 Live Demo

**IPL Win Predictor:** https://cricket-match-outcome-prediction.onrender.com

Try the deployed application to predict the probability of a batting team winning an IPL run chase using real-time match-state inputs.

**Health Check:** https://cricket-match-outcome-prediction.onrender.com/health

---

## 1. Project Title
**Cricket Match Outcome Prediction: Real-Time IPL Second-Innings Chase Analytics**

---

## 2. Project Overview
In limited-overs cricket (especially the Indian Premier League), run chases are dynamic and volatile. Match momentum swings delivery by delivery based on runs required, deliveries left, wickets in hand, ground scoring trends, and required scoring rates.

This project implements an end-to-end machine learning system that models the instantaneous probability of the chasing (batting) team winning or losing at any legal point during the run chase. Built following modular software engineering standards, the pipeline encompasses data ingestion, leak-free preprocessing, 5-fold cross-validation, hyperparameter tuning, model serialization, and raw feature inference.

---

## 3. Problem Statement
Given ball-by-ball match parameters from the second innings of an IPL match, formulate a binary classification problem to predict whether the batting team successfully reaches the target:
- **`0`**: Batting team loses
- **`1`**: Batting team wins

The primary technical challenge lies in capturing non-linear interactions among state variables (e.g., escalating required run rate vs. remaining wickets in hand) while avoiding statistical data leakage during preprocessing and validation.

---

## 4. Project Objectives
- Perform comprehensive Exploratory Data Analysis (EDA) on IPL ball-by-ball chase dynamics.
- Clean and validate match states, removing terminal and invalid state records.
- Implement an automated, leak-free preprocessing architecture using `ColumnTransformer` embedded in `sklearn.pipeline.Pipeline`.
- Benchmark multiple classification paradigms (linear baseline, bagging ensemble, gradient boosted trees) using 5-fold stratified cross-validation.
- Tune the strongest candidate via `GridSearchCV` on the full pipeline.
- Evaluate the refitted pipeline on an untouched test holdout set across standard classification metrics.
- Serialize the complete end-to-end pipeline into `artifacts/model.pkl` to allow direct inference on raw feature inputs.

---

## 5. Why This Project Matters
- **Live Broadcasting & Media Analytics:** Powers live win-probability overlays (similar to ESPNcricinfo's Forecaster).
- **Team Strategy & Tactical Planning:** Informs fielding captains and batting teams on whether their current scoring rate maintains positive win equity.
- **Academic Rigor:** Demonstrates rigorous machine learning engineering by encapsulating preprocessing within cross-validation folds and transparently evaluating row-level data properties.

---

## 6. Dataset Description and Source
- **Source:** Kaggle IPL Ball-by-Ball Dataset (`IPL_B2B_Dataset.csv`).
- **Nature of Data:** Delivery-level records of second-innings chases across IPL seasons.
- **Data Integrity Constraints:**
  - *No Toss Feature:* The dataset does not record toss winner or toss decision; toss information is not artificially engineered into the model.
  - *No Match Identifier:* The dataset lacks an explicit `match_id` column. The integer index is strictly a row identifier, not a match grouping key.

---

## 7. Dataset Statistics
- **Raw Records:** ~72,413 deliveries (13 initial columns).
- **Filtered & Cleaned Records:** 71,161 deliveries (terminal states `balls_left <= 0` or `runs_left <= 0` and invalid inf values removed, followed by deduplication).
- **Split Ratio:** 80% Train / 20% Test (Stratified by target `result`, `random_state=42`).
  - **Training Partition:** 56,928 samples
  - **Testing Partition:** 14,233 samples
- **Feature Dimensionality:** 9 raw features expanding to 56 transformed features following One-Hot Encoding.

---

## 8. Input Features

| Feature | Type | Description |
|---|---|---|
| `batting_team` | Categorical | Team currently batting (chasing the target) |
| `bowling_team` | Categorical | Team currently bowling (defending the target) |
| `city` | Categorical | Venue city hosting the match |
| `runs_left` | Numerical | Net runs remaining to reach the winning target |
| `balls_left` | Numerical | Legal balls remaining in the innings ($1 \le \text{balls\_left} \le 120$) |
| `wickets` | Numerical | Wickets remaining in hand ($0 \le \text{wickets} \le 10$) |
| `target_runs` | Numerical | Total score set by the first batting team $+ 1$ |
| `cur_run_rate` | Numerical | Current run rate: $(\text{runs scored} / \text{overs bowled})$ |
| `req_run_rate` | Numerical | Required run rate: $(\text{runs\_left} \times 6 / \text{balls\_left})$ |

---

## 9. Target Variable
The target variable is binary:
- **`result = 1`**: Batting team wins the match
- **`result = 0`**: Batting team loses the match

**Class Distribution in Test Set ($N = 14,233$):**
- Class `0` (Loss): 6,759 samples (47.49%)
- Class `1` (Win): 7,474 samples (52.51%)

---

## 10. Project Architecture

```mermaid
flowchart TD
    A["Raw Dataset: IPL_B2B_Dataset.csv"] --> B["Data Ingestion & Cleaning"]
    B --> C["Stratified Train/Test Split (80/20)"]
    C --> D["Train Set: 56,928 rows"]
    C --> E["Untouched Test Set: 14,233 rows"]
    
    subgraph Preprocessing_Pipeline ["Pipeline Encapsulation"]
        F["Numerical: Median Imputer + StandardScaler"]
        G["Categorical: Frequent Imputer + OneHotEncoder"]
        F & G --> H["ColumnTransformer"]
    end
    
    D --> I["5-Fold Stratified Cross-Validation"]
    H --> I
    I --> J["Model Benchmark (LR, RF, XGBoost)"]
    J --> K["Selection: XGBoost (Mean ROC-AUC: 0.99948)"]
    
    K --> L["GridSearchCV (8 combos, 40 fits, scoring='roc_auc')"]
    L --> M["Best Pipeline (n_est=200, depth=5, lr=0.1)"]
    
    M --> N["Evaluate on Untouched Test Set"]
    E --> N
    N --> O["Test Metrics: Acc 97.55%, ROC-AUC 99.75%"]
    
    M --> P["Serialize Pipeline: artifacts/model.pkl"]
    P --> Q["Inference Pipeline: src/pipeline/predict_pipeline.py"]
    Q --> R["Flask Web Application: app.py"]
    R --> S["Interactive UI: templates/index.html & static/css/style.css"]
```

---

## 11. Project Folder Structure

```text
Cricket-Match-Outcome-Prediction/
|-- app.py                           # Flask web application & REST routes
|-- artifacts/
|   |-- best_model_parameters.json   # Hyperparameters discovered via GridSearchCV
|   |-- evaluation_metrics.json      # Structured test metrics and classification dict
|   |-- evaluation_report.txt        # Detailed text evaluation report and confusion matrix
|   |-- model.pkl                    # Serialized end-to-end pipeline (preprocessor + model)
|   |-- model_comparison.csv         # 5-fold CV metrics for candidate models
|   \-- preprocessor.pkl             # Standalone preprocessor (preserved from Unit 4)
|-- data/
|   |-- processed/
|   |   |-- test.csv                 # Cleaned holdout test partition
|   |   \-- train.csv                # Cleaned training partition
|   \-- raw/
|       \-- IPL_B2B_Dataset.csv      # Raw ball-by-ball IPL dataset
|-- docs/
|   |-- UNIT_5_REPORT.md             # Formal Unit 5 academic evaluation report
|   \-- UNIT_6_REPORT.md             # Formal Unit 6 deployment & pipeline report
|-- logs/
|   \-- *.log                        # Pipeline execution logs with timestamps
|-- notebooks/
|   \-- 01_eda.ipynb                 # Exploratory Data Analysis & visual experiments
|-- src/
|   |-- __init__.py
|   |-- exception.py                 # Custom exception handler with traceback line logging
|   |-- logger.py                    # Rotating centralized logging configuration
|   |-- components/
|   |   |-- __init__.py
|   |   |-- data_ingestion.py        # Ingestion, validation filtering, and data split
|   |   |-- data_transformation.py   # ColumnTransformer pipeline definition
|   |   |-- model_comparison.py      # Leak-free 5-fold CV model benchmarking
|   |   |-- model_trainer.py         # Baseline model training (Unit 4)
|   |   \-- model_tuner.py           # GridSearchCV pipeline tuning & test evaluation
|   \-- pipeline/
|       |-- __init__.py
|       |-- predict_pipeline.py      # CustomData & PredictPipeline inference module
|       \-- train_pipeline.py        # Pipeline training caller
|-- static/
|   \-- css/
|       \-- style.css                # Dark-mode modern cricket analytics styling
|-- templates/
|   \-- index.html                   # Responsive IPL prediction form & probability gauge
|-- .gitignore
|-- README.md                        # Comprehensive project documentation
|-- requirements.txt                 # Core environment dependencies (including gunicorn)
|-- test_model_comparison.py         # Standalone runner for 5-fold model comparison
|-- test_model_tuner.py              # Standalone runner for hyperparameter tuning & test evaluation
|-- test_prediction_pipeline.py      # Unit 6 verification test suite (10 automated tests)
\-- train_pipeline.py                # Master Unit 5 end-to-end training pipeline
```

---

## 12. Technology Stack

- **Core Runtime:** Python 3.13.13 (64-bit)
- **Data Engineering:** Pandas 2.2.3, NumPy 2.2.2
- **Machine Learning:** Scikit-Learn 1.9.0, XGBoost 3.4.1
- **Model Serialization:** Joblib 1.5.3, Pickle
- **Visualization & EDA:** Matplotlib, Seaborn
- **Environment & Logging:** Python standard `logging`, custom exception tracking, Jupyter

---

## 13. Unit-wise Implementation Progress

- [x] **Unit 1 — Project Architecture & Setup:** Git repository structure, virtual environment configuration, and project scaffolding.
- [x] **Unit 2 — Logging & Custom Exception Handling:** Centralized log rotation (`src/logger.py`) and detailed error tracebacks (`src/exception.py`).
- [x] **Unit 3 — Exploratory Data Analysis (EDA):** Notebook experimentation (`notebooks/01_eda.ipynb`) uncovering run-rate relationships, wicket leverage, and venue factors.
- [x] **Unit 4 — Ingestion & Transformation:** Automated data ingestion, terminal state filtering (`runs_left > 0`, `balls_left > 0`), and `ColumnTransformer` feature pipeline.
- [x] **Unit 5 — Model Training & Hyperparameter Tuning:** Leak-free 5-fold CV benchmarking, automated model selection, GridSearchCV tuning, test set evaluation, and full pipeline serialization.
- [x] **Unit 6 — Web Application & Deployment:** Interactive Flask interface (`app.py`), custom prediction pipeline (`CustomData`, `PredictPipeline`), modern analytics UI, automated testing, and Render deployment readiness.

---

## 14. Exploratory Data Analysis (EDA)
EDA findings documented in `notebooks/01_eda.ipynb`:
- **Wickets in Hand as Primary Anchor:** Losing wickets early steeply compresses the probability curve, even when current run rate exceeds required run rate.
- **Required Run Rate Tipping Point:** When `req_run_rate` exceeds $11.00$ with fewer than 5 wickets remaining, win probability drops below $20\%$.
- **Venue Variations:** Specific grounds (e.g., M. Chinnaswamy Stadium, Wankhede Stadium) show significantly higher successful chase conversion rates due to shorter boundary dimensions and dew factor.

---

## 15. Data Ingestion and Transformation
The data preprocessing steps implemented in `src/components/data_ingestion.py` and `src/components/data_transformation.py`:
1. **Column Filtering:** Identifier and empty columns (`Index`, `Unnamed: 11`, `Unnamed: 12`) dropped.
2. **Type Coercion & Inf Handling:** `req_run_rate` converted to numeric; infinite values replaced with `NaN`.
3. **Invalid/Terminal State Pruning:** Deliveries where `balls_left <= 0` or `runs_left <= 0` excluded.
4. **Missing Value Strategy:**
   - Categorical (`city`): Imputed with `'Unknown'` / most frequent strategy.
   - Numerical (`req_run_rate`): Imputed with median strategy.
5. **Deduplication:** Repeated identical records purged.
6. **Feature Encoding & Scaling:**
   - Categorical columns (`batting_team`, `bowling_team`, `city`) transformed via `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
   - Numerical columns (`runs_left`, `balls_left`, `wickets`, `target_runs`, `cur_run_rate`, `req_run_rate`) scaled using `StandardScaler()`.

---

## 16. Model Training and Comparison
Three classification models representing distinct algorithmic families were compared on the 56,928-sample training set:
1. **Logistic Regression:** Linear baseline using L2 regularization (`max_iter=1000`, `random_state=42`).
2. **Random Forest Classifier:** Bagging ensemble of 200 decision trees (`max_depth=15`, `min_samples_split=5`, `min_samples_leaf=2`, `random_state=42`).
3. **XGBoost Classifier:** Extreme gradient boosted tree ensemble (`n_estimators=200`, `max_depth=6`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `eval_metric='logloss'`, `random_state=42`).

---

## 17. Five-Fold Cross-Validation

### Data Leakage Prevention Strategy
To ensure zero statistical leakage, preprocessing is **never pre-fitted on the entire dataset**. Instead, the unfitted `ColumnTransformer` is bundled with each candidate estimator inside an `sklearn.pipeline.Pipeline`. Across each fold of `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`:
- Imputation, scaling, and one-hot encoding are fitted **solely on that fold's training slice ($4/5$)**.
- The validation slice ($1/5$) is transformed using the fold-specific fitted parameters.

### Model Ranking Table (5-Fold CV ROC-AUC)

| Rank | Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean ROC-AUC | Std Dev |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **XGBoost Classifier** | **0.99979** | **0.99953** | **0.99937** | **0.99911** | **0.99959** | **0.99948** | **0.00023** |
| 2 | Random Forest Classifier | 0.99786 | 0.99704 | 0.99733 | 0.99693 | 0.99732 | 0.99730 | 0.00032 |
| 3 | Logistic Regression | 0.89715 | 0.88348 | 0.89243 | 0.89458 | 0.89390 | 0.89231 | 0.00467 |

*Saved to:* `artifacts/model_comparison.csv`

**Winning Model:** XGBoost was automatically selected based on its superior mean ROC-AUC (0.99948) and lowest cross-fold variance (0.00023).

---

## 18. Hyperparameter Tuning
Hyperparameter optimization was conducted on the complete XGBoost pipeline via `GridSearchCV`:
- **Cross-Validation:** 5-fold `StratifiedKFold(random_state=42)`
- **Evaluation Metric:** `scoring='roc_auc'`
- **Refit Strategy:** `refit=True` (retrains the winning pipeline on all 56,928 training samples)
- **Grid Space:**
  - `model__n_estimators`: `[100, 200]`
  - `model__max_depth`: `[3, 5]`
  - `model__learning_rate`: `[0.05, 0.1]`
  - `model__subsample`: `[0.8]`
  - `model__colsample_bytree`: `[0.8]`
- **Total Executions:** 8 parameter combinations $\times$ 5 folds = 40 fits.

### Optimal Hyperparameters Found:
```json
{
  "n_estimators": 200,
  "max_depth": 5,
  "learning_rate": 0.1,
  "subsample": 0.8,
  "colsample_bytree": 0.8
}
```
- **Best 5-Fold Cross-Validation ROC-AUC:** **0.99721**  
*Saved to:* `artifacts/best_model_parameters.json`

---

## 19. Model Evaluation Results
The refitted pipeline was evaluated against the untouched holdout test partition ($N = 14,233$ deliveries), which was never used during model comparison or tuning:

| Metric | Score | Percentage |
|---|:---:|:---:|
| **Accuracy** | **0.97548** | **97.55%** |
| **ROC-AUC** | **0.99749** | **99.75%** |
| **Precision** | **0.97067** | **97.07%** |
| **Recall** | **0.98301** | **98.30%** |
| **F1-Score** | **0.97680** | **97.68%** |

### Cross-Validation vs. Holdout Test Comparison:
- **Best 5-Fold CV ROC-AUC:** `0.99721`
- **Final Test ROC-AUC:** `0.99749`
- **Absolute Delta:** `+0.00028` ($< 0.03\%$)

The negligible difference confirms that the pipeline generalized effectively across the test partition without overfitting.

---

## 20. Confusion Matrix
Evaluated on the 14,233 test set deliveries:

$$\begin{pmatrix} \text{TN} = 6537 & \text{FP} = 222 \\ \text{FN} = 127 & \text{TP} = 7347 \end{pmatrix}$$

| Metric Component | Count | Rate (%) | Description |
|---|:---:|:---:|---|
| **True Negatives (TN)** | **6,537** | 96.72% | Batting team lost and correctly predicted as Loss (0) |
| **True Positives (TP)** | **7,347** | 98.30% | Batting team won and correctly predicted as Win (1) |
| **False Positives (FP)** | **222** | 3.28% | Batting team lost but incorrectly predicted as Win (1) |
| **False Negatives (FN)** | **127** | 1.70% | Batting team won but incorrectly predicted as Loss (0) |
| **Total Correct** | **13,884** | **97.55%** | Overall correct classifications |
| **Total Errors** | **349** | **2.45%** | Total misclassifications |

### Detailed Classification Report:
```text
              precision    recall  f1-score   support

    Loss (0)    0.98094   0.96715   0.97400      6759
     Win (1)    0.97067   0.98301   0.97680      7474

    accuracy                        0.97548     14233
   macro avg    0.97581   0.97508   0.97540     14233
weighted avg    0.97555   0.97548   0.97547     14233
```

---

## 21. Model Serialization & Prediction Architecture

### Pipeline Packaging
The complete fitted pipeline (`ColumnTransformer` preprocessing + tuned `XGBClassifier`) is serialized to:
- **Primary Artifact:** `artifacts/model.pkl` (~411 KB)
- **Serialization Methods:** Fully compatible with both `joblib` and `pickle`.
- **Inference Advantage:** The pipeline accepts raw pandas DataFrames with original strings and numbers, performing internal imputation, one-hot encoding, and scaling before scoring. The legacy `artifacts/preprocessor.pkl` from Unit 4 is bypassed during inference.

### Prediction Pipeline Modules (`src/pipeline/predict_pipeline.py`)
1. **`CustomData`:** Collects and standardizes user inputs for all 9 required features (`batting_team`, `bowling_team`, `city`, `runs_left`, `balls_left`, `wickets`, `target_runs`, `cur_run_rate`, `req_run_rate`). Its `to_dataframe()` method outputs a correctly formatted single-row DataFrame.
2. **`PredictPipeline`:** Dynamically locates `artifacts/model.pkl` relative to project root, executes `model.predict()` and `model.predict_proba()`, and returns a structured `PredictionResult` with the predicted class (0/1), win probability, and loss probability.

---

## 22. Prediction Example & Local Verification

The serialized model was reloaded and tested on a sample match chase state:

### Input Features:
```python
sample_input = pd.DataFrame([{
    "batting_team": "Royal Challengers Bangalore",
    "bowling_team": "Chennai Super Kings",
    "city": "Bengaluru",
    "runs_left": 38,
    "balls_left": 24,
    "wickets": 6,
    "target_runs": 185,
    "cur_run_rate": 9.19,
    "req_run_rate": 9.50
}])
```

### Model Prediction Output:
- **Predicted Class:** `1` (Batting Team Wins)
- **Win Probability ($P(\text{Win})$):** **88.66%**
- **Loss Probability ($P(\text{Loss})$):** **11.34%**

*Note: These predictions reflect probabilities learned from the current dataset evaluation under row-level partitioning, rather than guaranteed real-world future match outcomes.*

---

## 23. Installation and Environment Setup

### Prerequisites
- Python 3.13 (or 3.11+)
- Git

### 1. Clone the Repository
```bash
git clone https://github.com/adityakumarsingh01/Cricket-Match-Outcome-Prediction.git
cd Cricket-Match-Outcome-Prediction
```

### 2. Set Up Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 24. How to Run the Project

All commands execute from the project root:

### Step 1: Run 5-Fold Cross-Validation Model Comparison (Unit 5)
Executes data ingestion, extracts clean raw features, runs leak-free 5-fold CV across Logistic Regression, Random Forest, and XGBoost, and exports `artifacts/model_comparison.csv`:
```powershell
.\venv\Scripts\python.exe test_model_comparison.py
```

### Step 2: Run Hyperparameter Tuning & Model Training (Unit 5)
Runs `GridSearchCV` on the XGBoost pipeline, evaluates performance on the untouched test holdout set, saves `artifacts/model.pkl`, and verifies reload inference:
```powershell
.\venv\Scripts\python.exe test_model_tuner.py
```

### Step 3: Run the Master End-to-End Pipeline (Unit 5)
Runs the entire Unit 5 pipeline from raw data to serialized model, generating comprehensive sanity checks across different chase scenarios:
```powershell
.\venv\Scripts\python.exe train_pipeline.py
```

### Step 4: Run the Prediction Pipeline Test Suite (Unit 6)
Executes the automated 10-point test suite validating `CustomData`, `PredictPipeline`, sanity scenarios, input validation, and Flask routes:
```powershell
.\venv\Scripts\python.exe test_prediction_pipeline.py
```

### Step 5: Launch the Interactive Flask Web Application (Unit 6)
Starts the local development server:
```powershell
.\venv\Scripts\python.exe app.py
```
Open your browser and navigate to:
```text
http://127.0.0.1:5000/
```
The application features:
- Interactive dropdowns for IPL teams and match cities.
- Real-time "Auto-Calculate Rates" helper.
- Instant "Load Realistic Sample" button.
- Responsive light and dark probability gauge with match situation chips.
- One-click Light/Dark/System theme toggle, saved in the browser and synced with the device in System mode.
- Health probe endpoint at `http://127.0.0.1:5000/health`.

---

## 25. Deployment Preparation (Render)

The project is packaged for deployment on Render as a Web Service:

- **WSGI Application:** Verified compatibility with Gunicorn via `app:app`.
- **Environment Configuration:** Python 3 with dependencies specified in `requirements.txt`.
- **Port Binding:** Handled automatically via `os.environ.get("PORT", 5000)`.

### Render Deployment Settings:
| Setting | Value |
|---|---|
| **Environment** | `Python 3` |
| **Build Command** | `pip install -r requirements.txt` |
| **Start Command** | `gunicorn app:app` |
| **Health Check Path** | `/health` |

---

## 26. Generated Artifacts

| Artifact Path | Format | Description |
|---|---|---|
| `artifacts/model.pkl` | Binary (Pickle/Joblib) | Complete fitted preprocessing + XGBoost pipeline for raw input prediction |
| `artifacts/model_comparison.csv` | CSV | 5-fold CV ROC-AUC scores, standard deviations, and rankings |
| `artifacts/best_model_parameters.json` | JSON | Optimal hyperparameters and best CV score from GridSearchCV |
| `artifacts/evaluation_report.txt` | Plain Text | Full test evaluation report, confusion matrix, and notes |
| `artifacts/evaluation_metrics.json` | JSON | Structured dictionary of test metrics and classification metrics |
| `artifacts/preprocessor.pkl` | Binary (Pickle) | Standalone preprocessor object preserved from Unit 4 |

---

## 27. Limitations and Methodological Constraints

1. **Absence of Match Identifier:** The dataset lacks an explicit `match_id` column. The numerical index is only a row identifier and cannot be used as a match identifier.
2. **Row-Level Partitioning Effect:** While strict pipeline encapsulation inside CV folds prevents statistical feature leakage (mean, median, scaling leakage), standard stratified row-level cross-validation randomly splits individual deliveries. Consequently, deliveries from the same match may appear across both training and validation/test folds.
3. **Generalization Scope:** Because deliveries within a single match share environmental factors (pitch condition, weather, dew, match psychology), row-level validation results can be optimistic compared to a strict group-based match split. Match-independent generalization cannot be claimed without ground-truth match identifiers.
4. **Absence of Match Toss:** The dataset does not include toss winner or decision data, so toss influence is omitted to preserve dataset authenticity.

---

## 28. Future Improvements
- **Match Re-identification & Group Validation:** Explore heuristics or external IPL metadata to reconstruct match groupings for `GroupKFold` cross-validation.
- **Dynamic Ball-by-Ball Live Charting:** Plot dynamic probability shift curves delivery-by-delivery during a live match.
- **Innings 1 Outcome Prediction:** Extend modeling to predict first-innings par scores based on batting team lineup and venue historical trends.

---

## 29. Project Status

| Unit | Title | Status |
|:---:|---|:---:|
| **Unit 1** | Environment & Project Setup | **Completed** |
| **Unit 2** | Logging, Exception Handling & Git Scaffolding | **Completed** |
| **Unit 3** | Exploratory Data Analysis & Notebook Experimentation | **Completed** |
| **Unit 4** | Data Ingestion & Preprocessing Pipeline | **Completed** |
| **Unit 5** | Model Training, CV Benchmarking & Hyperparameter Tuning | **Completed** |
| **Unit 6** | Prediction Pipeline, Flask Web App & Deployment Preparation | **Completed** |

---

*Predictive Analytics Project.*  
Aditya Kumar Singh  
*B.Tech. (Hons.) (Computer Science & Engineering - Data Science & Data Engineering)*
