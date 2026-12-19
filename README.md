# 🏏 Cricket Match Outcome Prediction

> An end-to-end machine learning pipeline estimating IPL second-innings chase outcomes from user-provided match-state inputs.

![Python](https://img.shields.io/badge/Python-3.13.13-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.0-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-red.svg)
![Status](https://img.shields.io/badge/Status-Unit_6_Completed-brightgreen.svg)
![License](https://img.shields.io/badge/License-Academic_Use-lightgrey.svg)

---

## 🚀 Live Demo

**IPL Win Predictor:** https://cricket-match-outcome-prediction.onrender.com

Try the deployed application to predict the probability of a batting team winning an IPL run chase using user-provided match-state inputs. The application is not connected to a live cricket data feed.

**Health Check:** https://cricket-match-outcome-prediction.onrender.com/health

---

## 1. Project Title
**Cricket Match Outcome Prediction: IPL Second-Innings Chase Analytics**

---

## 2. Project Overview
In limited-overs cricket (especially the Indian Premier League), run chases are dynamic and volatile. Match momentum swings delivery by delivery based on runs required, deliveries left, wickets in hand, ground scoring trends, and required scoring rates.

This project implements an end-to-end machine learning system that estimates the probability of the chasing (batting) team winning or losing from a user-provided match state during a run chase. It does not ingest live match data. Built following modular software engineering standards, the pipeline encompasses data ingestion, leak-free preprocessing, 5-fold cross-validation, hyperparameter tuning, model serialization, and raw feature inference.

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
- Benchmark multiple classification paradigms using 5-fold stratified, reconstructed-match-group cross-validation.
- Tune the strongest candidate via `GridSearchCV` on the full pipeline.
- Evaluate the refitted pipeline on an untouched test holdout set across standard classification metrics.
- Serialize the complete end-to-end pipeline into `artifacts/model.pkl` to allow direct inference on raw feature inputs.

---

## 5. Why This Project Matters
- **Match-State Analysis:** Estimates win probability from supplied chase parameters; connecting a live broadcast would require a separate live-data feed integration.
- **Team Strategy & Tactical Planning:** Informs fielding captains and batting teams on whether their current scoring rate maintains positive win equity.
- **Academic Rigor:** Encapsulates preprocessing within grouped cross-validation folds and discloses that the source has no official match identifiers.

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
- **Filtered & Cleaned Records:** 71,166 deliveries (terminal states `balls_left <= 0` or `runs_left <= 0` and invalid inf values removed, followed by deduplication).
- **Split Ratio:** Approximately 80% Train / 20% Test, stratified by outcome while keeping reconstructed innings groups disjoint (`random_state=42`).
  - **Training Partition:** 56,917 deliveries across 499 reconstructed groups
  - **Testing Partition:** 14,249 deliveries across 126 reconstructed groups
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

**Class Distribution in Test Set ($N = 14,249$):**
- Class `0` (Loss): 6,756 samples (47.41%)
- Class `1` (Win): 7,493 samples (52.59%)

---

## 10. Project Architecture

```mermaid
flowchart TD
    A["Raw Dataset: IPL_B2B_Dataset.csv"] --> B["Data Ingestion & Cleaning"]
    B --> C["Stratified Group Train/Test Split (80/20)"]
    C --> D["Train: 56,917 rows / 499 groups"]
    C --> E["Test: 14,249 rows / 126 groups"]
    
    subgraph Preprocessing_Pipeline ["Pipeline Encapsulation"]
        F["Numerical: Median Imputer + StandardScaler"]
        G["Categorical: Frequent Imputer + OneHotEncoder"]
        F & G --> H["ColumnTransformer"]
    end
    
    D --> I["5-Fold StratifiedGroupKFold"]
    H --> I
    I --> J["Model Benchmark (LR, RF, XGBoost)"]
    J --> K["Selection: Logistic Regression (Mean ROC-AUC: 0.84740)"]
    
    K --> L["GridSearchCV (4 combos, 20 fits, scoring='roc_auc')"]
    L --> M["Best Pipeline (C=0.01)"]
    
    M --> N["Evaluate on Untouched Test Set"]
    E --> N
    N --> O["Test Metrics: Acc 75.10%, ROC-AUC 83.75%"]
    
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
|   |-- best_model_parameters.json   # Selected model and grouped-CV hyperparameters
|   |-- evaluation_metrics.json      # Structured test metrics and classification dict
|   |-- evaluation_report.txt        # Detailed text evaluation report and confusion matrix
|   |-- model.pkl                    # Serialized end-to-end pipeline (preprocessor + selected model)
|   |-- model_comparison.csv         # 5-fold grouped-CV metrics for candidate models
|   \-- preprocessor.pkl             # Standalone preprocessor (preserved from Unit 4)
|-- data/
|   |-- processed/
|   |   |-- test.csv                 # Cleaned holdout test partition
|   |   \-- train.csv                # Cleaned training partition
|   \-- raw/
|       \-- IPL_B2B_Dataset.csv      # Raw ball-by-ball IPL dataset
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
|   |   |-- data_ingestion.py        # Ingestion, validation filtering, and group-aware split
|   |   |-- data_transformation.py   # ColumnTransformer pipeline and group separation
|   |   |-- model_comparison.py      # 5-fold match-grouped model benchmarking
|   |   |-- model_trainer.py         # Baseline model training (Unit 4)
|   |   \-- model_tuner.py           # GridSearchCV pipeline tuning & test evaluation
|   \-- pipeline/
|       |-- __init__.py
|       |-- predict_pipeline.py      # CustomData & PredictPipeline inference module
|       \-- train_pipeline.py        # Pipeline training caller
|-- static/
|   |-- css/
|   |   \-- style.css                # Dark-mode modern cricket analytics styling
|   \-- js/
|       \-- main.js                  # Prediction interactions and PDF report download
|-- templates/
|   \-- index.html                   # Responsive IPL prediction form & probability gauge
|-- .gitignore
|-- README.md                        # Comprehensive project documentation
|-- requirements.txt                 # Core environment dependencies (including gunicorn)
|-- test_model_comparison.py         # Standalone runner for 5-fold model comparison
|-- test_model_tuner.py              # Standalone runner for hyperparameter tuning & test evaluation
|-- test_prediction_pipeline.py      # Prediction, validation, and report integration tests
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
Three classification models were compared on the 56,917-delivery training set (499 reconstructed groups):
1. **Logistic Regression:** Linear baseline using L2 regularization (`max_iter=1000`, `random_state=42`).
2. **Random Forest Classifier:** Bagging ensemble of 200 decision trees (`max_depth=15`, `min_samples_split=5`, `min_samples_leaf=2`, `random_state=42`).
3. **XGBoost Classifier:** Extreme gradient boosted tree ensemble (`n_estimators=200`, `max_depth=6`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `eval_metric='logloss'`, `random_state=42`).

---

## 17. Five-Fold Match-Grouped Cross-Validation

### Data Leakage Prevention Strategy
Preprocessing is **never pre-fitted on the entire dataset**. The `ColumnTransformer` is bundled with each candidate in an `sklearn.pipeline.Pipeline`. `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` keeps each reconstructed innings group in one fold, and each fold fits preprocessing only on its training rows.

The source does not contain an official `match_id`. Groups are inferred from contiguous source-order rows with stable batting team, bowling team, target, and result, and checked against innings-start and match-state reset constraints. Grouped results reduce leakage from the reconstructed source sequences but cannot establish official match-wise generalization.

### Model Ranking Table (5-Fold CV ROC-AUC)

| Rank | Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean ROC-AUC | Std Dev |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **Logistic Regression** | **0.83775** | **0.85836** | **0.83784** | **0.87581** | **0.82726** | **0.84740** | **0.01742** |
| 2 | Random Forest Classifier | 0.81031 | 0.86551 | 0.82150 | 0.84622 | 0.84281 | 0.83727 | 0.01941 |
| 3 | XGBoost Classifier | 0.78129 | 0.81165 | 0.78935 | 0.79295 | 0.83253 | 0.80156 | 0.01841 |

*Saved to:* `artifacts/model_comparison.csv`

**Selected Model:** Logistic Regression was selected because it achieved the highest mean grouped CV ROC-AUC (0.84740). The existing XGBoost candidate was retained and evaluated; it scored 0.80156 mean ROC-AUC under the grouped split.

---

## 18. Hyperparameter Tuning
Hyperparameter optimization was conducted on the selected Logistic Regression pipeline via `GridSearchCV`:
- **Cross-Validation:** 5-fold `StratifiedGroupKFold(random_state=42)`
- **Evaluation Metric:** `scoring='roc_auc'`
- **Refit Strategy:** `refit=True` (retrains the selected pipeline on all 56,917 training samples)
- **Grid Space:**
  - `model__C`: `[0.01, 0.1, 1.0, 10.0]`
- **Total Executions:** 4 parameter combinations $\times$ 5 folds = 20 fits.

### Optimal Hyperparameters Found:
```json
{
  "C": 0.01
}
```
- **Best 5-Fold Grouped Cross-Validation ROC-AUC:** **0.86156**
*Saved to:* `artifacts/best_model_parameters.json`

---

## 19. Model Evaluation Results
The refitted pipeline was evaluated against the untouched held-out reconstructed groups ($N = 14,249$ deliveries, 126 groups), which were not used during model comparison or tuning:

| Metric | Score | Percentage |
|---|:---:|:---:|
| **Accuracy** | **0.75100** | **75.10%** |
| **ROC-AUC** | **0.83746** | **83.75%** |
| **Precision** | **0.75727** | **75.73%** |
| **Recall** | **0.77486** | **77.49%** |
| **F1-Score** | **0.76596** | **76.60%** |

### Cross-Validation vs. Holdout Test Comparison:
- **Best 5-Fold Grouped CV ROC-AUC:** `0.86156`
- **Final Grouped Test ROC-AUC:** `0.83746`
- **Absolute Delta:** `-0.02410`

The grouped holdout score is lower than the best grouped CV score. These results are reported as measured; they do not justify the unusually high earlier row-wise performance as unseen-match generalization.

---

## 20. Confusion Matrix
Evaluated on the 14,249 test-set deliveries:

$$\begin{pmatrix} \text{TN} = 4895 & \text{FP} = 1861 \\ \text{FN} = 1687 & \text{TP} = 5806 \end{pmatrix}$$

| Metric Component | Count | Rate (%) | Description |
|---|:---:|:---:|---|
| **True Negatives (TN)** | **4,895** | 72.45% of actual losses | Batting team lost and correctly predicted as Loss (0) |
| **True Positives (TP)** | **5,806** | 77.49% of actual wins | Batting team won and correctly predicted as Win (1) |
| **False Positives (FP)** | **1,861** | 27.55% of actual losses | Batting team lost but incorrectly predicted as Win (1) |
| **False Negatives (FN)** | **1,687** | 22.51% of actual wins | Batting team won but incorrectly predicted as Loss (0) |
| **Total Correct** | **10,701** | **75.10%** | Overall correct classifications |
| **Total Errors** | **3,548** | **24.90%** | Total misclassifications |

### Detailed Classification Report:
```text
              precision    recall  f1-score   support

   Loss (0)    0.74369   0.72454   0.73399      6756
    Win (1)    0.75727   0.77486   0.76596      7493

   accuracy                        0.75100     14249
  macro avg    0.75048   0.74970   0.74998     14249
weighted avg    0.75083   0.75100   0.75080     14249
```

---

## 21. Model Serialization & Prediction Architecture

### Pipeline Packaging
The complete fitted pipeline (`ColumnTransformer` preprocessing + tuned Logistic Regression, `C=0.01`) is serialized to:
- **Primary Artifact:** `artifacts/model.pkl`
- **Serialization Methods:** Fully compatible with both `joblib` and `pickle`.
- **Inference Advantage:** The pipeline accepts raw pandas DataFrames with original strings and numbers, performing internal imputation, one-hot encoding, and scaling before scoring. The legacy `artifacts/preprocessor.pkl` from Unit 4 is bypassed during inference.

### Prediction Pipeline Modules (`src/pipeline/predict_pipeline.py`)
1. **`CustomData`:** Collects and standardizes user inputs for all 9 required features (`batting_team`, `bowling_team`, `city`, `runs_left`, `balls_left`, `wickets`, `target_runs`, `cur_run_rate`, `req_run_rate`). Its `to_dataframe()` method outputs a correctly formatted single-row DataFrame.
2. **`PredictPipeline`:** Dynamically locates `artifacts/model.pkl` relative to project root, executes `model.predict()` and `model.predict_proba()`, and returns a structured `PredictionResult` with the predicted class (0/1), win probability, and loss probability.

---

## 22. Prediction Example & Local Verification

The serialized model is reloaded and tested on a sample match chase state:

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

The output is generated dynamically from `artifacts/model.pkl`; it is not a fixed example percentage. The model estimates the chasing team's win probability from user-provided second-innings conditions and is not connected to a live data feed.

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

### Step 2: Run Grouped Model Selection, Hyperparameter Tuning & Evaluation (Unit 5)
Repeats grouped candidate comparison, tunes the best candidate with `GridSearchCV`, evaluates on the untouched grouped holdout, saves `artifacts/model.pkl`, and verifies reload inference:
```powershell
.\venv\Scripts\python.exe test_model_tuner.py
```

### Step 3: Run the Master End-to-End Pipeline (Unit 5)
Runs the entire Unit 5 pipeline from raw data to serialized model, generating comprehensive sanity checks across different chase scenarios:
```powershell
.\venv\Scripts\python.exe train_pipeline.py
```

### Step 4: Run the Prediction Pipeline Test Suite (Unit 6)
Executes the prediction, probability, validation, grouped-ingestion, PDF report, and Flask route tests:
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
- Instant "Auto-Calculate Rates" helper.
- Instant "Load Realistic Sample" button.
- Responsive light and dark probability gauge with match situation chips.
- One-click Light/Dark/System theme toggle, saved in the browser and synced with the device in System mode.
- A downloadable PDF analysis report with the current model prediction, calculated match observations, charts, and grouped holdout metrics.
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
| `artifacts/model.pkl` | Binary (Pickle) | Complete fitted preprocessing + selected classifier pipeline for raw input prediction |
| `artifacts/model_comparison.csv` | CSV | 5-fold CV ROC-AUC scores, standard deviations, and rankings |
| `artifacts/best_model_parameters.json` | JSON | Optimal hyperparameters and best CV score from GridSearchCV |
| `artifacts/evaluation_report.txt` | Plain Text | Full grouped holdout evaluation report, confusion matrix, and methodology notes |
| `artifacts/evaluation_metrics.json` | JSON | Structured dictionary of test metrics and classification metrics |
| `artifacts/preprocessor.pkl` | Binary (Pickle) | Standalone preprocessor object preserved from Unit 4 |

---

## 27. Limitations and Methodological Constraints

1. **Absence of Match Identifier:** The dataset lacks an explicit `match_id` column. The numerical index is only a row identifier and cannot be used as a match identifier.
2. **Reconstructed Group Limitation:** Groups are inferred from contiguous source-order innings sequences because there is no official `match_id`. The checks and group-disjoint partitions reduce same-group leakage, but the inferred groups are not verified official match identifiers.
3. **Generalization Scope:** The displayed metrics are evaluated on held-out reconstructed groups and are more appropriate than the earlier row-wise split for this dataset. Their validity still depends on the accuracy of source-order group reconstruction and should not be described as official match-wise validation.
4. **Absence of Match Toss:** The dataset does not include toss winner or decision data, so toss influence is omitted to preserve dataset authenticity.

---

## 28. Future Improvements
- **Match Re-identification & Group Validation:** Explore heuristics or external IPL metadata to reconstruct match groupings for `GroupKFold` cross-validation.
- **Live-Feed Integration and Dynamic Ball-by-Ball Charting:** Connect a live data provider and plot probability shifts delivery-by-delivery during a match.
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
