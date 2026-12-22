# 🏏 Cricket Match Outcome Prediction

> An end-to-end machine learning application that estimates IPL second-innings chase outcomes using user-provided match-state inputs.

![Python](https://img.shields.io/badge/Python-3.13-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.0-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-red.svg)
![Selected Model](https://img.shields.io/badge/Selected_Model-Logistic_Regression-success.svg)
![Status](https://img.shields.io/badge/Status-Unit_6_Completed-brightgreen.svg)
![License](https://img.shields.io/badge/License-Academic_Use-lightgrey.svg)

---

## 🚀 Live Demo

[**IPL Win Predictor ↗**](https://cricket-match-outcome-prediction.onrender.com)  

Try the deployed application to estimate the probability of a batting team winning an IPL run chase using user-provided match-state inputs.

[**Health Check ↗**](https://cricket-match-outcome-prediction.onrender.com/health)  

> Note: The application is not connected to a live cricket data feed. Predictions are generated from user-provided match conditions.

---

## 1. Project Title

**Cricket Match Outcome Prediction: IPL Second-Innings Chase Analytics**

## 2. Project Overview

In limited-overs cricket, especially the Indian Premier League (IPL), run chases are dynamic and influenced by several factors, including runs required, deliveries remaining, wickets in hand, current run rate, required run rate, and venue.

This project implements an end-to-end machine learning system that estimates the probability of the chasing team winning or losing based on a user-provided match state.

The project follows a modular machine learning architecture involving:

- Data ingestion and cleaning.
- Feature engineering and preprocessing.
- Five-fold grouped cross-validation.
- Model comparison and selection.
- Hyperparameter tuning.
- Model evaluation and serialization.
- Flask-based web application.
- Interactive prediction and PDF reporting.

**Final Selected Model: Logistic Regression**

## 3. Problem Statement

Given match-state parameters from the second innings of an IPL match, predict whether the batting team will successfully reach its target.

Binary classification:

- `0`: Batting team loses.
- `1`: Batting team wins.

The objective is to estimate the batting team's winning probability using historical IPL ball-by-ball data.

## 4. Project Objectives

- Perform exploratory data analysis on IPL ball-by-ball chase data.
- Clean and validate match-state records.
- Implement preprocessing using `ColumnTransformer` and Scikit-learn pipelines.
- Compare Logistic Regression, Random Forest, and XGBoost.
- Apply five-fold StratifiedGroupKFold cross-validation using reconstructed groups.
- Tune the selected model using GridSearchCV.
- Evaluate the final model on a held-out test partition.
- Serialize the complete preprocessing and prediction pipeline.
- Develop a Flask web application for interactive predictions.

## 5. Dataset Description

- **Source:** Kaggle IPL Ball-by-Ball Dataset.
- **Dataset:** `IPL_B2B_Dataset.csv`
- **Nature:** Delivery-level records of second-innings IPL chases.
- **Raw Records:** Approximately 72,413.
- **Cleaned Records:** 71,166.
- **Training Samples:** 56,917.
- **Testing Samples:** 14,249.

### Dataset limitations

- No official `match_id` column is available.
- The numerical index is treated as a row identifier, not an official match identifier.
- Match groups are reconstructed using contiguous source-order records and match-state checks.
- Toss information is unavailable and therefore excluded.

## 6. Input Features

| Feature | Type | Description |
|---|---|---|
| `batting_team` | Categorical | Team currently chasing |
| `bowling_team` | Categorical | Team defending the target |
| `city` | Categorical | Match venue city |
| `runs_left` | Numerical | Runs remaining to win |
| `balls_left` | Numerical | Legal deliveries remaining |
| `wickets` | Numerical | Wickets remaining |
| `target_runs` | Numerical | Target score |
| `cur_run_rate` | Numerical | Current scoring rate |
| `req_run_rate` | Numerical | Required scoring rate |

The nine raw features are transformed using numerical scaling and categorical encoding.

## 7. Target Variable

The target variable is `result`.

- `0`: Batting team loses.
- `1`: Batting team wins.

### Test-set class distribution

| Class | Samples | Percentage |
|---|---:|---:|
| Loss (0) | 6,756 | 47.41% |
| Win (1) | 7,493 | 52.59% |
| **Total** | **14,249** | **100%** |

## 8. Project Architecture

```mermaid
flowchart TD
    A["Raw IPL Dataset"] --> B["Data Ingestion & Cleaning"]
    B --> C["Reconstructed Group-Based Split"]
    C --> D["Training Data"]
    C --> E["Test Data"]

    D --> F["Preprocessing Pipeline"]
    F --> G["5-Fold StratifiedGroupKFold"]
    G --> H["Model Comparison"]

    H --> I["Logistic Regression Selected"]
    I --> J["GridSearchCV"]
    J --> K["Best Parameters: C = 0.01"]

    K --> L["Final Model Evaluation"]
    E --> L

    L --> M["Evaluation Metrics"]
    K --> N["model.pkl"]
    N --> O["Prediction Pipeline"]
    O --> P["Flask Application"]
    P --> Q["Interactive Dashboard"]
```

## 9. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Model Serialization | Joblib, Pickle |
| Visualization | Matplotlib, Seaborn |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Development | VS Code, Jupyter Notebook |
| Deployment | Render, Gunicorn |

**Important:** XGBoost is included as a benchmarked candidate model. Logistic Regression is the final selected and deployed model.

## 10. Data Preprocessing

The preprocessing workflow includes:

1. Removing unnecessary identifier and empty columns.
2. Converting required run rate to numeric format.
3. Replacing infinite values with missing values.
4. Removing terminal and invalid match states.
5. Handling missing numerical and categorical values.
6. Removing duplicate records.
7. Encoding categorical features using OneHotEncoder.
8. Scaling numerical features using StandardScaler.

### Preprocessing pipeline

**Numerical features:**
- Median imputation.
- StandardScaler.

**Categorical features:**
- Most-frequent imputation.
- OneHotEncoder with `handle_unknown='ignore'`.

All preprocessing transformations are encapsulated inside the Scikit-learn pipeline.

## 11. Model Training and Comparison

Three classification algorithms were evaluated:

1. Logistic Regression.
2. Random Forest Classifier.
3. XGBoost Classifier.

### Five-Fold Cross-Validation Results

| Rank | Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean ROC-AUC | Std Dev |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Logistic Regression** | 0.83775 | 0.85836 | 0.83784 | 0.87581 | 0.82726 | **0.84740** | 0.01742 |
| 2 | Random Forest | 0.81031 | 0.86551 | 0.82150 | 0.84622 | 0.84281 | 0.83727 | 0.01941 |
| 3 | XGBoost | 0.78129 | 0.81165 | 0.78935 | 0.79295 | 0.83253 | 0.80156 | 0.01841 |

### Model Comparison Chart

![Model Comparison](model_comparison.png)

**Selected Model: Logistic Regression**

Logistic Regression achieved the highest mean cross-validation ROC-AUC of **84.74%**, outperforming Random Forest and XGBoost in the model comparison experiment.

## 12. Hyperparameter Tuning

The selected Logistic Regression model was optimized using GridSearchCV.

| Parameter | Value |
|---|---|
| Algorithm | Logistic Regression |
| Cross-validation | 5-fold StratifiedGroupKFold |
| Scoring | ROC-AUC |
| Parameter | `C` |
| Search Values | 0.01, 0.1, 1.0, 10.0 |
| Best Parameter | **0.01** |
| Best Tuned CV ROC-AUC | **86.156%** |

The tuning process evaluated four parameter combinations across five folds, resulting in 20 fits.

### Best Hyperparameters

```json
{
    "C": 0.01
}
```

**Important distinction:**

- Model comparison mean ROC-AUC: 84.74%.
- Best tuned cross-validation ROC-AUC: 86.16%.

These values represent different experiments. The first compares the candidate models, while the second is the best cross-validation score obtained during hyperparameter tuning.

## 13. Final Model Evaluation

The final tuned Logistic Regression pipeline was evaluated on the held-out test partition containing 14,249 samples.

### Final Test Metrics

| Metric | Score | Percentage |
|---|---:|---:|
| Accuracy | 0.75100 | **75.10%** |
| ROC-AUC | 0.83746 | **83.75%** |
| Precision | 0.75727 | **75.73%** |
| Recall | 0.77486 | **77.49%** |
| F1-Score | 0.76596 | **76.60%** |

### Evaluation Metrics Chart

![Evaluation Metrics](evaluation_metrics.png)

### Cross-Validation vs Test Performance

| Evaluation | ROC-AUC |
|---|---:|
| Best Tuned CV | 86.16% |
| Held-out Test | 83.75% |
| Difference | -2.41 percentage points |

The held-out test score is lower than the best tuned cross-validation score. This difference is reported as measured and should not be interpreted as proof of perfect generalization.

## 14. Confusion Matrix

The confusion matrix summarizes the model's correct and incorrect predictions on the held-out test dataset.

### Confusion Matrix Visualization

![Confusion Matrix](confusion_matrix.png)

### Confusion Matrix Values

| Actual / Predicted | Loss (0) | Win (1) |
|---|---:|---:|
| Loss (0) | 4,895 | 1,861 |
| Win (1) | 1,687 | 5,806 |

### Classification Summary

| Component | Count |
|---|---:|
| True Negatives | 4,895 |
| False Positives | 1,861 |
| False Negatives | 1,687 |
| True Positives | 5,806 |
| Correct Predictions | 10,701 |
| Incorrect Predictions | 3,548 |

### Detailed Classification Report

```text
              precision    recall  f1-score   support

    Loss (0)    0.74369   0.72454   0.73399      6756
     Win (1)    0.75727   0.77486   0.76596      7493

    accuracy                        0.75100     14249
   macro avg    0.75048   0.74970   0.74998     14249
weighted avg    0.75083   0.75100   0.75080     14249
```

## 15. Data Leakage Prevention and Validation

The project uses a preprocessing pipeline to reduce data leakage during model validation.

- Numerical imputation and scaling are performed inside the Scikit-learn pipeline.
- Categorical imputation and one-hot encoding are also included in the pipeline.
- StratifiedGroupKFold is used for five-fold cross-validation.
- Reconstructed groups are kept within individual training, validation, or test partitions.
- The held-out test partition is not used during model fitting or hyperparameter tuning.

### Methodological limitation

The original dataset does not contain an official `match_id`.

Groups are reconstructed from contiguous source-order records using team names, target, outcome, and match-state checks.

Although this approach helps prevent the same reconstructed group from appearing in multiple partitions, it cannot guarantee that every reconstructed group corresponds to one official IPL match.

Therefore, the evaluation should be interpreted as performance on a held-out reconstructed-group partition, not as independently verified official match-wise validation.

## 16. Model Serialization and Prediction Pipeline

The complete fitted preprocessing and Logistic Regression pipeline is serialized to:

```text
artifacts/model.pkl
```

The pipeline accepts raw input data and automatically performs:

1. Missing-value handling.
2. Numerical scaling.
3. Categorical encoding.
4. Model prediction.
5. Win and loss probability calculation.

### Prediction Pipeline Modules

**CustomData**
- Collects user-provided match-state information.
- Converts the inputs into a structured Pandas DataFrame.

**PredictPipeline**
- Loads the serialized model.
- Executes `predict()` and `predict_proba()`.
- Returns the predicted outcome and probabilities.

## 17. Web Application Features

The Flask application provides:

- IPL batting and bowling team selection.
- Match city selection.
- Runs remaining and balls remaining inputs.
- Wickets remaining input.
- Current and required run-rate calculations.
- Win and loss probability visualization.
- Match scenario analysis.
- Interactive prediction dashboard.
- Downloadable PDF analysis report.
- Health-check endpoint.

The application uses the saved Logistic Regression pipeline and does not consume live cricket feeds.

**Live Application:**  
https://cricket-match-outcome-prediction.onrender.com

## 18. Project Folder Structure

```text
Cricket-Match-Outcome-Prediction/
|
|-- app.py
|-- artifacts/
|   |-- best_model_parameters.json
|   |-- evaluation_metrics.json
|   |-- evaluation_report.txt
|   |-- model.pkl
|   |-- model_comparison.csv
|   |-- preprocessor.pkl
|
|-- data/
|   |-- processed/
|   |   |-- test.csv
|   |   |-- train.csv
|   |-- raw/
|       |-- IPL_B2B_Dataset.csv
|
|-- logs/
|-- notebooks/
|   |-- 01_eda.ipynb
|
|-- src/
|   |-- components/
|   |-- pipeline/
|
|-- static/
|   |-- css/
|   |-- js/
|
|-- templates/
|   |-- index.html
|
|-- screenshots_updated/
|
|-- model_comparison.png
|-- evaluation_metrics.png
|-- confusion_matrix.png
|-- README.md
|-- requirements.txt
|-- train_pipeline.py
|-- test_model_comparison.py
|-- test_model_tuner.py
|-- test_prediction_pipeline.py
```

## 19. Unit-wise Implementation Progress

- [x] Unit 1 — Project Architecture and Setup.
- [x] Unit 2 — Logging and Custom Exception Handling.
- [x] Unit 3 — Exploratory Data Analysis.
- [x] Unit 4 — Data Ingestion and Transformation.
- [x] Unit 5 — Model Comparison, Training and Hyperparameter Tuning.
- [x] Unit 6 — Prediction Pipeline, Flask Application and Deployment Preparation.

## 20. Installation and Environment Setup

### Prerequisites

- Python 3.11 or later.
- Git.

### Clone the Repository

```bash
git clone https://github.com/adityakumarsingh01/Cricket-Match-Outcome-Prediction.git

cd Cricket-Match-Outcome-Prediction
```

### Create Virtual Environment

**Windows PowerShell:**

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

### Install Dependencies

```bash
pip install -r requirements.txt
```

## 21. How to Run the Project

Run the following commands from the project root.

### Step 1: Model Comparison

```powershell
python test_model_comparison.py
```

### Step 2: Hyperparameter Tuning and Evaluation

```powershell
python test_model_tuner.py
```

### Step 3: Complete Training Pipeline

```powershell
python train_pipeline.py
```

### Step 4: Prediction Pipeline Tests

```powershell
python test_prediction_pipeline.py
```

### Step 5: Start Flask Application

```powershell
python app.py
```

Open:

```text
http://127.0.0.1:5000/
```

## 22. Deployment Preparation

The application is prepared for deployment on Render.

| Setting | Value |
|---|---|
| Environment | Python 3 |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `gunicorn app:app` |
| Health Check Path | `/health` |

**Deployment URL:**  
https://cricket-match-outcome-prediction.onrender.com

## 23. Generated Artifacts

| Artifact | Description |
|---|---|
| `artifacts/model.pkl` | Complete fitted preprocessing and Logistic Regression pipeline |
| `artifacts/model_comparison.csv` | Five-fold model comparison results |
| `artifacts/best_model_parameters.json` | Selected model and optimal hyperparameters |
| `artifacts/evaluation_metrics.json` | Final test metrics and classification report |
| `artifacts/evaluation_report.txt` | Detailed evaluation report |
| `model_comparison.png` | Model comparison visualization |
| `evaluation_metrics.png` | Final test metrics visualization |
| `confusion_matrix.png` | Confusion matrix visualization |

## 24. Limitations

1. **No Official Match Identifier:** The source dataset does not contain an official `match_id`.
2. **Reconstructed Groups:** Match groups are inferred using contiguous source-order records and match-state checks.
3. **Generalization:** Results are based on held-out reconstructed groups. Official match-wise generalization has not been independently verified.
4. **No Live Data:** Predictions depend on user-provided match conditions and are not connected to a live cricket feed.
5. **Limited Features:** Toss information and additional player-level statistics are not included.

## 25. Future Improvements

- Validate reconstructed groups against official IPL match metadata.
- Integrate a reliable live cricket data provider.
- Add ball-by-ball probability tracking.
- Incorporate player-level and team-level statistics.
- Explore additional machine learning models and calibration techniques.
- Improve model performance using additional verified historical data.

## 26. Project Status

| Unit | Title | Status |
|---|---|---|
| Unit 1 | Environment and Project Setup | Completed |
| Unit 2 | Logging and Exception Handling | Completed |
| Unit 3 | Exploratory Data Analysis | Completed |
| Unit 4 | Data Ingestion and Preprocessing | Completed |
| Unit 5 | Model Training and Hyperparameter Tuning | Completed |
| Unit 6 | Prediction Pipeline and Web Application | Completed |

---

**Predictive Analytics Project**  
Aditya Kumar Singh  
**B.Tech. (Hons.) (Computer Science & Engineering - Data Science & Data Engineering)**  
[EMAIL](mailto:adityasingh81201@gmail.com) | [PORTFOLIO](https://portfolio-ecru-one-nzr8n36bhi.vercel.app/)