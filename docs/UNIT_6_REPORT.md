# 🏏 Unit 6: Building Prediction Pipeline & Model Deployment Report

**Project Title:** Cricket Match Outcome Prediction  
**Academic Module:** CSD 403 – Predictive Analytics Project  
**Author / Engineering Team:** Machine Learning Engineering  
**Unit Scope:** Prediction Pipeline Engineering, Flask Web Application, UI Development, Local Testing, and Render Deployment Preparation  
**Model Artifact:** `artifacts/model.pkl` (Complete Scikit-Learn Pipeline with Tuned XGBoost Classifier)  

---

## 1. Unit 6 Objective

The primary objective of **Unit 6** is to transition the machine learning model developed and tuned in Units 1–5 into an interactive, production-ready web application. This involves:
1. Encapsulating raw input mapping into a robust `CustomData` class.
2. Developing a production inference pipeline (`PredictPipeline`) that loads the complete serialized pipeline (`artifacts/model.pkl`) using `joblib` and evaluates raw inputs without manual preprocessor calls.
3. Building a responsive Flask web application (`app.py`) featuring comprehensive domain-aware input validation and safe error handling.
4. Designing a modern, responsive cricket analytics interface (`templates/index.html` and `static/css/style.css`) with real-time probability visualization.
5. Performing extensive local verification testing (`test_prediction_pipeline.py`) covering all pipeline mechanics, sanity scenarios, and web routes.
6. Preparing the codebase for production deployment on Render with Gunicorn WSGI configuration.

---

## 2. Prediction Pipeline Architecture

The prediction architecture strictly avoids preprocessor decoupling or redundant manual transformations:

```
[User Browser Form]
       │  (HTTP POST /predict)
       ▼
[Flask Route: app.py]
       │  (Input Validation & Sanitization)
       ▼
[CustomData Class: src/pipeline/predict_pipeline.py]
       │  (to_dataframe())
       ▼
[Raw 9-Feature DataFrame]
       │  (batting_team, bowling_team, city, runs_left, balls_left, wickets, target_runs, cur_run_rate, req_run_rate)
       ▼
[PredictPipeline: model.predict() & model.predict_proba()]
       │  (artifacts/model.pkl - ColumnTransformer + Tuned XGBoost)
       ▼
[PredictionResult Container]
       │  (predicted_class, win_probability, loss_probability)
       ▼
[Rendered UI: templates/index.html]
```

### Critical Architectural Rule:
The serialized artifact `artifacts/model.pkl` is an integrated `sklearn.pipeline.Pipeline` comprising:
1. `ColumnTransformer`:
   - Numerical sub-pipeline: `SimpleImputer(strategy='median')` followed by `StandardScaler()`.
   - Categorical sub-pipeline: `SimpleImputer(strategy='most_frequent')` followed by `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
2. `XGBClassifier`: Tuned XGBoost model (`n_estimators=200`, `max_depth=5`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`).

Consequently, the prediction pipeline passes raw DataFrames directly to `model.predict()` and `model.predict_proba()`. The legacy `artifacts/preprocessor.pkl` from Unit 4 is intentionally omitted to prevent double-scaling and schema misalignment.

---

## 3. CustomData Implementation

The `CustomData` class is located in `src/pipeline/predict_pipeline.py`. It packages the 9 domain features:
- Categorical: `batting_team`, `bowling_team`, `city`
- Numerical: `runs_left`, `balls_left`, `wickets`, `target_runs`, `cur_run_rate`, `req_run_rate`

### Schema Enforcement:
The `to_dataframe()` method converts user parameters into a single-row pandas DataFrame, ensuring exact column naming and ordering expected by the underlying `ColumnTransformer`:
```python
custom_data_input_dict = {
    "batting_team": [self.batting_team],
    "bowling_team": [self.bowling_team],
    "city": [self.city],
    "runs_left": [float(self.runs_left)],
    "balls_left": [float(self.balls_left)],
    "wickets": [float(self.wickets)],
    "target_runs": [float(self.target_runs)],
    "cur_run_rate": [float(self.cur_run_rate)],
    "req_run_rate": [float(self.req_run_rate)]
}
```

---

## 4. Model Loading and Inference

The `PredictPipeline` class implements robust artifact location and prediction execution:
- **Project Root Resolution:** Resolves paths relative to the file's directory (`os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "artifacts", "model.pkl"))`), ensuring the model loads reliably regardless of the working directory from which Python or Gunicorn is invoked.
- **Joblib Deserialization:** Loads the pipeline with `joblib.load()`.
- **Inference Execution:**
  - `predicted_class`: `int(model.predict(features)[0])` ($0$ = Loss, $1$ = Win).
  - `probabilities`: `model.predict_proba(features)[0]`.
    - Loss Probability: `float(probabilities[0])`
    - Win Probability: `float(probabilities[1])`
- **Output Container:** Wraps results in a `PredictionResult` object supporting both tuple unpacking (`pred, win_prob, loss_prob = pipeline.predict(df)`) and object/dictionary access.

---

## 5. Flask Web Application

`app.py` exposes three primary HTTP endpoints:
1. **`GET /` (Home Page):** Renders the prediction form, dynamically injecting valid team and city options matching training data distributions.
2. **`POST /predict` (Inference Endpoint):** Extracts form payload, invokes input validation, converts data via `CustomData`, queries `PredictPipeline`, and returns probability projections to the template.
3. **`GET /health` (Health Probe):** Returns JSON `{"status": "healthy", "service": "Cricket Match Outcome Prediction API", "model": "XGBoost Pipeline", "version": "1.0.0"}` with HTTP 200 for container orchestrators and monitoring uptime checks.

---

## 6. HTML/CSS Interface

The user interface (`templates/index.html` and `static/css/style.css`) is styled with a modern, dark cricket analytics aesthetic:
- **Design Elements:** Deep navy/charcoal background (`#0B1120`), glowing ambient stadium backdrops, high-contrast typography (`Outfit` and `Inter` fonts), and clean card elevations.
- **Form Architecture:**
  1. *Teams & Venue:* Dropdowns for Batting Team, Bowling Team, and City.
  2. *Score & Resources:* Number inputs for Target Runs, Runs Left, Balls Left, and Wickets in Hand.
  3. *Scoring Rates:* Number inputs for Current Run Rate (CRR) and Required Run Rate (RRR).
  4. *Quick Helper Buttons:* Includes an "Auto-Calculate Rates" helper and a "Load Realistic Sample" shortcut for immediate testing.
- **Result Visualization:**
  - Prominent winner proclamation.
  - Dual Probability Progress Meter (Emerald green for Win, Coral red for Loss).
  - Match situation summary chips (Target, Needed, Overs Left, Wickets, CRR, RRR).
  - Clear academic disclaimer clarifying statistical probability vs. guaranteed outcome.
- **Responsive Layout:** Mobile-optimized via CSS Grid and Flexbox with media query breakpoints.

---

## 7. Input Validation & Error Handling

To ensure application resilience, `validate_prediction_input()` enforces the following rules:
- **Presence Check:** All 9 fields must be present and non-empty.
- **Categorical Authenticity:** Teams and cities must match values from the training data.
- **Different Teams Rule:** Batting team and bowling team cannot be identical.
- **Domain Numerical Constraints:**
  - `runs_left > 0`
  - `1 <= balls_left <= 120` (maximum 20-over T20 innings)
  - `0 <= wickets <= 10`
  - `target_runs > 0`
  - `cur_run_rate >= 0` and `req_run_rate >= 0`
- **Graceful Failure:** Returns user-friendly error banners on HTTP 400 instead of crashing or exposing internal stack traces.

---

## 8. Local Testing Results

A dedicated automated test suite (`test_prediction_pipeline.py`) was executed using `unittest`:

```text
Ran 10 tests in 2.041s
OK

Test A PASSED: CustomData creates exact DataFrame schema.
Test B PASSED: artifacts/model.pkl loaded successfully as sklearn.pipeline.Pipeline.
Test C, D, E PASSED: Output pred=1, win_prob=0.8866, loss_prob=0.1134
Test F PASSED: Win (0.9701) + Loss (0.0299) = 1.00000
Test G PASSED: High-win scenario predicted Class 1 (Win prob: 97.3742%)
Test H PASSED: High-loss scenario predicted Class 0 (Loss prob: 99.8015%)
Test I PASSED: Validation constraints properly caught and rejected invalid inputs.
Test J PASSED: Flask GET / returned HTTP 200 with HTML form.
Test K PASSED: Flask POST /predict returned HTTP 200 with prediction outcome.
Test L PASSED: Flask GET /health returned {'model': 'XGBoost Pipeline', 'service': 'Cricket Match Outcome Prediction API', 'status': 'healthy', 'version': '1.0.0'}
```

### Specific Sanity Scenario Verifications:
1. **High-Probability Win:** CSK chasing 15 runs off 36 balls with 9 wickets in hand $\rightarrow$ Predicted: `Class 1 (Win)`, Probability: **$97.37\%$**.
2. **High-Probability Loss:** RR chasing 75 runs off 12 balls with 2 wickets in hand $\rightarrow$ Predicted: `Class 0 (Loss)`, Probability: **$99.80\%$**.
3. **Probability Complement:** Win probability $+$ Loss probability $= 1.00000$ across all tested samples.

---

## 9. Deployment Preparation

The project is structured for manual deployment on Render (Web Service):
- **WSGI Compatibility:** Verified that `app:app` is cleanly importable as a WSGI application (`app.app.wsgi_app`).
- **Dependencies:** Updated `requirements.txt` to include `gunicorn` alongside `flask`, `scikit-learn`, `xgboost`, `pandas`, `numpy`, and `joblib`.
- **Render Configuration:**
  - **Environment:** Python 3
  - **Build Command:** `pip install -r requirements.txt`
  - **Start Command:** `gunicorn app:app`
  - **Port Binding:** `app.py` dynamically binds to `os.environ.get("PORT", 5000)`.

---

## 10. Conclusion

Unit 6 has been completed and verified locally. The full prediction pipeline is operational, decoupled from obsolete preprocessors, resiliently validated, and served through a modern analytics interface ready for production deployment.
