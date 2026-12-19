import csv
import json
import math
import os
import joblib
from datetime import datetime
from io import BytesIO
from flask import Flask, render_template, request, jsonify, send_file

from src.pipeline.predict_pipeline import CustomData, PredictPipeline
from src.logger import logging

app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True

# List of valid teams and cities matching training data distributions
TEAMS = [
    "Chennai Super Kings",
    "Deccan Chargers",
    "Delhi Capitals",
    "Delhi Daredevils",
    "Kings XI Punjab",
    "Kolkata Knight Riders",
    "Mumbai Indians",
    "Rajasthan Royals",
    "Royal Challengers Bangalore",
    "Sunrisers Hyderabad"
]

CITIES = [
    "Abu Dhabi",
    "Ahmedabad",
    "Bangalore",
    "Bengaluru",
    "Bloemfontein",
    "Cape Town",
    "Centurion",
    "Chandigarh",
    "Chennai",
    "Cuttack",
    "Delhi",
    "Dharamsala",
    "Durban",
    "East London",
    "Hyderabad",
    "Indore",
    "Jaipur",
    "Johannesburg",
    "Kimberley",
    "Kolkata",
    "Mohali",
    "Mumbai",
    "Nagpur",
    "Port Elizabeth",
    "Pune",
    "Raipur",
    "Ranchi",
    "Sharjah",
    "Unknown",
    "Visakhapatnam"
]


def load_evaluation_data(artifacts_dir=None):
    """Load the latest saved test metrics and cross-validation comparison."""
    if artifacts_dir is None:
        artifacts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
    metrics_path = os.path.join(artifacts_dir, "evaluation_metrics.json")
    comparison_path = os.path.join(artifacts_dir, "model_comparison.csv")
    parameters_path = os.path.join(artifacts_dir, "best_model_parameters.json")
    model_path = os.path.join(artifacts_dir, "model.pkl")

    try:
        with open(metrics_path, encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)
    except FileNotFoundError:
        logging.warning("Evaluation metrics are not available: %s", metrics_path)
        return None, [], "Evaluation metrics are missing. Run train_pipeline.py to rebuild them."
    except (OSError, json.JSONDecodeError) as error:
        logging.error("Unable to load evaluation metrics from %s: %s", metrics_path, error)
        return None, [], "Evaluation metrics could not be read. Check the saved evaluation artifact."

    required_metrics = {
        "accuracy", "roc_auc", "precision", "recall", "f1_score",
        "confusion_matrix", "test_samples", "cross_validation_method",
        "evaluation_method", "train_match_groups", "test_match_groups",
        "best_cv_roc_auc", "cross_validation_scoring", "selected_model"
    }
    if not isinstance(metrics, dict) or not required_metrics.issubset(metrics):
        logging.error("Evaluation metrics file is missing required fields: %s", metrics_path)
        return None, [], "Saved evaluation metadata is incomplete. Run train_pipeline.py to rebuild it."

    try:
        with open(parameters_path, encoding="utf-8") as parameters_file:
            parameters = json.load(parameters_file)
    except FileNotFoundError:
        logging.warning("Selected model metadata is not available: %s", parameters_path)
        return None, [], "Selected-model metadata is missing. Run train_pipeline.py to rebuild the evaluation artifacts."
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        logging.error("Unable to load selected model metadata from %s: %s", parameters_path, error)
        return None, [], "Selected-model metadata could not be read. Check the saved training artifacts."
    if not isinstance(parameters, dict):
        logging.error("Selected model metadata must contain a JSON object: %s", parameters_path)
        return None, [], "Selected-model metadata is malformed. Run train_pipeline.py to rebuild it."

    try:
        pipeline = joblib.load(model_path)
        classifier = pipeline.named_steps["model"]
    except Exception as error:
        logging.error("Unable to load the saved model from %s: %s", model_path, error)
        return None, [], "The saved model could not be loaded. Check artifacts/model.pkl."

    classifier_names = {
        "LogisticRegression": "Logistic Regression",
        "RandomForestClassifier": "Random Forest",
        "XGBClassifier": "XGBoost"
    }
    artifact_model = classifier_names.get(type(classifier).__name__, type(classifier).__name__)
    selected_model = metrics["selected_model"]
    if (
        selected_model != parameters.get("selected_model")
        or selected_model != artifact_model
    ):
        logging.error(
            "Model identity mismatch: metrics=%s parameters=%s saved_pipeline=%s",
            selected_model,
            parameters.get("selected_model"),
            artifact_model
        )
        return None, [], (
            "The saved model and evaluation metadata do not match. "
            "Run train_pipeline.py to rebuild them together."
        )

    try:
        cv_metadata_matches = (
            metrics["cross_validation_scoring"] == "roc_auc"
            and parameters.get("cross_validation_scoring") == "roc_auc"
            and metrics["cross_validation_method"] == parameters.get("cross_validation_method")
            and math.isclose(
                float(metrics["best_cv_roc_auc"]),
                float(parameters.get("best_cv_roc_auc", float("nan"))),
                abs_tol=0.00005
            )
        )
    except (TypeError, ValueError):
        cv_metadata_matches = False
    if not cv_metadata_matches:
        logging.error("Cross-validation metadata is inconsistent across evaluation artifacts.")
        return None, [], (
            "Cross-validation metadata is inconsistent. "
            "Run train_pipeline.py to rebuild the evaluation artifacts."
        )

    try:
        numeric_metrics = ("accuracy", "roc_auc", "precision", "recall", "f1_score", "best_cv_roc_auc")
        for key in numeric_metrics:
            metrics[key] = float(metrics[key])
            if not math.isfinite(metrics[key]) or not 0.0 <= metrics[key] <= 1.0:
                raise ValueError(f"{key} must be a finite value between 0 and 1.")

        matrix = metrics["confusion_matrix"]
        counts = {key: int(matrix[key]) for key in ("tn", "fp", "fn", "tp")}
        test_samples = int(metrics["test_samples"])
        if test_samples <= 0 or any(value < 0 for value in counts.values()):
            raise ValueError("Test sample size and confusion-matrix counts must be positive.")
        if sum(counts.values()) != test_samples:
            raise ValueError("Confusion-matrix total does not match test sample size.")

        tn, fp, fn, tp = (counts[key] for key in ("tn", "fp", "fn", "tp"))
        derived = {
            "accuracy": (tn + tp) / test_samples,
            "precision": tp / (tp + fp),
            "recall": tp / (tp + fn)
        }
        derived["f1_score"] = (
            2 * derived["precision"] * derived["recall"]
            / (derived["precision"] + derived["recall"])
        )
        if any(
            not math.isclose(metrics[key], value, rel_tol=0.0, abs_tol=1e-10)
            for key, value in derived.items()
        ):
            raise ValueError("Saved classification metrics do not match the confusion matrix.")

        metrics["confusion_matrix"] = counts
        metrics["test_samples"] = test_samples
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        logging.error("Evaluation metrics failed consistency checks: %s", error)
        return None, [], (
            "Saved evaluation metrics are incomplete or inconsistent. "
            "Run train_pipeline.py to recalculate them."
        )

    try:
        with open(comparison_path, newline="", encoding="utf-8") as comparison_file:
            comparison = list(csv.DictReader(comparison_file))
    except FileNotFoundError:
        logging.warning("Model comparison results are not available: %s", comparison_path)
        comparison = []
    except OSError as error:
        logging.error("Unable to load model comparison results from %s: %s", comparison_path, error)
        comparison = []

    return metrics, comparison, None


@app.context_processor
def inject_evaluation_data():
    metrics, comparison, evaluation_error = load_evaluation_data()
    return {
        "evaluation_metrics": metrics,
        "model_comparison": comparison,
        "evaluation_error": evaluation_error
    }


def validate_prediction_input(form_data):
    """
    Validates all form fields, parses numerical values, and enforces cricket domain constraints.
    Returns (cleaned_dict, error_message).
    """
    try:
        batting_team = form_data.get("batting_team", "").strip()
        bowling_team = form_data.get("bowling_team", "").strip()
        city = form_data.get("city", "").strip()

        # Check required categoricals
        if not batting_team or not bowling_team or not city:
            return None, "All categorical fields (Batting Team, Bowling Team, City) are required."

        if batting_team not in TEAMS:
            return None, f"Selected batting team '{batting_team}' is not recognized."

        if bowling_team not in TEAMS:
            return None, f"Selected bowling team '{bowling_team}' is not recognized."

        if city not in CITIES:
            return None, f"Selected city '{city}' is not recognized."

        if batting_team == bowling_team:
            return None, "Batting and Bowling teams cannot be identical. Please select two different teams."

        # Numeric fields validation
        raw_numeric_fields = {
            "runs_left": form_data.get("runs_left"),
            "balls_left": form_data.get("balls_left"),
            "wickets": form_data.get("wickets"),
            "target_runs": form_data.get("target_runs"),
            "cur_run_rate": form_data.get("cur_run_rate"),
            "req_run_rate": form_data.get("req_run_rate")
        }

        # Check for missing numeric fields
        for field, val in raw_numeric_fields.items():
            if val is None or str(val).strip() == "":
                return None, f"Field '{field.replace('_', ' ').title()}' is required."

        try:
            runs_left = float(raw_numeric_fields["runs_left"])
            balls_left = float(raw_numeric_fields["balls_left"])
            wickets = float(raw_numeric_fields["wickets"])
            target_runs = float(raw_numeric_fields["target_runs"])
            cur_run_rate = float(raw_numeric_fields["cur_run_rate"])
            req_run_rate = float(raw_numeric_fields["req_run_rate"])
        except (TypeError, ValueError):
            return None, "All numerical fields must contain valid numeric digits."

        numeric_values = {
            "runs_left": runs_left,
            "balls_left": balls_left,
            "wickets": wickets,
            "target_runs": target_runs,
            "cur_run_rate": cur_run_rate,
            "req_run_rate": req_run_rate
        }
        if not all(math.isfinite(value) for value in numeric_values.values()):
            return None, "All numerical fields must contain finite values."

        for field in ("runs_left", "balls_left", "wickets", "target_runs"):
            if not numeric_values[field].is_integer():
                return None, f"Field '{field.replace('_', ' ').title()}' must be a whole number."

        # Domain constraint checks
        if runs_left <= 0:
            return None, "Runs Left must be greater than 0 for an active run chase."

        if balls_left < 1 or balls_left > 120:
            return None, "Balls Left must be between 1 and 120 (a maximum 20-over innings)."

        if wickets < 0 or wickets > 10:
            return None, "Wickets remaining in hand must be between 0 and 10."

        if target_runs <= 0:
            return None, "Target Runs must be a positive integer greater than 0."

        if runs_left > target_runs:
            return None, "Runs Left cannot exceed the target runs."

        if cur_run_rate < 0:
            return None, "Current Run Rate cannot be negative."

        if req_run_rate < 0:
            return None, "Required Run Rate cannot be negative."

        current_score = target_runs - runs_left
        balls_bowled = 120 - balls_left
        if balls_bowled == 0 and current_score > 0:
            return None, "Current Score must be 0 before any deliveries have been bowled."

        calculated_cur_run_rate = round(
            current_score / (balls_bowled / 6.0), 2
        ) if balls_bowled > 0 else 0.0
        calculated_req_run_rate = round((runs_left * 6.0) / balls_left, 2)

        if not math.isclose(cur_run_rate, calculated_cur_run_rate, abs_tol=0.01):
            return None, (
                "Current Run Rate must match the match state "
                f"({calculated_cur_run_rate:.2f})."
            )

        if not math.isclose(req_run_rate, calculated_req_run_rate, abs_tol=0.01):
            return None, (
                "Required Run Rate must match the match state "
                f"({calculated_req_run_rate:.2f})."
            )

        cleaned_data = {
            "batting_team": batting_team,
            "bowling_team": bowling_team,
            "city": city,
            "runs_left": int(runs_left),
            "balls_left": int(balls_left),
            "wickets": int(wickets),
            "target_runs": int(target_runs),
            "cur_run_rate": calculated_cur_run_rate,
            "req_run_rate": calculated_req_run_rate
        }

        return cleaned_data, None

    except Exception as e:
        logging.error(f"Error during input validation: {e}")
        return None, f"Input validation encountered an unexpected error: {str(e)}"


@app.route("/", methods=["GET"])
def index():
    """Renders the main IPL match predictor interface."""
    return render_template(
        "index.html",
        teams=TEAMS,
        cities=CITIES,
        prediction=None,
        error=None,
        form_data={}
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Handles match state submission, executes model inference, and returns either HTML or JSON."""
    is_ajax = (
        request.headers.get("X-Requested-With") == "XMLHttpRequest"
        or request.is_json
        or "application/json" in request.headers.get("Accept", "")
    )

    if request.is_json:
        form_data = request.get_json() or {}
    else:
        form_data = request.form.to_dict()

    cleaned_data, error_message = validate_prediction_input(form_data)
    if error_message:
        if is_ajax:
            return jsonify({
                "status": "error",
                "message": error_message
            }), 400
        return render_template(
            "index.html",
            teams=TEAMS,
            cities=CITIES,
            prediction=None,
            error=error_message,
            form_data=form_data
        ), 400

    try:
        custom_data = CustomData(
            batting_team=cleaned_data["batting_team"],
            bowling_team=cleaned_data["bowling_team"],
            city=cleaned_data["city"],
            runs_left=cleaned_data["runs_left"],
            balls_left=cleaned_data["balls_left"],
            wickets=cleaned_data["wickets"],
            target_runs=cleaned_data["target_runs"],
            cur_run_rate=cleaned_data["cur_run_rate"],
            req_run_rate=cleaned_data["req_run_rate"]
        )

        features_df = custom_data.to_dataframe()
        pipeline = PredictPipeline()
        result = pipeline.predict(features_df)

        win_pct = round(result.win_probability * 100, 2)
        loss_pct = round(result.loss_probability * 100, 2)

        predicted_winner = (
            cleaned_data["batting_team"]
            if result.predicted_class == 1
            else cleaned_data["bowling_team"]
        )

        # Derived match state metrics for enhanced analytics
        target_runs = int(cleaned_data["target_runs"])
        runs_left = int(cleaned_data["runs_left"])
        balls_left = int(cleaned_data["balls_left"])
        wickets = int(cleaned_data["wickets"])
        cur_run_rate = float(cleaned_data["cur_run_rate"])
        req_run_rate = float(cleaned_data["req_run_rate"])

        current_score = target_runs - runs_left
        balls_bowled = 120 - balls_left
        overs_completed = balls_bowled // 6
        wickets_lost = 10 - wickets
        overs_left = round(balls_left / 6.0, 1)
        rate_delta = round(cur_run_rate - req_run_rate, 2)
        runs_per_ball = round(runs_left / balls_left, 2) if balls_left > 0 else 0.0

        # Pressure classification logic
        if req_run_rate >= 11.0 or wickets <= 3 or runs_left > (balls_left * 2):
            chase_pressure = "HIGH"
            pressure_color = "danger"
            pressure_desc = "High pressure: Required scoring rate is steep or remaining batting resources are severely depleted."
        elif req_run_rate <= 7.5 and wickets >= 6 and cur_run_rate >= (req_run_rate - 0.5):
            chase_pressure = "LOW"
            pressure_color = "success"
            pressure_desc = "Low pressure: Chasing team controls the required trajectory with solid wickets in hand."
        else:
            chase_pressure = "MODERATE"
            pressure_color = "amber"
            pressure_desc = "Moderate pressure: Balanced run chase requiring sustained strike rotation and boundary conservation."

        # Dynamic AI analytical insights
        insights = []
        if rate_delta >= 1.0:
            insights.append(f"Favorable Run Rate: Current rate ({cur_run_rate:.2f}) leads required rate ({req_run_rate:.2f}) by +{rate_delta:.2f} rpo, easing boundary urgency.")
        elif rate_delta <= -1.0:
            insights.append(f"Accelerating Deficit: Current rate ({cur_run_rate:.2f}) trails required rate ({req_run_rate:.2f}) by {abs(rate_delta):.2f} rpo; immediate acceleration required.")
        else:
            insights.append(f"Balanced Scoring Pace: CRR ({cur_run_rate:.2f}) closely mirrors RRR ({req_run_rate:.2f}) with a narrow delta of {rate_delta:+.2f} rpo.")

        if wickets >= 7:
            insights.append(f"Abundant Wicket Reserves: {wickets} wickets remaining permits aggressive middle-overs boundary targeting.")
        elif wickets <= 3:
            insights.append(f"Depleted Batting Depth: Only {wickets} wickets left creates critical risk; another dismissal heavily compromises chase equity.")
        else:
            insights.append(f"Moderate Wicket Capital: {wickets} wickets in hand provides reasonable stability for death-over planning.")

        insights.append(f"Delivery Economy: {runs_left} runs required from {balls_left} deliveries translates to {runs_per_ball:.2f} runs per ball ({overs_left} overs remaining).")

        prediction_payload = {
            "predicted_class": result.predicted_class,
            "predicted_winner": predicted_winner,
            "batting_team": cleaned_data["batting_team"],
            "bowling_team": cleaned_data["bowling_team"],
            "win_probability": win_pct,
            "loss_probability": loss_pct,
            "outcome_text": "Batting Team Wins" if result.predicted_class == 1 else "Bowling Team Wins / Batting Team Loses",
            "match_summary": {
                "runs_left": runs_left,
                "balls_left": balls_left,
                "overs_left": overs_left,
                "overs_completed": overs_completed,
                "wickets": wickets,
                "wickets_lost": wickets_lost,
                "target_runs": target_runs,
                "current_score": current_score,
                "cur_run_rate": cur_run_rate,
                "req_run_rate": req_run_rate,
                "rate_delta": rate_delta,
                "runs_per_ball": runs_per_ball,
                "chase_pressure": chase_pressure,
                "pressure_color": pressure_color,
                "pressure_desc": pressure_desc,
                "city": cleaned_data["city"],
                "insights": insights
            }
        }

        if is_ajax:
            return jsonify({
                "status": "success",
                "prediction": prediction_payload
            }), 200

        return render_template(
            "index.html",
            teams=TEAMS,
            cities=CITIES,
            prediction=prediction_payload,
            error=None,
            form_data=form_data
        )

    except Exception as e:
        logging.error(f"Inference pipeline execution error: {e}")
        if is_ajax:
            return jsonify({
                "status": "error",
                "message": "An error occurred while generating match prediction. Please verify inputs."
            }), 500
        return render_template(
            "index.html",
            teams=TEAMS,
            cities=CITIES,
            prediction=None,
            error="An error occurred while generating match prediction. Please verify inputs.",
            form_data=form_data
        ), 500


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint confirming API readiness."""
    metrics, _, evaluation_error = load_evaluation_data()
    return jsonify({
        "status": "healthy",
        "service": "Cricket Match Outcome Prediction API",
        "model": f"{metrics['selected_model']} Pipeline" if metrics else "Model status unverified",
        "evaluation_status": "available" if metrics else "unavailable",
        "evaluation_message": evaluation_error,
        "version": "1.0.0"
    }), 200


@app.route("/report", methods=["POST"])
def download_report():
    """Recompute a validated scenario and generate a PDF with the saved evaluation artifacts."""
    payload = request.get_json(silent=True)
    prediction = payload.get("prediction") if isinstance(payload, dict) else None
    if not isinstance(prediction, dict) or not isinstance(prediction.get("match_summary"), dict):
        return jsonify({"status": "error", "message": "A completed prediction is required."}), 400

    requested_summary = prediction["match_summary"]
    form_data = {
        "batting_team": prediction.get("batting_team", ""),
        "bowling_team": prediction.get("bowling_team", ""),
        "city": requested_summary.get("city", ""),
        "target_runs": requested_summary.get("target_runs"),
        "runs_left": requested_summary.get("runs_left"),
        "balls_left": requested_summary.get("balls_left"),
        "wickets": requested_summary.get("wickets"),
        "cur_run_rate": requested_summary.get("cur_run_rate"),
        "req_run_rate": requested_summary.get("req_run_rate")
    }
    cleaned_data, error_message = validate_prediction_input(form_data)
    if error_message:
        return jsonify({"status": "error", "message": error_message}), 400

    metrics, _, evaluation_error = load_evaluation_data()
    if metrics is None:
        return jsonify({
            "status": "error",
            "message": (
                "The report requires verified model evaluation metrics. "
                + (evaluation_error or "Check the evaluation artifacts.")
            )
        }), 503

    try:
        model_input = CustomData(**cleaned_data).to_dataframe()
        model_result = PredictPipeline().predict(model_input)
        win_probability = round(model_result.win_probability * 100, 2)
        loss_probability = round(model_result.loss_probability * 100, 2)
        target_runs = cleaned_data["target_runs"]
        runs_left = cleaned_data["runs_left"]
        balls_left = cleaned_data["balls_left"]
        wickets = cleaned_data["wickets"]
        cur_run_rate = cleaned_data["cur_run_rate"]
        req_run_rate = cleaned_data["req_run_rate"]
        current_score = target_runs - runs_left
        balls_bowled = 120 - balls_left
        overs_completed = balls_bowled // 6
        wickets_lost = 10 - wickets
        predicted_winner = (
            cleaned_data["batting_team"]
            if model_result.predicted_class == 1
            else cleaned_data["bowling_team"]
        )
        if req_run_rate >= 11.0 or wickets <= 3 or runs_left > balls_left * 2:
            chase_pressure = "HIGH"
        elif req_run_rate <= 7.5 and wickets >= 6 and cur_run_rate >= req_run_rate - 0.5:
            chase_pressure = "LOW"
        else:
            chase_pressure = "MODERATE"
        summary = {
            "city": cleaned_data["city"],
            "target_runs": target_runs,
            "runs_left": runs_left,
            "balls_left": balls_left,
            "wickets": wickets,
            "cur_run_rate": cur_run_rate,
            "req_run_rate": req_run_rate,
            "chase_pressure": chase_pressure
        }
        prediction = {
            "batting_team": cleaned_data["batting_team"],
            "bowling_team": cleaned_data["bowling_team"],
            "predicted_winner": predicted_winner,
            "win_probability": win_probability,
            "loss_probability": loss_probability,
            "match_summary": summary
        }
    except Exception as error:
        logging.error("Unable to recompute model prediction for PDF report: %s", error)
        return jsonify({
            "status": "error",
            "message": "The match scenario could not be recomputed for the report."
        }), 500

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
    except ImportError as error:
        logging.error("PDF report dependency is unavailable: %s", error)
        return jsonify({"status": "error", "message": "PDF report generation is unavailable."}), 503

    current_score = target_runs - runs_left
    balls_bowled = 120 - balls_left
    overs_completed = balls_bowled // 6
    wickets_lost = 10 - wickets
    report_buffer = BytesIO()
    generated_at = datetime.now().astimezone()
    generated_label = generated_at.strftime("%B %d, %Y at %H:%M %Z")
    colors = {"navy": "#101a2d", "cyan": "#00c8e8", "blue": "#4b8cff", "muted": "#667085"}

    with PdfPages(report_buffer) as pdf:
        figure = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        figure.text(0.08, 0.95, "IPL WIN PREDICTOR", fontsize=20, weight="bold", color=colors["navy"])
        figure.text(
            0.08, 0.92,
            f"Match Scenario Analysis | {metrics['selected_model']} Pipeline",
            fontsize=11, color=colors["muted"]
        )
        figure.text(0.08, 0.89, "Generated " + generated_label, fontsize=9, color=colors["muted"])
        figure.text(0.08, 0.84, "MATCH DETAILS", fontsize=11, weight="bold", color=colors["navy"])
        details = (
            f"Chasing team: {prediction['batting_team']}    |    Defending team: {prediction['bowling_team']}\n"
            f"Venue: {summary['city']}    |    Target: {target_runs} runs\n"
            f"Predicted winner: {prediction['predicted_winner']}    |    Chase pressure: {summary['chase_pressure']}"
        )
        figure.text(0.08, 0.80, details, fontsize=10, color=colors["navy"], linespacing=1.8)
        figure.text(0.08, 0.70, "CURRENT MATCH SITUATION", fontsize=11, weight="bold", color=colors["navy"])
        situation = (
            f"Score: {current_score}/{wickets_lost}    |    Overs completed: {overs_completed}\n"
            f"Runs required: {runs_left}    |    Balls remaining: {balls_left}    |    Wickets in hand: {wickets}\n"
            f"Current run rate: {cur_run_rate:.2f}    |    Required run rate: {req_run_rate:.2f}"
        )
        figure.text(0.08, 0.66, situation, fontsize=10, color=colors["navy"], linespacing=1.8)
        figure.text(0.08, 0.56, "MODEL ESTIMATE", fontsize=11, weight="bold", color=colors["navy"])
        probability_axis = figure.add_axes([0.11, 0.45, 0.78, 0.08])
        probability_axis.barh(
            ["Chasing team", "Defending team"],
            [win_probability, loss_probability],
            color=[colors["cyan"], colors["blue"]]
        )
        probability_axis.set_xlim(0, 100)
        probability_axis.set_xlabel("Estimated win probability (%)")
        for spine in ("top", "right", "left"):
            probability_axis.spines[spine].set_visible(False)
        probability_axis.tick_params(axis="y", length=0)
        for index, value in enumerate((win_probability, loss_probability)):
            probability_axis.text(value + 1, index, f"{value:.2f}%", va="center", fontsize=9)
        figure.text(
            0.08, 0.38,
            "These are model estimates from user-provided second-innings match conditions, not live-feed data.",
            fontsize=9, color=colors["muted"], wrap=True
        )
        observations = (
            f"Required scoring pace: {runs_left / balls_left:.2f} runs per ball\n"
            f"Run-rate difference (CRR - RRR): {cur_run_rate - req_run_rate:+.2f} runs per over\n"
            f"Chasing team has {wickets} wickets remaining."
        )
        figure.text(0.08, 0.30, "CALCULATED OBSERVATIONS", fontsize=11, weight="bold", color=colors["navy"])
        figure.text(0.08, 0.26, observations, fontsize=10, color=colors["navy"], linespacing=1.8)
        figure.text(
            0.08, 0.08,
            "Model estimates the chasing team's win probability using current match conditions during the second innings.",
            fontsize=8, color=colors["muted"], wrap=True
        )
        pdf.savefig(figure, bbox_inches="tight")
        plt.close(figure)

        figure = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        figure.text(0.08, 0.95, "MODEL EVALUATION", fontsize=18, weight="bold", color=colors["navy"])
        figure.text(
            0.08, 0.91,
            f"Validation: {metrics['evaluation_method']}\n"
            f"Tuned CV ROC-AUC: {metrics['best_cv_roc_auc']:.5f} "
            f"({metrics['cross_validation_method']}, scoring={metrics['cross_validation_scoring']})\n"
            f"Training groups: {metrics['train_match_groups']:,}    |    Test groups: {metrics['test_match_groups']:,}\n"
            f"Test deliveries: {metrics['test_samples']:,}",
            fontsize=10, color=colors["navy"], linespacing=1.7
        )
        metric_names = ("Accuracy", "ROC-AUC", "Precision", "Recall", "F1-score")
        metric_values = [
            metrics["accuracy"], metrics["roc_auc"], metrics["precision"],
            metrics["recall"], metrics["f1_score"]
        ]
        metric_axis = figure.add_axes([0.12, 0.60, 0.76, 0.18])
        metric_axis.barh(metric_names, [value * 100 for value in metric_values], color=colors["cyan"])
        metric_axis.set_xlim(0, 100)
        metric_axis.set_xlabel("Score (%)")
        for spine in ("top", "right", "left"):
            metric_axis.spines[spine].set_visible(False)
        metric_axis.tick_params(axis="y", length=0)
        for index, value in enumerate(metric_values):
            metric_axis.text(value * 100 + 0.5, index, f"{value * 100:.2f}%", va="center", fontsize=9)
        confusion = metrics["confusion_matrix"]
        matrix_axis = figure.add_axes([0.22, 0.22, 0.56, 0.25])
        matrix_axis.imshow([
            [confusion["tn"], confusion["fp"]],
            [confusion["fn"], confusion["tp"]]
        ], cmap="Blues")
        matrix_axis.set_xticks([0, 1])
        matrix_axis.set_xticklabels(["Predicted loss", "Predicted win"])
        matrix_axis.set_yticks([0, 1])
        matrix_axis.set_yticklabels(["Actual loss", "Actual win"])
        matrix_axis.set_title("Held-out Test Confusion Matrix")
        for row, values in enumerate(((confusion["tn"], confusion["fp"]), (confusion["fn"], confusion["tp"]))):
            for column, value in enumerate(values):
                matrix_axis.text(column, row, f"{value:,}", ha="center", va="center", color=colors["navy"], weight="bold")
        figure.text(
            0.08, 0.08,
            "Match groups are reconstructed from contiguous source-order innings sequences because the dataset has no official match_id. "
            "Results therefore describe unseen reconstructed groups, not verified official-match holdout performance.",
            fontsize=8, color=colors["muted"], wrap=True
        )
        pdf.savefig(figure, bbox_inches="tight")
        plt.close(figure)

    report_buffer.seek(0)
    filename = "IPL_Match_Analysis_" + "_vs_".join(
        team.replace(" ", "_") for team in (
            prediction["batting_team"], prediction["bowling_team"]
        )
    ) + ".pdf"
    return send_file(
        report_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=filename
    )


@app.errorhandler(404)
def not_found(error):
    logging.warning("Requested route was not found: %s", error)
    return render_template(
        "index.html",
        teams=TEAMS,
        cities=CITIES,
        prediction=None,
        error="The requested page was not found.",
        form_data={}
    ), 404


@app.errorhandler(500)
def server_error(error):
    logging.error("Unhandled Flask request error: %s", error)
    return render_template(
        "index.html",
        teams=TEAMS,
        cities=CITIES,
        prediction=None,
        error="Internal server error encountered. Please check logs.",
        form_data={}
    ), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "False").lower() in ["true", "1"]
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
