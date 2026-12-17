import os
import sys
from flask import Flask, render_template, request, jsonify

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
        except ValueError:
            return None, "All numerical fields must contain valid numeric digits."

        # Domain constraint checks
        if runs_left <= 0:
            return None, "Runs Left must be greater than 0 for an active run chase."

        if balls_left < 1 or balls_left > 120:
            return None, "Balls Left must be between 1 and 120 (a maximum 20-over innings)."

        if wickets < 0 or wickets > 10:
            return None, "Wickets remaining in hand must be between 0 and 10."

        if target_runs <= 0:
            return None, "Target Runs must be a positive integer greater than 0."

        if cur_run_rate < 0:
            return None, "Current Run Rate cannot be negative."

        if req_run_rate < 0:
            return None, "Required Run Rate cannot be negative."

        cleaned_data = {
            "batting_team": batting_team,
            "bowling_team": bowling_team,
            "city": city,
            "runs_left": runs_left,
            "balls_left": balls_left,
            "wickets": wickets,
            "target_runs": target_runs,
            "cur_run_rate": cur_run_rate,
            "req_run_rate": req_run_rate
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

        current_score = max(0, target_runs - runs_left)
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
                "wickets": wickets,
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
    return jsonify({
        "status": "healthy",
        "service": "Cricket Match Outcome Prediction API",
        "model": "XGBoost Pipeline",
        "version": "1.0.0"
    }), 200


@app.errorhandler(404)
def not_found(e):
    return render_template(
        "index.html",
        teams=TEAMS,
        cities=CITIES,
        prediction=None,
        error="The requested page was not found.",
        form_data={}
    ), 404


@app.errorhandler(500)
def server_error(e):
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
