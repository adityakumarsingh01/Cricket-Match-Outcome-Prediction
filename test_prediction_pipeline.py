import os
import sys
import unittest
import numpy as np
import pandas as pd

from src.pipeline.predict_pipeline import CustomData, PredictPipeline, PredictionResult
from app import app, validate_prediction_input


class TestPredictionPipelineAndFlask(unittest.TestCase):
    """
    Unit 6 comprehensive verification test suite:
    Validates CustomData, PredictPipeline, model loading, raw inference,
    probability properties, domain sanity checks, and Flask routes.
    """

    @classmethod
    def setUpClass(cls):
        cls.pipeline = PredictPipeline()
        cls.client = app.test_client()

    def test_a_custom_data_creates_dataframe(self):
        """A. CustomData creates the correct DataFrame with exact columns and shapes."""
        data = CustomData(
            batting_team="Royal Challengers Bangalore",
            bowling_team="Chennai Super Kings",
            city="Bengaluru",
            runs_left=38,
            balls_left=24,
            wickets=6,
            target_runs=185,
            cur_run_rate=9.19,
            req_run_rate=9.50
        )
        df = data.to_dataframe()

        expected_columns = [
            "batting_team",
            "bowling_team",
            "city",
            "runs_left",
            "balls_left",
            "wickets",
            "target_runs",
            "cur_run_rate",
            "req_run_rate"
        ]

        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(df.shape, (1, 9))
        self.assertListEqual(list(df.columns), expected_columns)
        self.assertEqual(df["batting_team"].iloc[0], "Royal Challengers Bangalore")
        self.assertEqual(df["target_runs"].iloc[0], 185.0)
        print("Test A PASSED: CustomData creates exact DataFrame schema.")

    def test_b_saved_model_loads_successfully(self):
        """B. The saved model loads successfully from artifacts/model.pkl."""
        self.assertIsNotNone(self.pipeline.model)
        from sklearn.pipeline import Pipeline
        self.assertIsInstance(self.pipeline.model, Pipeline)
        print("Test B PASSED: artifacts/model.pkl loaded successfully as sklearn.pipeline.Pipeline.")

    def test_c_d_e_raw_input_prediction_and_probabilities(self):
        """C, D, E. Raw input is accepted, prediction generated, win/loss probabilities returned."""
        data = CustomData(
            batting_team="Royal Challengers Bangalore",
            bowling_team="Chennai Super Kings",
            city="Bengaluru",
            runs_left=38,
            balls_left=24,
            wickets=6,
            target_runs=185,
            cur_run_rate=9.19,
            req_run_rate=9.50
        )
        df = data.to_dataframe()
        result = self.pipeline.predict(df)

        self.assertIsInstance(result, PredictionResult)
        self.assertIn(result.predicted_class, [0, 1])
        self.assertIsInstance(result.win_probability, float)
        self.assertIsInstance(result.loss_probability, float)
        self.assertGreaterEqual(result.win_probability, 0.0)
        self.assertLessEqual(result.win_probability, 1.0)
        self.assertGreaterEqual(result.loss_probability, 0.0)
        self.assertLessEqual(result.loss_probability, 1.0)
        print(f"Test C, D, E PASSED: Output pred={result.predicted_class}, win_prob={result.win_probability:.4f}, loss_prob={result.loss_probability:.4f}")

    def test_f_probabilities_sum_to_one(self):
        """F. Win probability + loss probability equals approximately 1."""
        data = CustomData(
            batting_team="Mumbai Indians",
            bowling_team="Kolkata Knight Riders",
            city="Mumbai",
            runs_left=45,
            balls_left=30,
            wickets=7,
            target_runs=170,
            cur_run_rate=8.33,
            req_run_rate=9.00
        )
        result = self.pipeline.predict(data.to_dataframe())
        total_prob = result.win_probability + result.loss_probability
        self.assertAlmostEqual(total_prob, 1.0, places=5)
        print(f"Test F PASSED: Win ({result.win_probability:.4f}) + Loss ({result.loss_probability:.4f}) = {total_prob:.5f}")

    def test_g_high_probability_win_scenario(self):
        """G. High-probability win scenario behaves sensibly."""
        # 15 runs needed off 36 balls with 9 wickets in hand (CRR 9.0, RRR 2.5)
        data = CustomData(
            batting_team="Chennai Super Kings",
            bowling_team="Delhi Capitals",
            city="Chennai",
            runs_left=15,
            balls_left=36,
            wickets=9,
            target_runs=150,
            cur_run_rate=9.64,
            req_run_rate=2.50
        )
        result = self.pipeline.predict(data.to_dataframe())
        self.assertEqual(result.predicted_class, 1)
        self.assertGreater(result.win_probability, 0.90)
        print(f"Test G PASSED: High-win scenario predicted Class 1 (Win prob: {result.win_probability:.4%})")

    def test_h_high_probability_loss_scenario(self):
        """H. High-probability loss scenario behaves sensibly."""
        # 75 runs needed off 12 balls with 2 wickets in hand (RRR 37.5)
        data = CustomData(
            batting_team="Rajasthan Royals",
            bowling_team="Sunrisers Hyderabad",
            city="Hyderabad",
            runs_left=75,
            balls_left=12,
            wickets=2,
            target_runs=210,
            cur_run_rate=7.50,
            req_run_rate=37.50
        )
        result = self.pipeline.predict(data.to_dataframe())
        self.assertEqual(result.predicted_class, 0)
        self.assertGreater(result.loss_probability, 0.90)
        print(f"Test H PASSED: High-loss scenario predicted Class 0 (Loss prob: {result.loss_probability:.4%})")

    def test_i_invalid_form_inputs_rejected(self):
        """I. Invalid form inputs are rejected safely with clear messages."""
        # Identical teams
        invalid_same_teams = {
            "batting_team": "Chennai Super Kings",
            "bowling_team": "Chennai Super Kings",
            "city": "Chennai",
            "runs_left": "20",
            "balls_left": "20",
            "wickets": "5",
            "target_runs": "160",
            "cur_run_rate": "8.4",
            "req_run_rate": "6.0"
        }
        cleaned, err = validate_prediction_input(invalid_same_teams)
        self.assertIsNone(cleaned)
        self.assertIn("cannot be identical", err)

        # Negative runs left
        invalid_neg_runs = invalid_same_teams.copy()
        invalid_neg_runs["bowling_team"] = "Mumbai Indians"
        invalid_neg_runs["runs_left"] = "-5"
        cleaned, err = validate_prediction_input(invalid_neg_runs)
        self.assertIsNone(cleaned)
        self.assertIn("Runs Left must be greater than 0", err)

        # Invalid balls left (> 120)
        invalid_balls = invalid_same_teams.copy()
        invalid_balls["bowling_team"] = "Mumbai Indians"
        invalid_balls["balls_left"] = "130"
        cleaned, err = validate_prediction_input(invalid_balls)
        self.assertIsNone(cleaned)
        self.assertIn("between 1 and 120", err)
        print("Test I PASSED: Validation constraints properly caught and rejected invalid inputs.")

    def test_j_flask_get_home(self):
        """J. Flask GET / works."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"IPL Win Predictor", response.data)
        self.assertIn(b"Royal Challengers Bangalore", response.data)
        print("Test J PASSED: Flask GET / returned HTTP 200 with HTML form.")

    def test_k_flask_post_predict(self):
        """K. Flask POST /predict works."""
        payload = {
            "batting_team": "Royal Challengers Bangalore",
            "bowling_team": "Chennai Super Kings",
            "city": "Bengaluru",
            "runs_left": "38",
            "balls_left": "24",
            "wickets": "6",
            "target_runs": "185",
            "cur_run_rate": "9.19",
            "req_run_rate": "9.50"
        }
        response = self.client.post("/predict", data=payload)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Live Scenario Projection", response.data)
        self.assertIn(b"88.66", response.data)  # verified win prob in HTML
        print("Test K PASSED: Flask POST /predict returned HTTP 200 with prediction outcome.")

    def test_l_flask_get_health(self):
        """L. Flask GET /health works."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        json_data = response.get_json()
        self.assertEqual(json_data["status"], "healthy")
        print(f"Test L PASSED: Flask GET /health returned {json_data}")


if __name__ == "__main__":
    unittest.main()
