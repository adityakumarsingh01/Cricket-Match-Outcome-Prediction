import os
import json
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)

from src.pipeline.predict_pipeline import CustomData, PredictPipeline, PredictionResult
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from app import app, load_evaluation_data, validate_prediction_input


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

    def test_match_groups_reconstruct_from_ordered_innings(self):
        source = pd.DataFrame({
            "Index": [0, 1, 2, 3],
            "batting_team": ["Team A", "Team A", "Team B", "Team B"],
            "bowling_team": ["Team B", "Team B", "Team A", "Team A"],
            "target_runs": [180, 180, 170, 170],
            "result": [1, 1, 0, 0],
            "balls_left": [119, 118, 119, 118],
            "runs_left": [180, 179, 170, 168],
            "wickets": [10, 10, 10, 9]
        })

        groups = DataIngestion.reconstruct_match_groups(source)

        self.assertEqual(groups.tolist(), [0, 0, 1, 1])
        self.assertTrue(
            set(groups.iloc[:2]).isdisjoint(set(groups.iloc[2:]))
        )

        invalid_source = source.copy()
        invalid_source.loc[2, "balls_left"] = 70
        with self.assertRaisesRegex(ValueError, "119-balls-left"):
            DataIngestion.reconstruct_match_groups(invalid_source)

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
        self.assertAlmostEqual(result.win_probability + result.loss_probability, 1.0, places=6)
        self.assertEqual(
            result.predicted_class,
            1 if result.win_probability >= result.loss_probability else 0
        )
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

        valid_state = {
            "batting_team": "Mumbai Indians",
            "bowling_team": "Chennai Super Kings",
            "city": "Mumbai",
            "runs_left": "65",
            "balls_left": "30",
            "wickets": "6",
            "target_runs": "185",
            "cur_run_rate": "8",
            "req_run_rate": "13"
        }
        invalid_values = [
            ("runs_left", "NaN", "finite"),
            ("balls_left", "30.5", "whole number"),
            ("wickets", "6.5", "whole number"),
            ("runs_left", "200", "cannot exceed"),
            ("cur_run_rate", "7", "must match"),
            ("req_run_rate", "12", "must match")
        ]
        for field, value, expected_error in invalid_values:
            invalid_data = valid_state.copy()
            invalid_data[field] = value
            cleaned, err = validate_prediction_input(invalid_data)
            self.assertIsNone(cleaned, field)
            self.assertIn(expected_error, err, field)

        missing_field = valid_state.copy()
        missing_field.pop("balls_left")
        cleaned, err = validate_prediction_input(missing_field)
        self.assertIsNone(cleaned)
        self.assertIn("Balls Left", err)
        print("Test I PASSED: Validation constraints properly caught and rejected invalid inputs.")

    def test_match_metrics_and_prediction_for_mumbai_chennai(self):
        payload = {
            "batting_team": "Mumbai Indians",
            "bowling_team": "Chennai Super Kings",
            "city": "Mumbai",
            "target_runs": "185",
            "runs_left": "65",
            "balls_left": "30",
            "wickets": "6",
            "cur_run_rate": "8",
            "req_run_rate": "13"
        }
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 200)
        response_data = response.get_json()
        self.assertEqual(set(response_data), {"status", "prediction"})
        self.assertEqual(response_data["status"], "success")
        result = response_data["prediction"]
        self.assertEqual(
            set(result),
            {
                "predicted_class", "predicted_winner", "batting_team",
                "bowling_team", "win_probability", "loss_probability",
                "outcome_text", "match_summary"
            }
        )
        summary = result["match_summary"]

        self.assertEqual(summary["current_score"], 120)
        self.assertEqual(summary["overs_completed"], 15)
        self.assertEqual(summary["cur_run_rate"], 8.0)
        self.assertEqual(summary["req_run_rate"], 13.0)
        self.assertEqual(summary["wickets_lost"], 4)
        self.assertAlmostEqual(
            result["win_probability"] + result["loss_probability"], 100.0, places=2
        )
        self.assertEqual(
            result["predicted_winner"],
            payload["batting_team"]
            if result["win_probability"] >= result["loss_probability"]
            else payload["bowling_team"]
        )

    def test_text_report_uses_recomputed_prediction_and_grouped_metrics(self):
        prediction_response = self.client.post("/predict", json={
            "batting_team": "Mumbai Indians",
            "bowling_team": "Chennai Super Kings",
            "city": "Mumbai",
            "target_runs": "185",
            "runs_left": "65",
            "balls_left": "30",
            "wickets": "6",
            "cur_run_rate": "8",
            "req_run_rate": "13"
        })
        self.assertEqual(prediction_response.status_code, 200)

        report_response = self.client.post(
            "/report",
            json={"prediction": prediction_response.get_json()["prediction"]}
        )
        self.assertEqual(report_response.status_code, 200)
        self.assertEqual(report_response.mimetype, "text/plain")
        self.assertIn("charset=utf-8", report_response.headers["Content-Type"])
        self.assertIn(
            'attachment; filename=Cricket_Match_Prediction_Report.txt',
            report_response.headers["Content-Disposition"]
        )

        report_text = report_response.data.decode("utf-8")
        prediction = prediction_response.get_json()["prediction"]
        summary = prediction["match_summary"]
        self.assertTrue(report_text.startswith("                 __________________"))
        artwork = report_text.split("============================================================", 1)[0]
        self.assertTrue(artwork.isascii())
        self.assertIn("CRICKET MATCH PREDICTION REPORT", report_text)
        self.assertIn("Batting team:       Mumbai Indians", report_text)
        self.assertIn("Bowling team:       Chennai Super Kings", report_text)
        self.assertIn("City:               Mumbai", report_text)
        self.assertIn(f"Target runs:        {summary['target_runs']}", report_text)
        self.assertIn(f"Current score:      {summary['current_score']}/{summary['wickets_lost']}", report_text)
        self.assertIn(f"Overs completed:    {summary['overs_completed']}", report_text)
        self.assertIn(f"Wickets lost:       {summary['wickets_lost']}", report_text)
        self.assertIn(f"Runs remaining:     {summary['runs_left']}", report_text)
        self.assertIn(f"Balls remaining:    {summary['balls_left']}", report_text)
        self.assertIn(f"Wickets in hand:    {summary['wickets']}", report_text)
        self.assertIn(f"Current run rate:   {summary['cur_run_rate']:.2f}", report_text)
        self.assertIn(f"Required run rate:  {summary['req_run_rate']:.2f}", report_text)
        self.assertIn(f"Chase pressure:     {summary['chase_pressure']}", report_text)
        self.assertRegex(report_text, r"Generated: \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} .+ \(UTC[+-]\d{4}\)")
        self.assertIn(f"Predicted outcome:  {prediction['predicted_winner']} predicted to win", report_text)
        self.assertIn(f"Win probability:    {prediction['win_probability']:.2f}% (batting team)", report_text)
        self.assertIn(f"Loss probability:   {prediction['loss_probability']:.2f}% (batting team)", report_text)
        self.assertIn("MODEL EVALUATION", report_text)
        self.assertIn("Held-out test confusion matrix:", report_text)

        missing_prediction = self.client.post("/report", json={})
        self.assertEqual(missing_prediction.status_code, 400)

    def test_home_metrics_are_read_from_current_evaluation_artifacts(self):
        metrics, _, error = load_evaluation_data()
        self.assertIsNotNone(metrics)
        self.assertIsNone(error)
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(metrics["selected_model"].encode(), response.data)
        self.assertIn(f"{metrics['accuracy'] * 100:.2f}%".encode(), response.data)
        self.assertIn(f"{metrics['roc_auc'] * 100:.2f}%".encode(), response.data)
        self.assertIn(f"{metrics['best_cv_roc_auc'] * 100:.2f}%".encode(), response.data)
        self.assertIn(f"{metrics['precision'] * 100:.2f}%".encode(), response.data)
        self.assertIn(f"{metrics['recall'] * 100:.2f}%".encode(), response.data)
        self.assertIn(f"{metrics['f1_score'] * 100:.2f}%".encode(), response.data)
        self.assertNotIn(b"N/A", response.data)
        self.assertNotIn(b"Unavailable", response.data)

    def test_saved_evaluation_metrics_match_saved_model_predictions(self):
        X_train, X_test, y_train, y_test, _, _ = (
            DataTransformation().get_clean_data_with_groups(
                "data/processed/train.csv",
                "data/processed/test.csv"
            )
        )
        predictions = self.pipeline.model.predict(X_test)
        classes = list(self.pipeline.model.classes_)
        probabilities = self.pipeline.model.predict_proba(X_test)[:, classes.index(1)]
        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        metrics, _, error = load_evaluation_data()

        self.assertIsNone(error)
        self.assertEqual(len(y_test), metrics["test_samples"])
        self.assertEqual(
            matrix.tolist(),
            [
                [metrics["confusion_matrix"]["tn"], metrics["confusion_matrix"]["fp"]],
                [metrics["confusion_matrix"]["fn"], metrics["confusion_matrix"]["tp"]]
            ]
        )
        self.assertAlmostEqual(metrics["accuracy"], accuracy_score(y_test, predictions), places=12)
        self.assertAlmostEqual(metrics["roc_auc"], roc_auc_score(y_test, probabilities), places=12)
        self.assertAlmostEqual(metrics["precision"], precision_score(y_test, predictions), places=12)
        self.assertAlmostEqual(metrics["recall"], recall_score(y_test, predictions), places=12)
        self.assertAlmostEqual(metrics["f1_score"], f1_score(y_test, predictions), places=12)

    def test_missing_evaluation_artifact_has_actionable_message(self):
        with tempfile.TemporaryDirectory() as artifacts_dir:
            metrics, comparison, error = load_evaluation_data(artifacts_dir)

        self.assertIsNone(metrics)
        self.assertEqual(comparison, [])
        self.assertIn("Run train_pipeline.py", error)

    def test_evaluation_artifacts_reject_classifier_mismatch(self):
        source_dir = os.path.join(os.path.dirname(__file__), "artifacts")
        with open(os.path.join(source_dir, "evaluation_metrics.json"), encoding="utf-8") as file:
            metrics_artifact = json.load(file)
        with open(os.path.join(source_dir, "best_model_parameters.json"), encoding="utf-8") as file:
            parameters_artifact = json.load(file)
        metrics_artifact["selected_model"] = "XGBoost"
        parameters_artifact["selected_model"] = "XGBoost"

        with tempfile.TemporaryDirectory() as artifacts_dir:
            with open(
                os.path.join(artifacts_dir, "evaluation_metrics.json"),
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(metrics_artifact, file)
            with open(
                os.path.join(artifacts_dir, "best_model_parameters.json"),
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(parameters_artifact, file)
            joblib.dump(self.pipeline.model, os.path.join(artifacts_dir, "model.pkl"))
            metrics, _, error = load_evaluation_data(artifacts_dir)

        self.assertIsNone(metrics)
        self.assertIn("saved model and evaluation metadata do not match", error)

    def test_numeric_gaps_are_left_for_train_fitted_preprocessing(self):
        rows = []
        for group_index in range(10):
            target = 160 + group_index
            result = group_index % 2
            for delivery_index, (balls_left, runs_left, wickets) in enumerate(
                ((119, target, 10), (118, target - 1, 10))
            ):
                rows.append({
                    "Index": len(rows),
                    "batting_team": f"Team {group_index}",
                    "bowling_team": f"Opponent {group_index}",
                    "city": "Test City",
                    "target_runs": target,
                    "result": result,
                    "balls_left": balls_left,
                    "runs_left": runs_left,
                    "wickets": wickets,
                    "cur_run_rate": float(delivery_index),
                    "req_run_rate": None if group_index == 0 and delivery_index == 0 else 8.0
                })

        with tempfile.TemporaryDirectory() as work_dir:
            raw_path = os.path.join(work_dir, "raw.csv")
            processed_dir = os.path.join(work_dir, "processed")
            pd.DataFrame(rows).to_csv(raw_path, index=False)
            ingestion = DataIngestion()
            ingestion.raw_data_path = raw_path
            ingestion.processed_dir = processed_dir
            ingestion.train_data_path = os.path.join(processed_dir, "train.csv")
            ingestion.test_data_path = os.path.join(processed_dir, "test.csv")
            train_path, test_path = ingestion.initiate_data_ingestion()

            partitions = [pd.read_csv(train_path), pd.read_csv(test_path)]
            self.assertEqual(
                sum(partition["req_run_rate"].isna().sum() for partition in partitions),
                1
            )
            X_train, X_test, _, _, _, _ = DataTransformation().get_clean_data_with_groups(
                train_path,
                test_path
            )
            preprocessor = DataTransformation().get_data_transformer_object()
            transformed_train = preprocessor.fit_transform(X_train)
            transformed_test = preprocessor.transform(X_test)

        self.assertTrue(np.isfinite(transformed_train).all())
        self.assertTrue(np.isfinite(transformed_test).all())

    def test_additional_match_states_are_accepted(self):
        scenarios = [
            {
                "batting_team": "Royal Challengers Bangalore",
                "bowling_team": "Rajasthan Royals",
                "city": "Bengaluru",
                "target_runs": "190",
                "runs_left": "70",
                "balls_left": "42",
                "wickets": "5",
                "cur_run_rate": "9.23",
                "req_run_rate": "10"
            },
            {
                "batting_team": "Chennai Super Kings",
                "bowling_team": "Delhi Capitals",
                "city": "Chennai",
                "target_runs": "150",
                "runs_left": "15",
                "balls_left": "36",
                "wickets": "9",
                "cur_run_rate": "9.64",
                "req_run_rate": "2.5"
            }
        ]
        for payload in scenarios:
            response = self.client.post("/predict", json=payload)
            self.assertEqual(response.status_code, 200, response.get_json())

    def test_j_flask_get_home(self):
        """J. Flask GET / works."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"IPL Win Predictor", response.data)
        self.assertIn(b"Royal Challengers Bangalore", response.data)
        self.assertIn(b"MATCH SCENARIO ANALYSIS", response.data)
        self.assertIn(b"let mode = 'dark';", response.data)
        self.assertIn(b'aria-label="Switch theme. Current theme: Dark."', response.data)
        self.assertNotIn(b"88.66", response.data)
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
        expected = self.pipeline.predict(CustomData(
            batting_team=payload["batting_team"],
            bowling_team=payload["bowling_team"],
            city=payload["city"],
            runs_left=38,
            balls_left=24,
            wickets=6,
            target_runs=185,
            cur_run_rate=9.19,
            req_run_rate=9.50
        ).to_dataframe())
        response = self.client.post("/predict", data=payload)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"MATCH SCENARIO ANALYSIS", response.data)
        self.assertNotIn(b"Live Scenario Projection", response.data)
        self.assertIn(f"{expected.win_probability * 100:.2f}".encode(), response.data)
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
