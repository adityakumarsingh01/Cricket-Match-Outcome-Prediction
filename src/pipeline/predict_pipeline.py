import os
import sys
import math
import pandas as pd
import joblib

from src.logger import logging
from src.exception import CustomException


class PredictionResult:
    """
    Structured prediction container that supports both tuple unpacking:
        pred_class, win_prob, loss_prob = result
    and object/dict access:
        result.predicted_class, result['win_probability'], etc.
    """

    def __init__(self, predicted_class: int, win_probability: float, loss_probability: float):
        self.predicted_class = int(predicted_class)
        self.win_probability = float(win_probability)
        self.loss_probability = float(loss_probability)
        self.outcome = "Batting team wins" if self.predicted_class == 1 else "Batting team loses"

    def __iter__(self):
        return iter((self.predicted_class, self.win_probability, self.loss_probability))

    def __getitem__(self, item):
        data = {
            "predicted_class": self.predicted_class,
            "win_probability": self.win_probability,
            "loss_probability": self.loss_probability,
            "outcome": self.outcome
        }
        return data[item]

    def to_dict(self):
        return {
            "predicted_class": self.predicted_class,
            "win_probability": self.win_probability,
            "loss_probability": self.loss_probability,
            "outcome": self.outcome
        }

    def __repr__(self):
        return (
            f"PredictionResult(predicted_class={self.predicted_class}, "
            f"win_probability={self.win_probability:.4f}, "
            f"loss_probability={self.loss_probability:.4f}, "
            f"outcome='{self.outcome}')"
        )


class CustomData:
    """
    Responsible for mapping and packaging the nine raw cricket match features
    into a pandas DataFrame with the exact column ordering expected by the trained pipeline.
    """

    def __init__(
        self,
        batting_team: str,
        bowling_team: str,
        city: str,
        runs_left: int,
        balls_left: int,
        wickets: int,
        target_runs: int,
        cur_run_rate: float,
        req_run_rate: float
    ):
        self.batting_team = batting_team
        self.bowling_team = bowling_team
        self.city = city
        self.runs_left = runs_left
        self.balls_left = balls_left
        self.wickets = wickets
        self.target_runs = target_runs
        self.cur_run_rate = cur_run_rate
        self.req_run_rate = req_run_rate

    def to_dataframe(self) -> pd.DataFrame:
        """
        Converts input attributes into a single-row DataFrame matching the model's schema.
        """
        try:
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

            df = pd.DataFrame(custom_data_input_dict)
            logging.info("CustomData successfully converted to DataFrame")
            return df

        except Exception as e:
            logging.error("Exception occurred in CustomData.to_dataframe()")
            raise CustomException(e, sys)

    def get_data_as_data_frame(self) -> pd.DataFrame:
        """Alias for to_dataframe for interface compatibility."""
        return self.to_dataframe()


class PredictPipeline:
    """
    Encapsulates inference against the serialized end-to-end pipeline (artifacts/model.pkl).
    Loads the pipeline via joblib, accepts a raw 9-feature DataFrame, and generates predictions.
    """

    def __init__(self, model_path: str = None):
        try:
            if model_path is None:
                # Resolve relative to project root
                base_dir = os.path.abspath(
                    os.path.join(os.path.dirname(__file__), "..", "..")
                )
                self.model_path = os.path.join(base_dir, "artifacts", "model.pkl")
            else:
                self.model_path = model_path

            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model artifact not found at {self.model_path}")

            logging.info(f"Loading trained pipeline from: {self.model_path}")
            self.model = joblib.load(self.model_path)
            logging.info("Trained pipeline successfully loaded into memory")

        except Exception as e:
            logging.error(f"Error loading model in PredictPipeline: {e}")
            raise CustomException(e, sys)

    def predict(self, features: pd.DataFrame) -> PredictionResult:
        """
        Generates predictions and class probabilities for the provided raw input DataFrame.

        Parameters:
            features (pd.DataFrame): 9-column DataFrame of raw match features.

        Returns:
            PredictionResult: Container yielding (predicted_class, win_prob, loss_prob).
        """
        try:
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

            missing_cols = [c for c in expected_columns if c not in features.columns]
            if missing_cols:
                raise ValueError(f"Features DataFrame missing required columns: {missing_cols}")

            # Re-order columns strictly as expected by the pipeline
            ordered_features = features[expected_columns].copy()

            logging.info("Executing pipeline prediction on raw feature DataFrame")
            raw_pred = self.model.predict(ordered_features)
            raw_proba = self.model.predict_proba(ordered_features)

            predicted_class = int(raw_pred[0])
            classes = [int(label) for label in self.model.classes_]
            if 0 not in classes or 1 not in classes:
                raise ValueError(f"Model classes must include 0 and 1; received {classes}.")

            class_probabilities = raw_proba[0]
            if len(class_probabilities) != len(classes):
                raise ValueError("Model probability output does not match its class labels.")

            probability_by_class = {
                label: float(class_probabilities[index])
                for index, label in enumerate(classes)
            }
            loss_probability = probability_by_class[0]
            win_probability = probability_by_class[1]

            if not all(
                math.isfinite(probability) and 0.0 <= probability <= 1.0
                for probability in probability_by_class.values()
            ):
                raise ValueError("Model returned invalid class probabilities.")

            if not math.isclose(
                loss_probability + win_probability, 1.0, abs_tol=1e-6
            ):
                raise ValueError("Model class probabilities do not sum to 1.")

            most_likely_class = max(
                probability_by_class, key=probability_by_class.get
            )
            if predicted_class != most_likely_class:
                raise ValueError(
                    "Model class prediction does not match its highest class probability."
                )

            logging.info(
                f"Prediction complete. Class: {predicted_class}, "
                f"Win Prob: {win_probability:.4f}, Loss Prob: {loss_probability:.4f}"
            )

            return PredictionResult(
                predicted_class=predicted_class,
                win_probability=win_probability,
                loss_probability=loss_probability
            )

        except Exception as e:
            logging.error(f"Exception during prediction execution: {e}")
            raise CustomException(e, sys)
