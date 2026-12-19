import os
import sys
import pickle
import pandas as pd

from src.logger import logging
from src.exception import CustomException
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_comparison import ModelComparison
from src.components.model_tuner import ModelTuner


class TrainPipeline:
    """
    End-to-end training pipeline for Unit 5:
    1. Data Ingestion
    2. Data Preprocessing Setup (Leak-free ColumnTransformer)
    3. 5-Fold Stratified Cross-Validation Model Comparison
    4. Best Model Selection
    5. Hyperparameter Tuning via GridSearchCV
    6. Final Test Dataset Evaluation
    7. Model Pipeline Serialization & Verification
    """

    def __init__(self):
        self.artifacts_dir = os.path.join("artifacts")
        os.makedirs(self.artifacts_dir, exist_ok=True)

    def run_pipeline(self):
        try:
            print("\n" + "#" * 75)
            print("CRICKET MATCH OUTCOME PREDICTION: UNIT 5 COMPLETE TRAINING PIPELINE")
            print("#" * 75)

            # ==================================================================
            # STEP 1: DATA INGESTION
            # ==================================================================
            print("\n" + "=" * 75)
            print("STEP 1: REUSING EXISTING DATA INGESTION PIPELINE")
            print("=" * 75)
            logging.info("Initiating Step 1: Data Ingestion")
            ingestion = DataIngestion()
            train_path, test_path = ingestion.initiate_data_ingestion()
            print(f"Ingestion completed.")
            print(f"  - Training dataset path : {train_path}")
            print(f"  - Testing dataset path  : {test_path}")

            # ==================================================================
            # STEP 2: DATA PREPARATION (LEAK-FREE SETUP)
            # ==================================================================
            print("\n" + "=" * 75)
            print("STEP 2: PREPARING RAW DATA & TRANSFORMATION PIPELINE OBJECT")
            print("=" * 75)
            logging.info("Initiating Step 2: Extracting clean raw data & ColumnTransformer")
            transformation = DataTransformation()
            (
                X_train,
                X_test,
                y_train,
                y_test,
                groups_train,
                groups_test
            ) = transformation.get_clean_data_with_groups(train_path, test_path)
            if not set(groups_train).isdisjoint(set(groups_test)):
                raise ValueError(
                    "Reconstructed match groups overlap between train and test."
                )
            preprocessor = transformation.get_data_transformer_object()
            print(f"Clean raw training set shape : {X_train.shape}")
            print(f"Clean raw test set shape     : {X_test.shape}")
            print(
                f"Match groups (train/test)    : "
                f"{groups_train.nunique()} / {groups_test.nunique()}"
            )
            print("Preprocessing architecture   : ColumnTransformer (median SimpleImputer +")
            print("                               StandardScaler for numeric features,")
            print("                               most_frequent SimpleImputer +")
            print("                               OneHotEncoder for categorical features)")

            # ==================================================================
            # STEP 3: 5-FOLD STRATIFIED CROSS-VALIDATION MODEL COMPARISON
            # ==================================================================
            print("\n" + "=" * 75)
            print("STEP 3: 5-FOLD STRATIFIED CROSS-VALIDATION MODEL COMPARISON")
            print("=" * 75)
            logging.info("Initiating Step 3: Model comparison across candidates")
            comparison = ModelComparison()
            results_df = comparison.compare_models(
                X_train=X_train,
                y_train=y_train,
                groups=groups_train,
                preprocessor=preprocessor
            )

            # Automatically select the best model based on Mean ROC-AUC
            best_model_name = results_df.iloc[0]["Model"]
            best_model_score = results_df.iloc[0]["Mean ROC-AUC"]
            logging.info(
                f"Best model selected automatically: {best_model_name} "
                f"with Mean ROC-AUC: {best_model_score:.5f}"
            )
            print(f"\n>>> AUTOMATIC SELECTION: Highest Mean CV ROC-AUC is '{best_model_name}' ({best_model_score:.5f})")

            # ==================================================================
            # STEP 4, 5, 6: HYPERPARAMETER TUNING, TEST EVALUATION, SERIALIZATION
            # ==================================================================
            print("\n" + "=" * 75)
            print("STEP 4, 5, 6: HYPERPARAMETER TUNING, EVALUATION & SAVING FINAL PIPELINE")
            print("=" * 75)
            logging.info(f"Initiating Model Tuning on best model: {best_model_name}")
            tuner = ModelTuner()
            best_pipeline, best_params, metrics = tuner.initiate_model_tuning(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                groups_train=groups_train,
                groups_test=groups_test,
                model_name=best_model_name,
                preprocessor=preprocessor
            )

            # ==================================================================
            # STEP 7: MULTI-SCENARIO RAW INFERENCE VERIFICATION
            # ==================================================================
            print("\n" + "=" * 75)
            print("STEP 7: COMPREHENSIVE SANITY CHECKS ON SERIALIZED PIPELINE")
            print("=" * 75)
            self._verify_scenarios(tuner.model_path)

            print("\n" + "#" * 75)
            print("UNIT 5 EXECUTION COMPLETED SUCCESSFULLY!")
            print("#" * 75)
            return {
                "comparison_results": results_df,
                "best_model_name": best_model_name,
                "best_params": best_params,
                "test_metrics": metrics
            }

        except Exception as e:
            logging.error(f"Error executing TrainPipeline: {e}")
            raise CustomException(e, sys)

    def _verify_scenarios(self, model_path):
        """
        Tests the reloaded complete pipeline on realistic chase scenarios
        (likely win vs likely loss) using pure raw input DataFrames.
        """
        with open(model_path, "rb") as f:
            pipeline = pickle.load(f)

        scenarios = [
            {
                "description": "High Probability of Win (20 runs needed off 30 balls, 8 wickets in hand)",
                "data": {
                    "batting_team": "Chennai Super Kings",
                    "bowling_team": "Mumbai Indians",
                    "city": "Mumbai",
                    "runs_left": 20,
                    "balls_left": 30,
                    "wickets": 8,
                    "target_runs": 160,
                    "cur_run_rate": 9.33,
                    "req_run_rate": 4.00
                }
            },
            {
                "description": "High Probability of Loss (75 runs needed off 12 balls, 2 wickets in hand)",
                "data": {
                    "batting_team": "Royal Challengers Bangalore",
                    "bowling_team": "Kolkata Knight Riders",
                    "city": "Bengaluru",
                    "runs_left": 75,
                    "balls_left": 12,
                    "wickets": 2,
                    "target_runs": 210,
                    "cur_run_rate": 7.50,
                    "req_run_rate": 37.50
                }
            }
        ]

        for s in scenarios:
            df = pd.DataFrame([s["data"]])
            pred = pipeline.predict(df)[0]
            proba = pipeline.predict_proba(df)[0]
            print(f"\nScenario: {s['description']}")
            print(f"  Outcome: {'WIN (1)' if pred == 1 else 'LOSS (0)'}")
            print(f"  Win Probability : {proba[1]:.4%}")
            print(f"  Loss Probability: {proba[0]:.4%}")


if __name__ == "__main__":
    try:
        pipeline = TrainPipeline()
        pipeline.run_pipeline()
    except Exception as e:
        print(f"\nPipeline failed with exception: {e}")
        sys.exit(1)
