import os
import sys
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_tuner import ModelTuner


if __name__ == "__main__":
    try:
        print("\n===== TEST MODEL TUNER: UNIT 5 =====")

        # 1. Ingestion
        print("\n[Step 1] Loading Ingestion...")
        ingestion = DataIngestion()
        train_path, test_path = ingestion.initiate_data_ingestion()

        # 2. Extract clean raw features
        print("\n[Step 2] Extracting clean raw train/test partitions...")
        transformation = DataTransformation()
        X_train, X_test, y_train, y_test = transformation.get_clean_data(
            train_path,
            test_path
        )
        preprocessor = transformation.get_data_transformer_object()

        # 3. Model Tuner
        print("\n[Step 3] Initiating Model Tuner on XGBoost...")
        tuner = ModelTuner()
        best_pipeline, best_params, metrics = tuner.initiate_model_tuning(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            model_name="XGBoost",
            preprocessor=preprocessor
        )

        # 4. Verify artifact existence
        required_artifacts = [
            os.path.join("artifacts", "model.pkl"),
            os.path.join("artifacts", "best_model_parameters.json"),
            os.path.join("artifacts", "evaluation_report.txt")
        ]

        print("\n===== ARTIFACT VERIFICATION =====")
        all_passed = True
        for artifact in required_artifacts:
            exists = os.path.exists(artifact) and os.path.getsize(artifact) > 0
            status = "FOUND" if exists else "MISSING"
            print(f"  - {artifact}: {status}")
            if not exists:
                all_passed = False

        if all_passed:
            print("\n[SUCCESS] test_model_tuner.py passed all verification checks!")
        else:
            print("\n[FAILURE] One or more required artifacts are missing.")
            sys.exit(1)

    except Exception as e:
        print(f"\n[ERROR] test_model_tuner failed: {e}")
        sys.exit(1)
