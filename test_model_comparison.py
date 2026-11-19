import sys
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_comparison import ModelComparison


if __name__ == "__main__":
    try:
        print("\n===== DATA INGESTION =====")
        ingestion = DataIngestion()
        train_path, test_path = ingestion.initiate_data_ingestion()

        print("\n===== DATA EXTRACTION (RAW FEATURES FOR LEAK-FREE PIPELINE) =====")
        transformation = DataTransformation()
        X_train, X_test, y_train, y_test = transformation.get_clean_data(
            train_path,
            test_path
        )
        preprocessor = transformation.get_data_transformer_object()

        print("\n===== MODEL COMPARISON =====")
        comparison = ModelComparison()
        results = comparison.compare_models(
            X_train=X_train,
            y_train=y_train,
            preprocessor=preprocessor
        )

        print("\n===== FINAL MODEL RANKING SUMMARY =====")
        print(
            results[
                ["Model", "Mean ROC-AUC", "Standard Deviation"]
            ].to_string()
        )

    except Exception as e:
        print(f"Error executing test_model_comparison: {e}")
        sys.exit(1)
