import os
import sys
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.logger import logging
from src.exception import CustomException
from src.components.data_transformation import DataTransformation


class ModelComparison:
    """
    Compares baseline candidate models (Logistic Regression, Random Forest, XGBoost)
    using 5-fold stratified, match-grouped cross-validation with strict fold-level preprocessing
    encapsulation inside an sklearn Pipeline to prevent data leakage.
    """

    def __init__(self):
        self.cv = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=42
        )
        self.artifacts_dir = os.path.join("artifacts")
        os.makedirs(self.artifacts_dir, exist_ok=True)
        self.comparison_csv_path = os.path.join(
            self.artifacts_dir,
            "model_comparison.csv"
        )

    def compare_models(self, X_train, y_train, groups, preprocessor=None):
        """
        Runs 5-fold grouped cross-validation on Logistic Regression, Random Forest, and XGBoost.
        Embeds ColumnTransformer preprocessing inside the Pipeline for each fold.
        """
        try:
            if groups is None or len(groups) != len(X_train):
                raise ValueError(
                    "One reconstructed match-group identifier is required for every training row."
                )

            logging.info("Starting 5-fold match-grouped model comparison (Unit 5)")

            # Retrieve unfitted ColumnTransformer if not passed
            if preprocessor is None:
                transformer = DataTransformation()
                preprocessor = transformer.get_data_transformer_object()

            models = {
                "Logistic Regression": LogisticRegression(
                    max_iter=1000,
                    random_state=42
                ),
                "Random Forest": RandomForestClassifier(
                    n_estimators=200,
                    max_depth=15,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1
                ),
                "XGBoost": XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1
                )
            }

            results = []

            print("\n" + "=" * 70)
            print("UNIT 5: FIVE-FOLD STRATIFIED GROUP CROSS-VALIDATION MODEL COMPARISON")
            print("=" * 70)
            print("DATA LEAKAGE PREVENTION: ColumnTransformer preprocessing is")
            print("encapsulated in an sklearn Pipeline and fitted solely on each")
            print("fold's training partition (SimpleImputer, StandardScaler, OneHotEncoder).")
            print("=" * 70)

            for model_name, model in models.items():
                logging.info(f"Cross-validating pipeline for: {model_name}")
                print(f"\nEvaluating: {model_name}...")

                # Embed preprocessor and estimator into an end-to-end Pipeline
                pipeline = Pipeline(
                    steps=[
                        ("preprocessor", preprocessor),
                        ("model", model)
                    ]
                )

                # Keep every reconstructed match group inside one validation fold.
                scores = cross_val_score(
                    pipeline,
                    X_train,
                    y_train,
                    cv=self.cv,
                    scoring="roc_auc",
                    groups=groups,
                    n_jobs=1
                )

                mean_auc = float(scores.mean())
                std_auc = float(scores.std())

                results.append({
                    "Model": model_name,
                    "Mean ROC-AUC": round(mean_auc, 5),
                    "Standard Deviation": round(std_auc, 5),
                    "Fold 1": round(float(scores[0]), 5),
                    "Fold 2": round(float(scores[1]), 5),
                    "Fold 3": round(float(scores[2]), 5),
                    "Fold 4": round(float(scores[3]), 5),
                    "Fold 5": round(float(scores[4]), 5)
                })

                print(f"  Fold ROC-AUC: {[round(s, 5) for s in scores]}")
                print(f"  Mean ROC-AUC: {mean_auc:.5f} (+/- {std_auc:.5f})")

            results_df = pd.DataFrame(results)
            results_df = results_df.sort_values(
                by="Mean ROC-AUC",
                ascending=False
            ).reset_index(drop=True)
            results_df.index = results_df.index + 1
            results_df.index.name = "Rank"

            # Save comparison results to CSV
            results_df.to_csv(self.comparison_csv_path)
            logging.info(f"Model comparison results saved to: {self.comparison_csv_path}")

            print("\n" + "=" * 70)
            print("FINAL MODEL RANKING (5-Fold CV ROC-AUC)")
            print("=" * 70)
            print(results_df[["Model", "Mean ROC-AUC", "Standard Deviation"]].to_string())
            print("=" * 70)

            print("\nLIMITATION & METHODOLOGY NOTE:")
            print("The dataset lacks an explicit match_id column. While fold-level")
            print("pipeline preprocessing eliminates statistical feature leakage,")
            print("Groups reconstructed from ordered innings rows remain intact in each")
            print("fold. The source has no official match_id, so group reconstruction")
            print("is validated against the dataset's team, target, result, and state sequence.")
            print("=" * 70 + "\n")

            logging.info("Model comparison completed successfully")
            return results_df

        except Exception as e:
            logging.error("Exception occurred during model comparison")
            raise CustomException(e, sys)
