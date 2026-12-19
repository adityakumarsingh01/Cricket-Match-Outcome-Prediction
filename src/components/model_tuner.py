import os
import sys
import json
import pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from xgboost import XGBClassifier

from src.logger import logging
from src.exception import CustomException
from src.components.data_transformation import DataTransformation


class ModelTuner:
    """
    Performs hyperparameter tuning via GridSearchCV on the best performing model
    using an end-to-end Pipeline (ColumnTransformer + Classifier) to prevent
    data leakage across CV folds. Evaluates on the untouched test dataset and
    serializes the final pipeline to artifacts/model.pkl.
    """

    def __init__(self):
        self.artifacts_dir = os.path.join("artifacts")
        os.makedirs(self.artifacts_dir, exist_ok=True)

        self.model_path = os.path.join(self.artifacts_dir, "model.pkl")
        self.best_params_path = os.path.join(
            self.artifacts_dir,
            "best_model_parameters.json"
        )
        self.evaluation_report_path = os.path.join(
            self.artifacts_dir,
            "evaluation_report.txt"
        )
        self.metrics_json_path = os.path.join(
            self.artifacts_dir,
            "evaluation_metrics.json"
        )

        self.cv = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=42
        )

    def tune_model(
        self,
        X_train,
        y_train,
        groups,
        model_name="XGBoost",
        preprocessor=None
    ):
        """
        Tunes the selected model using GridSearchCV embedded within an sklearn Pipeline.
        Keeps reconstructed match groups intact and re-fits preprocessing inside each fold.
        """
        try:
            if groups is None or len(groups) != len(X_train):
                raise ValueError(
                    "One reconstructed match-group identifier is required for every training row."
                )

            logging.info(f"Hyperparameter tuning started for best model: {model_name}")

            if preprocessor is None:
                transformer = DataTransformation()
                preprocessor = transformer.get_data_transformer_object()

            if model_name == "XGBoost":
                base_model = XGBClassifier(
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1
                )
                param_grid = {
                    "model__n_estimators": [100, 200],
                    "model__max_depth": [3, 5],
                    "model__learning_rate": [0.05, 0.1],
                    "model__subsample": [0.8],
                    "model__colsample_bytree": [0.8]
                }
            elif model_name == "Random Forest":
                base_model = RandomForestClassifier(
                    random_state=42,
                    n_jobs=-1
                )
                param_grid = {
                    "model__n_estimators": [100, 200],
                    "model__max_depth": [10, 15],
                    "model__min_samples_split": [2, 5]
                }
            elif model_name == "Logistic Regression":
                base_model = LogisticRegression(
                    max_iter=1000,
                    random_state=42
                )
                param_grid = {
                    "model__C": [0.01, 0.1, 1.0, 10.0]
                }
            else:
                raise ValueError(f"Unsupported model name for tuning: {model_name}")

            # Assemble full pipeline (leak-free)
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", base_model)
                ]
            )

            print("\n" + "=" * 70)
            print(f"UNIT 5: HYPERPARAMETER TUNING VIA GRIDSEARCHCV ({model_name})")
            print("=" * 70)
            print(f"Total parameter combinations: {np.prod([len(v) for v in param_grid.values()])}")
            print(
                "Cross-Validation: 5-Fold StratifiedGroupKFold "
                "(scoring='roc_auc', refit=True)"
            )
            print("=" * 70)

            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                cv=self.cv,
                scoring="roc_auc",
                refit=True,
                n_jobs=1,
                verbose=1
            )

            logging.info("Fitting GridSearchCV on training dataset...")
            grid_search.fit(X_train, y_train, groups=groups)

            best_pipeline = grid_search.best_estimator_
            best_cv_score = float(grid_search.best_score_)
            best_params = grid_search.best_params_

            # Format clean parameter dict (strip 'model__' prefix)
            clean_params = {
                k.replace("model__", ""): v
                for k, v in best_params.items()
            }

            logging.info(f"Hyperparameter tuning completed. Best CV ROC-AUC: {best_cv_score:.5f}")
            logging.info(f"Best hyperparameters: {clean_params}")

            print("\n===== BEST HYPERPARAMETERS =====")
            for param, val in clean_params.items():
                print(f"  - {param}: {val}")

            print("\n===== BEST CROSS-VALIDATION ROC-AUC =====")
            print(f"  {best_cv_score:.5f}")

            # Save best parameters to JSON
            params_to_save = {
                "selected_model": model_name,
                "best_cv_roc_auc": round(best_cv_score, 5),
                "cross_validation_method": "5-fold StratifiedGroupKFold",
                "cross_validation_scoring": "roc_auc",
                "best_hyperparameters": clean_params,
                "pipeline_grid_params": best_params
            }

            with open(self.best_params_path, "w") as f:
                json.dump(params_to_save, f, indent=4)

            logging.info(f"Best model parameters saved to: {self.best_params_path}")

            return best_pipeline, clean_params, best_cv_score

        except Exception as e:
            logging.error("Exception occurred during hyperparameter tuning")
            raise CustomException(e, sys)

    def evaluate_test(
        self,
        pipeline,
        X_test,
        y_test,
        best_cv_score=None,
        train_match_group_count=None,
        test_groups=None
    ):
        """
        Evaluates the refitted pipeline on the untouched test set.
        Computes Accuracy, ROC-AUC, Precision, Recall, F1, Confusion Matrix,
        and Classification Report.
        """
        try:
            if test_groups is None or len(test_groups) != len(X_test):
                raise ValueError(
                    "One reconstructed match-group identifier is required for every test row."
                )

            test_match_group_count = int(pd.Series(test_groups).nunique())
            logging.info(
                "Starting final evaluation on the match-group-disjoint test partition"
            )

            classes = list(pipeline.classes_)
            if 0 not in classes or 1 not in classes:
                raise ValueError(
                    f"Model classes must include 0 and 1; received {classes}."
                )
            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test)[:, classes.index(1)]

            acc = float(accuracy_score(y_test, y_pred))
            auc = float(roc_auc_score(y_test, y_proba))
            prec = float(precision_score(y_test, y_pred))
            rec = float(recall_score(y_test, y_pred))
            f1 = float(f1_score(y_test, y_pred))

            cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()

            cls_report_str = classification_report(
                y_test,
                y_pred,
                target_names=["Loss (0)", "Win (1)"],
                digits=5
            )
            cls_report_dict = classification_report(
                y_test,
                y_pred,
                target_names=["Loss (0)", "Win (1)"],
                output_dict=True
            )

            print("\n" + "=" * 70)
            print("UNIT 5: FINAL TEST DATASET EVALUATION")
            print("=" * 70)
            print(f"Accuracy  : {acc:.5f}")
            print(f"ROC-AUC   : {auc:.5f}")
            print(f"Precision : {prec:.5f}")
            print(f"Recall    : {rec:.5f}")
            print(f"F1-Score  : {f1:.5f}")
            print("\nConfusion Matrix:")
            print(f"  [[TN={tn}, FP={fp}],")
            print(f"   [FN={fn}, TP={tp}]]")
            print("\nClassification Report:\n")
            print(cls_report_str)

            if best_cv_score is not None:
                diff = auc - best_cv_score
                print("=" * 70)
                print("CROSS-VALIDATION VS TEST ROC-AUC COMPARISON")
                print("=" * 70)
                print(f"Best 5-Fold CV ROC-AUC : {best_cv_score:.5f}")
                print(f"Final Test ROC-AUC     : {auc:.5f}")
                print(f"Absolute Difference    : {diff:+.5f}")
                if abs(diff) < 0.01:
                    print("Status: Model generalizes exceptionally well without significant overfitting.")
                print("=" * 70)

            # Build comprehensive text evaluation report
            diff_str = (
                f"{auc - best_cv_score:+.5f}"
                if best_cv_score is not None
                else "Not recorded"
            )
            cv_score_str = (
                f"{best_cv_score:.5f}"
                if best_cv_score is not None
                else "Not recorded"
            )
            classifier_names = {
                "LogisticRegression": "Logistic Regression",
                "RandomForestClassifier": "Random Forest",
                "XGBClassifier": "XGBoost"
            }
            selected_model = classifier_names.get(
                type(pipeline.named_steps["model"]).__name__,
                type(pipeline.named_steps["model"]).__name__
            )
            report_content = (
                "======================================================================\n"
                "CRICKET MATCH OUTCOME PREDICTION: UNIT 5 FINAL EVALUATION REPORT\n"
                "======================================================================\n\n"
                f"Selected Classifier: {selected_model}\n"
                f"Evaluation Target: 'result' (0 = Loss, 1 = Win)\n"
                f"Test Dataset Samples: {len(y_test):,}\n\n"
                "--- CROSS-VALIDATION VS TEST PERFORMANCE ---\n"
                f"Tuned 5-Fold Grouped CV ROC-AUC : {cv_score_str}\n"
                f"Held-out Test ROC-AUC           : {auc:.5f}\n"
                f"ROC-AUC Difference              : {diff_str}\n\n"
                "Cross-validation scoring: ROC-AUC\n"
                "Validation Method: 5-fold StratifiedGroupKFold on training groups\n"
                "Test Match Groups: "
                f"{test_match_group_count:,} (held out from model fitting and CV)\n\n"
                "--- FINAL TEST METRICS ---\n"
                f"Accuracy               : {acc:.5f}\n"
                f"ROC-AUC                : {auc:.5f}\n"
                f"Precision              : {prec:.5f}\n"
                f"Recall                 : {rec:.5f}\n"
                f"F1-Score               : {f1:.5f}\n\n"
                "--- CONFUSION MATRIX ---\n"
                f"True Negatives (TN)    : {tn}\n"
                f"False Positives (FP)   : {fp}\n"
                f"False Negatives (FN)   : {fn}\n"
                f"True Positives (TP)    : {tp}\n\n"
                "--- DETAILED CLASSIFICATION REPORT ---\n"
                f"{cls_report_str}\n"
                "--- VALIDATION & METHODOLOGICAL LIMITATION NOTE ---\n"
                "1. Data Leakage Prevention:\n"
                "   All transformations (imputation, standard scaling, one-hot encoding)\n"
                "   were encapsulated inside the scikit-learn Pipeline and fitted solely\n"
                "   on training folds during CV and only on training data during final fit.\n"
                "   The test partition remained strictly untouched until final evaluation.\n\n"
                "2. Match-wise data partitioning:\n"
                "   The dataset has no official match_id. Groups are reconstructed from\n"
                "   contiguous source-order sequences with constant teams, target, and\n"
                "   outcome, and validated against innings-start and state-reset checks.\n"
                "   Whole reconstructed groups are kept in a single train, validation,\n"
                "   or test partition. This is a source-order reconstruction, not an\n"
                "   official match identifier, and should be treated as such.\n"
                "======================================================================\n"
            )

            with open(self.evaluation_report_path, "w") as f:
                f.write(report_content)

            metrics_data = {
                "accuracy": acc,
                "roc_auc": auc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1,
                "confusion_matrix": {
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp)
                },
                "best_cv_roc_auc": best_cv_score,
                "selected_model": selected_model,
                "cross_validation_method": "5-fold StratifiedGroupKFold",
                "cross_validation_scoring": "roc_auc",
                "evaluation_method": "StratifiedGroupKFold held-out match-group fold",
                "train_match_groups": train_match_group_count,
                "test_match_groups": test_match_group_count,
                "test_samples": int(len(y_test)),
                "classification_report": cls_report_dict
            }

            with open(self.metrics_json_path, "w") as f:
                json.dump(metrics_data, f, indent=4)

            logging.info("Final evaluation completed successfully")
            logging.info(f"Evaluation report written to: {self.evaluation_report_path}")

            return metrics_data

        except Exception as e:
            logging.error("Exception occurred during test evaluation")
            raise CustomException(e, sys)

    def save_pipeline(self, pipeline):
        """
        Serializes the complete fitted Pipeline (preprocessor + model)
        to artifacts/model.pkl.
        """
        try:
            logging.info(f"Saving final trained pipeline to: {self.model_path}")

            with open(self.model_path, "wb") as f:
                pickle.dump(pipeline, f)

            if os.path.exists(self.model_path) and os.path.getsize(self.model_path) > 0:
                logging.info(
                    f"Model saved successfully. File size: "
                    f"{os.path.getsize(self.model_path):,} bytes"
                )
                print(f"\nFinal complete pipeline saved successfully to: {self.model_path}")
            else:
                raise IOError("Model file was not created or is empty.")

            return self.model_path

        except Exception as e:
            logging.error("Exception occurred while saving model pipeline")
            raise CustomException(e, sys)

    def initiate_model_tuning(
        self,
        X_train,
        y_train,
        X_test,
        y_test,
        groups_train,
        groups_test,
        model_name="XGBoost",
        preprocessor=None
    ):
        """
        Executes the entire tuning, serialization, and test evaluation workflow.
        """
        try:
            # 1. Hyperparameter tuning via GridSearchCV
            best_pipeline, clean_params, best_cv_score = self.tune_model(
                X_train=X_train,
                y_train=y_train,
                groups=groups_train,
                model_name=model_name,
                preprocessor=preprocessor
            )

            # 2. Serialize complete pipeline to artifacts/model.pkl
            self.save_pipeline(best_pipeline)

            # 3. Final evaluation on untouched test set
            metrics = self.evaluate_test(
                pipeline=best_pipeline,
                X_test=X_test,
                y_test=y_test,
                best_cv_score=best_cv_score,
                train_match_group_count=int(pd.Series(groups_train).nunique()),
                test_groups=groups_test
            )

            # 4. Verification: Test reloading and inference with raw input
            self.verify_saved_pipeline()

            return best_pipeline, clean_params, metrics

        except Exception as e:
            logging.error("Exception occurred in initiate_model_tuning")
            raise CustomException(e, sys)

    def verify_saved_pipeline(self):
        """
        Reloads artifacts/model.pkl and performs test inference on a raw input sample.
        """
        try:
            logging.info("Verifying saved model.pkl by reloading and performing test inference")

            with open(self.model_path, "rb") as f:
                loaded_pipeline = pickle.load(f)

            # Test sample with raw un-preprocessed features
            sample_raw = pd.DataFrame([{
                "batting_team": "Chennai Super Kings",
                "bowling_team": "Mumbai Indians",
                "city": "Mumbai",
                "runs_left": 25,
                "balls_left": 18,
                "wickets": 7,
                "target_runs": 165,
                "cur_run_rate": 8.24,
                "req_run_rate": 8.33
            }])

            pred = loaded_pipeline.predict(sample_raw)
            proba = loaded_pipeline.predict_proba(sample_raw)

            print("\n" + "=" * 70)
            print("VERIFICATION: INFERENCE TEST ON RELOADED PIPELINE (artifacts/model.pkl)")
            print("=" * 70)
            print("Sample raw input record:")
            print(sample_raw.to_dict(orient="records")[0])
            print(f"Predicted Class       : {pred[0]} ({'Win' if pred[0] == 1 else 'Loss'})")
            print(f"Win Probability       : {proba[0][1]:.4f}")
            print(f"Loss Probability      : {proba[0][0]:.4f}")
            print("Pipeline verification : PASSED (raw features accepted and transformed successfully)")
            print("=" * 70 + "\n")

            logging.info(
                f"Model reload verification passed. Pred: {pred[0]}, "
                f"Win prob: {proba[0][1]:.4f}"
            )
            return True

        except Exception as e:
            logging.error("Saved pipeline verification failed")
            raise CustomException(e, sys)
