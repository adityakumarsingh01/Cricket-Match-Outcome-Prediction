import sys
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.components.data_ingestion import MATCH_GROUP_COLUMN
from src.logger import logging
from src.exception import CustomException


class DataTransformation:

    def __init__(self):
        self.preprocessor = None

        self.numerical_features = [
            'runs_left',
            'balls_left',
            'wickets',
            'target_runs',
            'cur_run_rate',
            'req_run_rate'
        ]

        self.categorical_features = [
            'batting_team',
            'bowling_team',
            'city'
        ]

    def get_data_transformer_object(self):

        try:
            logging.info(
                "Creating cricket data transformation pipeline"
            )

            numerical_pipeline = Pipeline(
                steps=[
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler())
                ]
            )

            categorical_pipeline = Pipeline(
                steps=[
                    (
                        'imputer',
                        SimpleImputer(strategy='most_frequent')
                    ),
                    (
                        'one_hot_encoder',
                        OneHotEncoder(
                            handle_unknown='ignore',
                            sparse_output=False
                        )
                    )
                ]
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    (
                        'numerical',
                        numerical_pipeline,
                        self.numerical_features
                    ),
                    (
                        'categorical',
                        categorical_pipeline,
                        self.categorical_features
                    )
                ]
            )

            logging.info(
                "Data transformation pipeline created successfully"
            )

            return preprocessor

        except Exception as e:
            logging.error(
                "Error while creating data transformation pipeline"
            )
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):

        try:
            logging.info("Starting data transformation")

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            target_column = 'result'

            train_drop_columns = [
                column for column in (target_column, MATCH_GROUP_COLUMN)
                if column in train_df
            ]
            test_drop_columns = [
                column for column in (target_column, MATCH_GROUP_COLUMN)
                if column in test_df
            ]
            X_train = train_df.drop(columns=train_drop_columns)
            y_train = train_df[target_column]

            X_test = test_df.drop(columns=test_drop_columns)
            y_test = test_df[target_column]

            X_train = X_train.replace(
                [np.inf, -np.inf], np.nan
            )

            X_test = X_test.replace(
                [np.inf, -np.inf], np.nan
            )

            train_valid = (
                (X_train['balls_left'] > 0) &
                (X_train['runs_left'] > 0)
            )

            test_valid = (
                (X_test['balls_left'] > 0) &
                (X_test['runs_left'] > 0)
            )

            X_train = X_train[train_valid].copy()
            y_train = y_train.loc[X_train.index]

            X_test = X_test[test_valid].copy()
            y_test = y_test.loc[X_test.index]

            logging.info(
                "Removed invalid/terminal match states"
            )

            self.preprocessor = (
                self.get_data_transformer_object()
            )

            X_train_transformed = (
                self.preprocessor.fit_transform(X_train)
            )

            X_test_transformed = (
                self.preprocessor.transform(X_test)
            )

            logging.info(
                "Data transformation completed successfully"
            )

            logging.info(
                f"Transformed train shape: "
                f"{X_train_transformed.shape}"
            )

            logging.info(
                f"Transformed test shape: "
                f"{X_test_transformed.shape}"
            )

            return (
                X_train_transformed,
                X_test_transformed,
                y_train,
                y_test,
                self.preprocessor
            )

        except Exception as e:
            logging.error(
                "Exception occurred during data transformation"
            )
            raise CustomException(e, sys)

    def get_clean_data_with_groups(self, train_path, test_path):
        """
        Returns clean raw model features, targets, and separate reconstructed match groups.
        """
        try:
            logging.info("Loading clean raw data and reconstructed match groups")

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            for partition_name, partition in (
                ("training", train_df),
                ("test", test_df)
            ):
                if MATCH_GROUP_COLUMN not in partition.columns:
                    raise ValueError(
                        f"The {partition_name} partition has no reconstructed "
                        "match-group identifiers. Rerun data ingestion before training."
                    )

            target_column = 'result'

            groups_train = train_df[MATCH_GROUP_COLUMN]
            groups_test = test_df[MATCH_GROUP_COLUMN]
            X_train = train_df.drop(columns=[target_column, MATCH_GROUP_COLUMN])
            y_train = train_df[target_column]

            X_test = test_df.drop(columns=[target_column, MATCH_GROUP_COLUMN])
            y_test = test_df[target_column]

            X_train = X_train.replace([np.inf, -np.inf], np.nan)
            X_test = X_test.replace([np.inf, -np.inf], np.nan)

            train_valid = (
                (X_train['balls_left'] > 0) &
                (X_train['runs_left'] > 0)
            )

            test_valid = (
                (X_test['balls_left'] > 0) &
                (X_test['runs_left'] > 0)
            )

            X_train = X_train.loc[train_valid].copy().reset_index(drop=True)
            y_train = y_train.loc[train_valid].reset_index(drop=True)
            groups_train = groups_train.loc[train_valid].reset_index(drop=True)

            X_test = X_test.loc[test_valid].copy().reset_index(drop=True)
            y_test = y_test.loc[test_valid].reset_index(drop=True)
            groups_test = groups_test.loc[test_valid].reset_index(drop=True)

            if not set(groups_train).isdisjoint(set(groups_test)):
                raise ValueError(
                    "Training and test partitions contain overlapping match groups."
                )

            logging.info(
                f"Clean raw train shape: {X_train.shape}, test shape: {X_test.shape}"
            )

            return (
                X_train,
                X_test,
                y_train,
                y_test,
                groups_train,
                groups_test
            )

        except Exception as e:
            logging.error(
                "Exception occurred while loading clean raw data"
            )
            raise CustomException(e, sys)

    def get_clean_data(self, train_path, test_path):
        """Backward-compatible feature/target loader without group metadata."""
        X_train, X_test, y_train, y_test, _, _ = self.get_clean_data_with_groups(
            train_path,
            test_path
        )
        return X_train, X_test, y_train, y_test