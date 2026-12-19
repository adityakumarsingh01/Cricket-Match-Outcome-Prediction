import os
import sys
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold

from src.logger import logging
from src.exception import CustomException


MATCH_GROUP_COLUMN = "__match_group_id"


class DataIngestion:
    def __init__(self):
        self.raw_data_path = os.path.join(
            "data",
            "raw",
            "IPL_B2B_Dataset.csv"
        )

        self.processed_dir = os.path.join(
            "data",
            "processed"
        )

        self.train_data_path = os.path.join(
            self.processed_dir,
            "train.csv"
        )

        self.test_data_path = os.path.join(
            self.processed_dir,
            "test.csv"
        )

    @staticmethod
    def reconstruct_match_groups(df):
        """Reconstruct innings groups from the source's ordered match-state rows."""
        required_columns = {
            "batting_team",
            "bowling_team",
            "target_runs",
            "result",
            "balls_left",
            "runs_left",
            "wickets"
        }
        missing_columns = required_columns.difference(df.columns)
        if missing_columns:
            raise ValueError(
                "Cannot reconstruct match groups; missing columns: "
                + ", ".join(sorted(missing_columns))
            )
        if df.empty:
            raise ValueError("Cannot reconstruct match groups from an empty dataset.")

        if "Index" in df.columns:
            source_index = pd.to_numeric(df["Index"], errors="coerce")
            if (
                source_index.isna().any()
                or source_index.duplicated().any()
                or not source_index.is_monotonic_increasing
                or (source_index.diff().dropna() != 1).any()
            ):
                raise ValueError(
                    "The source rows are not in contiguous original Index order; "
                    "match-wise splitting cannot be verified."
                )

        group_key_columns = [
            "batting_team",
            "bowling_team",
            "target_runs",
            "result"
        ]
        if df[group_key_columns].isna().any().any():
            raise ValueError(
                "Cannot reconstruct match groups when team, target, or result "
                "identifiers are missing."
            )

        starts_group = df[group_key_columns].ne(
            df[group_key_columns].shift()
        ).any(axis=1)
        starts_group.iloc[0] = True
        group_ids = starts_group.cumsum().sub(1).astype("int64")

        balls_left = pd.to_numeric(df["balls_left"], errors="coerce")
        group_starts = balls_left.loc[starts_group]
        if group_starts.isna().any() or not group_starts.eq(119).all():
            raise ValueError(
                "The source sequence does not have a consistent 119-balls-left "
                "innings start; match-wise splitting cannot be verified."
            )

        runs_left = pd.to_numeric(df["runs_left"], errors="coerce")
        wickets = pd.to_numeric(df["wickets"], errors="coerce")
        runs_increase = runs_left.groupby(group_ids, sort=False).diff().gt(0)
        wickets_increase = wickets.groupby(group_ids, sort=False).diff().gt(0)
        if runs_increase.any() or wickets_increase.any():
            raise ValueError(
                "Match-state rows reset within a reconstructed group; "
                "match-wise splitting cannot be verified."
            )

        return pd.Series(
            group_ids.to_numpy(),
            index=df.index,
            name=MATCH_GROUP_COLUMN
        )

    def initiate_data_ingestion(self):
        """
        Reads the raw cricket dataset, performs basic data cleaning,
        reconstructs match groups, splits by group, and saves the datasets
        inside data/processed/.
        """

        try:
            logging.info("Starting cricket data ingestion")

            # Create processed directory if it does not exist
            os.makedirs(
                self.processed_dir,
                exist_ok=True
            )

            # Read raw dataset
            df = pd.read_csv(
                self.raw_data_path,
                low_memory=False
            )

            logging.info(
                f"Raw dataset loaded successfully: {df.shape}"
            )

            df[MATCH_GROUP_COLUMN] = self.reconstruct_match_groups(df)

            # Remove unnecessary columns
            columns_to_drop = [
                'Index',
                'Unnamed: 11',
                'Unnamed: 12'
            ]

            existing_columns_to_drop = [
                col for col in columns_to_drop
                if col in df.columns
            ]

            df = df.drop(
                columns=existing_columns_to_drop
            )

            logging.info(
                "Removed unnecessary identifier/empty columns"
            )

            # Convert required run rate to numeric
            df['req_run_rate'] = pd.to_numeric(
                df['req_run_rate'],
                errors='coerce'
            )

            # Replace infinite values with NaN
            df = df.replace(
                [float('inf'), float('-inf')],
                pd.NA
            )

            # Remove invalid/terminal match states
            df = df[
                (df['balls_left'] > 0) &
                (df['runs_left'] > 0)
            ].copy()

            logging.info(
                "Removed invalid/terminal match states"
            )

            # Handle missing categorical values
            df['city'] = df['city'].fillna(
                'Unknown'
            )

            # Keep numeric gaps for the pipeline imputer, which is fitted only on training rows.
            logging.info(
                "Numeric missing values are retained for train-fitted preprocessing"
            )

            # Remove duplicate rows
            before_duplicates = len(df)

            df = df.drop_duplicates().reset_index(
                drop=True
            )

            after_duplicates = len(df)

            logging.info(
                f"Removed {before_duplicates - after_duplicates} "
                f"duplicate rows"
            )

            # Separate features and target
            X = df.drop(
                columns=['result']
            )

            y = df['result']

            groups = X[MATCH_GROUP_COLUMN]
            splitter = StratifiedGroupKFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            )
            train_indices, test_indices = next(
                splitter.split(X, y, groups=groups)
            )
            train_groups = set(groups.iloc[train_indices])
            test_groups = set(groups.iloc[test_indices])
            if not train_groups.isdisjoint(test_groups):
                raise RuntimeError(
                    "Match groups overlap between training and test partitions."
                )

            train_df = X.iloc[train_indices].copy()
            train_df['result'] = y.iloc[train_indices].to_numpy()

            test_df = X.iloc[test_indices].copy()
            test_df['result'] = y.iloc[test_indices].to_numpy()

            # Save processed datasets
            train_df.to_csv(
                self.train_data_path,
                index=False
            )

            test_df.to_csv(
                self.test_data_path,
                index=False
            )

            logging.info(
                f"Training dataset saved: "
                f"{self.train_data_path}"
            )

            logging.info(
                f"Testing dataset saved: "
                f"{self.test_data_path}"
            )

            logging.info(
                f"Training shape: {train_df.shape}"
            )

            logging.info(
                f"Testing shape: {test_df.shape}"
            )
            logging.info(
                "Group-disjoint split saved using StratifiedGroupKFold: "
                f"{len(train_groups):,} training groups, "
                f"{len(test_groups):,} test groups"
            )

            return (
                self.train_data_path,
                self.test_data_path
            )

        except Exception as e:
            logging.error(
                "Exception occurred during data ingestion"
            )

            raise CustomException(
                e,
                sys
            )