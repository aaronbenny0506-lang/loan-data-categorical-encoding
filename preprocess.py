"""
preprocess.py
--------------
Loan Dataset Preprocessing Script

Steps performed:
1. Load the dataset using Pandas
2. Identify categorical columns
3. Convert categorical values to numerical values using suitable
   encoding techniques (binary mapping, ordinal mapping, one-hot encoding)
4. All transformations are done using Pandas only (no scikit-learn)

Usage:
    python src/preprocess.py --input data/loan.csv --output data/loan_cleaned.csv
"""

import argparse
import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """Load the raw dataset from a CSV file."""
    df = pd.read_csv(path)
    print(f"Loaded dataset with shape: {df.shape}")
    return df


def identify_categorical_columns(df: pd.DataFrame) -> list:
    """Return a list of column names that hold categorical (text) data."""
    categorical_cols = df.select_dtypes(include=["object", "str"]).columns.tolist()
    print(f"Identified categorical columns: {categorical_cols}")
    return categorical_cols


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing values in key numeric columns.

    Only a handful of rows in this dataset contain nulls, so dropping
    them is simpler and safer than imputing values for a loan-risk model.
    """
    before = len(df)
    df = df.dropna()
    after = len(df)
    print(f"Dropped {before - after} rows containing missing values.")
    return df


def encode_binary_column(df: pd.DataFrame, column: str, mapping: dict) -> pd.DataFrame:
    """Encode a two-category (binary) column using a simple 0/1 mapping."""
    df[column] = df[column].map(mapping)
    return df


def encode_ordinal_column(df: pd.DataFrame, column: str, order: list) -> pd.DataFrame:
    """Encode an ordinal categorical column (categories with a natural order)
    using integer codes that respect that order.
    """
    order_mapping = {category: rank for rank, category in enumerate(order)}
    df[column] = df[column].map(order_mapping)
    return df


def encode_nominal_columns(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Encode nominal categorical columns (no natural order) using
    one-hot encoding via pandas.get_dummies.
    """
    df = pd.get_dummies(df, columns=columns, prefix=columns, drop_first=False)
    # Convert the resulting boolean dummy columns to 0/1 integers
    dummy_cols = [c for c in df.columns if any(c.startswith(p + "_") for p in columns)]
    df[dummy_cols] = df[dummy_cols].astype(int)
    return df


def preprocess(input_path: str, output_path: str) -> pd.DataFrame:
    df = load_data(input_path)

    categorical_cols = identify_categorical_columns(df)

    df = handle_missing_values(df)

    # --- Binary column: previous_loan_defaults_on_file (Yes/No) ---
    df = encode_binary_column(
        df, "previous_loan_defaults_on_file", {"No": 0, "Yes": 1}
    )

    # --- Ordinal column: person_education (has a natural ranking) ---
    education_order = [
        "High School",
        "Associate",
        "Bachelor",
        "Master",
        "Doctorate",
    ]
    df = encode_ordinal_column(df, "person_education", education_order)

    # --- Nominal columns: loan_intent, person_home_ownership (no order) ---
    nominal_cols = [
        col
        for col in categorical_cols
        if col not in ["previous_loan_defaults_on_file", "person_education"]
    ]
    df = encode_nominal_columns(df, nominal_cols)

    print(f"Final dataset shape after encoding: {df.shape}")
    print(f"Final columns: {df.columns.tolist()}")

    df.to_csv(output_path, index=False)
    print(f"Cleaned dataset saved to: {output_path}")

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess the loan dataset.")
    parser.add_argument(
        "--input", type=str, default="data/loan.csv", help="Path to raw input CSV"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/loan_cleaned.csv",
        help="Path to save the cleaned/encoded CSV",
    )
    args = parser.parse_args()

    preprocess(args.input, args.output)
