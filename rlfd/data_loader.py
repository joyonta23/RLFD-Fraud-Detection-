import os
import pandas as pd
import numpy as np
from typing import Tuple

def load_and_clean_data(path: str) -> pd.DataFrame:
    """
    Loads all CSV files from a directory, concatenates them, and performs initial cleaning.

    Args:
        path (str): The path to the directory containing CSV files.

    Returns:
        pd.DataFrame: A single, cleaned DataFrame.
    """
    all_files = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.csv')]
    if not all_files:
        raise FileNotFoundError(f"No CSV files found in directory: {path}")

    df_list = []
    total_rows = 0
    total_fraud = 0

    print("Loading data...")
    for file in all_files:
        # The creditcard.csv dataset typically has 31 columns: Time, V1-V28, Amount, Class.
        # Explicitly define column names to handle inconsistent field counts in rows.
        column_names = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
        df = pd.read_csv(file, sep=",", header=None, names=column_names, engine='python')

        # Drop rows where 'Class' is NaN, as these are critical for labels
        initial_rows = len(df)
        df.dropna(subset=['Class'], inplace=True)
        if len(df) < initial_rows:
            print(f"  - Dropped {initial_rows - len(df)} rows with NaN in 'Class' from {os.path.basename(file)}")

        # Convert 'Class' to integer type, handling potential float representation after NaN drop
        df['Class'] = df['Class'].astype(int)

        # Now we can safely refer to the 'Class' column
        fraud_count = np.sum(df['Class'] == 1)
        total_rows += len(df)
        total_fraud += fraud_count

        print(f"  - Loaded {os.path.basename(file)}: {len(df)} rows, "
              f"{100 * fraud_count / len(df):.2f}% fraud")
        df_list.append(df)

    full_df = pd.concat(df_list, ignore_index=True, sort=False)
    print(f"\nTotal rows loaded: {total_rows}")
    print(f"Overall fraud percentage: {100 * total_fraud / total_rows:.2f}%\n")

    print("Dropping duplicates and performing initial feature engineering...")
    # Drop duplicates, keeping the last transaction record
    # For creditcard.csv, we'll drop duplicates based on all columns except the 'Class' label.
    original_columns = full_df.columns.tolist()
    feature_columns = [col for col in original_columns if col != 'Class']

    df_cleaned = full_df.drop_duplicates(subset=feature_columns, keep='last').copy()

    # --- Initial Feature Engineering ---
    # The original feature engineering ('CountryCodeBIC_isIT', 'isWeekEnd', 'hour') 
    # is specific to the 'bonifico' dataset. These columns are not present in 'creditcard.csv'.
    # For now, let's comment out the original feature engineering that relies on specific column names.

    # 1. Country Code - Not applicable to creditcard.csv
    # df_cleaned['CountryCodeBIC_isIT'] = df_cleaned['CountryCodeBIC'] == 'f415bf7b07a9b2c07029144aafb3c59d0187682ecd2b8c8ac911e742a38a5f36'

    # 2. Weekend/Weekday - Not applicable as 'bonifico.prodotto_dataora' is not present in creditcard.csv
    # df_cleaned['bonifico.prodotto_dataora'] = pd.to_datetime(df_cleaned['bonifico.prodotto_dataora'])
    # df_cleaned['isWeekEnd'] = df_cleaned['bonifico.prodotto_dataora'].dt.weekday.isin([5, 6])

    # 3. Hour of the day - Not applicable as 'bonifico.prodotto_dataora' is not present in creditcard.csv
    # df_cleaned['hour'] = df_cleaned['bonifico.prodotto_dataora'].dt.hour

    print(f"Dataframe shape after cleaning: {df_cleaned.shape}")
    return df_cleaned
