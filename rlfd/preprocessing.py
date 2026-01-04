import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import mutual_info_classif
from typing import Tuple, List

def preprocess_features(df: pd.DataFrame, top_n: int, top_m: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Processes the raw dataframe to create scaled numerical features.
    Adapted for creditcard.csv which lacks client-specific and geographical features.

    Args:
        df (pd.DataFrame): The input dataframe from the data loader.
        top_n (int): The number of top categorical features to select based on mutual information.
        top_m (int): For each selected categorical feature, keeps the top M most frequent values.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: 
            - df_ids: A DataFrame with transaction ID and label.
            - features_df: A DataFrame with the final, scaled features.
    """
    print("Starting feature preprocessing...")

    # For creditcard.csv, we'll sort by 'Time'.
    # No 'bonifico.prodotto_bt' or 'bonifico.prodotto_dataora' for sorting.
    df = df.sort_values(by=['Time']).reset_index(drop=True)

    # Spatial median calculation and 'distance_from_median' are not applicable to creditcard.csv.
    # These lines are removed.

    # Separate identifiers and labels from features
    # For creditcard.csv, no 'bonifico.prodotto_bt'. We create a 'transaction_id' from the index.
    # The 'Class' column is the label.
    df['transaction_id'] = df.index # Create a unique ID for each transaction
    df_ids = df[['transaction_id', 'Class']].copy()
    # Drop 'transaction_id', 'Time', and 'Class' from features_df
    features_df = df.drop(columns=['transaction_id', 'Time', 'Class'])

    # --- Categorical Feature Handling ---
    # creditcard.csv typically has only numerical features (V1-V28, Amount).
    # This block will execute only if 'object' type columns are present.
    categorical_cols = features_df.select_dtypes(include=['object']).columns
    
    if len(categorical_cols) > 0 and top_n > 0:
        # The mutual_info_classif requires integer labels. 'Class' is integer.
        cat_for_mi = features_df[categorical_cols].astype('category').apply(lambda x: x.cat.codes)
        mi_scores = mutual_info_classif(cat_for_mi, df_ids['Class'], discrete_features=True) # Use 'Class' as label
        top_n_features = pd.Series(mi_scores, index=categorical_cols).nlargest(top_n).index.tolist()
        print(f"Selected top {len(top_n_features)} categorical features: {top_n_features}")
        
        for col in top_n_features:
            top_m_values = features_df[col].value_counts().nlargest(top_m).index
            features_df[col] = features_df[col].where(features_df[col].isin(top_m_values), 'Other')
            
        cols_to_drop = [col for col in categorical_cols if col not in top_n_features]
        features_df = features_df.drop(columns=cols_to_drop)
        
        features_df = pd.get_dummies(features_df, drop_first=True)
    else:
        print("No categorical features or top_n_categorical is 0, skipping categorical handling.")

    # Scale all features
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features_df)
    features_df = pd.DataFrame(features_scaled, columns=features_df.columns, index=features_df.index)
    
    print(f"Preprocessing complete. Final feature shape: {features_df.shape}")
    return df_ids, features_df

def create_windows(df_ids: pd.DataFrame, features_df: pd.DataFrame, window_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Creates padded, sliding windows of transaction sequences. Adapted for creditcard.csv by treating
    the entire sorted dataset as one long sequence.

    Args:
        df_ids (pd.DataFrame): DataFrame with transaction IDs and labels.
        features_df (pd.DataFrame): DataFrame with scaled features.
        window_size (int): The length of each sequence window.

    Returns:
        Tuple containing windows, masks, labels, and transaction IDs for each window.
    """
    print(f"Creating windows of size {window_size}...")
    windows, masks, labels, bt_ids = [], [], [], []

    # All transactions are treated as one continuous sequence for windowing.
    # The 'transaction_id' from df_ids will serve as the identifier for the last transaction in each window.
    
    # Ensure features_df and df_ids are aligned by index (from previous sorting and reset_index)
    all_features = features_df.values
    all_labels = df_ids['Class'].values
    all_transaction_ids = df_ids['transaction_id'].values # Use the transaction ID here

    n_total_transactions = len(all_features)

    if n_total_transactions == 0:
        print("No transactions to create windows from.")
        return np.array(windows), np.array(masks), np.array(labels), np.array(bt_ids)

    # Handle cases where the total number of transactions is less than the window size
    if n_total_transactions < window_size:
        pad_len = window_size - n_total_transactions
        padding = np.full((pad_len, all_features.shape[1]), -10.0) # Use -10 as padding value
        
        # Combine actual features with padding
        current_window = np.vstack([all_features, padding])
        current_mask = [1] * n_total_transactions + [0] * pad_len
        current_label = all_labels[-1] if n_total_transactions > 0 else 0 # Label of the last actual transaction
        current_bt_id = all_transaction_ids[-1] if n_total_transactions > 0 else -1 # ID of the last actual transaction
        
        windows.append(current_window)
        masks.append(current_mask)
        labels.append(current_label)
        bt_ids.append(current_bt_id)
    else:
        # Create sliding windows
        for i in range(n_total_transactions - window_size + 1):
            current_window = all_features[i : i + window_size]
            current_mask = [1] * window_size # All elements in this window are actual transactions
            current_label = all_labels[i + window_size - 1] # Label of the last transaction in the window
            current_bt_id = all_transaction_ids[i + window_size - 1] # ID of the last transaction in the window
            
            windows.append(current_window)
            masks.append(current_mask)
            labels.append(current_label)
            bt_ids.append(current_bt_id)

    print(f"Created {len(windows)} windows.")
    return np.array(windows), np.array(masks), np.array(labels), np.array(bt_ids)
