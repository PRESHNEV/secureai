import pandas as pd
import numpy as np
import joblib

def load_raw_data(config, train=True):
    print("Loading raw data...")
    if train:
        df_trans = pd.read_csv(config['data']['train_transaction'])
        try:
            df_identity = pd.read_csv(config['data']['train_identity'])
            df = df_trans.merge(df_identity, on='TransactionID', how='left')
        except FileNotFoundError:
            df = df_trans
    else:
        df_trans = pd.read_csv(config['data']['test_transaction'])
        try:
            df_identity = pd.read_csv(config['data']['test_identity'])
            df = df_trans.merge(df_identity, on='TransactionID', how='left')
        except FileNotFoundError:
            df = df_trans
    return df

def add_time_features(df):
    if 'TransactionDT' in df.columns:
        df['Hour'] = (df['TransactionDT'] // 3600) % 24
        df['Day'] = (df['TransactionDT'] // 86400) % 7
        df['Weekend'] = (df['Day'] >= 5).astype(int)
    return df

def auto_select_features(df, target_col='isFraud', id_cols=['TransactionID'], max_missing=0.9):
    drop_cols = [c for c in id_cols if c in df.columns]
    if target_col in df.columns:
        drop_cols.append(target_col)
    df_features = df.drop(columns=drop_cols)

    missing_ratio = df_features.isnull().mean()
    keep_cols = missing_ratio[missing_ratio <= max_missing].index.tolist()
    df_features = df_features[keep_cols]

    numeric_cols = df_features.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = df_features.select_dtypes(include=['object']).columns.tolist()

    print(f"Auto-selected {len(numeric_cols)} numeric and {len(categorical_cols)} categorical features")
    return numeric_cols, categorical_cols

def fit_preprocessing(df_train, numeric_cols, categorical_cols):
    """
    Fit imputation values and categorical mappings on training data only.
    Returns median_values, cat_fill, cat_mappings, feature_columns.
    """
    print("Fitting preprocessing on training data...")
    median_values = {}
    cat_fill = {}
    cat_mappings = {}

    for col in numeric_cols:
        if col in df_train.columns:
            median_values[col] = df_train[col].median()

    for col in categorical_cols:
        if col in df_train.columns:
            
            series = df_train[col].fillna('Unknown').astype(str)
            unique_vals = sorted(series.unique())
            mapping = {val: idx for idx, val in enumerate(unique_vals)}
            cat_mappings[col] = mapping
            cat_fill[col] = 'Unknown'
        else:
            cat_mappings[col] = {}

    feature_columns = numeric_cols + categorical_cols
    return median_values, cat_fill, cat_mappings, feature_columns

def apply_preprocessing(df, median_values, cat_fill, cat_mappings, feature_columns):
    df = df.copy()

    for col, val in median_values.items():
        if col in df.columns:
            df[col] = df[col].fillna(val)

    for col, val in cat_fill.items():
        if col in df.columns:
            df[col] = df[col].fillna(val)

    for col, mapping in cat_mappings.items():
        if col in df.columns:
            df[col] = df[col].astype(str).map(lambda x: mapping.get(x, -1))

    missing_cols = [c for c in feature_columns if c not in df.columns]
    if missing_cols:
        df_missing = pd.DataFrame(0, index=df.index, columns=missing_cols)
        df = pd.concat([df, df_missing], axis=1)

    X = df[feature_columns].astype(float)
    return X

def save_preprocessing(filename, median_values, cat_fill, cat_mappings, feature_columns):
    joblib.dump({
        'median_values': median_values,
        'cat_fill': cat_fill,
        'cat_mappings': cat_mappings,
        'feature_columns': feature_columns
    }, filename)
    print(f"Preprocessing artifacts saved to {filename}")

def load_preprocessing(filename):
    data = joblib.load(filename)
    return data['median_values'], data['cat_fill'], data['cat_mappings'], data['feature_columns']