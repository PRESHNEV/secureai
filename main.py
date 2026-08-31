import pandas as pd
import numpy as np
import joblib
import yaml
import warnings
from pathlib import Path
from sklearn.model_selection import train_test_split

from src.preprocessing import (
    load_raw_data,
    add_time_features,
    auto_select_features,
    fit_preprocessing,
    apply_preprocessing,
    save_preprocessing
)
from src.model import train_hybrid_model, handle_imbalance
from src.validation import find_best_threshold, evaluate_model, plot_confusion_matrix, plot_roc_curve

warnings.filterwarnings('ignore')

def load_config(path='config/config.yaml'):
    with open(path) as f:
        return yaml.safe_load(f)

def main():
    print("=" * 60)
    print("FRAUD DETECTION PIPELINE (Corrected)")
    print("=" * 60)

    config = load_config()

    df = load_raw_data(config, train=True)

    df = add_time_features(df)

    if 'TransactionID' in df.columns:
        df = df.drop(columns=['TransactionID'])

    train_df, val_df = train_test_split(
        df,
        test_size=config['model']['test_size'],
        random_state=config['model']['random_state'],
        stratify=df['isFraud']
    )
    print(f"Train rows: {len(train_df)}, Validation rows: {len(val_df)}")

    numeric_cols, categorical_cols = auto_select_features(train_df)

    median_vals, cat_fill, cat_mappings, feature_columns = fit_preprocessing(
        train_df, numeric_cols, categorical_cols
    )
    print(f"Total features selected: {len(feature_columns)}")

    X_train = apply_preprocessing(train_df, median_vals, cat_fill, cat_mappings, feature_columns)
    X_val = apply_preprocessing(val_df, median_vals, cat_fill, cat_mappings, feature_columns)

    y_train = train_df['isFraud'].values
    y_val = val_df['isFraud'].values

    X_train_bal, y_train_bal = handle_imbalance(X_train, y_train)

    model = train_hybrid_model(X_train_bal, y_train_bal, config)

    best_thr = find_best_threshold(model, X_val, y_val)

    results = evaluate_model(model, X_val, y_val, threshold=best_thr)

    Path("outputs").mkdir(exist_ok=True)
    plot_confusion_matrix(results['confusion_matrix'])
    plot_roc_curve(y_val, results['y_pred_proba'])

    joblib.dump(model, "outputs/hybrid_model.joblib")
    save_preprocessing("outputs/preprocessing.joblib", median_vals, cat_fill, cat_mappings, feature_columns)

    print("\nTraining complete. Run 'python predict.py' to generate test predictions.")

if __name__ == "__main__":
    main()