import pandas as pd
import numpy as np
import joblib
import yaml
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

from src.preprocessing import (
    load_raw_data,
    add_time_features,
    load_preprocessing,
    apply_preprocessing
)

def load_config(path='config/config.yaml'):
    with open(path) as f:
        return yaml.safe_load(f)

def main():
    print("=" * 60)
    print("FRAUD DETECTION - TEST PREDICTION + VALIDATION ACCURACY")
    print("=" * 60)

    config = load_config()
    print("\nLoading training data for validation...")
    train_df = load_raw_data(config, train=True)
    train_df = add_time_features(train_df)

    train_data, val_data = train_test_split(
        train_df, test_size=0.2, random_state=42, stratify=train_df['isFraud']
    )

    median_vals, cat_fill, cat_mappings, feature_columns = load_preprocessing("outputs/preprocessing.joblib")

    X_train = apply_preprocessing(train_data, median_vals, cat_fill, cat_mappings, feature_columns)
    y_train = train_data['isFraud'].values

    X_val = apply_preprocessing(val_data, median_vals, cat_fill, cat_mappings, feature_columns)
    y_val = val_data['isFraud'].values

    model = joblib.load("outputs/hybrid_model.joblib")

    print("\n" + "=" * 60)
    print("VALIDATION SET PERFORMANCE")
    print("=" * 60)

    y_prob = model.predict_proba(X_val)[:, 1]
    threshold = 0.45
    y_pred = (y_prob >= threshold).astype(int)

    acc = accuracy_score(y_val, y_pred)
    print(f"\nValidation Accuracy : {acc:.4f}")
    print(f"ROC AUC             : {roc_auc_score(y_val, y_prob):.4f}")

    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, target_names=['Legit', 'Fraud']))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

    print("\n" + "=" * 60)
    print("GENERATING TEST PREDICTIONS")
    print("=" * 60)

    test_df = load_raw_data(config, train=False)
    test_df = add_time_features(test_df)

    if 'TransactionID' in test_df.columns:
        test_ids = test_df['TransactionID'].values
        test_df = test_df.drop(columns=['TransactionID'])
    else:
        test_ids = None

    X_test = apply_preprocessing(test_df, median_vals, cat_fill, cat_mappings, feature_columns)
    fraud_proba = model.predict_proba(X_test)[:, 1]

    if test_ids is not None:
        submission = pd.DataFrame({
            'TransactionID': test_ids,
            'isFraud': fraud_proba
        })
    else:
        submission = pd.DataFrame({'isFraud': fraud_proba})

    output_path = config['data']['test_output_path']
    Path(output_path).parent.mkdir(exist_ok=True)
    submission.to_csv(output_path, index=False)

    print(f"\nPredictions saved to {output_path}")
    print(submission.head(10))

    print("\n" + "=" * 60)
    print("✓ COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()