import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from imblearn.over_sampling import SMOTE
import lightgbm as lgb

def handle_imbalance(X_train, y_train, sampling_strategy='auto'):
    """Apply SMOTE to the training set."""
    print("Applying SMOTE...")
    smote = SMOTE(random_state=42, sampling_strategy=sampling_strategy)
    X_bal, y_bal = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE - Train shape: {X_bal.shape}")
    print(f"Fraud rate after SMOTE: {y_bal.mean():.4f}")
    return X_bal, y_bal

def train_hybrid_model(X_train, y_train, config):
    """Train a hybrid model (Random Forest + LightGBM) using soft voting."""
    print("Training hybrid model (RF + LightGBM)...")

    rf = RandomForestClassifier(
        n_estimators=config['model'].get('n_estimators', 100),
        max_depth=config['model'].get('max_depth', 10),
        random_state=42,
        n_jobs=-1
    )

    lgbm = lgb.LGBMClassifier(
        objective='binary',
        metric='auc',
        n_estimators=config['lightgbm'].get('n_estimators', 100),
        learning_rate=config['lightgbm'].get('learning_rate', 0.1),
        max_depth=config['lightgbm'].get('max_depth', -1),
        num_leaves=config['lightgbm'].get('num_leaves', 31),
        verbose=-1,
        n_jobs=-1
    )

    hybrid = VotingClassifier(
        estimators=[('rf', rf), ('lgb', lgbm)],
        voting='soft'
    )
    hybrid.fit(X_train, y_train)
    print("Hybrid model training complete!")
    return hybrid