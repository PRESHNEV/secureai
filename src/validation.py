import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve
)

def find_best_threshold(model, X_val, y_val):
    """Find the threshold that maximizes F1 score on validation set."""
    probs = model.predict_proba(X_val)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_val, probs)
    f1 = 2 * (precision * recall) / (precision + recall)
    best_idx = np.argmax(f1)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    print(f"Best threshold (max F1): {best_threshold:.3f}")
    return best_threshold

def evaluate_model(model, X_val, y_val, threshold=0.5):
    """Evaluate the model using a specific threshold."""
    probs = model.predict_proba(X_val)[:, 1]
    preds = (probs >= threshold).astype(int)

    print(f"\nEvaluation (threshold = {threshold:.3f}):")
    print(classification_report(y_val, preds, target_names=['Legit', 'Fraud']))

    cm = confusion_matrix(y_val, preds)
    print("Confusion Matrix:")
    print(cm)

    roc_auc = roc_auc_score(y_val, probs)
    pr_auc = average_precision_score(y_val, probs)
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"PR AUC: {pr_auc:.4f}")

    return {
        'y_pred': preds,
        'y_pred_proba': probs,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'confusion_matrix': cm
    }

def plot_confusion_matrix(cm, output_path='outputs/confusion_matrix.png'):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Confusion matrix saved to {output_path}")
    plt.close()

def plot_roc_curve(y_val, y_pred_proba, output_path='outputs/roc_curve.png'):
    fpr, tpr, _ = roc_curve(y_val, y_pred_proba)
    auc = roc_auc_score(y_val, y_pred_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"ROC curve saved to {output_path}")
    plt.close()