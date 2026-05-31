from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import numpy as np

def calculate_metrics(y_true, y_pred):
    """
    Calculate classification metrics.
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0)
    }
    return metrics

def print_classification_report(y_true, y_pred, target_names):
    """
    Prints a detailed classification report.
    """
    print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))
