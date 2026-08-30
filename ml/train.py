import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

try:
    from ml.dataset import generate_reading_dataset
except ImportError:
    from dataset import generate_reading_dataset


def train_and_evaluate_model(model_save_path: str = 'ml/dyslexia_model.pkl'):
    """
    Loads reading dataset, performs 80/20 train-test split, trains a RandomForestClassifier,
    evaluates its performance (Accuracy, Precision, Recall, F1-score, Confusion Matrix),
    prints feature importances sorted from highest to lowest, and exports the trained model.
    """
    print("Generating reading benchmark dataset...")
    df = generate_reading_dataset(num_samples=500, random_state=42, noise_level=0.15)

    feature_cols = [
        'regression_ratio',
        'avg_fixation_duration',
        'fixations_per_second',
        'saccade_velocity',
        'gaze_variance_y'
    ]
    target_col = 'is_dyslexic'

    X = df[feature_cols]
    y = df[target_col]

    # Perform 80/20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"Dataset split: {len(X_train)} train samples, {len(X_test)} test samples.")

    # Initialize and train Random Forest Classifier
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train.values, y_train)

    # Evaluate model predictions on test set
    y_pred = clf.predict(X_test.values)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    # Compute and sort feature importances
    importances = clf.feature_importances_
    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': importances
    }).sort_values(by='importance', ascending=False).reset_index(drop=True)

    print("\n--- Model Evaluation Results ---")
    print(f"Accuracy:        {acc:.4f}")
    print(f"Precision:       {prec:.4f}")
    print(f"Recall:          {rec:.4f}")
    print(f"F1-Score:        {f1:.4f}")
    print("\nConfusion Matrix:")
    print(cm)

    print("\n--- Random Forest Feature Importances (Highest to Lowest) ---")
    for _, row in importance_df.iterrows():
        print(f"  {row['feature']:<25}: {row['importance']:.4f}")
    print("-------------------------------------------------------------\n")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(model_save_path)), exist_ok=True)

    # Save trained model artifact
    joblib.dump(clf, model_save_path)
    print(f"Model successfully saved to: {model_save_path}")

    return {
        'model': clf,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'confusion_matrix': cm,
        'feature_importances': importance_df
    }


if __name__ == '__main__':
    train_and_evaluate_model()
