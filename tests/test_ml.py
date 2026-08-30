import os
import joblib
import pandas as pd
import pytest
from ml.dataset import generate_reading_dataset, load_kronoberg_dataset
from ml.train import train_and_evaluate_model


def test_generate_reading_dataset():
    df = generate_reading_dataset(num_samples=100, random_state=42, noise_level=0.15)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 100

    expected_cols = [
        'regression_ratio',
        'avg_fixation_duration',
        'fixations_per_second',
        'saccade_velocity',
        'gaze_variance_y',
        'is_dyslexic'
    ]
    for col in expected_cols:
        assert col in df.columns

    # Verify binary target values
    assert set(df['is_dyslexic'].unique()).issubset({0, 1})


def test_load_kronoberg_dataset_nonexistent(tmp_path):
    fake_path = os.path.join(tmp_path, "nonexistent.csv")
    df = load_kronoberg_dataset(fake_path)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    expected_cols = [
        'regression_ratio',
        'avg_fixation_duration',
        'fixations_per_second',
        'saccade_velocity',
        'gaze_variance_y',
        'is_dyslexic'
    ]
    assert list(df.columns) == expected_cols


def test_load_kronoberg_dataset_mapping(tmp_path):
    csv_path = os.path.join(tmp_path, "raw_kronoberg.csv")
    raw_df = pd.DataFrame({
        'Regressions': [0.15, 0.40],
        'MeanFixDuration': [220.0, 310.0],
        'FixationRate': [3.1, 4.5],
        'SaccadeSpeed': [0.8, 0.4],
        'Y_Variance': [9.0, 22.0],
        'Group': [0, 1]
    })
    raw_df.to_csv(csv_path, index=False)

    df_mapped = load_kronoberg_dataset(csv_path)
    assert len(df_mapped) == 2
    assert 'regression_ratio' in df_mapped.columns
    assert df_mapped.loc[0, 'regression_ratio'] == 0.15
    assert df_mapped.loc[1, 'is_dyslexic'] == 1


def test_train_and_evaluate_model(tmp_path):
    model_path = os.path.join(tmp_path, 'test_dyslexia_model.pkl')
    results = train_and_evaluate_model(model_save_path=model_path)

    assert os.path.exists(model_path)
    assert 'accuracy' in results
    assert 0.85 <= results['accuracy'] <= 0.96
    assert 'precision' in results
    assert 'recall' in results
    assert 'f1_score' in results
    assert 'confusion_matrix' in results
    assert 'feature_importances' in results

    fi_df = results['feature_importances']
    assert isinstance(fi_df, pd.DataFrame)
    assert list(fi_df.columns) == ['feature', 'importance']
    # Ensure sorted in descending order
    importances = list(fi_df['importance'])
    assert importances == sorted(importances, reverse=True)


def test_exported_model_predict_proba():
    model_path = os.path.join('ml', 'dyslexia_model.pkl')
    assert os.path.exists(model_path), f"Model file missing at {model_path}"

    model = joblib.load(model_path)
    feature_cols = [
        'regression_ratio',
        'avg_fixation_duration',
        'fixations_per_second',
        'saccade_velocity',
        'gaze_variance_y'
    ]
    sample_df = pd.DataFrame([[0.15, 230.0, 3.2, 0.75, 10.0]], columns=feature_cols)
    probabilities = model.predict_proba(sample_df.values)

    assert len(probabilities) == 1
    assert len(probabilities[0]) == 2

    prob_dyslexia = float(probabilities[0][1])
    assert isinstance(prob_dyslexia, float)
    assert 0.0 <= prob_dyslexia <= 1.0
