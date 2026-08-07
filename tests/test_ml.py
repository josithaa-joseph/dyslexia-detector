import os
import pandas as pd
import pytest
from ml.dataset import generate_reading_dataset
from ml.train import train_and_evaluate_model


def test_generate_reading_dataset():
    df = generate_reading_dataset(num_samples=100, random_state=42)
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


def test_train_and_evaluate_model(tmp_path):
    model_path = os.path.join(tmp_path, 'test_dyslexia_model.pkl')
    results = train_and_evaluate_model(model_save_path=model_path)
    
    assert os.path.exists(model_path)
    assert 'accuracy' in results
    assert results['accuracy'] > 0.8
    assert 'precision' in results
    assert 'recall' in results
    assert 'f1_score' in results
    assert 'confusion_matrix' in results
