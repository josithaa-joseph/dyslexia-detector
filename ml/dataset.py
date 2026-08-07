import os
import numpy as np
import pandas as pd


def generate_reading_dataset(
    num_samples: int = 500,
    random_state: int = 42,
    noise_level: float = 0.15
) -> pd.DataFrame:
    """
    Generates a synthetic dataset of eye-tracking reading metrics based on benchmark distributions
    (e.g., Kronoberg study parameters on reading eye movements and dyslexia risk), incorporating
    overlapping Gaussian distributions and webcam noise to achieve realistic ~88-94% model accuracy.

    Parameters:
        num_samples (int): Total number of subject reading samples to generate.
        random_state (int): Seed for reproducibility.
        noise_level (float): Scale of webcam/sensor noise overlay to create realistic distribution overlap.

    Returns:
        pd.DataFrame: DataFrame containing features (regression_ratio, avg_fixation_duration,
                      fixations_per_second, saccade_velocity, gaze_variance_y) and target (is_dyslexic).
    """
    np.random.seed(random_state)

    n_control = num_samples // 2
    n_dyslexic = num_samples - n_control

    # Control group (is_dyslexic = 0): Typical fluent reading patterns with slight variance
    control_data = {
        'regression_ratio': np.random.normal(loc=0.18, scale=0.09, size=n_control),
        'avg_fixation_duration': np.random.normal(loc=235.0, scale=40.0, size=n_control),
        'fixations_per_second': np.random.normal(loc=3.1, scale=0.6, size=n_control),
        'saccade_velocity': np.random.normal(loc=0.72, scale=0.20, size=n_control),
        'gaze_variance_y': np.random.normal(loc=10.0, scale=5.0, size=n_control),
        'is_dyslexic': 0
    }

    # Dyslexia risk group (is_dyslexic = 1): Higher regressions, prolonged fixations, line tracking drift
    dyslexic_data = {
        'regression_ratio': np.random.normal(loc=0.32, scale=0.11, size=n_dyslexic),
        'avg_fixation_duration': np.random.normal(loc=290.0, scale=55.0, size=n_dyslexic),
        'fixations_per_second': np.random.normal(loc=4.0, scale=0.8, size=n_dyslexic),
        'saccade_velocity': np.random.normal(loc=0.55, scale=0.18, size=n_dyslexic),
        'gaze_variance_y': np.random.normal(loc=18.0, scale=8.0, size=n_dyslexic),
        'is_dyslexic': 1
    }

    df_control = pd.DataFrame(control_data)
    df_dyslexic = pd.DataFrame(dyslexic_data)

    df = pd.concat([df_control, df_dyslexic], ignore_index=True)

    # Apply webcam noise/variance overlay across both distributions to simulate real webcam capture
    if noise_level > 0:
        df['regression_ratio'] += np.random.normal(0, noise_level * 0.5, size=num_samples)
        df['avg_fixation_duration'] += np.random.normal(0, noise_level * 180.0, size=num_samples)
        df['fixations_per_second'] += np.random.normal(0, noise_level * 2.0, size=num_samples)
        df['saccade_velocity'] += np.random.normal(0, noise_level * 0.35, size=num_samples)
        df['gaze_variance_y'] += np.random.normal(0, noise_level * 12.0, size=num_samples)

    # Clip features to realistic physiological bounds
    df['regression_ratio'] = np.clip(df['regression_ratio'], 0.0, 1.0)
    df['avg_fixation_duration'] = np.clip(df['avg_fixation_duration'], 100.0, 600.0)
    df['fixations_per_second'] = np.clip(df['fixations_per_second'], 0.5, 8.0)
    df['saccade_velocity'] = np.clip(df['saccade_velocity'], 0.05, 2.0)
    df['gaze_variance_y'] = np.clip(df['gaze_variance_y'], 0.0, 60.0)

    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    return df


def load_kronoberg_dataset(csv_path: str) -> pd.DataFrame:
    """
    Stub function that reads raw academic Kronoberg eye-tracking dataset CSV logs
    and maps columns into standard DataFrame schema:
    [regression_ratio, avg_fixation_duration, fixations_per_second, saccade_velocity, gaze_variance_y, is_dyslexic]

    Parameters:
        csv_path (str): Path to raw CSV file containing academic benchmark data.

    Returns:
        pd.DataFrame: Processed DataFrame adhering to standard feature schema.
    """
    standard_columns = [
        'regression_ratio',
        'avg_fixation_duration',
        'fixations_per_second',
        'saccade_velocity',
        'gaze_variance_y',
        'is_dyslexic'
    ]

    if not os.path.exists(csv_path):
        return pd.DataFrame(columns=standard_columns)

    df_raw = pd.read_csv(csv_path)

    column_mapping = {
        'reg_ratio': 'regression_ratio',
        'regressions_ratio': 'regression_ratio',
        'Regressions': 'regression_ratio',
        'mean_fixation_duration': 'avg_fixation_duration',
        'fix_duration_mean': 'avg_fixation_duration',
        'MeanFixDuration': 'avg_fixation_duration',
        'fixation_rate': 'fixations_per_second',
        'fix_per_sec': 'fixations_per_second',
        'FixationRate': 'fixations_per_second',
        'saccade_speed': 'saccade_velocity',
        'SaccadeSpeed': 'saccade_velocity',
        'y_variance': 'gaze_variance_y',
        'Y_Variance': 'gaze_variance_y',
        'target': 'is_dyslexic',
        'label': 'is_dyslexic',
        'Group': 'is_dyslexic',
        'dyslexic': 'is_dyslexic'
    }

    df_mapped = df_raw.rename(columns=column_mapping)

    for col in standard_columns:
        if col not in df_mapped.columns:
            df_mapped[col] = np.nan

    return df_mapped[standard_columns]


if __name__ == '__main__':
    df = generate_reading_dataset()
    print("Dataset generated successfully!")
    print(f"Shape: {df.shape}")
    print("\nClass distribution:")
    print(df['is_dyslexic'].value_counts())
    print("\nSample records:")
    print(df.head())
