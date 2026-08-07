import numpy as np
import pandas as pd


def generate_reading_dataset(num_samples: int = 500, random_state: int = 42) -> pd.DataFrame:
    """
    Generates a synthetic dataset of eye-tracking reading metrics based on benchmark distributions
    (e.g., Kronoberg study parameters on reading eye movements and dyslexia risk).

    Parameters:
        num_samples (int): Total number of subject reading samples to generate.
        random_state (int): Seed for reproducibility.

    Returns:
        pd.DataFrame: DataFrame containing features (regression_ratio, avg_fixation_duration,
                      fixations_per_second, saccade_velocity, gaze_variance_y) and target (is_dyslexic).
    """
    np.random.seed(random_state)

    n_control = num_samples // 2
    n_dyslexic = num_samples - n_control

    # Parameters derived from eye-tracking reading studies (e.g. Kronoberg cohort)
    # Control group (is_dyslexic = 0): Typical fluent reading patterns
    control_data = {
        'regression_ratio': np.clip(np.random.normal(loc=0.15, scale=0.05, size=n_control), 0.02, 0.30),
        'avg_fixation_duration': np.clip(np.random.normal(loc=225.0, scale=25.0, size=n_control), 150.0, 300.0),
        'fixations_per_second': np.clip(np.random.normal(loc=3.0, scale=0.4, size=n_control), 1.8, 4.2),
        'saccade_velocity': np.clip(np.random.normal(loc=0.85, scale=0.12, size=n_control), 0.55, 1.30),
        'gaze_variance_y': np.clip(np.random.normal(loc=8.0, scale=2.5, size=n_control), 2.0, 16.0),
        'is_dyslexic': 0
    }

    # Dyslexia risk group (is_dyslexic = 1): Characterized by higher regressions, prolonged fixations,
    # higher fixation rate due to sub-lexical re-reading, lower saccade velocity, and line tracking drift
    dyslexic_data = {
        'regression_ratio': np.clip(np.random.normal(loc=0.42, scale=0.08, size=n_dyslexic), 0.25, 0.75),
        'avg_fixation_duration': np.clip(np.random.normal(loc=330.0, scale=45.0, size=n_dyslexic), 240.0, 480.0),
        'fixations_per_second': np.clip(np.random.normal(loc=4.8, scale=0.6, size=n_dyslexic), 3.5, 6.5),
        'saccade_velocity': np.clip(np.random.normal(loc=0.42, scale=0.10, size=n_dyslexic), 0.15, 0.65),
        'gaze_variance_y': np.clip(np.random.normal(loc=24.0, scale=6.0, size=n_dyslexic), 10.0, 45.0),
        'is_dyslexic': 1
    }

    df_control = pd.DataFrame(control_data)
    df_dyslexic = pd.DataFrame(dyslexic_data)

    df = pd.concat([df_control, df_dyslexic], ignore_index=True)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    return df


if __name__ == '__main__':
    df = generate_reading_dataset()
    print("Dataset generated successfully!")
    print(f"Shape: {df.shape}")
    print("\nClass distribution:")
    print(df['is_dyslexic'].value_counts())
    print("\nSample records:")
    print(df.head())
