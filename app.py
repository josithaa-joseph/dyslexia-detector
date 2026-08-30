import logging
import os
import random
import json
import joblib
import numpy as np

from scipy import stats
from flask import Flask, render_template, request, jsonify

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Required metric keys expected in the /analyze request payload
REQUIRED_METRIC_KEYS = [
    'regressionRatio',
    'avgFixationDuration',
    'fixationsPerSecond',
    'saccadeVelocity',
    'fixationCount'
]

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'ml', 'dyslexia_model.pkl')
dyslexia_model = None
FEATURE_IMPORTANCES = {}
FEATURE_COLS = [
    'regression_ratio',
    'avg_fixation_duration',
    'fixations_per_second',
    'saccade_velocity',
    'gaze_variance_y'
]


def load_ml_model():
    global dyslexia_model, FEATURE_IMPORTANCES
    if os.path.exists(MODEL_PATH):
        try:
            dyslexia_model = joblib.load(MODEL_PATH)
            if hasattr(dyslexia_model, 'feature_importances_'):
                FEATURE_IMPORTANCES = {
                    feat: round(float(imp), 4)
                    for feat, imp in zip(FEATURE_COLS, dyslexia_model.feature_importances_)
                }
            logger.info("Loaded dyslexia ML model successfully from %s", MODEL_PATH)
        except Exception as err:
            logger.error("Failed to load ML model from %s: %s", MODEL_PATH, err)
            dyslexia_model = None
            FEATURE_IMPORTANCES = {}
    else:
        logger.warning("ML model file not found at %s. Falling back to heuristic scoring.", MODEL_PATH)


load_ml_model()


def mock_dyslexia_analysis(gaze_data):
    """
    A mock analysis function that simulates eye-tracking metrics analysis.
    For legacy gazeData payloads, calculates basic statistics and returns a risk score.
    """
    if not gaze_data:
        return 0.5  # default uncertainty

    x_coords = [point['x'] for point in gaze_data]
    y_coords = [point['y'] for point in gaze_data]

    total_distance = 0
    for i in range(1, len(x_coords)):
        dx = x_coords[i] - x_coords[i-1]
        dy = y_coords[i] - y_coords[i-1]
        total_distance += np.sqrt(dx**2 + dy**2)

    avg_distance = total_distance / len(x_coords) if len(x_coords) > 1 else 0

    regressions = 0
    for i in range(1, len(x_coords)):
        if x_coords[i] < x_coords[i-1]:
            regressions += 1

    regression_ratio = regressions / len(x_coords) if len(x_coords) > 0 else 0

    risk_score = (regression_ratio * 0.6) + (min(avg_distance / 100, 1) * 0.4)
    risk_score += random.uniform(-0.1, 0.1)
    return max(0.0, min(1.0, risk_score))


# Clearly-labeled weight constants for score_reading_metrics
WEIGHT_REGRESSION_RATIO = 0.50      # Weight for regression frequency (primary indicator)
WEIGHT_FIXATION_DURATION = 0.25    # Weight for abnormal fixation duration
WEIGHT_FIXATION_RATE = 0.15        # Weight for abnormal fixation rate
WEIGHT_SACCADE_VELOCITY = 0.10     # Weight for low saccade velocity


def score_reading_metrics(metrics):
    """
    Computes a heuristic dyslexia risk score between 0.0 and 1.0 from structured reading metrics.
    """
    if not metrics or not isinstance(metrics, dict):
        return 0.0

    fixation_count = metrics.get('fixationCount', 0)
    if fixation_count <= 0:
        return 0.0

    # 1. Regression Ratio Sub-Score
    regression_ratio = metrics.get('regressionRatio', metrics.get('regression_ratio', 0.0))
    s_regression = min(1.0, max(0.0, regression_ratio / 0.50))

    # 2. Fixation Duration Sub-Score
    duration = metrics.get('avgFixationDuration', metrics.get('avg_fixation_duration', 250.0))
    if duration < 200.0:
        s_duration = min(1.0, (200.0 - duration) / 100.0)
    elif duration > 300.0:
        s_duration = min(1.0, (duration - 300.0) / 150.0)
    else:
        s_duration = 0.0

    # 3. Fixation Rate Sub-Score
    rate = metrics.get('fixationsPerSecond', metrics.get('fixations_per_second', 3.0))
    if rate > 4.0:
        s_rate = min(1.0, (rate - 4.0) / 3.0)
    elif rate < 2.0:
        s_rate = min(1.0, (2.0 - rate) / 1.5)
    else:
        s_rate = 0.0

    # 4. Saccade Velocity Sub-Score
    velocity = metrics.get('saccadeVelocity', metrics.get('saccade_velocity', 0.6))
    s_velocity = min(1.0, max(0.0, (0.6 - velocity) / 0.5)) if velocity < 0.6 else 0.0

    risk_score = (
        (WEIGHT_REGRESSION_RATIO * s_regression) +
        (WEIGHT_FIXATION_DURATION * s_duration) +
        (WEIGHT_FIXATION_RATE * s_rate) +
        (WEIGHT_SACCADE_VELOCITY * s_velocity)
    )

    return max(0.0, min(1.0, risk_score))


def get_recommendation(risk_score):
    """A recommender system based on the risk score."""
    if risk_score < 0.3:
        return "Low risk detected. Recommended: Advanced phonics and fluency games."
    elif risk_score < 0.7:
        return "Medium risk detected. Recommended: Focused phonological awareness and decoding exercises."
    else:
        return "High risk detected. Recommended: Intensive, multi-sensory literacy intervention. Consider professional assessment."


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.get_json() or {}

        # Support legacy gazeData payload
        if 'gazeData' in data and 'metrics' not in data:
            gaze_data = data.get('gazeData', [])
            if not gaze_data:
                logger.warning("Validation failure: empty legacy gazeData payload")
                return jsonify({'success': False, 'error': 'Insufficient gaze data captured'}), 400

            risk_score = mock_dyslexia_analysis(gaze_data)
            recommendation = get_recommendation(risk_score)
            logger.info("Processed legacy gazeData (%d points) | Risk score: %.2f", len(gaze_data), risk_score)
            return jsonify({
                'success': True,
                'risk_score': round(risk_score, 2),
                'ml_risk_score': round(risk_score, 2),
                'recommendation': recommendation,
                'feature_importances': FEATURE_IMPORTANCES,
                'metrics': {}
            })

        # Extract metrics payload
        metrics = data.get('metrics', data)
        if not isinstance(metrics, dict):
            logger.warning("Validation failure: invalid payload type %s", type(metrics))
            return jsonify({'success': False, 'error': 'Invalid metrics payload structure'}), 400

        # 1. Validate required metric keys
        missing_keys = [key for key in REQUIRED_METRIC_KEYS if key not in metrics]
        if missing_keys:
            err_msg = f"Missing required metric key(s): {', '.join(missing_keys)}"
            logger.warning("Validation failure: %s", err_msg)
            return jsonify({'success': False, 'error': err_msg}), 400

        # 2. Check for zero fixations
        fixation_count = metrics.get('fixationCount', 0)
        if fixation_count == 0:
            err_msg = "Insufficient gaze data captured"
            logger.warning("Validation failure: fixationCount == 0")
            return jsonify({'success': False, 'error': err_msg}), 400

        # Log incoming metrics
        logger.info("Incoming metrics payload: %s", metrics)

        # 3. Compute heuristic score
        risk_score = score_reading_metrics(metrics)

        # 4. Extract feature vector and compute ML risk score using loaded model
        reg_ratio = float(metrics.get('regressionRatio', metrics.get('regression_ratio', 0.0)))
        avg_dur = float(metrics.get('avgFixationDuration', metrics.get('avg_fixation_duration', 250.0)))
        fix_rate = float(metrics.get('fixationsPerSecond', metrics.get('fixations_per_second', 3.0)))
        sac_vel = float(metrics.get('saccadeVelocity', metrics.get('saccade_velocity', 0.6)))
        gaze_var_y = float(metrics.get('gazeVarianceY', metrics.get('gaze_variance_y', 10.0)))

        # Build 2D NumPy array in the model's feature order:
        # [regression_ratio, avg_fixation_duration, fixations_per_second, saccade_velocity, gaze_variance_y]
        features = np.array([[reg_ratio, avg_dur, fix_rate, sac_vel, gaze_var_y]])

        feature_metrics = {
            'regression_ratio': reg_ratio,
            'avg_fixation_duration': avg_dur,
            'fixations_per_second': fix_rate,
            'saccade_velocity': sac_vel,
            'gaze_variance_y': gaze_var_y,
        }

        is_ml_prediction = False
        if dyslexia_model is not None:
            try:
                prob = dyslexia_model.predict_proba(features)[0][1]
                ml_risk_score = float(prob * 100)
                is_ml_prediction = True
            except Exception as err:
                logger.error("Error during ML model inference: %s", err)
                ml_risk_score = round(risk_score * 100, 2)
        else:
            ml_risk_score = round(risk_score * 100, 2)

        # Use ml_risk_score (or primary score) for recommendation; convert back to 0-1 scale
        recommendation = get_recommendation(ml_risk_score / 100.0)

        # Log calculated scores and recommendation
        logger.info(
            "Analysis success | Heuristic score: %.2f | ML risk score: %.2f | Recommendation: %s",
            risk_score, ml_risk_score, recommendation
        )

        return jsonify({
            'success': True,
            'risk_score': round(risk_score, 2),
            'ml_risk_score': ml_risk_score,
            'is_ml_prediction': is_ml_prediction,
            'recommendation': recommendation,
            'feature_importances': FEATURE_IMPORTANCES,
            'feature_metrics': feature_metrics,
            'metrics': metrics
        })

    except Exception as e:
        logger.error("Unexpected error during /analyze: %s", str(e), exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


if __name__ == '__main__':
    app.run(debug=True, port=5001)
