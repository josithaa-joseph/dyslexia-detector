import logging
from flask import Flask, render_template, request, jsonify
import json
import numpy as np
from scipy import stats
import random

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

# load pre-trained model here in real app
# for this prototype, a simple statistical mock analysis is used

def mock_dyslexia_analysis(gaze_data):
    """
    A mock analysis function that simulates the ViT model.
    In reality, this would be a complex deep learning model.
    For now, we just calculate some simple statistics and invent a score.
    """
    if not gaze_data:
        return 0.5  # default uncertainty

    x_coords = [point['x'] for point in gaze_data]
    y_coords = [point['y'] for point in gaze_data]

    # Calculate basic metrics mentioned in the paper
    total_distance = 0
    for i in range(1, len(x_coords)):
        dx = x_coords[i] - x_coords[i-1]
        dy = y_coords[i] - y_coords[i-1]
        total_distance += np.sqrt(dx**2 + dy**2)

    avg_distance = total_distance / len(x_coords) if len(x_coords) > 1 else 0

    # Calculate "regressions" - movements to the left (for a left-to-right language)
    regressions = 0
    for i in range(1, len(x_coords)):
        if x_coords[i] < x_coords[i-1]:
            regressions += 1

    regression_ratio = regressions / len(x_coords) if len(x_coords) > 0 else 0

    # Mock "AI" logic: More regressions and erratic movement (high avg distance) -> higher risk score
    # This is a gross oversimplification for the prototype.
    risk_score = (regression_ratio * 0.6) + (min(avg_distance / 100, 1) * 0.4)

    # Add some randomness to make it feel more real, then clamp between 0 and 1.
    risk_score += random.uniform(-0.1, 0.1)
    return max(0.0, min(1.0, risk_score))

# Clearly-labeled weight constants for score_reading_metrics
WEIGHT_REGRESSION_RATIO = 0.50      # Weight for regression frequency (primary indicator)
WEIGHT_FIXATION_DURATION = 0.25    # Weight for abnormal fixation duration (short/erratic or long decoding struggle)
WEIGHT_FIXATION_RATE = 0.15        # Weight for abnormal fixation rate (fixations per second)
WEIGHT_SACCADE_VELOCITY = 0.10     # Weight for low saccade velocity (sluggish progressive movements)

def score_reading_metrics(metrics):
    """
    Computes a dyslexia risk score between 0.0 and 1.0 from structured reading metrics.

    Accepts a dictionary with keys:
      - regressionRatio (float): Proportion of fixations that are regressions (0.0 to 1.0).
      - avgFixationDuration (float): Average fixation duration in milliseconds.
      - fixationsPerSecond (float): Reading rate in fixations per second.
      - saccadeVelocity (float): Average saccade speed in px/ms.
      - fixationCount (int/float): Total number of recorded fixations.

    Returns:
      float: Risk score bounded between 0.0 (lowest risk) and 1.0 (highest risk).
             Returns 0.0 for empty or invalid metrics input.
    """
    if not metrics or not isinstance(metrics, dict):
        return 0.0

    fixation_count = metrics.get('fixationCount', 0)
    if fixation_count <= 0:
        return 0.0

    # 1. Regression Ratio Sub-Score (0.0 to 1.0)
    # Benchmark: >0.50 regression ratio indicates significant reading difficulty
    regression_ratio = metrics.get('regressionRatio', 0.0)
    s_regression = min(1.0, max(0.0, regression_ratio / 0.50))

    # 2. Fixation Duration Sub-Score (0.0 to 1.0)
    # Benchmark: Normal reading fixations range between 200ms and 300ms.
    # Deviations below 200ms (erratic/unstable) or above 300ms (decoding struggle) increase risk score.
    duration = metrics.get('avgFixationDuration', 250.0)
    if duration < 200.0:
        s_duration = min(1.0, (200.0 - duration) / 100.0)
    elif duration > 300.0:
        s_duration = min(1.0, (duration - 300.0) / 150.0)
    else:
        s_duration = 0.0

    # 3. Fixation Rate Sub-Score (0.0 to 1.0)
    # Benchmark: Normal reading rate is 2.0 to 4.0 fixations/sec.
    # Abnormally high (>4.0) or low (<2.0) rates increase risk score.
    rate = metrics.get('fixationsPerSecond', 3.0)
    if rate > 4.0:
        s_rate = min(1.0, (rate - 4.0) / 3.0)
    elif rate < 2.0:
        s_rate = min(1.0, (2.0 - rate) / 1.5)
    else:
        s_rate = 0.0

    # 4. Saccade Velocity Sub-Score (0.0 to 1.0)
    # Benchmark: Saccade speeds below 0.6 px/ms indicate sluggish progressive moves
    velocity = metrics.get('saccadeVelocity', 0.6)
    s_velocity = min(1.0, max(0.0, (0.6 - velocity) / 0.5)) if velocity < 0.6 else 0.0

    # Calculate weighted total score
    risk_score = (
        (WEIGHT_REGRESSION_RATIO * s_regression) +
        (WEIGHT_FIXATION_DURATION * s_duration) +
        (WEIGHT_FIXATION_RATE * s_rate) +
        (WEIGHT_SACCADE_VELOCITY * s_velocity)
    )

    return max(0.0, min(1.0, risk_score))

def get_recommendation(risk_score):
    """A mock recommender system based on the risk score."""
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
                'recommendation': recommendation,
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

        # 3. Compute score and recommendation
        risk_score = score_reading_metrics(metrics)
        recommendation = get_recommendation(risk_score)

        # Log calculated score and recommendation
        logger.info("Analysis success | Risk score: %.2f | Recommendation: %s", risk_score, recommendation)

        return jsonify({
            'success': True,
            'risk_score': round(risk_score, 2),
            'recommendation': recommendation,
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
