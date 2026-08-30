import os
import numpy as np
import pytest

import app


def test_mock_analysis_returns_default_for_empty_gaze_data():
    assert app.mock_dyslexia_analysis([]) == 0.5


def test_mock_analysis_without_regressions_has_no_regression_component(monkeypatch):
    monkeypatch.setattr(app.random, "uniform", lambda _low, _high: 0.0)
    gaze_data = [
        {"x": 0, "y": 0},
        {"x": 10, "y": 0},
        {"x": 20, "y": 0},
        {"x": 30, "y": 0},
        {"x": 40, "y": 0},
    ]

    # With no leftward moves, only the average-distance component remains.
    assert app.mock_dyslexia_analysis(gaze_data) == pytest.approx(0.032)


def test_mock_analysis_with_regressions_scores_higher(monkeypatch):
    monkeypatch.setattr(app.random, "uniform", lambda _low, _high: 0.0)
    no_regression_data = [
        {"x": 0, "y": 0},
        {"x": 10, "y": 0},
        {"x": 20, "y": 0},
        {"x": 30, "y": 0},
        {"x": 40, "y": 0},
    ]
    many_regression_data = [
        {"x": 40, "y": 0},
        {"x": 30, "y": 0},
        {"x": 20, "y": 0},
        {"x": 10, "y": 0},
        {"x": 0, "y": 0},
    ]

    assert app.mock_dyslexia_analysis(many_regression_data) > app.mock_dyslexia_analysis(
        no_regression_data
    )


@pytest.mark.parametrize(
    ("risk_score", "expected"),
    [
        (0.29, "Low risk detected. Recommended: Advanced phonics and fluency games."),
        (0.3, "Medium risk detected. Recommended: Focused phonological awareness and decoding exercises."),
        (0.69, "Medium risk detected. Recommended: Focused phonological awareness and decoding exercises."),
        (0.7, "High risk detected. Recommended: Intensive, multi-sensory literacy intervention. Consider professional assessment."),
    ],
)
def test_get_recommendation_uses_correct_risk_bands(risk_score, expected):
    assert app.get_recommendation(risk_score) == expected


def test_score_reading_metrics_low_risk():
    metrics = {
        "regressionRatio": 0.05,
        "avgFixationDuration": 240.0,
        "fixationsPerSecond": 3.0,
        "saccadeVelocity": 0.8,
        "fixationCount": 20,
    }
    score = app.score_reading_metrics(metrics)
    assert score < 0.3


def test_score_reading_metrics_high_risk():
    metrics = {
        "regressionRatio": 0.55,
        "avgFixationDuration": 110.0,
        "fixationsPerSecond": 5.5,
        "saccadeVelocity": 0.15,
        "fixationCount": 25,
    }
    score = app.score_reading_metrics(metrics)
    assert score > 0.7


@pytest.mark.parametrize(
    "invalid_input",
    [
        {},
        None,
        {"fixationCount": 0},
        {"fixationCount": -5},
        "invalid_string",
    ],
)
def test_score_reading_metrics_edge_cases(invalid_input):
    assert app.score_reading_metrics(invalid_input) == 0.0


@pytest.fixture
def client():
    app.app.config["TESTING"] = True
    with app.app.test_client() as client:
        yield client


def test_analyze_route_with_metrics_payload(client):
    payload = {
        "metrics": {
            "regressionRatio": 0.1,
            "avgFixationDuration": 230.0,
            "fixationsPerSecond": 3.2,
            "saccadeVelocity": 0.75,
            "fixationCount": 15,
        }
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 200
    data = response.get_json()
    assert data["success"] is True
    assert "risk_score" in data
    assert "ml_risk_score" in data
    assert "is_ml_prediction" in data
    assert "recommendation" in data
    assert "feature_metrics" in data
    assert "metrics" in data
    assert data["metrics"]["fixationCount"] == 15


def test_analyze_route_returns_ml_risk_score_and_feature_metrics(client):
    """Verify that /analyze returns ml_risk_score in 0-100 range and correct feature_metrics
    when the trained ML model is available."""
    import app as app_module

    payload = {
        "metrics": {
            "regressionRatio": 0.15,
            "avgFixationDuration": 230.0,
            "fixationsPerSecond": 3.2,
            "saccadeVelocity": 0.75,
            "gazeVarianceY": 10.0,
            "fixationCount": 20,
        }
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 200
    data = response.get_json()

    # ml_risk_score must be a percentage (0-100)
    ml_risk_score = data["ml_risk_score"]
    assert isinstance(ml_risk_score, float)
    assert 0.0 <= ml_risk_score <= 100.0

    # If the model file exists, is_ml_prediction should be True
    if os.path.exists(app_module.MODEL_PATH):
        assert data["is_ml_prediction"] is True

    # feature_metrics must expose all 5 model features
    feature_metrics = data["feature_metrics"]
    expected_keys = [
        "regression_ratio",
        "avg_fixation_duration",
        "fixations_per_second",
        "saccade_velocity",
        "gaze_variance_y",
    ]
    for key in expected_keys:
        assert key in feature_metrics, f"feature_metrics missing key: {key}"

    # Values should match the payload
    assert feature_metrics["regression_ratio"] == pytest.approx(0.15)
    assert feature_metrics["avg_fixation_duration"] == pytest.approx(230.0)
    assert feature_metrics["fixations_per_second"] == pytest.approx(3.2)
    assert feature_metrics["saccade_velocity"] == pytest.approx(0.75)
    assert feature_metrics["gaze_variance_y"] == pytest.approx(10.0)


def test_analyze_route_heuristic_fallback_when_no_model(client, monkeypatch):
    """When dyslexia_model is None, is_ml_prediction must be False and
    ml_risk_score should still be a valid percentage in 0-100 range."""
    import app as app_module

    monkeypatch.setattr(app_module, "dyslexia_model", None)

    payload = {
        "metrics": {
            "regressionRatio": 0.3,
            "avgFixationDuration": 250.0,
            "fixationsPerSecond": 3.0,
            "saccadeVelocity": 0.6,
            "gazeVarianceY": 12.0,
            "fixationCount": 10,
        }
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 200
    data = response.get_json()

    assert data["success"] is True
    assert data["is_ml_prediction"] is False
    ml_risk_score = data["ml_risk_score"]
    assert isinstance(ml_risk_score, float)
    assert 0.0 <= ml_risk_score <= 100.0


def test_analyze_route_missing_required_keys(client):
    payload = {
        "metrics": {
            "regressionRatio": 0.1,
            "fixationCount": 10,
        }
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 400
    data = response.get_json()
    assert data["success"] is False
    assert "Missing required metric key(s)" in data["error"]


def test_analyze_route_zero_fixations(client):
    payload = {
        "metrics": {
            "regressionRatio": 0.0,
            "avgFixationDuration": 0.0,
            "fixationsPerSecond": 0.0,
            "saccadeVelocity": 0.0,
            "fixationCount": 0,
        }
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 400
    data = response.get_json()
    assert data["success"] is False
    assert data["error"] == "Insufficient gaze data captured"



