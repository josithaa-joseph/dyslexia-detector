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
    assert "recommendation" in data
    assert "metrics" in data
    assert data["metrics"]["fixationCount"] == 15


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



