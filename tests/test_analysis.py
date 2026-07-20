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
