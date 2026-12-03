"""Tests for src/threshold_cv.py:метрики (F1, balanced accuracy, etc.).

Hand-computed example: y = [0, 0, 1, 1], proba = [0.1, 0.6, 0.4, 0.9],
threshold 0.5 -> predictions [0, 1, 0, 1], i.e. TP=1, FP=1, FN=1, TN=1.
Hence precision = recall = F1 = 0.5, specificity = 0.5, balanced acc = 0.5.
"""

import numpy as np
import pytest

from threshold_cv import метрики


def test_metrics_hand_computed():
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.6, 0.4, 0.9])
    m = метрики(y, proba, 0.5)
    assert m["F1"] == pytest.approx(0.5)
    assert m["сбал"] == pytest.approx(0.5)
    assert m["точн"] == pytest.approx(0.5)
    assert m["полн"] == pytest.approx(0.5)


def test_metrics_perfect_threshold():
    """A perfectly separating threshold must give 1.0 across the board."""
    y = np.array([0, 0, 0, 1, 1, 1])
    proba = np.array([0.05, 0.2, 0.4, 0.6, 0.8, 0.95])
    m = метрики(y, proba, 0.5)
    assert m["F1"] == pytest.approx(1.0)
    assert m["сбал"] == pytest.approx(1.0)
    assert m["точн"] == pytest.approx(1.0)
    assert m["полн"] == pytest.approx(1.0)


def test_metrics_zero_division_safe():
    """No predicted positives -> precision/F1 must be 0, not an exception."""
    y = np.array([0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.4])
    m = метрики(y, proba, 0.5)
    assert m["F1"] == 0.0
    assert m["точн"] == 0.0
    assert m["полн"] == 0.0
