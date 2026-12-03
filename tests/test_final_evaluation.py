"""Guard rails on results/final_evaluation.csv.

If the pipeline is accidentally broken or rerun with different settings,
the headline strict-split metrics must stay in the published ranges
(ROC-AUC 0.85-0.88, RMSE 0.90-0.93, seed 42).
"""

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "results" / "final_evaluation.csv"


@pytest.fixture(scope="module")
def metrics():
    assert CSV.exists(), "results/final_evaluation.csv is missing"
    df = pd.read_csv(CSV, encoding="utf-8-sig")
    return df.set_index("деление")


class TestFinalEvaluation:
    def test_both_splits_present(self, metrics):
        assert "по каркасам" in metrics.index
        assert "строгое" in metrics.index

    def test_strict_roc_auc_in_range(self, metrics):
        auc = metrics.loc["строгое", "ТЕСТ_ROC_AUC"]
        assert 0.85 <= auc <= 0.88, f"strict ROC-AUC {auc} out of range"

    def test_strict_rmse_in_range(self, metrics):
        rmse = metrics.loc["строгое", "ТЕСТ_RMSE"]
        assert 0.90 <= rmse <= 0.93, f"strict RMSE {rmse} out of range"
