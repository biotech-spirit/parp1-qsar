"""Smoke test for the predict logic on a tiny committed fixture.

src/predict.py does not exist yet (Agent 3 deliverable pending), so this
test exercises the prediction pipeline directly: train a small RandomForest
(10 trees, same hyperparameters as the project model) on 12 fixture
molecules and verify that class probabilities are finite and within [0, 1].

The fixture (tests/fixtures/molecules_sample.csv) is a 12-row excerpt of
data/processed/train_strict.csv; data/processed itself is gitignored, so
the fixture keeps the test runnable on a fresh clone.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import fingerprints as fp

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "molecules_sample.csv"


def test_rf_predict_proba_sane_on_fixture():
    df = pd.read_csv(FIXTURE, encoding="utf-8-sig")
    assert len(df) >= 10, "fixture must contain ~10 molecules"

    mols, bad = fp.молекулы_из_smiles(df["canonical_smiles"])
    assert not bad, "fixture contains unparseable SMILES"
    X = fp.матрица_признаков(mols)
    y = df["активный"].to_numpy()

    clf = RandomForestClassifier(
        n_estimators=10, max_features="sqrt", min_samples_leaf=1,
        random_state=42,
    )
    clf.fit(X, y)
    proba = clf.predict_proba(X)

    assert proba.shape == (len(df), 2)
    assert not np.isnan(proba).any(), "predict_proba returned NaN"
    assert (proba >= 0.0).all() and (proba <= 1.0).all(), "proba outside [0, 1]"
    assert np.allclose(proba.sum(axis=1), 1.0), "class probabilities must sum to 1"
