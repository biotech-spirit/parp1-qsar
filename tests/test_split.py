"""Tests for the strict scaffold split (train_strict / test_strict).

data/processed/*.csv is gitignored (too large for the repo), so these
tests skip cleanly on a fresh clone where the files are absent.
"""

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ROOT / "data" / "processed" / "train_strict.csv"
TEST = ROOT / "data" / "processed" / "test_strict.csv"

pytestmark = pytest.mark.skipif(
    not (TRAIN.exists() and TEST.exists()),
    reason="data/processed/*.csv is gitignored; split files absent on fresh clone",
)


@pytest.fixture(scope="module")
def split_frames():
    train = pd.read_csv(TRAIN, encoding="utf-8-sig")
    test = pd.read_csv(TEST, encoding="utf-8-sig")
    return train, test


class TestStrictSplit:
    def test_no_molecule_overlap(self, split_frames):
        train, test = split_frames
        overlap = set(train["molecule_chembl_id"]) & set(test["molecule_chembl_id"])
        assert not overlap, f"train/test share {len(overlap)} molecules"

    def test_no_scaffold_overlap(self, split_frames):
        train, test = split_frames
        overlap = set(train["scaffold"]) & set(test["scaffold"])
        assert not overlap, f"train/test share {len(overlap)} scaffolds"
