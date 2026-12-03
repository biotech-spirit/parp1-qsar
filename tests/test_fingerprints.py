"""Tests for src/fingerprints.py (ECFP4, radius 2, 2048 bits)."""

import numpy as np
from rdkit import Chem

import fingerprints as fp

CAFFEINE = "Cn1c(=O)c2c(ncn2C)n(C)c1=O"


class TestFingerprintMatrix:
    def test_determinism(self):
        """The same molecule must always produce the same bit vector."""
        mols, bad = fp.молекулы_из_smiles([CAFFEINE, CAFFEINE])
        assert not bad
        X = fp.матрица_признаков(mols)
        assert np.array_equal(X[0], X[1])

    def test_shape_and_dtype(self):
        """Feature matrix is (n_molecules, 2048) with dtype uint8."""
        mols, _ = fp.молекулы_из_smiles([CAFFEINE, "CCO", "c1ccccc1"])
        X = fp.матрица_признаков(mols)
        assert X.shape == (3, 2048)
        assert X.dtype == np.uint8

    def test_bad_smiles_reported(self):
        """Unparseable SMILES yield None molecules and land in the bad list."""
        smiles = ["CCO", "not_a_smiles", "C1CC", CAFFEINE]
        mols, bad = fp.молекулы_из_smiles(smiles)
        assert bad == [1, 2]
        assert mols[1] is None and mols[2] is None
        assert mols[0] is not None and mols[3] is not None
        # Bad molecules produce an all-zero feature row, not garbage.
        X = fp.матрица_признаков(mols)
        assert (X[1] == 0).all() and (X[2] == 0).all()
        assert X[0].sum() > 0
