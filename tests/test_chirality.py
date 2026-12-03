"""Tests for chirality handling of the fingerprint generators.

(R)- and (S)-alanine differ only in the stereo tag of the alpha carbon.
The project's main generator is achiral (includeChirality=False), so both
enantiomers must collapse to the SAME fingerprint; the chiral variant in
src/fingerprints_chiral.py must distinguish them.
"""

import numpy as np
from rdkit import Chem

import fingerprints as fp
import fingerprints_chiral as fpc

ALANINE_R = "C[C@H](N)C(O)=O"
ALANINE_S = "C[C@@H](N)C(O)=O"


def _fp_pair(generator):
    mols = [Chem.MolFromSmiles(ALANINE_R), Chem.MolFromSmiles(ALANINE_S)]
    assert all(m is not None for m in mols)
    return [generator.GetFingerprintAsNumPy(m) for m in mols]


class TestChirality:
    def test_achiral_generator_collapses_enantiomers(self):
        gen = fp.получить_генератор()
        a, b = _fp_pair(gen)
        assert np.array_equal(a, b)

    def test_chiral_generator_separates_enantiomers(self):
        gen = fpc.получить_генератор()
        a, b = _fp_pair(gen)
        assert not np.array_equal(a, b)
