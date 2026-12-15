import unittest

import numpy as np
import pandas as pd

from scripts.markov import fit_tpm, fundamental_matrix, state_evolution, steady_state


class TransitionTests(unittest.TestCase):
    def setUp(self):
        # Each transient state has an exit, so the transient block is invertible.
        self.panel = pd.DataFrame({
            "state_idx": [0, 0, 0, 1, 2, 3, 4, 5, 0, 0],
            "next_state_idx": [0, 1, 5, 2, 3, 4, 4, 5, None, 4],
            "vintage": [2020] * 9 + [2021],
        })

    def test_counts_and_vintage_filter(self):
        counts, matrix = fit_tpm(self.panel, vintage=2020)
        self.assertEqual(counts.sum(), 8)
        np.testing.assert_allclose(matrix.sum(axis=1), 1)
        np.testing.assert_allclose(matrix[0], [1/3, 1/3, 0, 0, 0, 1/3])

    def test_absorption(self):
        _, matrix = fit_tpm(self.panel, vintage=2020)
        probabilities = fundamental_matrix(matrix)["B"]
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        np.testing.assert_allclose(probabilities[0], [0.5, 0.5])
        evolution = state_evolution(matrix, np.eye(6)[0], 50)
        np.testing.assert_allclose(evolution[-1, 4:], probabilities[0])
        np.testing.assert_allclose(steady_state(matrix)[4:], probabilities[0])

    def test_stress_preserves_terminal_states(self):
        _, matrix = fit_tpm(self.panel, vintage=2020, stress_multiplier=1.75)
        np.testing.assert_allclose(matrix.sum(axis=1), 1)
        np.testing.assert_allclose(matrix[4:], np.eye(6)[4:])
        self.assertGreater(fundamental_matrix(matrix)["B"][0, 0], 0.5)
