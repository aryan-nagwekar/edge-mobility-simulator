"""Verify joint policy evaluation against a dense linear solve and on paper grid7."""
import numpy as np

from analysis.validate_optimal import evaluate_joint, validate_grid7


def test_joint_policy_equation_matches_dense_linear_solve():
    p = np.array([[0.2, 0.8], [0.6, 0.4]])
    tx = np.array([[0, 2], [2, 0]])
    mig = np.array([[0, 1], [1, 0]])
    sync = np.array([[0, 0.5], [0.5, 0]])
    states = list(np.ndindex((2, 2, 2, 2)))
    staying = np.array([state[:2] for state in states]).reshape(2, 2, 2, 2, 2)
    reversing = 1 - staying
    value, bound = evaluate_joint(p, p, tx, mig, sync, [staying, reversing], 0.9)
    transition, immediate = np.zeros((16, 16)), np.zeros(16)
    for index, (m1, m2, n1, n2) in enumerate(states):
        for a1, a2 in ((m1, m2), (1 - m1, 1 - m2)):
            for x, y in np.ndindex((2, 2)):
                probability = 0.5 * p[n1, x] * p[n2, y]
                transition[index, states.index((a1, a2, x, y))] += probability
                immediate[index] += probability * (
                    tx[x, a1] + tx[y, a2] + mig[m1, a1] + mig[m2, a2] + sync[a1, a2])
    reference = np.linalg.solve(np.eye(16) - 0.9 * transition, immediate)
    np.testing.assert_allclose(value.ravel(), reference, atol=1e-9, rtol=0)
    assert bound < 1e-9


def test_joint_grid7_exact_policy_dominance():
    solution, comparisons = validate_grid7()
    assert len(comparisons) == 7
    assert solution.value.size == 147456
    assert min(row["min_gap_to_optimal"] for row in comparisons) >= -2e-7
