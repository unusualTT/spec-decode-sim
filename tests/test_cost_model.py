import math

import pytest

from spec_decode_sim.cost_model import (
    expected_speedup,
    expected_tokens_per_step,
    optimal_k,
    theory_table,
)


def test_tokens_per_step_matches_geometric_sum():
    alpha, k = 0.7, 5
    assert expected_tokens_per_step(alpha, k) == pytest.approx(sum(alpha**i for i in range(k + 1)))


def test_alpha_zero_gives_one_token_per_step():
    for k in range(6):
        assert expected_tokens_per_step(0.0, k) == 1.0
    # With alpha = 0 speculation only adds draft cost.
    assert expected_speedup(0.0, 4, 0.1) == pytest.approx(1 / 1.4)


def test_alpha_one_is_continuous_limit():
    k = 6
    assert expected_tokens_per_step(1.0, k) == k + 1
    assert expected_tokens_per_step(1 - 1e-9, k) == pytest.approx(k + 1, rel=1e-6)
    assert expected_speedup(1.0, k, 0.0) == k + 1


def test_k_zero_is_plain_decoding():
    assert expected_tokens_per_step(0.9, 0) == 1.0
    assert expected_speedup(0.9, 0, 0.5) == 1.0


def test_speedup_formula():
    alpha, k, c = 0.8, 4, 0.1
    expected = (1 - alpha ** (k + 1)) / (1 - alpha) / (k * c + 1)
    assert expected_speedup(alpha, k, c) == pytest.approx(expected)


def test_optimal_k_matches_brute_force():
    for alpha in (0.5, 0.8, 0.95):
        for c in (0.01, 0.1, 0.3):
            k, s = optimal_k(alpha, c, k_max=40)
            best = max(range(1, 41), key=lambda j: expected_speedup(alpha, j, c))
            assert k == best
            assert s == pytest.approx(expected_speedup(alpha, best, c))


def test_optimal_k_zero_when_speculation_does_not_pay():
    assert optimal_k(0.1, 1.0) == (0, 1.0)


def test_free_perfect_draft_wants_max_k():
    k, s = optimal_k(1.0, 0.0, k_max=16)
    assert k == 16 and math.isclose(s, 17)


def test_theory_table_shape():
    rows = theory_table(0.8, 0.1, k_max=5)
    assert [r.k for r in rows] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("alpha,k,c", [(-0.1, 1, 0.1), (1.1, 1, 0.1), (0.5, -1, 0.1), (0.5, 1, -1)])
def test_invalid_inputs(alpha, k, c):
    with pytest.raises(ValueError):
        expected_speedup(alpha, k, c)
