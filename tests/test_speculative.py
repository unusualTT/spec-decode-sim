import numpy as np
import pytest

from spec_decode_sim.models import BigramLM, LanguageModel, make_draft, make_target
from spec_decode_sim.sampling import sample_token, softmax, top_k_filter
from spec_decode_sim.speculative import autoregressive_generate, speculative_generate


def marginals(model: BigramLM, start: int, steps: int) -> list[np.ndarray]:
    """Exact distribution of each generated position under the target bigram model."""
    dist = model.probs([start])
    out = [dist]
    for _ in range(steps - 1):
        dist = dist @ model.transition_matrix()
        out.append(dist)
    return out


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    return 0.5 * float(np.abs(p - q).sum())


@pytest.mark.parametrize("k", [1, 3])
def test_speculative_sampling_preserves_target_distribution(k):
    vocab, n_runs, n_tokens = 6, 20_000, 3
    target = make_target(vocab, seed=3, sharpness=1.5)
    # A heavily mismatched draft so that the rejection/residual path is exercised.
    draft = make_draft(target, mismatch=0.8, seed=4)
    rng = np.random.default_rng(123)

    counts = np.zeros((n_tokens, vocab))
    accepted = proposed = 0
    for _ in range(n_runs):
        res = speculative_generate(target, draft, [0], n_tokens, k, rng)
        counts[np.arange(n_tokens), res.tokens] += 1
        accepted += res.stats.accepted
        proposed += res.stats.proposed
    assert 0.1 < accepted / proposed < 0.9  # both branches are actually taken

    for pos, exact in enumerate(marginals(target, 0, n_tokens)):
        empirical = counts[pos] / n_runs
        # TV between an empirical histogram and the truth shrinks like sqrt(V / N);
        # with V=6, N=20k that is ~0.01, so 0.02 is a comfortable bound.
        assert total_variation(empirical, exact) < 0.02
        # Pearson chi-square, df = 5. The 99.9th percentile is ~20.5.
        chi2 = float((((counts[pos] - n_runs * exact) ** 2) / (n_runs * exact)).sum())
        assert chi2 < 20.5


def test_draft_distribution_alone_would_fail_the_same_check():
    """Sanity check that the test above has power: the draft's marginal differs."""
    target = make_target(6, seed=3, sharpness=1.5)
    draft = make_draft(target, mismatch=0.8, seed=4)
    assert total_variation(target.probs([0]), draft.probs([0])) > 0.1


def test_identical_draft_accepts_everything():
    target = make_target(32, seed=0)
    res = speculative_generate(target, target, [1], 200, 4, np.random.default_rng(0))
    assert res.stats.acceptance_rate == 1.0
    assert res.stats.rejected == 0
    # 200 tokens in steps of k + 1 = 5 tokens.
    assert res.stats.target_calls == 40


def test_exact_token_count_and_stats_consistency():
    target = make_target(16, seed=0)
    draft = make_draft(target, mismatch=0.4, seed=1)
    for n in (1, 2, 7, 50):
        res = speculative_generate(target, draft, [2, 3], n, 4, np.random.default_rng(n))
        s = res.stats
        assert len(res.tokens) == n == s.new_tokens
        # Every step emits its accepted drafts plus exactly one extra token.
        assert s.new_tokens == s.accepted + s.steps
        assert s.steps == s.target_calls
        assert s.draft_calls == s.proposed
        assert all(0 <= t < 16 for t in res.tokens)


def test_seeded_runs_are_deterministic():
    target = make_target(32, seed=0)
    draft = make_draft(target, mismatch=0.3, seed=1)
    a = speculative_generate(target, draft, [0], 100, 3, np.random.default_rng(7))
    b = speculative_generate(target, draft, [0], 100, 3, np.random.default_rng(7))
    c = speculative_generate(target, draft, [0], 100, 3, np.random.default_rng(8))
    assert a.tokens == b.tokens and a.stats == b.stats
    assert a.tokens != c.tokens


def test_autoregressive_baseline_counts_one_pass_per_token():
    target = make_target(8, seed=0)
    res = autoregressive_generate(target, [], 25, np.random.default_rng(0))
    assert len(res.tokens) == 25 and res.stats.target_calls == 25


def test_acceptance_falls_with_mismatch():
    target = make_target(32, seed=0)
    rates = []
    for m in (0.0, 0.2, 0.5, 0.9):
        draft = make_draft(target, mismatch=m, seed=1)
        res = speculative_generate(target, draft, [0], 1000, 4, np.random.default_rng(0))
        rates.append(res.stats.alpha_estimate)
    assert rates[0] == 1.0
    assert rates == sorted(rates, reverse=True)


def test_models_satisfy_protocol_and_normalise():
    target = make_target(10, seed=0, top_k=3)
    assert isinstance(target, LanguageModel)
    p = target.probs([4])
    assert p.shape == (10,) and p.sum() == pytest.approx(1.0)
    assert np.count_nonzero(p) == 3
    assert target.probs([]).sum() == pytest.approx(1.0)


def test_sampling_helpers():
    logits = np.array([1.0, 2.0, 3.0])
    assert softmax(logits).sum() == pytest.approx(1.0)
    assert softmax(logits, temperature=0).tolist() == [0.0, 0.0, 1.0]
    # Lower temperature sharpens the distribution.
    assert softmax(logits, 0.5)[2] > softmax(logits, 1.0)[2]
    assert top_k_filter(softmax(logits), 1).tolist() == [0.0, 0.0, 1.0]
    rng = np.random.default_rng(0)
    assert {sample_token(np.array([0.0, 1.0, 0.0]), rng) for _ in range(50)} == {1}
