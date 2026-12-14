"""Speculative sampling (Leviathan et al., 2023; Chen et al., 2023).

Each step:

1. The draft model ``q`` proposes ``k`` tokens autoregressively.
2. The target model ``p`` scores all ``k + 1`` prefixes. On real hardware this is a
   single batched forward pass, so it is counted as one target call here.
3. Drafted token ``x_i`` is accepted with probability ``min(1, p(x_i) / q(x_i))``.
4. On the first rejection, a replacement is sampled from ``norm(max(0, p - q))`` and the
   step ends. If all ``k`` drafts are accepted, a bonus token is sampled from ``p`` at
   position ``k + 1``.

This procedure emits tokens distributed exactly according to the target model.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from spec_decode_sim.models import LanguageModel
from spec_decode_sim.sampling import sample_token


@dataclass
class GenerationStats:
    """Counters collected during generation."""

    new_tokens: int = 0
    steps: int = 0
    proposed: int = 0
    accepted: int = 0
    rejected: int = 0
    target_calls: int = 0
    draft_calls: int = 0

    @property
    def acceptance_rate(self) -> float:
        """Fraction of drafted tokens that were accepted."""
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def alpha_estimate(self) -> float:
        """Per-token acceptance probability among drafts that were actually verified.

        Drafts after the first rejection in a step are never checked, so this is the
        quantity that matches ``alpha`` in the analytic cost model.
        """
        tested = self.accepted + self.rejected
        return self.accepted / tested if tested else 0.0

    @property
    def mean_accepted_per_step(self) -> float:
        return self.accepted / self.steps if self.steps else 0.0

    @property
    def tokens_per_target_call(self) -> float:
        return self.new_tokens / self.target_calls if self.target_calls else 0.0


@dataclass
class GenerationResult:
    tokens: list[int]
    stats: GenerationStats = field(default_factory=GenerationStats)


def autoregressive_generate(
    target: LanguageModel,
    prompt: Sequence[int],
    max_new_tokens: int,
    rng: np.random.Generator,
) -> GenerationResult:
    """Baseline: one target forward pass per generated token."""
    tokens = list(prompt)
    stats = GenerationStats()
    for _ in range(max_new_tokens):
        tokens.append(sample_token(target.probs(tokens), rng))
        stats.target_calls += 1
        stats.steps += 1
        stats.new_tokens += 1
    return GenerationResult(tokens[len(prompt) :], stats)


def speculative_step(
    target: LanguageModel,
    draft: LanguageModel,
    context: list[int],
    k: int,
    rng: np.random.Generator,
    stats: GenerationStats,
) -> list[int]:
    """Run one draft-then-verify step and return the newly emitted tokens (1 to k+1)."""
    # 1. Draft k tokens autoregressively.
    drafted: list[int] = []
    q_dists: list[np.ndarray] = []
    for _ in range(k):
        q = draft.probs(context + drafted)
        q_dists.append(q)
        drafted.append(sample_token(q, rng))
    stats.draft_calls += k
    stats.proposed += k

    # 2. Score all k + 1 prefixes with the target (one batched pass in practice).
    p_dists = [target.probs(context + drafted[:i]) for i in range(k + 1)]
    stats.target_calls += 1
    stats.steps += 1

    # 3. Accept/reject left to right.
    emitted: list[int] = []
    for i, x in enumerate(drafted):
        p, q = p_dists[i], q_dists[i]
        if rng.random() < min(1.0, p[x] / q[x]):
            emitted.append(x)
            stats.accepted += 1
            continue
        # 4. Rejected: resample from the residual distribution norm(max(0, p - q)).
        stats.rejected += 1
        residual = np.maximum(p - q, 0.0)
        total = residual.sum()
        emitted.append(sample_token(residual / total if total > 0 else p, rng))
        return emitted

    # All drafts accepted: the target pass already gives us one extra token for free.
    emitted.append(sample_token(p_dists[k], rng))
    return emitted


def speculative_generate(
    target: LanguageModel,
    draft: LanguageModel,
    prompt: Sequence[int],
    max_new_tokens: int,
    k: int,
    rng: np.random.Generator,
) -> GenerationResult:
    """Generate ``max_new_tokens`` tokens with speculative sampling.

    The draft length is clipped near the end so that exactly ``max_new_tokens`` tokens
    are produced (a step with ``k`` drafts emits at most ``k + 1`` tokens).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if target.vocab_size != draft.vocab_size:
        raise ValueError("target and draft must share a vocabulary")
    tokens = list(prompt)
    stats = GenerationStats()
    while stats.new_tokens < max_new_tokens:
        remaining = max_new_tokens - stats.new_tokens
        new = speculative_step(target, draft, tokens, min(k, remaining - 1), rng, stats)
        tokens.extend(new)
        stats.new_tokens += len(new)
    return GenerationResult(tokens[len(prompt) :], stats)
