"""Empirical benchmark: measured speculative decoding cost versus the analytic model.

Cost is counted in target-forward-pass equivalents rather than wall time, which is what
the analytic model predicts and what dominates on memory-bandwidth-bound hardware.
A draft forward pass costs ``cost_ratio`` target passes.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from spec_decode_sim.cost_model import expected_speedup
from spec_decode_sim.models import make_draft, make_target
from spec_decode_sim.speculative import autoregressive_generate, speculative_generate


@dataclass(frozen=True)
class BenchConfig:
    mismatch: float = 0.2
    tokens: int = 2000
    seed: int = 0
    vocab_size: int = 64
    cost_ratio: float = 0.1
    temperature: float = 1.0


@dataclass(frozen=True)
class BenchRow:
    k: int
    alpha: float
    acceptance_rate: float
    mean_accepted_per_step: float
    tokens_per_target_call: float
    empirical_speedup: float
    analytic_speedup: float


def run_bench(ks: Iterable[int], cfg: BenchConfig) -> list[BenchRow]:
    """Run baseline and speculative decoding for each ``k`` and compare costs."""
    target = make_target(cfg.vocab_size, seed=cfg.seed, temperature=cfg.temperature)
    draft = make_draft(target, mismatch=cfg.mismatch, seed=cfg.seed + 1)
    prompt = [0]

    baseline = autoregressive_generate(
        target, prompt, cfg.tokens, np.random.default_rng(cfg.seed)
    ).stats
    baseline_cost = baseline.target_calls  # one target pass per token

    rows = []
    for k in ks:
        stats = speculative_generate(
            target, draft, prompt, cfg.tokens, k, np.random.default_rng(cfg.seed)
        ).stats
        cost = stats.target_calls + cfg.cost_ratio * stats.draft_calls
        alpha = stats.alpha_estimate
        rows.append(
            BenchRow(
                k=k,
                alpha=alpha,
                acceptance_rate=stats.acceptance_rate,
                mean_accepted_per_step=stats.mean_accepted_per_step,
                tokens_per_target_call=stats.tokens_per_target_call,
                empirical_speedup=baseline_cost / cost,
                analytic_speedup=expected_speedup(alpha, k, cfg.cost_ratio),
            )
        )
    return rows
