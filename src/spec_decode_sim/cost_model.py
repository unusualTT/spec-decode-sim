"""Analytic cost model for speculative decoding (Leviathan et al., 2023).

Assume each drafted token is accepted independently with probability ``alpha``, the
draft proposes ``k`` tokens per step, and one draft forward pass costs ``c`` times a
target forward pass. Then the expected number of tokens emitted per verification step
is a truncated geometric series

    E[tokens] = (1 - alpha^(k+1)) / (1 - alpha)

and each step costs ``k * c + 1`` target-pass equivalents, so the expected speedup
over plain autoregressive decoding is ``E[tokens] / (k * c + 1)``.
"""

from __future__ import annotations

from dataclasses import dataclass


def _check(alpha: float, k: int, c: float = 0.0) -> None:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if k < 0:
        raise ValueError("k must be >= 0")
    if c < 0:
        raise ValueError("cost ratio c must be >= 0")


def expected_tokens_per_step(alpha: float, k: int) -> float:
    """Expected tokens produced per target forward pass (accepted drafts + 1)."""
    _check(alpha, k)
    if alpha == 1.0:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def expected_speedup(alpha: float, k: int, c: float) -> float:
    """Expected wall-time speedup versus autoregressive decoding with the target."""
    _check(alpha, k, c)
    return expected_tokens_per_step(alpha, k) / (k * c + 1.0)


@dataclass(frozen=True)
class TheoryRow:
    k: int
    tokens_per_step: float
    speedup: float


def theory_table(alpha: float, c: float, k_max: int = 10) -> list[TheoryRow]:
    """Expected tokens/step and speedup for ``k = 1 .. k_max``."""
    return [
        TheoryRow(k, expected_tokens_per_step(alpha, k), expected_speedup(alpha, k, c))
        for k in range(1, k_max + 1)
    ]


def optimal_k(alpha: float, c: float, k_max: int = 64) -> tuple[int, float]:
    """Return ``(k, speedup)`` maximising expected speedup over ``k = 0 .. k_max``.

    ``k = 0`` means plain decoding (speedup 1.0); it wins when the draft is too
    expensive or too inaccurate for speculation to pay off. Ties go to the smaller k.
    """
    best_k, best = 0, 1.0
    for k in range(1, k_max + 1):
        s = expected_speedup(alpha, k, c)
        if s > best + 1e-12:
            best_k, best = k, s
    return best_k, best
