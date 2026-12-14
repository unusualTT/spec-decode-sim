"""Toy autoregressive language models.

The target is a seeded bigram model: the next-token distribution depends only on the
last token (or on a dedicated start row for an empty context). The draft is a copy of
the target whose logits are blended with independent noise, so a single ``mismatch``
knob in ``[0, 1]`` moves the draft from identical to the target (``0``) to unrelated
(``1``) and therefore controls the acceptance rate.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from spec_decode_sim.sampling import softmax, top_k_filter


@runtime_checkable
class LanguageModel(Protocol):
    """Anything that maps a token context to a next-token distribution."""

    vocab_size: int

    def probs(self, context: Sequence[int]) -> np.ndarray:
        """Return a normalised probability vector of length ``vocab_size``."""
        ...


class BigramLM:
    """Bigram language model defined by a ``(vocab_size + 1, vocab_size)`` logit table.

    Row ``i`` holds the logits after token ``i``; the final row is used for an empty
    context. Temperature and top-k are applied inside :meth:`probs`, so the returned
    vector is exactly the distribution the model samples from. Speculative sampling
    must compare these final (warped) distributions.
    """

    def __init__(
        self, logits: np.ndarray, temperature: float = 1.0, top_k: int | None = None
    ) -> None:
        logits = np.asarray(logits, dtype=np.float64)
        if logits.ndim != 2 or logits.shape[0] != logits.shape[1] + 1:
            raise ValueError("logits must have shape (vocab_size + 1, vocab_size)")
        self.logits = logits
        self.vocab_size = logits.shape[1]
        self.temperature = temperature
        self.top_k = top_k
        # The model is tiny, so precompute every row once.
        self._table = top_k_filter(softmax(logits, temperature), top_k)

    def probs(self, context: Sequence[int]) -> np.ndarray:
        row = context[-1] if len(context) else self.vocab_size
        return self._table[row]

    def transition_matrix(self) -> np.ndarray:
        """``(vocab_size, vocab_size)`` matrix with ``P[i, j] = p(j | i)``."""
        return self._table[: self.vocab_size]


def make_target(
    vocab_size: int = 64,
    seed: int = 0,
    sharpness: float = 3.0,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> BigramLM:
    """Create a random target model. Larger ``sharpness`` gives peakier distributions."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, sharpness, size=(vocab_size + 1, vocab_size))
    return BigramLM(logits, temperature=temperature, top_k=top_k)


def make_draft(
    target: BigramLM,
    mismatch: float = 0.2,
    seed: int = 1,
    temperature: float | None = None,
    top_k: int | None = None,
) -> BigramLM:
    """Create a draft model that approximates ``target``.

    The draft logits are ``(1 - mismatch) * target + mismatch * noise`` where the noise
    has the same scale as the target logits. Sampling settings default to the target's.
    """
    if not 0.0 <= mismatch <= 1.0:
        raise ValueError("mismatch must be in [0, 1]")
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, target.logits.std(), size=target.logits.shape)
    logits = (1.0 - mismatch) * target.logits + mismatch * noise
    return BigramLM(
        logits,
        temperature=target.temperature if temperature is None else temperature,
        top_k=target.top_k if top_k is None else top_k,
    )
