"""Sampling helpers: temperature, top-k filtering and categorical draws."""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax over the last axis with temperature scaling.

    ``temperature == 0`` yields a one-hot distribution on the argmax (greedy).
    """
    logits = np.asarray(logits, dtype=np.float64)
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if temperature == 0:
        out = np.zeros_like(logits)
        np.put_along_axis(out, np.argmax(logits, axis=-1)[..., None], 1.0, axis=-1)
        return out
    z = logits / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def top_k_filter(probs: np.ndarray, k: int | None) -> np.ndarray:
    """Keep the ``k`` most likely tokens and renormalise. ``None``/``0`` disables it."""
    probs = np.asarray(probs, dtype=np.float64)
    if not k or k >= probs.shape[-1]:
        return probs
    if k < 0:
        raise ValueError("top_k must be >= 0")
    kth = np.partition(probs, -k, axis=-1)[..., -k, None]
    out = np.where(probs >= kth, probs, 0.0)
    return out / out.sum(axis=-1, keepdims=True)


def sample_token(probs: np.ndarray, rng: np.random.Generator) -> int:
    """Draw one index from a (not necessarily normalised) non-negative vector."""
    cdf = np.cumsum(probs)
    idx = int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"))
    return min(idx, len(cdf) - 1)
