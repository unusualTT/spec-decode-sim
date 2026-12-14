"""Speculative decoding over toy language models, plus an analytic cost model."""

from spec_decode_sim.cost_model import expected_speedup, expected_tokens_per_step, optimal_k
from spec_decode_sim.models import BigramLM, LanguageModel, make_draft, make_target
from spec_decode_sim.speculative import (
    GenerationResult,
    GenerationStats,
    autoregressive_generate,
    speculative_generate,
)

__all__ = [
    "BigramLM",
    "GenerationResult",
    "GenerationStats",
    "LanguageModel",
    "autoregressive_generate",
    "expected_speedup",
    "expected_tokens_per_step",
    "make_draft",
    "make_target",
    "optimal_k",
    "speculative_generate",
]

__version__ = "0.1.0"
