"""Command-line interface: ``specsim theory`` and ``specsim bench``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from spec_decode_sim.bench import BenchConfig, run_bench
from spec_decode_sim.cost_model import optimal_k, theory_table


def format_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Render rows as a right-aligned plain-text table."""

    def cell(v: object) -> str:
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    body = [[cell(v) for v in row] for row in rows]
    widths = [max(len(h), *(len(r[i]) for r in body)) for i, h in enumerate(headers)]
    lines = ["  ".join(h.rjust(w) for h, w in zip(headers, widths, strict=True))]
    lines.append("  ".join("-" * w for w in widths))
    lines += ["  ".join(c.rjust(w) for c, w in zip(r, widths, strict=True)) for r in body]
    return "\n".join(lines)


def _int_list(text: str) -> list[int]:
    try:
        values = [int(v) for v in text.split(",") if v.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers: {text!r}") from exc
    if not values or any(v < 1 for v in values):
        raise argparse.ArgumentTypeError("k values must be positive integers")
    return values


def cmd_theory(args: argparse.Namespace) -> int:
    rows = theory_table(args.alpha, args.cost_ratio, args.k_max)
    print(f"alpha={args.alpha}  cost_ratio={args.cost_ratio}")
    print(
        format_table(
            ["k", "E[tokens/step]", "speedup"], [(r.k, r.tokens_per_step, r.speedup) for r in rows]
        )
    )
    k, s = optimal_k(args.alpha, args.cost_ratio)
    if k == 0:
        print("\noptimal k = 0 (speculation does not pay off; use plain decoding)")
    else:
        print(f"\noptimal k = {k} (expected speedup {s:.3f}x)")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    cfg = BenchConfig(
        mismatch=args.mismatch,
        tokens=args.tokens,
        seed=args.seed,
        vocab_size=args.vocab_size,
        cost_ratio=args.cost_ratio,
        temperature=args.temperature,
    )
    rows = run_bench(args.k, cfg)
    print(
        f"mismatch={cfg.mismatch}  tokens={cfg.tokens}  vocab={cfg.vocab_size}  "
        f"cost_ratio={cfg.cost_ratio}  seed={cfg.seed}"
    )
    headers = [
        "k",
        "alpha",
        "accept_rate",
        "tokens/target_pass",
        "empirical_speedup",
        "analytic_speedup",
    ]
    table = [
        (
            r.k,
            r.alpha,
            r.acceptance_rate,
            r.tokens_per_target_call,
            r.empirical_speedup,
            r.analytic_speedup,
        )
        for r in rows
    ]
    print(format_table(headers, table))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="specsim", description="Speculative decoding simulator and cost model."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    th = sub.add_parser("theory", help="analytic speedup table for given alpha and cost ratio")
    th.add_argument("--alpha", type=float, required=True, help="per-token acceptance rate")
    th.add_argument("--cost-ratio", type=float, required=True, help="draft/target cost ratio c")
    th.add_argument("--k-max", type=int, default=10, help="largest draft length to tabulate")
    th.set_defaults(func=cmd_theory)

    be = sub.add_parser("bench", help="empirical benchmark on toy models")
    be.add_argument("--k", type=_int_list, default=[1, 2, 4, 6, 8], help="e.g. 1,2,4,6,8")
    be.add_argument("--mismatch", type=float, default=0.2, help="draft mismatch in [0, 1]")
    be.add_argument("--tokens", type=int, default=2000, help="tokens to generate per run")
    be.add_argument("--seed", type=int, default=0)
    be.add_argument("--vocab-size", type=int, default=64)
    be.add_argument("--cost-ratio", type=float, default=0.1, help="draft/target cost ratio c")
    be.add_argument("--temperature", type=float, default=1.0)
    be.set_defaults(func=cmd_bench)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ValueError as exc:
        parser.error(str(exc))
    return 2  # pragma: no cover - parser.error exits
