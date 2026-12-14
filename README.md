# spec-decode-sim

A small, dependency-light implementation of **speculative decoding** for LLM inference,
built on toy language models so the algorithm and its cost model can be studied on a
laptop without a GPU.

It provides:

- An exact implementation of speculative sampling (draft-then-verify with the
  rejection-sampling acceptance rule), which provably samples from the target model.
- A plain autoregressive baseline for comparison.
- An analytic cost model that predicts expected speedup from draft length `k`,
  acceptance rate `alpha` and draft/target cost ratio `c`, and finds the optimal `k`.
- A benchmark that measures acceptance and cost on toy models and compares them with the
  analytic prediction.
- A `specsim` CLI for both.

The only runtime dependency is NumPy.

## How speculative decoding works

Autoregressive decoding with a large model is usually memory-bandwidth bound: each
forward pass produces one token, yet the hardware could score many positions for almost
the same cost. Speculative decoding exploits this with a cheap **draft** model `q` and the
expensive **target** model `p`:

1. The draft proposes `k` tokens `x_1 .. x_k` autoregressively.
2. The target scores all `k + 1` prefixes in a single forward pass.
3. Going left to right, each draft token is accepted with probability

   ```
   accept x_i  with probability  min(1, p(x_i) / q(x_i))
   ```

4. At the first rejection, a replacement token is sampled from the residual distribution

   ```
   x' ~ norm(max(0, p(.) - q(.)))
   ```

   and the step ends. If all `k` drafts are accepted, one bonus token is sampled from the
   target's distribution at position `k + 1`.

Every step emits between 1 and `k + 1` tokens for one target pass, and the output is
distributed **exactly** as if sampled from the target alone. This repository checks that
property empirically in `tests/test_speculative.py` (total-variation and chi-square tests
on per-position token distributions over 20,000 runs with a deliberately poor draft).

### Cost model

If each draft token is accepted independently with probability `alpha`, the expected
number of tokens per target pass and the expected speedup are

```
E[tokens per step] = (1 - alpha^(k+1)) / (1 - alpha)
speedup            = E[tokens per step] / (k * c + 1)
```

where `c` is the cost of one draft forward pass relative to one target pass. Larger `k`
yields more tokens per step but wastes more draft work after a rejection, so there is an
optimal `k` for each `(alpha, c)`.

## Quickstart

```bash
pip install -e ".[dev]"

specsim theory --alpha 0.8 --cost-ratio 0.1
specsim bench --k 1,2,4,6,8 --mismatch 0.2 --tokens 2000 --seed 0

pytest
ruff check . && ruff format --check .
```

Library use:

```python
import numpy as np
from spec_decode_sim import make_target, make_draft, speculative_generate

target = make_target(vocab_size=64, seed=0)
draft = make_draft(target, mismatch=0.2, seed=1)
result = speculative_generate(
    target, draft, prompt=[0], max_new_tokens=100, k=4, rng=np.random.default_rng(0)
)
print(result.tokens[:10], result.stats.alpha_estimate, result.stats.tokens_per_target_call)
```

## Results

All numbers below are copied from actual runs of the CLI.

### Analytic model

```
$ specsim theory --alpha 0.8 --cost-ratio 0.1
alpha=0.8  cost_ratio=0.1
 k  E[tokens/step]  speedup
--  --------------  -------
 1           1.800    1.636
 2           2.440    2.033
 3           2.952    2.271
 4           3.362    2.401
 5           3.689    2.460
 6           3.951    2.470
 7           4.161    2.448
 8           4.329    2.405
 9           4.463    2.349
10           4.571    2.285

optimal k = 6 (expected speedup 2.470x)
```

### Empirical benchmark

The target is a random bigram model over 64 tokens; the draft blends the target's logits
with noise (`mismatch` in `[0, 1]`). Cost is measured in target-forward-pass equivalents,
with each draft pass costing `cost_ratio` of a target pass.

```
$ specsim bench --k 1,2,4,6,8 --mismatch 0.2 --tokens 2000 --seed 0
mismatch=0.2  tokens=2000  vocab=64  cost_ratio=0.1  seed=0
k  alpha  accept_rate  tokens/target_pass  empirical_speedup  analytic_speedup
-  -----  -----------  ------------------  -----------------  ----------------
1  0.749        0.749               1.748              1.589             1.590
2  0.775        0.693               2.387              1.989             1.979
4  0.747        0.505               3.017              2.155             2.165
6  0.758        0.428               3.565              2.230             2.212
8  0.765        0.357               3.854              2.142             2.152
```

With a worse draft, longer speculation stops paying off and eventually loses to plain
decoding (speedup below 1):

```
$ specsim bench --k 1,2,4,6,8 --mismatch 0.5 --tokens 2000 --seed 0
mismatch=0.5  tokens=2000  vocab=64  cost_ratio=0.1  seed=0
k  alpha  accept_rate  tokens/target_pass  empirical_speedup  analytic_speedup
-  -----  -----------  ------------------  -----------------  ----------------
1  0.373        0.373               1.373              1.248             1.248
2  0.351        0.236               1.472              1.226             1.228
4  0.365        0.141               1.565              1.118             1.118
6  0.369        0.097               1.581              0.989             0.989
8  0.370        0.073               1.586              0.882             0.882
```

Column meanings:

- `alpha`: accepted / (accepted + rejected), i.e. the acceptance probability of drafts
  that were actually verified. This is the `alpha` of the cost model.
- `accept_rate`: accepted / proposed. Drafts after a rejection are discarded unverified,
  so this falls as `k` grows even when `alpha` is constant.
- `empirical_speedup`: baseline cost (one target pass per token) divided by
  `target_passes + cost_ratio * draft_passes`.
- `analytic_speedup`: the cost model evaluated at the measured `alpha`. Close agreement
  indicates that the independent-acceptance assumption holds well for these models.

## Project layout

```
src/spec_decode_sim/
  models.py        LanguageModel protocol, seeded bigram target, noisy draft
  sampling.py      softmax with temperature, top-k filtering, categorical sampling
  speculative.py   speculative_generate, autoregressive_generate, GenerationStats
  cost_model.py    expected tokens/step, expected speedup, optimal k
  bench.py         empirical sweep over k, compared with the cost model
  cli.py           `specsim theory` and `specsim bench`
tests/             cost model, distribution-preservation, determinism, CLI tests
```

## Limitations

- The models are toy bigram models over a small vocabulary. They are useful for checking
  correctness and cost accounting, not for measuring quality or real latency.
- Cost is counted in forward passes. Real speedups depend on hardware, memory bandwidth,
  batch size, KV-cache handling and how well verification of `k + 1` positions is
  actually amortised; at large batch sizes inference becomes compute bound and the
  benefit of speculation shrinks.
- The target "scores `k + 1` positions in one pass" by construction; there is no real
  batched kernel here.
- The analytic model assumes i.i.d. acceptance. Real acceptance varies with context.
- Tree-based and multi-draft variants (e.g. token trees, self-speculation) are not
  implemented.

## References

- Y. Leviathan, M. Kalman, Y. Matias. *Fast Inference from Transformers via Speculative
  Decoding.* ICML 2023. arXiv:2211.17192.
- C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, J. Jumper. *Accelerating
  Large Language Model Decoding with Speculative Sampling.* 2023. arXiv:2302.01318.

## License

MIT. See [LICENSE](LICENSE).
