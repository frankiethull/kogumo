# Kogumo tiers

Seven tiers, largest to smallest. All predict 99 quantiles, levels
0.01 to 0.99. Checkpoint repos on Hugging Face are
`Nanite-Labs/nanites-kogumo-<tier>-tabular`. Weights download on
first use and cache locally; a local checkpoint path can be passed
instead (`checkpoint=` in Python, `weights_path=` in R).

| tier | params | context cap | geo RMSE vs RF | notes |
|---|---|---|---|---|
| micro | 3.67M | 4096 | 0.942 | most accurate, 10/13 wins |
| nano | 2.22M | 4096 | 0.943 | near micro, 10/13 wins |
| nano-v1.5 | 2.22M | 16384 | 0.935 | nano retrain (lr 1e-3, long-row diet), 10/13 wins; 0.929 at e8/ctx4096, 0.907 at e8/ctx16384 (12/13) |
| pico | 0.72M | 4096 | 0.974 | 8/13 wins |
| femto | 0.40M | 4096 | 1.017 | plain, no distillation, 7/13 wins |
| atto | 0.35M | 16384 | 0.985 | distilled; 0.948 at recommended config |
| zepto | 0.18M | 8192 | 1.025 | distilled; 1.000 at recommended config |

Benchmark basis: TabArena regression subset, 13 datasets, 222
splits, geo-mean RMSE ratio vs RandomForest-default (RF = 1.000,
lower is better), tier-comparable protocol unless a recommended
configuration is stated. These are suite averages, not a promise
for your table. Measure on your split.

## Choosing

- Default: **atto** with `num_estimators=8`. Distilled from a larger
  teacher, accuracy close to micro at the recommended configuration,
  largest context cap.
- Accuracy first, latency free: **micro**, then nano. Expect small
  gains over atto, not a different league.
- Size or speed first, many repeated predictions, edge deployment:
  **zepto** with `num_estimators=8`, context cap 8192.
- pico and femto exist to complete the size ladder and for ensemble
  diversity. Femto is not distilled and is usually dominated by
  atto at similar size; prefer atto unless you specifically want an
  undistilled member.

## Context and estimators

- Context cap is the maximum labeled rows kept as in-context
  examples. Above the cap, the most recent rows (last in the order
  given) are kept in Python. Order matters: sort so the rows you
  most want kept come last, and disclose truncation.
- `num_estimators` averages recipe variants (preprocessing options,
  sign flips, column order). 8 is the recommended setting; fewer is
  faster and noisier, more has diminishing returns. Compare tiers at
  equal `num_estimators` or the comparison is confounded.
- Predictions are deterministic given a fixed seed
  (`random_state=` in Python, `seed=` in R). Report the seed, and
  check seed spread before trusting small differences.
