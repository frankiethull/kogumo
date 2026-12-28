# The experiment graph

Nodes produce experiments; edges say where to go next. Every node
scores on the locked validation rows and records through the
harness before moving on. Kinds in parentheses are the `kind`
values to record.

```
frame -> lock split -> baseline -> tier sweep -> features --+
                          ^            |  ^          |        |
                          |            v  |          v        |
                          |         boosting <-------+        |
                          |            |                      |
                          |            v                      |
                          +-------- ensembles <---------------+
                                       |
                          external lane (challengers, same split)
                                       |
                                       v
                          calibration / conformal
                                       |
                                       v
                          report best -> locked test, once

Two lanes: internal (tier, features, boost, ensemble, conformal,
calibration) and external (kind `external`). Baseline is the
reference row, not a lane and not a competitor.
```

## Nodes

1. **Frame.** Task, target, metric, direction, split shape,
   budget, win definition, external-lane decision (internal-only,
   core, or full; default core on, strong/TFM on approval).
   Output: steering notes including the lane decision. No score.
2. **Lock split** (`session.json`). Context/train, validation,
   calibration slice, locked test. Fingerprint validation ids.
   Output: session. No score.
3. **Baseline** (`baseline`). Median/mean or class prior only.
   The reference, not a competitor; ridge/logistic are external.
   Edge: if nothing later beats it, the answer is the baseline.
4. **Tier sweep** (`tier`). Smallest first, equal
   `num_estimators` and seed, seconds recorded. Regression: zepto,
   atto, femto, pico, nano, micro. Classification: nano (atto only
   with a local checkpoint, labeled). Edge back: a feature win at
   one tier re-checks the neighboring tier.
5. **Features** (`features`). One idea per experiment against the
   current best: lookup joins as-of prediction time, datetime,
   lags, interactions, missingness, in-fold encodings, target
   transforms scored on the original scale. Edge back to tier
   sweep when a feature changes the tier ordering; edge forward
   when two consecutive ideas fail to beat best by more than noise.
6. **Boosting** (`boost`). Self first (default identity), hgb
   opt-in for accuracy, both gated single-pass. Record gate
   verdict, shrinkage, seconds. Edge back to features when the
   gate refuses; a refusal is a recorded result, never overridden.
7. **External lane** (`external`). Tiered challengers from
   `references/external.md`: core (ridge/logistic, ElasticNet,
   HistGradientBoosting, RandomForest/ExtraTrees or ranger, SVM,
   KNN, kernel ridge/GP), strong (XGBoost, LightGBM, CatBoost,
   Cubist, RealMLP, TabM, ModernNCA, EBM, AutoGluon), TFM
   (TabPFN, TabICLv2, Kumo Tabular Small). Lane scope follows
   the framing decision; opt-out records as a failed external
   record and the ship call is labeled internal-only. Same locked split, same or declared
   feature budget, tuning counted and labeled, seconds recorded,
   skips and failures recorded with reason. No heavy install or
   weight download without user approval, asked once for the
   lane. Edge: an external win beyond noise ends the ship call
   for kogumo; a tie goes to smallest-within-noise steering.
8. **Ensembles** (`ensemble`). Caruana selection on OOF
   predictions with deployment-shaped folds. Candidates: tiers,
   context variants, boosted setups, external members.
   Record weights. Edge back to features when the ensemble exposes
   a weak regime; forward when OOF gain over best single is inside
   noise.
9. **Calibration / conformal** (`conformal`). On the winning
   setup only, calibration rows separate from selection rows.
   Regression: coverage with width. Classification: calibrated
   probabilities, then APS/RAPS sets with coverage and set size,
   then thresholds or costs on calibrated probabilities.
10. **Report** (`report_facts.json`, `leaderboard.md`). Numbers
   from the facts file. Then the locked test, once, as a
   confirmation recorded separately from the leaderboard.

## Edge rules

- Never skip baseline or lock. An experiment without a fingerprint
  match does not join the leaderboard.
- Ridge without the rest of the external lane is not a fair
  comparison. Run the lane, record skips with reasons, or label
  the loop internal-only and do not test ridge.
- One change per experiment. Bundled changes fork the graph into
  untestable branches.
- A node may loop, but the budget does not reset. Failures count.
- Calibration never feeds selection. If calibration reveals a
  problem, that is a new feature or ensemble experiment scored on
  validation, then recalibration.
- The test set has exactly one inbound edge, from report, and no
  outbound edges. A disappointing test score is reported, not
  looped on.

## Stopping

- Budget spent: stop and report the shortlist.
- Two consecutive ideas in a node fail to beat current best by
  more than noise (seed spread or metric standard error): leave
  the node.
- Best score plateau across a full pass of features, boosting,
  and ensembles: calibrate, report, confirm.
- Dozens of experiments on the same validation rows: the best
  score is selection-biased. Say so, and let the locked test
  arbitrate the shortlist once.
