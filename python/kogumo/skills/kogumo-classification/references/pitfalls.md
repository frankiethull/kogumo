# Classification pitfalls

- **Atto pending means pending.** Nano classification weights are
  published and download by default; atto is in training and needs a
  local checkpoint or explicit backend. Stub backend output proves
  wiring only. Never report it, or the 3-dataset nano pilot, as full
  kogumo benchmark evidence.
- **More than 10 labels is unsupported.** The classification head caps
  at 10 classes. Do not hide the cap by merging labels without saying
  the task changed, and do not threshold a regression median as a
  substitute classifier.
- **Accuracy hides imbalance.** A majority-class rule can look strong
  while the rare class is never found. Lead with log loss, Brier, ECE,
  reliability, and per-class sensitivity or precision.
- **AUC is not calibration.** Ranking can be excellent while
  probabilities are badly scaled. Thresholds, expected costs, and
  decision curves need calibrated probabilities.
- **Calibrate on OOF probabilities.** Fitting a calibrator on the same
  rows used to score it flatters the result. The wrappers cross-fit;
  keep final test rows untouched.
- **Class weighting changes the prior.** Balanced context, class
  weights, and prior correction change what probabilities mean.
  Calibrate after weighting and state the target prior.
- **Context truncation can erase a class or regime.** The default cap
  keeps recent rows. For imbalanced or time-ordered data, check class
  counts and regime coverage after capping. Balanced context helps
  counts, not necessarily deployment relevance.
- **Temporal and grouped data leak under shuffled folds.** Calibration,
  boosting gates, ensemble selection, and conformal calibration all
  inherit the split. Use blocked or grouped evaluation when deployment
  has time or entity structure.
- **Boosting gate refusal is a result.** If cross-fitted OOF log loss
  does not beat the base at any shrinkage, prediction stays base-only.
  Do not force trees past the gate or iterate rounds until noise wins.
- **Multiclass boosting is one-vs-rest.** It is not a joint softmax
  gradient booster. Say so when describing the model.
- **Conformal coverage is marginal.** APS/RAPS sets target average
  coverage under exchangeability. Rare classes, new sites, and regime
  shifts can undercover. Report set size and per-class coverage.
- **Thresholds need costs.** Youden and F1 encode implicit tradeoffs.
  When false positives and false negatives have real costs, state them
  and tune or decide by expected cost.
- **Fine-tuning can overfit or forget.** Held-out log-loss selection
  restores the best state, including step 0. Compare with the frozen
  checkpoint, use multiple seeds for small gains, and recheck
  calibration and generic-task behavior.
- **Diet validation is by table.** Row splits leak table identity.
  Hold out whole tables, keep final tables untouched, and abandon the
  diet when held-table log loss does not beat base beyond seed spread.
- **Explainability is not causal.** Permutation importance and PDP
  describe model reliance, not intervention effects.
