# SPDX-License-Identifier: Apache-2.0
"""Explainability worked example on simulated data with known drivers.

The target is built from a strong driver, a weak feature, a feature
correlated with the driver but with no direct effect, and pure noise,
so the right answers are known before the model sees anything:

    y = 3 * driver + 0.5 * weak + noise

Install from the repository (see python/README.md), then run this
file. Weights download from Hugging Face on first use and cache
locally, as in examples/quickstart.py. To use a local checkpoint
instead, set the KOGUMO_CHECKPOINT environment variable to its path.

Data is kept small so this runs on CPU in about two minutes
at the recommended 8 estimators. The context-side tools refit a clone per
permutation and per block, which is where most of the time goes;
raise n_repeats and n_blocks for real work and expect the runtime to
grow in proportion.
"""
import os

import numpy as np
import pandas as pd

from kogumo import (KogumoRegressor, ale, calibration_report,
                    context_influence, explain_prediction,
                    nearest_context, partial_dependence,
                    permutation_importance)

CHECKPOINT = os.environ.get("KOGUMO_CHECKPOINT") or None

rng = np.random.default_rng(0)
n = 450
driver = rng.normal(size=n)
weak = rng.normal(size=n)
correlated = 0.9 * driver + np.sqrt(1.0 - 0.9**2) * rng.normal(size=n)
noise = rng.normal(size=n)
y = 3.0 * driver + 0.5 * weak + rng.normal(scale=0.5, size=n)
X = pd.DataFrame(
    {
        "driver": driver,
        "weak": weak,
        "correlated": correlated,
        "noise": noise,
    }
)
X_context, y_context = X.iloc[:300], y[:300]
X_query, y_query = X.iloc[300:], y[300:]
print(f"context {len(y_context)} rows, query {len(y_query)} rows, "
      f"checkpoint {'local file' if CHECKPOINT else 'Hugging Face zepto'}")
print("truth: y = 3*driver + 0.5*weak + noise; correlated and noise "
      "have no direct effect")

model = KogumoRegressor(
    tier="zepto", num_estimators=8, random_state=0, checkpoint=CHECKPOINT,
)
model.use(X_context, y_context)
pred = model.predict(X_query)
rmse = float(np.sqrt(np.mean((pred - y_query) ** 2)))
print(f"\nquery RMSE (median) {rmse:.3f} (target std {y_query.std():.3f})")

# -- permutation importance, both scopes ----------------------------------
# Query scope: permute a query column, context fixed. Context scope:
# permute a context column, refit a clone, predict the same queries.
# The driver should dominate both. Watch correlated: it carries much
# of the driver signal, so importance splits between the pair and
# neither number alone tells the whole story.
importance = permutation_importance(
    model, X_query, y_query, scope="both", n_repeats=2, random_state=0,
)
print("\npermutation importance (RMSE and pinball increase):")
print(importance.round(3).to_string(index=False))

# -- partial dependence and ALE -------------------------------------------
pdp = partial_dependence(model, X_query, "driver", grid_size=10)
print("\npartial dependence on driver (head):")
print(pdp.head().round(3).to_string(index=False))
print("partial dependence on driver (tail):")
print(pdp.tail().round(3).to_string(index=False))

ale_driver = ale(model, X_query, "driver", n_bins=10)
print("\nALE on driver (effect centered to weighted mean zero):")
print(ale_driver.round(3).to_string(index=False))

# -- one prediction, occluded ----------------------------------------------
# Occlusion replaces one value at a time with its context median.
# Contributions need not sum to anything; this is not Shapley.
row = X_query.iloc[[int(np.argmax(np.abs(driver[300:])))]]
print(f"\nexplaining query row with driver={row['driver'].iloc[0]:.2f}, "
      f"baseline median {model.predict(row)[0]:.3f}:")
local = explain_prediction(model, row)
print(local.round(3).to_string(index=False))

# -- context-side diagnostics ----------------------------------------------
influence = context_influence(model, X_query, n_blocks=5, random_state=0)
print("\nleave-one-block-out context influence (first 32 query rows):")
print(influence.round(3).to_string(index=False))

nearest = nearest_context(model, X_query, k=3)
print("\nnearest context rows for the first two query rows:")
print(nearest[nearest["query_row"] < 2].round(3).to_string(index=False))

# -- calibration ------------------------------------------------------------
report = calibration_report(y_query, model.predict_quantiles(X_query),
                            n_groups=5)
print("\ncalibration on the query rows:")
print(report)


# -- plots (optional plotnine) ----------------------------------------------
# Result frames are the source of truth; these are views of them.
# Without plotnine installed this section skips with a note.
try:
    from kogumo import (plot_ale, plot_calibration,
                        plot_context_influence, plot_explanation,
                        plot_importance, plot_pdp)
except ImportError:
    plot_importance = None
if plot_importance is None:
    print("\nplotnine not installed; skipping plots "
          "(pip install plotnine)")
else:
    for name, plot in [
        ("importance", plot_importance(importance)),
        ("pdp", plot_pdp(pdp, feature="driver")),
        ("ale", plot_ale(ale_driver, feature="driver")),
        ("explanation", plot_explanation(local)),
        ("context_influence", plot_context_influence(influence)),
        ("calibration", plot_calibration(report)),
    ]:
        path = f"explainability_{name}.png"
        plot.save(path, dpi=130, verbose=False)
        print(f"saved {path}")
