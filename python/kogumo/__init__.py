# SPDX-License-Identifier: Apache-2.0
"""Kogumo: tiny regression-first tabular foundation models (99 quantiles)."""
from kogumo.config import (DEFAULT_CONFIG, HF_REPOS, MODEL_KWARGS_NANO,
                           NUM_QUANTILES, TIERS, count_params)
from kogumo.extensions import (BoostGateResult, BoostShrinkageResult,
                               CaruanaResult, ConformalCQRResult,
                               ConformalMondrianResult, boost_gate,
                               boost_shrinkage, caruana, conformal_cqr,
                               conformal_mondrian)
from kogumo.finetune import finetune
from kogumo.model import (NanoKumoTabular, build_regressor, pinball_loss,
                          save_checkpoint)
from kogumo.sklearn_api import KogumoRegressor
from kogumo.sklearn_extensions import (CaruanaEnsemble, ConformalRegressor,
                                       ResidualBoostingRegressor)

__all__ = ["DEFAULT_CONFIG", "HF_REPOS", "MODEL_KWARGS_NANO", "NUM_QUANTILES", "TIERS",
           "count_params", "NanoKumoTabular", "build_regressor", "pinball_loss", "finetune",
           "save_checkpoint",
           "KogumoRegressor",
           "ConformalRegressor", "CaruanaEnsemble",
           "ResidualBoostingRegressor",
           "conformal_cqr", "conformal_mondrian", "caruana",
           "boost_gate", "boost_shrinkage",
           "ConformalCQRResult", "ConformalMondrianResult", "CaruanaResult",
           "BoostGateResult", "BoostShrinkageResult"]
