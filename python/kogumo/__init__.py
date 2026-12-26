# SPDX-License-Identifier: Apache-2.0
"""Kogumo: tiny regression-first tabular foundation models (99 quantiles)."""
from kogumo.config import (DEFAULT_CONFIG, HF_REPOS, MODEL_KWARGS_NANO,
                           NUM_QUANTILES, TIERS, count_params)
from kogumo.explain import (CalibrationReport, ale, calibration_report,
                            context_influence, explain_prediction,
                            nearest_context, partial_dependence,
                            permutation_importance, shap_predict_fn)
from kogumo.extensions import (BoostGateResult, BoostShrinkageResult,
                               CaruanaResult, ConformalCQRResult,
                               ConformalMondrianResult, boost_gate,
                               boost_shrinkage, caruana, conformal_cqr,
                               conformal_mondrian)
from kogumo.diet import DIET_DEFAULTS, diet_train
from kogumo.finetune import finetune
from kogumo.hgb import HGBRegressor
from kogumo.plots import (plot_ale, plot_calibration,
                          plot_context_influence, plot_explanation,
                          plot_importance, plot_pdp)
from kogumo.model import (NanoKumoTabular, build_regressor, pinball_loss,
                          save_checkpoint)
from kogumo.sklearn_api import KogumoRegressor
from kogumo.sklearn_extensions import (CaruanaEnsemble, ConformalRegressor,
                                       ResidualBoostingRegressor)
from kogumo.skills import install_skills, skills_path

__all__ = ["DEFAULT_CONFIG", "HF_REPOS", "MODEL_KWARGS_NANO", "NUM_QUANTILES", "TIERS",
           "count_params", "NanoKumoTabular", "build_regressor", "pinball_loss", "finetune",
           "diet_train", "DIET_DEFAULTS",
           "save_checkpoint",
           "KogumoRegressor",
           "ConformalRegressor", "CaruanaEnsemble",
           "ResidualBoostingRegressor", "HGBRegressor",
           "conformal_cqr", "conformal_mondrian", "caruana",
           "boost_gate", "boost_shrinkage",
           "ConformalCQRResult", "ConformalMondrianResult", "CaruanaResult",
           "BoostGateResult", "BoostShrinkageResult",
           "permutation_importance", "partial_dependence", "ale",
           "context_influence", "nearest_context", "explain_prediction",
           "calibration_report", "CalibrationReport", "shap_predict_fn",
           "plot_importance", "plot_pdp", "plot_ale",
           "plot_calibration", "plot_explanation",
           "plot_context_influence",
           "install_skills", "skills_path"]
