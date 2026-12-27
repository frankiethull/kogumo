# SPDX-License-Identifier: Apache-2.0
"""Kogumo: tiny tabular foundation models, regression and classification."""
from kogumo.config import (CLS_TIERS, DEFAULT_CONFIG,
                           HF_CLASSIFICATION_REPOS,
                           HF_CLASSIFICATION_REVISIONS, HF_REPOS,
                           PUBLISHED_CLS_TIERS,
                           MAX_CLASSES, MODEL_KWARGS_NANO,
                           NUM_QUANTILES, TIERS, count_params,
                           count_params_cls)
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
from kogumo.hgb import HGBClassifier, HGBRegressor
from kogumo.plots import (plot_ale, plot_calibration,
                          plot_classification_calibration,
                          plot_context_influence, plot_explanation,
                          plot_importance, plot_pdp)
from kogumo.model import (NanoKumoClassifier, NanoKumoTabular,
                          build_classifier, build_regressor,
                          cross_entropy_loss, pinball_loss,
                          save_checkpoint)
from kogumo.classification import (
    CalibratedClassifier, CaruanaClassifier, ConformalClassifier,
    KogumoClassifier, LogOddsBoostingClassifier,
    ProbabilityCalibrator, StubClassifierBackend, auc_ovr,
    balanced_context_indices, brier_score, class_weights,
    classification_calibration_report, classification_metrics,
    conformal_quantile, conformal_scores, conformal_sets,
    decision_curve, diet_classifier, encode_labels,
    expected_calibration_error, expected_cost_predict,
    finetune_classifier, fit_calibrator, log_loss,
    partial_dependence_classifier, permutation_importance_classifier,
    prior_correction, reliability_table, softmax, threshold_tune,
    validate_proba)
from kogumo.sklearn_api import KogumoRegressor
from kogumo.sklearn_extensions import (CaruanaEnsemble, ConformalRegressor,
                                       ResidualBoostingRegressor)
from kogumo.skills import install_skills, skills_path

__all__ = ["DEFAULT_CONFIG", "HF_REPOS", "HF_CLASSIFICATION_REPOS",
           "HF_CLASSIFICATION_REVISIONS", "PUBLISHED_CLS_TIERS",
           "MODEL_KWARGS_NANO", "NUM_QUANTILES", "TIERS",
           "MAX_CLASSES", "CLS_TIERS", "count_params", "count_params_cls",
           "NanoKumoTabular", "build_regressor", "pinball_loss", "finetune",
           "NanoKumoClassifier", "build_classifier", "cross_entropy_loss",
           "KogumoClassifier", "StubClassifierBackend",
           "CalibratedClassifier", "LogOddsBoostingClassifier",
           "CaruanaClassifier", "ConformalClassifier",
           "ProbabilityCalibrator", "fit_calibrator",
           "encode_labels", "validate_proba", "softmax", "log_loss",
           "brier_score", "expected_calibration_error",
           "reliability_table", "classification_metrics", "auc_ovr",
           "classification_calibration_report",
           "conformal_scores", "conformal_quantile", "conformal_sets",
           "threshold_tune", "decision_curve", "expected_cost_predict",
           "class_weights", "prior_correction",
           "balanced_context_indices",
           "finetune_classifier", "diet_classifier",
           "permutation_importance_classifier",
           "partial_dependence_classifier",
           "diet_train", "DIET_DEFAULTS",
           "save_checkpoint",
           "KogumoRegressor",
           "ConformalRegressor", "CaruanaEnsemble",
           "ResidualBoostingRegressor", "HGBRegressor", "HGBClassifier",
           "conformal_cqr", "conformal_mondrian", "caruana",
           "boost_gate", "boost_shrinkage",
           "ConformalCQRResult", "ConformalMondrianResult", "CaruanaResult",
           "BoostGateResult", "BoostShrinkageResult",
           "permutation_importance", "partial_dependence", "ale",
           "context_influence", "nearest_context", "explain_prediction",
           "calibration_report", "CalibrationReport", "shap_predict_fn",
           "plot_importance", "plot_pdp", "plot_ale",
           "plot_calibration", "plot_classification_calibration",
           "plot_explanation",
           "plot_context_influence",
           "install_skills", "skills_path"]
