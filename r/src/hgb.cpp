// SPDX-License-Identifier: Apache-2.0
// R .Call binding for the vendored hgb.hpp core. No Rcpp dependency:
// the surface is two functions over numeric matrices, and the fitted
// model crosses the boundary as plain lists so it survives saveRDS
// and matches the Python wrapper's state layout.
// Include order matters: R.h macro-defines `length`, which mangles
// libc++ standard headers (for example <locale>, pulled in by hgb.h)
// included after it on macOS. C++ headers go first.
#include <vector>

#include "hgb.h"

#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

namespace {

using kogumo_hgb::HistGradientBoosting;
using kogumo_hgb::Node;
using kogumo_hgb::Params;
using kogumo_hgb::Tree;

// Params arrive as one numeric vector, order fixed by R/hgb.R:
// max_iter, learning_rate, max_leaf_nodes, min_samples_leaf,
// l2_regularization, max_bins, early_stopping, validation_fraction,
// n_iter_no_change, seed, loss (0 squared, 1 logistic).
Params read_params(SEXP params_sexp) {
  const double* v = REAL(params_sexp);
  Params params;
  params.max_iter = static_cast<int>(v[0]);
  params.learning_rate = v[1];
  params.max_leaf_nodes = static_cast<int>(v[2]);
  params.min_samples_leaf = static_cast<int>(v[3]);
  params.l2_regularization = v[4];
  params.max_bins = static_cast<int>(v[5]);
  params.early_stopping = v[6] != 0.0;
  params.validation_fraction = v[7];
  params.n_iter_no_change = static_cast<int>(v[8]);
  params.seed = static_cast<unsigned long long>(v[9]);
  params.loss = length(params_sexp) > 10 && v[10] == 1.0
                    ? kogumo_hgb::Loss::kLogistic
                    : kogumo_hgb::Loss::kSquared;
  return params;
}

// R matrices are column-major; the core wants row-major.
std::vector<double> row_major(SEXP x_sexp, int n, int p) {
  const double* x = REAL(x_sexp);
  std::vector<double> out(static_cast<std::size_t>(n) * p);
  for (int j = 0; j < p; ++j) {
    for (int i = 0; i < n; ++i) {
      out[static_cast<std::size_t>(i) * p + j] =
          x[static_cast<std::size_t>(j) * n + i];
    }
  }
  return out;
}

SEXP make_numeric(const std::vector<double>& values) {
  SEXP out = PROTECT(allocVector(REALSXP, values.size()));
  for (std::size_t i = 0; i < values.size(); ++i) {
    REAL(out)[i] = values[i];
  }
  UNPROTECT(1);
  return out;
}

SEXP make_integer(const std::vector<int>& values) {
  SEXP out = PROTECT(allocVector(INTSXP, values.size()));
  for (std::size_t i = 0; i < values.size(); ++i) {
    INTEGER(out)[i] = values[i];
  }
  UNPROTECT(1);
  return out;
}

void set_named(SEXP list, int index, const char* name, SEXP value) {
  SET_VECTOR_ELT(list, index, value);
  SEXP names = getAttrib(list, R_NamesSymbol);
  SET_STRING_ELT(names, index, mkChar(name));
}

SEXP state_to_list(const HistGradientBoosting& model) {
  SEXP thresholds = PROTECT(
      allocVector(VECSXP, model.thresholds().size()));
  for (std::size_t f = 0; f < model.thresholds().size(); ++f) {
    SET_VECTOR_ELT(thresholds, f, make_numeric(model.thresholds()[f]));
  }

  SEXP trees = PROTECT(allocVector(VECSXP, model.trees().size()));
  for (std::size_t t = 0; t < model.trees().size(); ++t) {
    const Tree& tree = model.trees()[t];
    const std::size_t n = tree.nodes.size();
    std::vector<double> value(n), threshold(n);
    std::vector<int> feature(n), split_bin(n), missing_go_left(n),
        left(n), right(n), is_leaf(n);
    for (std::size_t i = 0; i < n; ++i) {
      const Node& node = tree.nodes[i];
      value[i] = node.value;
      threshold[i] = node.threshold;
      feature[i] = node.feature;
      split_bin[i] = node.split_bin;
      missing_go_left[i] = node.missing_go_left ? 1 : 0;
      left[i] = node.left;
      right[i] = node.right;
      is_leaf[i] = node.is_leaf ? 1 : 0;
    }
    SEXP tree_list = PROTECT(allocVector(VECSXP, 8));
    SEXP names = PROTECT(allocVector(STRSXP, 8));
    setAttrib(tree_list, R_NamesSymbol, names);
    UNPROTECT(1);
    set_named(tree_list, 0, "value", make_numeric(value));
    set_named(tree_list, 1, "feature", make_integer(feature));
    set_named(tree_list, 2, "split_bin", make_integer(split_bin));
    set_named(tree_list, 3, "threshold", make_numeric(threshold));
    set_named(tree_list, 4, "missing_go_left",
              make_integer(missing_go_left));
    set_named(tree_list, 5, "left", make_integer(left));
    set_named(tree_list, 6, "right", make_integer(right));
    set_named(tree_list, 7, "is_leaf", make_integer(is_leaf));
    SET_VECTOR_ELT(trees, t, tree_list);
    UNPROTECT(1);
  }

  SEXP state = PROTECT(allocVector(VECSXP, 4));
  SEXP names = PROTECT(allocVector(STRSXP, 4));
  setAttrib(state, R_NamesSymbol, names);
  UNPROTECT(1);
  SEXP init = PROTECT(ScalarReal(model.init_value()));
  set_named(state, 0, "init", init);
  UNPROTECT(1);
  SEXP n_features = PROTECT(ScalarInteger(model.n_features()));
  set_named(state, 1, "n_features", n_features);
  UNPROTECT(1);
  set_named(state, 2, "thresholds", thresholds);
  set_named(state, 3, "trees", trees);
  UNPROTECT(3);
  return state;
}

SEXP get_named(SEXP list, const char* name) {
  SEXP names = getAttrib(list, R_NamesSymbol);
  for (int i = 0; i < length(list); ++i) {
    if (strcmp(CHAR(STRING_ELT(names, i)), name) == 0) {
      return VECTOR_ELT(list, i);
    }
  }
  return R_NilValue;
}

bool model_from_state(SEXP state, const Params& params,
                      HistGradientBoosting* model) {
  SEXP init_sexp = get_named(state, "init");
  SEXP n_features_sexp = get_named(state, "n_features");
  SEXP thresholds_sexp = get_named(state, "thresholds");
  SEXP trees_sexp = get_named(state, "trees");
  if (init_sexp == R_NilValue || n_features_sexp == R_NilValue ||
      thresholds_sexp == R_NilValue || trees_sexp == R_NilValue) {
    return false;
  }
  const int n_features = INTEGER(n_features_sexp)[0];
  std::vector<std::vector<double>> thresholds(length(thresholds_sexp));
  for (int f = 0; f < length(thresholds_sexp); ++f) {
    SEXP col = VECTOR_ELT(thresholds_sexp, f);
    thresholds[f].assign(REAL(col), REAL(col) + length(col));
  }
  std::vector<Tree> trees(length(trees_sexp));
  for (int t = 0; t < length(trees_sexp); ++t) {
    SEXP tree_list = VECTOR_ELT(trees_sexp, t);
    SEXP value = get_named(tree_list, "value");
    SEXP feature = get_named(tree_list, "feature");
    SEXP split_bin = get_named(tree_list, "split_bin");
    SEXP threshold = get_named(tree_list, "threshold");
    SEXP missing_go_left = get_named(tree_list, "missing_go_left");
    SEXP left = get_named(tree_list, "left");
    SEXP right = get_named(tree_list, "right");
    SEXP is_leaf = get_named(tree_list, "is_leaf");
    if (value == R_NilValue || feature == R_NilValue ||
        split_bin == R_NilValue || threshold == R_NilValue ||
        missing_go_left == R_NilValue || left == R_NilValue ||
        right == R_NilValue || is_leaf == R_NilValue) {
      return false;
    }
    Tree& tree = trees[t];
    tree.nodes.resize(length(value));
    for (int i = 0; i < length(value); ++i) {
      Node& node = tree.nodes[i];
      node.value = REAL(value)[i];
      node.feature = INTEGER(feature)[i];
      node.split_bin = INTEGER(split_bin)[i];
      node.threshold = REAL(threshold)[i];
      node.missing_go_left = INTEGER(missing_go_left)[i] != 0;
      node.left = INTEGER(left)[i];
      node.right = INTEGER(right)[i];
      node.is_leaf = INTEGER(is_leaf)[i] != 0;
    }
  }
  *model = HistGradientBoosting(params);
  return model->restore(REAL(init_sexp)[0], n_features,
                        std::move(thresholds), std::move(trees));
}

}  // namespace

extern "C" {

SEXP kogumo_hgb_fit(SEXP x_sexp, SEXP y_sexp, SEXP params_sexp,
                    SEXP weight_sexp, SEXP offset_sexp) {
  const int n = nrows(x_sexp);
  const int p = ncols(x_sexp);
  if (length(y_sexp) != n) {
    Rf_error("x and y length mismatch");
  }
  const double* weight =
      weight_sexp == R_NilValue ? nullptr : REAL(weight_sexp);
  const double* offset =
      offset_sexp == R_NilValue ? nullptr : REAL(offset_sexp);
  if ((weight != nullptr && length(weight_sexp) != n) ||
      (offset != nullptr && length(offset_sexp) != n)) {
    Rf_error("sample_weight / init_offset length mismatch");
  }
  std::vector<double> x = row_major(x_sexp, n, p);
  HistGradientBoosting model(read_params(params_sexp));
  if (!model.fit(x.data(), REAL(y_sexp), n, p, weight, offset)) {
    Rf_error("hgb fit failed: check inputs and params "
             "(targets must be finite; logistic targets must be 0/1)");
  }
  return state_to_list(model);
}

SEXP kogumo_hgb_predict(SEXP state_sexp, SEXP x_sexp,
                        SEXP params_sexp) {
  const int n = nrows(x_sexp);
  const int p = ncols(x_sexp);
  HistGradientBoosting model(read_params(params_sexp));
  if (!model_from_state(state_sexp, read_params(params_sexp), &model)) {
    Rf_error("inconsistent hgb model state");
  }
  std::vector<double> x = row_major(x_sexp, n, p);
  std::vector<double> out(n);
  if (!model.predict(x.data(), n, p, out.data())) {
    Rf_error("hgb predict failed: feature count mismatch");
  }
  return make_numeric(out);
}

static const R_CallMethodDef kCallEntries[] = {
    {"kogumo_hgb_fit", (DL_FUNC)&kogumo_hgb_fit, 5},
    {"kogumo_hgb_predict", (DL_FUNC)&kogumo_hgb_predict, 3},
    {nullptr, nullptr, 0},
};

void R_init_kogumo(DllInfo* dll) {
  R_registerRoutines(dll, nullptr, kCallEntries, nullptr, nullptr);
  R_useDynamicSymbols(dll, FALSE);
}

}  // extern "C"
