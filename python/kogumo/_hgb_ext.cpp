// SPDX-License-Identifier: Apache-2.0
// Python C API binding for the vendored hgb.hpp core. No pybind11:
// the surface is two functions over float64 buffers, and the fitted
// model crosses the boundary as plain lists so the Python wrapper can
// store it in numpy arrays that pickle cleanly.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <vector>

#include "hgb.hpp"

namespace {

using kogumo_hgb::HistGradientBoosting;
using kogumo_hgb::Node;
using kogumo_hgb::Params;
using kogumo_hgb::Tree;

bool parse_params(PyObject* obj, Params* params) {
  int max_iter, max_leaf_nodes, min_samples_leaf, max_bins;
  int early_stopping, n_iter_no_change, loss;
  double learning_rate, l2_regularization, validation_fraction;
  unsigned long long seed;
  if (!PyArg_ParseTuple(obj, "idiidiidiKi", &max_iter, &learning_rate,
                        &max_leaf_nodes, &min_samples_leaf,
                        &l2_regularization, &max_bins, &early_stopping,
                        &validation_fraction, &n_iter_no_change, &seed,
                        &loss)) {
    return false;
  }
  params->max_iter = max_iter;
  params->learning_rate = learning_rate;
  params->max_leaf_nodes = max_leaf_nodes;
  params->min_samples_leaf = min_samples_leaf;
  params->l2_regularization = l2_regularization;
  params->max_bins = max_bins;
  params->early_stopping = early_stopping != 0;
  params->validation_fraction = validation_fraction;
  params->n_iter_no_change = n_iter_no_change;
  params->seed = seed;
  params->loss = loss == 1 ? kogumo_hgb::Loss::kLogistic
                           : kogumo_hgb::Loss::kSquared;
  return true;
}

// Borrow a C-contiguous float64 buffer. Caller releases with
// PyBuffer_Release. Sets a Python error and returns false on mismatch.
bool get_f64_buffer(PyObject* obj, Py_buffer* view, int ndim,
                    const char* name) {
  if (PyObject_GetBuffer(obj, view,
                         PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) != 0) {
    return false;
  }
  if (view->ndim != ndim || view->itemsize != 8 ||
      (view->format != nullptr && view->format[0] != 'd')) {
    PyBuffer_Release(view);
    PyErr_Format(PyExc_ValueError, "%s must be a float64 array", name);
    return false;
  }
  return true;
}

PyObject* float_list(const std::vector<double>& values) {
  PyObject* list = PyList_New(static_cast<Py_ssize_t>(values.size()));
  if (list == nullptr) return nullptr;
  for (std::size_t i = 0; i < values.size(); ++i) {
    PyObject* item = PyFloat_FromDouble(values[i]);
    if (item == nullptr) {
      Py_DECREF(list);
      return nullptr;
    }
    PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), item);
  }
  return list;
}

PyObject* state_to_dict(const HistGradientBoosting& model) {
  PyObject* thresholds = PyList_New(
      static_cast<Py_ssize_t>(model.thresholds().size()));
  if (thresholds == nullptr) return nullptr;
  for (std::size_t f = 0; f < model.thresholds().size(); ++f) {
    PyObject* item = float_list(model.thresholds()[f]);
    if (item == nullptr) {
      Py_DECREF(thresholds);
      return nullptr;
    }
    PyList_SET_ITEM(thresholds, static_cast<Py_ssize_t>(f), item);
  }

  PyObject* trees = PyList_New(static_cast<Py_ssize_t>(model.trees().size()));
  if (trees == nullptr) {
    Py_DECREF(thresholds);
    return nullptr;
  }
  for (std::size_t t = 0; t < model.trees().size(); ++t) {
    const Tree& tree = model.trees()[t];
    const Py_ssize_t n = static_cast<Py_ssize_t>(tree.nodes.size());
    PyObject* value = PyList_New(n);
    PyObject* feature = PyList_New(n);
    PyObject* split_bin = PyList_New(n);
    PyObject* threshold = PyList_New(n);
    PyObject* missing_go_left = PyList_New(n);
    PyObject* left = PyList_New(n);
    PyObject* right = PyList_New(n);
    PyObject* is_leaf = PyList_New(n);
    if (!value || !feature || !split_bin || !threshold ||
        !missing_go_left || !left || !right || !is_leaf) {
      Py_XDECREF(value); Py_XDECREF(feature); Py_XDECREF(split_bin);
      Py_XDECREF(threshold); Py_XDECREF(missing_go_left);
      Py_XDECREF(left); Py_XDECREF(right); Py_XDECREF(is_leaf);
      Py_DECREF(trees);
      Py_DECREF(thresholds);
      return nullptr;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
      const Node& node = tree.nodes[static_cast<std::size_t>(i)];
      PyList_SET_ITEM(value, i, PyFloat_FromDouble(node.value));
      PyList_SET_ITEM(feature, i, PyLong_FromLong(node.feature));
      PyList_SET_ITEM(split_bin, i, PyLong_FromLong(node.split_bin));
      PyList_SET_ITEM(threshold, i, PyFloat_FromDouble(node.threshold));
      PyList_SET_ITEM(missing_go_left, i,
                      PyLong_FromLong(node.missing_go_left ? 1 : 0));
      PyList_SET_ITEM(left, i, PyLong_FromLong(node.left));
      PyList_SET_ITEM(right, i, PyLong_FromLong(node.right));
      PyList_SET_ITEM(is_leaf, i, PyLong_FromLong(node.is_leaf ? 1 : 0));
    }
    PyObject* tree_dict = PyDict_New();
    if (tree_dict == nullptr) {
      Py_DECREF(value); Py_DECREF(feature); Py_DECREF(split_bin);
      Py_DECREF(threshold); Py_DECREF(missing_go_left);
      Py_DECREF(left); Py_DECREF(right); Py_DECREF(is_leaf);
      Py_DECREF(trees);
      Py_DECREF(thresholds);
      return nullptr;
    }
    PyDict_SetItemString(tree_dict, "value", value);
    PyDict_SetItemString(tree_dict, "feature", feature);
    PyDict_SetItemString(tree_dict, "split_bin", split_bin);
    PyDict_SetItemString(tree_dict, "threshold", threshold);
    PyDict_SetItemString(tree_dict, "missing_go_left", missing_go_left);
    PyDict_SetItemString(tree_dict, "left", left);
    PyDict_SetItemString(tree_dict, "right", right);
    PyDict_SetItemString(tree_dict, "is_leaf", is_leaf);
    Py_DECREF(value); Py_DECREF(feature); Py_DECREF(split_bin);
    Py_DECREF(threshold); Py_DECREF(missing_go_left);
    Py_DECREF(left); Py_DECREF(right); Py_DECREF(is_leaf);
    PyList_SET_ITEM(trees, static_cast<Py_ssize_t>(t), tree_dict);
  }

  PyObject* state = PyDict_New();
  if (state == nullptr) {
    Py_DECREF(trees);
    Py_DECREF(thresholds);
    return nullptr;
  }
  PyDict_SetItemString(state, "init",
                       PyFloat_FromDouble(model.init_value()));
  PyDict_SetItemString(state, "n_features",
                       PyLong_FromLong(model.n_features()));
  PyDict_SetItemString(state, "thresholds", thresholds);
  PyDict_SetItemString(state, "trees", trees);
  Py_DECREF(thresholds);
  Py_DECREF(trees);
  return state;
}

bool read_float_seq(PyObject* obj, std::vector<double>* out) {
  PyObject* seq = PySequence_Fast(obj, "expected a sequence");
  if (seq == nullptr) return false;
  const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  out->resize(static_cast<std::size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    (*out)[static_cast<std::size_t>(i)] =
        PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq, i));
    if (PyErr_Occurred()) {
      Py_DECREF(seq);
      return false;
    }
  }
  Py_DECREF(seq);
  return true;
}

bool read_long_seq(PyObject* obj, std::vector<long>* out) {
  PyObject* seq = PySequence_Fast(obj, "expected a sequence");
  if (seq == nullptr) return false;
  const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  out->resize(static_cast<std::size_t>(n));
  for (Py_ssize_t i = 0; i < n; ++i) {
    (*out)[static_cast<std::size_t>(i)] =
        PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, i));
    if (PyErr_Occurred()) {
      Py_DECREF(seq);
      return false;
    }
  }
  Py_DECREF(seq);
  return true;
}

bool model_from_state(PyObject* state, const Params& params,
                      HistGradientBoosting* model) {
  PyObject* init_obj = PyDict_GetItemString(state, "init");
  PyObject* n_features_obj = PyDict_GetItemString(state, "n_features");
  PyObject* thresholds_obj = PyDict_GetItemString(state, "thresholds");
  PyObject* trees_obj = PyDict_GetItemString(state, "trees");
  if (!init_obj || !n_features_obj || !thresholds_obj || !trees_obj) {
    PyErr_SetString(PyExc_ValueError, "malformed hgb model state");
    return false;
  }
  const double init = PyFloat_AsDouble(init_obj);
  const long n_features = PyLong_AsLong(n_features_obj);
  if (PyErr_Occurred()) return false;

  PyObject* thresholds_seq =
      PySequence_Fast(thresholds_obj, "thresholds must be a sequence");
  if (thresholds_seq == nullptr) return false;
  std::vector<std::vector<double>> thresholds;
  const Py_ssize_t p = PySequence_Fast_GET_SIZE(thresholds_seq);
  thresholds.resize(static_cast<std::size_t>(p));
  for (Py_ssize_t f = 0; f < p; ++f) {
    if (!read_float_seq(PySequence_Fast_GET_ITEM(thresholds_seq, f),
                        &thresholds[static_cast<std::size_t>(f)])) {
      Py_DECREF(thresholds_seq);
      return false;
    }
  }
  Py_DECREF(thresholds_seq);

  PyObject* trees_seq = PySequence_Fast(trees_obj, "trees must be a sequence");
  if (trees_seq == nullptr) return false;
  std::vector<Tree> trees;
  const Py_ssize_t n_trees = PySequence_Fast_GET_SIZE(trees_seq);
  trees.resize(static_cast<std::size_t>(n_trees));
  for (Py_ssize_t t = 0; t < n_trees; ++t) {
    PyObject* tree_dict = PySequence_Fast_GET_ITEM(trees_seq, t);
    std::vector<double> value, threshold;
    std::vector<long> feature, split_bin, missing_go_left, left, right,
        is_leaf;
    const bool ok =
        read_float_seq(PyDict_GetItemString(tree_dict, "value"), &value) &&
        read_long_seq(PyDict_GetItemString(tree_dict, "feature"), &feature) &&
        read_long_seq(PyDict_GetItemString(tree_dict, "split_bin"),
                      &split_bin) &&
        read_float_seq(PyDict_GetItemString(tree_dict, "threshold"),
                       &threshold) &&
        read_long_seq(PyDict_GetItemString(tree_dict, "missing_go_left"),
                      &missing_go_left) &&
        read_long_seq(PyDict_GetItemString(tree_dict, "left"), &left) &&
        read_long_seq(PyDict_GetItemString(tree_dict, "right"), &right) &&
        read_long_seq(PyDict_GetItemString(tree_dict, "is_leaf"), &is_leaf);
    if (!ok) {
      Py_DECREF(trees_seq);
      return false;
    }
    Tree& tree = trees[static_cast<std::size_t>(t)];
    tree.nodes.resize(value.size());
    for (std::size_t i = 0; i < value.size(); ++i) {
      Node& node = tree.nodes[i];
      node.value = value[i];
      node.feature = static_cast<int>(feature[i]);
      node.split_bin = static_cast<int>(split_bin[i]);
      node.threshold = threshold[i];
      node.missing_go_left = missing_go_left[i] != 0;
      node.left = static_cast<int>(left[i]);
      node.right = static_cast<int>(right[i]);
      node.is_leaf = is_leaf[i] != 0;
    }
  }
  Py_DECREF(trees_seq);

  *model = HistGradientBoosting(params);
  if (!model->restore(init, static_cast<int>(n_features),
                      std::move(thresholds), std::move(trees))) {
    PyErr_SetString(PyExc_ValueError, "inconsistent hgb model state");
    return false;
  }
  return true;
}

PyObject* hgb_fit(PyObject*, PyObject* args) {
  PyObject *x_obj, *y_obj, *params_obj;
  PyObject* weight_obj = Py_None;
  PyObject* offset_obj = Py_None;
  if (!PyArg_ParseTuple(args, "OOO|OO", &x_obj, &y_obj, &params_obj,
                        &weight_obj, &offset_obj)) {
    return nullptr;
  }
  Params params;
  if (!parse_params(params_obj, &params)) return nullptr;
  Py_buffer x_view, y_view, weight_view, offset_view;
  bool have_weight = weight_obj != Py_None;
  bool have_offset = offset_obj != Py_None;
  if (!get_f64_buffer(x_obj, &x_view, 2, "X")) return nullptr;
  if (!get_f64_buffer(y_obj, &y_view, 1, "y")) {
    PyBuffer_Release(&x_view);
    return nullptr;
  }
  if (have_weight && !get_f64_buffer(weight_obj, &weight_view, 1,
                                     "sample_weight")) {
    PyBuffer_Release(&x_view);
    PyBuffer_Release(&y_view);
    return nullptr;
  }
  if (have_offset && !get_f64_buffer(offset_obj, &offset_view, 1,
                                     "init_offset")) {
    PyBuffer_Release(&x_view);
    PyBuffer_Release(&y_view);
    if (have_weight) PyBuffer_Release(&weight_view);
    return nullptr;
  }
  const int n = static_cast<int>(x_view.shape[0]);
  const int p = static_cast<int>(x_view.shape[1]);
  HistGradientBoosting model(params);
  bool ok = false;
  if (static_cast<int>(y_view.shape[0]) == n &&
      (!have_weight || static_cast<int>(weight_view.shape[0]) == n) &&
      (!have_offset || static_cast<int>(offset_view.shape[0]) == n)) {
    const double* weight_ptr =
        have_weight ? static_cast<const double*>(weight_view.buf)
                    : nullptr;
    const double* offset_ptr =
        have_offset ? static_cast<const double*>(offset_view.buf)
                    : nullptr;
    Py_BEGIN_ALLOW_THREADS
    ok = model.fit(static_cast<const double*>(x_view.buf),
                   static_cast<const double*>(y_view.buf), n, p,
                   weight_ptr, offset_ptr);
    Py_END_ALLOW_THREADS
  }
  PyBuffer_Release(&x_view);
  PyBuffer_Release(&y_view);
  if (have_weight) PyBuffer_Release(&weight_view);
  if (have_offset) PyBuffer_Release(&offset_view);
  if (!ok) {
    PyErr_SetString(PyExc_ValueError,
                    "hgb fit failed: check inputs and params "
                    "(targets must be finite)");
    return nullptr;
  }
  return state_to_dict(model);
}

PyObject* hgb_predict(PyObject*, PyObject* args) {
  PyObject *state_obj, *x_obj, *params_obj;
  if (!PyArg_ParseTuple(args, "OOO", &state_obj, &x_obj, &params_obj)) {
    return nullptr;
  }
  Params params;
  if (!parse_params(params_obj, &params)) return nullptr;
  HistGradientBoosting model(params);
  if (!model_from_state(state_obj, params, &model)) return nullptr;
  Py_buffer x_view;
  if (!get_f64_buffer(x_obj, &x_view, 2, "X")) return nullptr;
  const int n = static_cast<int>(x_view.shape[0]);
  const int p = static_cast<int>(x_view.shape[1]);
  std::vector<double> out(static_cast<std::size_t>(n));
  bool ok = false;
  Py_BEGIN_ALLOW_THREADS
  ok = model.predict(static_cast<const double*>(x_view.buf), n, p,
                     out.data());
  Py_END_ALLOW_THREADS
  PyBuffer_Release(&x_view);
  if (!ok) {
    PyErr_SetString(PyExc_ValueError,
                    "hgb predict failed: feature count mismatch");
    return nullptr;
  }
  return float_list(out);
}

PyMethodDef kMethods[] = {
    {"fit", hgb_fit, METH_VARARGS,
     "fit(X, y, params[, sample_weight, init_offset]) -> state dict"},
    {"predict", hgb_predict, METH_VARARGS,
     "predict(state, X, params) -> list of predictions"},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef kModule = {PyModuleDef_HEAD_INIT, "_hgb",
                       "Vendored hgb.cpp histogram boosting core.", -1,
                       kMethods};

}  // namespace

PyMODINIT_FUNC PyInit__hgb(void) { return PyModule_Create(&kModule); }
