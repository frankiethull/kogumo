// SPDX-License-Identifier: Apache-2.0
// hgb.hpp: clean-room histogram gradient boosting for squared-error
// regression and binary logistic loss, written for kogumo residual
// correction. Multiclass classification uses one logistic booster per
// class (one-vs-rest log-odds corrections), stated in the wrappers.
//
// Semantics follow the public behavior of histogram gradient boosting
// (255 value bins, leaf-wise growth, L2 leaf regularization, shrinkage,
// optional early stopping). No third-party code is copied. The intent is
// one small core that R and Python wrappers can both call, so results are
// identical across languages by construction.
//
// Contract:
// - Numeric features only. NaN is a dedicated missing bin; the split
//   search learns whether missing goes left or right at each split.
//   +/-inf is treated as missing. Targets must be finite.
// - Constant columns are safe: they produce no split candidates.
// - Tiny data is safe: if no split clears min_samples_leaf and the gain
//   floor, the model is just the target mean.
// - Deterministic: no randomness except the early-stopping validation
//   split, which uses a fixed-seed PRNG. Ties break toward the lower
//   feature index, then the lower bin, then missing-goes-left.
// - Threading (OpenMP, when compiled in) parallelizes over features
//   during histogram building and over rows during prediction. Each
//   histogram is built by one thread in fixed row order, so results do
//   not depend on thread count.

#ifndef KOGUMO_HGB_HPP
#define KOGUMO_HGB_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace kogumo_hgb {

enum class Loss { kSquared = 0, kLogistic = 1 };

struct Params {
  Loss loss = Loss::kSquared;
  int max_iter = 200;
  double learning_rate = 0.06;
  int max_leaf_nodes = 31;
  int min_samples_leaf = 20;
  double l2_regularization = 0.0;
  int max_bins = 255;          // value bins; missing gets one extra bin
  double min_gain_to_split = 0.0;
  bool early_stopping = false;
  double validation_fraction = 0.1;
  int n_iter_no_change = 10;
  double tol = 1e-7;
  std::uint64_t seed = 7;
};

struct Node {
  bool is_leaf = true;
  double value = 0.0;          // leaf output before shrinkage
  int feature = -1;
  int split_bin = -1;
  double threshold = 0.0;      // raw-value threshold: x <= threshold goes left
  bool missing_go_left = true;
  int left = -1;
  int right = -1;
};

struct Tree {
  std::vector<Node> nodes;     // node 0 is the root
};

// Compact prediction node: split on binned feature values.
struct FlatNode {
  float value = 0.0f;          // leaf output, shrinkage folded in
  std::int32_t left = -1;
  std::int32_t right = -1;
  std::int16_t feature = -1;
  std::int16_t split_bin = -1;
  bool is_leaf = true;
  bool missing_go_left = true;
};

namespace detail {

inline bool is_missing(double x) { return !std::isfinite(x); }

// SplitMix64: tiny deterministic PRNG for the validation split.
struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed + 0x9e3779b97f4a7c15ULL) {}
  std::uint64_t next() {
    std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
};

struct SplitCandidate {
  double gain = -std::numeric_limits<double>::infinity();
  int feature = -1;
  int bin = -1;                // bins <= bin go left (missing aside)
  bool missing_go_left = true;
};

struct LeafWork {
  int node_index = -1;
  std::vector<int> rows;
  // Histogram per feature: [feature][bin] gradient/hessian/count sums.
  // Bin index max_bins is the missing bin.
  // Gradient and hessian sums are float, matching common HGB
  // implementations; accumulation order is fixed, so results stay
  // deterministic. Counts are kept separately because min_samples_leaf
  // is a row count, not a hessian sum (logistic hessians are < 1).
  std::vector<float> hist_g;
  std::vector<float> hist_h;
  std::vector<int> hist_n;
  double sum_g = 0.0;
  double sum_h = 0.0;
  SplitCandidate best;
};

}  // namespace detail

class HistGradientBoosting {
 public:
  explicit HistGradientBoosting(Params params = Params()) : params_(params) {}

  const Params& params() const { return params_; }
  int n_trees() const { return static_cast<int>(trees_.size()); }
  int n_features() const { return n_features_; }
  double init_value() const { return init_; }

  // Fitted state access for language wrappers that serialize the model
  // into plain arrays (so a fitted model survives pickling in Python
  // and saveRDS in R, and both languages can compare predictions on a
  // shared fixture). Leaf values in trees() are unshrunk; shrinkage
  // is folded in when the flat prediction nodes are rebuilt.
  const std::vector<std::vector<double>>& thresholds() const {
    return thresholds_;
  }
  const std::vector<Tree>& trees() const { return trees_; }

  // Restore a fitted model from serialized state. Params must match
  // the params the model was fitted with (learning_rate folds into
  // leaf values, max_bins defines the missing bin). Returns false on
  // inconsistent state.
  bool restore(double init, int n_features,
               std::vector<std::vector<double>> thresholds,
               std::vector<Tree> trees) {
    if (n_features <= 0 ||
        static_cast<int>(thresholds.size()) != n_features) {
      return false;
    }
    for (const Tree& t : trees) {
      if (t.nodes.empty()) return false;
      for (const Node& node : t.nodes) {
        if (!node.is_leaf &&
            (node.feature < 0 || node.feature >= n_features ||
             node.left < 0 ||
             node.left >= static_cast<int>(t.nodes.size()) ||
             node.right < 0 ||
             node.right >= static_cast<int>(t.nodes.size()))) {
          return false;
        }
      }
    }
    init_ = init;
    n_features_ = n_features;
    thresholds_ = std::move(thresholds);
    trees_ = std::move(trees);
    flatten();
    return true;
  }

  // X is row-major n x p. Returns false on invalid input.
  // sample_weight (optional) multiplies gradient and hessian.
  // init_offset (optional) is a per-row starting score: for logistic
  // residual boosting it carries the base model log-odds, and the
  // fitted trees are the correction (init_value() is then 0, so
  // predict() returns the correction alone). Without an offset,
  // squared loss starts at the weighted mean and logistic loss at
  // the weighted log-odds of y (y must be 0/1).
  bool fit(const double* X, const double* y, int n, int p,
           const double* sample_weight = nullptr,
           const double* init_offset = nullptr) {
    if (X == nullptr || y == nullptr || n <= 0 || p <= 0) return false;
    if (params_.max_iter < 0 || params_.max_leaf_nodes < 1 ||
        params_.min_samples_leaf < 1 || params_.max_bins < 2 ||
        params_.max_bins > 255 || !(params_.learning_rate > 0.0) ||
        params_.l2_regularization < 0.0) {
      return false;
    }
    for (int i = 0; i < n; ++i) {
      if (!std::isfinite(y[i])) return false;
      if (params_.loss == Loss::kLogistic &&
          y[i] != 0.0 && y[i] != 1.0) {
        return false;
      }
      if (sample_weight != nullptr &&
          !(sample_weight[i] >= 0.0 && std::isfinite(sample_weight[i]))) {
        return false;
      }
      if (init_offset != nullptr && !std::isfinite(init_offset[i])) {
        return false;
      }
    }
    trees_.clear();
    n_features_ = p;

    // Optional early-stopping split. Training rows drive binning and
    // histograms; validation rows only score each iteration.
    std::vector<int> train_rows(n), val_rows;
    for (int i = 0; i < n; ++i) train_rows[i] = i;
    const bool use_es = params_.early_stopping && n >= 50 &&
                        params_.validation_fraction > 0.0 &&
                        params_.validation_fraction < 1.0;
    if (use_es) {
      detail::Rng rng(params_.seed);
      for (int i = n - 1; i > 0; --i) {
        int j = static_cast<int>(rng.next() % static_cast<std::uint64_t>(i + 1));
        std::swap(train_rows[i], train_rows[j]);
      }
      int n_val = std::max(1, static_cast<int>(std::llround(
                                   params_.validation_fraction * n)));
      val_rows.assign(train_rows.begin(), train_rows.begin() + n_val);
      train_rows.erase(train_rows.begin(), train_rows.begin() + n_val);
    }
    const int n_train = static_cast<int>(train_rows.size());

    auto weight_of = [&](int r) {
      return sample_weight != nullptr ? sample_weight[r] : 1.0;
    };
    if (init_offset != nullptr) {
      init_ = 0.0;
    } else if (params_.loss == Loss::kLogistic) {
      double pos = 0.0, neg = 0.0;
      for (int r : train_rows) {
        if (y[r] == 1.0) pos += weight_of(r); else neg += weight_of(r);
      }
      // Smoothed log-odds so a single-class context stays finite.
      init_ = std::log((pos + 0.5) / (neg + 0.5));
    } else {
      double sw = 0.0, mean = 0.0;
      for (int r : train_rows) {
        mean += weight_of(r) * y[r];
        sw += weight_of(r);
      }
      init_ = sw > 0.0 ? mean / sw : 0.0;
    }

    build_bins(X, train_rows, p);

    // Row-major binned training matrix: histogram building walks rows
    // outer, features inner, so each gradient is loaded once and all
    // feature histograms stay cache-resident.
    const int nb = params_.max_bins + 1;  // plus missing bin
    std::vector<std::uint8_t> binned(static_cast<std::size_t>(p) * n_train);
#pragma omp parallel for schedule(static) if (static_cast<long long>(n_train) * p > 1048576)
    for (int i = 0; i < n_train; ++i) {
      std::uint8_t* row = &binned[static_cast<std::size_t>(i) * p];
      const double* xrow = X + static_cast<std::size_t>(train_rows[i]) * p;
      for (int f = 0; f < p; ++f) row[f] = bin_of(f, xrow[f]);
    }

    std::vector<double> pred(n_train), val_pred(val_rows.size());
    for (int i = 0; i < n_train; ++i) {
      pred[i] = init_ + (init_offset != nullptr
                             ? init_offset[train_rows[i]] : 0.0);
    }
    for (std::size_t i = 0; i < val_rows.size(); ++i) {
      val_pred[i] = init_ + (init_offset != nullptr
                                 ? init_offset[val_rows[i]] : 0.0);
    }
    double best_val = std::numeric_limits<double>::infinity();
    int best_iter = -1;
    int since_best = 0;

    std::vector<int> all_rows(n_train);
    for (int i = 0; i < n_train; ++i) all_rows[i] = i;

    for (int iter = 0; iter < params_.max_iter; ++iter) {
      std::vector<double> grad(n_train), hess(n_train);
      for (int i = 0; i < n_train; ++i) {
        const double w = weight_of(train_rows[i]);
        if (params_.loss == Loss::kLogistic) {
          const double prob = 1.0 / (1.0 + std::exp(-pred[i]));
          grad[i] = w * (prob - y[train_rows[i]]);
          hess[i] = w * std::max(prob * (1.0 - prob), 1e-6);
        } else {
          grad[i] = w * (pred[i] - y[train_rows[i]]);
          hess[i] = w;
        }
      }

      Tree tree = grow_tree(binned, grad, hess, all_rows, p, nb, &pred);
      if (tree.nodes.size() == 1 && tree.nodes[0].value == 0.0) {
        break;  // nothing learnable; further trees would repeat this
      }
      // Training predictions were updated by leaf inside grow_tree.
      trees_.push_back(std::move(tree));

      if (use_es) {
        const Tree& t = trees_.back();
        double sse = 0.0, sw = 0.0;
        for (std::size_t i = 0; i < val_rows.size(); ++i) {
          val_pred[i] += params_.learning_rate *
                         tree_predict_raw(t, X + static_cast<std::size_t>(val_rows[i]) * p);
          const double w = weight_of(val_rows[i]);
          sw += w;
          if (params_.loss == Loss::kLogistic) {
            const double z = val_pred[i];
            // log(1 + exp(z)) - y*z, stably.
            const double softplus =
                z > 0.0 ? z + std::log1p(std::exp(-z))
                        : std::log1p(std::exp(z));
            sse += w * (softplus - y[val_rows[i]] * z);
          } else {
            double d = val_pred[i] - y[val_rows[i]];
            sse += w * d * d;
          }
        }
        double val_loss = sw > 0.0 ? sse / sw : sse;
        if (val_loss < best_val - params_.tol) {
          best_val = val_loss;
          best_iter = iter;
          since_best = 0;
        } else if (++since_best >= params_.n_iter_no_change) {
          break;
        }
      }
    }
    if (use_es && best_iter >= 0 &&
        best_iter + 1 < static_cast<int>(trees_.size())) {
      trees_.resize(best_iter + 1);
    }
    flatten();
    return true;
  }

  bool predict(const double* X, int n, int p, double* out) const {
    if (X == nullptr || out == nullptr || n < 0 || p != n_features_) {
      return false;
    }
    // Bin the input once; traversal then compares bytes.
    std::vector<std::uint8_t> binned(static_cast<std::size_t>(n) * p);
#pragma omp parallel for schedule(static) if (static_cast<long long>(n) * p > 1048576)
    for (int i = 0; i < n; ++i) {
      std::uint8_t* brow = &binned[static_cast<std::size_t>(i) * p];
      const double* row = X + static_cast<std::size_t>(i) * p;
      for (int f = 0; f < p; ++f) brow[f] = bin_of(f, row[f]);
    }
    const int missing_bin = params_.max_bins;
    const FlatNode* nodes = flat_nodes_.data();
#pragma omp parallel for schedule(static) if (n > 8192)
    for (int i = 0; i < n; ++i) {
      const std::uint8_t* brow = &binned[static_cast<std::size_t>(i) * p];
      double s = init_;
      for (int offset : tree_offsets_) {
        int idx = offset;
        while (!nodes[idx].is_leaf) {
          const FlatNode& node = nodes[idx];
          int b = brow[node.feature];
          bool go_left = (b == missing_bin) ? node.missing_go_left
                                            : (b <= node.split_bin);
          idx = offset + (go_left ? node.left : node.right);
        }
        s += nodes[idx].value;
      }
      out[i] = s;
    }
    return true;
  }

 private:
  Params params_;
  int n_features_ = 0;
  double init_ = 0.0;
  std::vector<Tree> trees_;
  std::vector<FlatNode> flat_nodes_;
  std::vector<int> tree_offsets_;
  // Per-feature sorted bin thresholds; value bins are 0..thresholds.size().
  std::vector<std::vector<double>> thresholds_;

  // Fold shrinkage into leaf values and flatten trees into one array
  // for fast prediction traversal.
  void flatten() {
    flat_nodes_.clear();
    tree_offsets_.clear();
    for (Tree& t : trees_) {
      tree_offsets_.push_back(static_cast<int>(flat_nodes_.size()));
      for (Node& node : t.nodes) {
        FlatNode flat;
        flat.value = node.is_leaf
                         ? static_cast<float>(node.value *
                                              params_.learning_rate)
                         : 0.0f;
        flat.left = node.left;
        flat.right = node.right;
        flat.feature = static_cast<std::int16_t>(node.feature);
        flat.split_bin = static_cast<std::int16_t>(node.split_bin);
        flat.is_leaf = node.is_leaf;
        flat.missing_go_left = node.missing_go_left;
        flat_nodes_.push_back(flat);
      }
    }
  }

  void build_bins(const double* X, const std::vector<int>& rows, int p) {
    thresholds_.assign(p, {});
    const int max_thresholds = params_.max_bins - 1;
    // Cap the quantile sample so binning stays cheap on huge inputs.
    const std::size_t cap = 200000;
    std::vector<int> sample = rows;
    if (sample.size() > cap) {
      detail::Rng rng(params_.seed ^ 0x51ab3ULL);
      for (std::size_t i = sample.size() - 1; i > 0; --i) {
        std::size_t j = rng.next() % (i + 1);
        std::swap(sample[i], sample[j]);
      }
      sample.resize(cap);
      std::sort(sample.begin(), sample.end());
    }
#pragma omp parallel for schedule(dynamic, 1) if (static_cast<long long>(sample.size()) * p > 1048576)
    for (int f = 0; f < p; ++f) {
      std::vector<double> vals;
      vals.reserve(sample.size());
      for (int r : sample) {
        double v = X[static_cast<std::size_t>(r) * p + f];
        if (std::isfinite(v)) vals.push_back(v);
      }
      if (vals.size() < 2) continue;
      std::sort(vals.begin(), vals.end());
      if (vals.front() == vals.back()) continue;  // constant column
      std::vector<double>& th = thresholds_[f];
      for (int k = 1; k <= max_thresholds; ++k) {
        double q = static_cast<double>(k) / (max_thresholds + 1);
        std::size_t idx = static_cast<std::size_t>(q * (vals.size() - 1));
        double cand = vals[idx];
        // Thresholds sit between distinct values so bins are nonempty
        // on at least one side for the sampled data.
        if (cand == vals.back()) continue;
        if (!th.empty() && cand <= th.back()) continue;
        th.push_back(cand);
      }
    }
  }

  std::uint8_t bin_of(int f, double v) const {
    if (detail::is_missing(v)) {
      return static_cast<std::uint8_t>(params_.max_bins);
    }
    const std::vector<double>& th = thresholds_[f];
    // First threshold >= v gives the bin; values above all thresholds
    // land in the last value bin.
    int lo = 0, hi = static_cast<int>(th.size());
    const double* t = th.data();
    while (lo < hi) {
      int mid = (lo + hi) >> 1;
      if (t[mid] < v) lo = mid + 1; else hi = mid;
    }
    return static_cast<std::uint8_t>(lo);
  }

  double leaf_value(double sum_g, double sum_h) const {
    return -sum_g / (sum_h + params_.l2_regularization);
  }

  double split_gain(double gl, double hl, double gr, double hr,
                    double g, double h) const {
    const double l2 = params_.l2_regularization;
    return 0.5 * (gl * gl / (hl + l2) + gr * gr / (hr + l2) -
                  g * g / (h + l2));
  }

  void build_histogram(const std::vector<std::uint8_t>& binned,
                       const std::vector<double>& grad,
                       const std::vector<double>& hess,
                       const std::vector<int>& rows, int p, int nb,
                       int /*n_train*/, detail::LeafWork& leaf) const {
    leaf.hist_g.assign(static_cast<std::size_t>(p) * nb, 0.0f);
    leaf.hist_h.assign(static_cast<std::size_t>(p) * nb, 0.0f);
    leaf.hist_n.assign(static_cast<std::size_t>(p) * nb, 0);
    float* hg = leaf.hist_g.data();
    float* hh = leaf.hist_h.data();
    int* hn = leaf.hist_n.data();
    leaf.sum_g = 0.0;
    leaf.sum_h = 0.0;
    for (int r : rows) {
      const std::uint8_t* brow = &binned[static_cast<std::size_t>(r) * p];
      const float g = static_cast<float>(grad[r]);
      const float h = static_cast<float>(hess[r]);
      leaf.sum_g += grad[r];
      leaf.sum_h += hess[r];
      for (int f = 0; f < p; ++f) {
        std::size_t idx = static_cast<std::size_t>(f) * nb + brow[f];
        hg[idx] += g;
        hh[idx] += h;
        hn[idx] += 1;
      }
    }
  }

  // Histogram subtraction: sibling = parent - child. Counts stay exact;
  // gradient sums match direct building up to floating-point order.
  void subtract_histogram(const detail::LeafWork& parent,
                          const detail::LeafWork& child,
                          detail::LeafWork& sibling) const {
    const std::size_t m = parent.hist_g.size();
    sibling.hist_g.resize(m);
    sibling.hist_h.resize(m);
    sibling.hist_n.resize(m);
    for (std::size_t i = 0; i < m; ++i) {
      sibling.hist_g[i] = parent.hist_g[i] - child.hist_g[i];
      sibling.hist_h[i] = parent.hist_h[i] - child.hist_h[i];
      sibling.hist_n[i] = parent.hist_n[i] - child.hist_n[i];
    }
    sibling.sum_g = parent.sum_g - child.sum_g;
    sibling.sum_h = parent.sum_h - child.sum_h;
  }

  detail::SplitCandidate find_best_split(const detail::LeafWork& leaf,
                                         int p, int nb) const {
    const int missing_bin = params_.max_bins;
    const int min_leaf = params_.min_samples_leaf;
    std::vector<detail::SplitCandidate> per_feature(p);
#pragma omp parallel for schedule(dynamic, 1) if (p * nb > 65536)
    for (int f = 0; f < p; ++f) {
      detail::SplitCandidate best;
      const float* hg = &leaf.hist_g[static_cast<std::size_t>(f) * nb];
      const float* hh = &leaf.hist_h[static_cast<std::size_t>(f) * nb];
      const int* hn = &leaf.hist_n[static_cast<std::size_t>(f) * nb];
      const double gm = hg[missing_bin];
      const double hm = hh[missing_bin];
      const int nm = hn[missing_bin];
      double gl = 0.0;
      double hl = 0.0;
      int nl = 0;
      // Last value bin cannot be a split point (right side would hold
      // only missing rows, covered by missing_go_left at earlier bins).
      for (int b = 0; b < missing_bin - 1; ++b) {
        gl += hg[b];
        hl += hh[b];
        nl += hn[b];
        const int nr_base = static_cast<int>(leaf.rows.size()) - nl - nm;
        if (nr_base < 0) break;
        // Option 1: missing goes left.
        {
          int n_left = nl + nm;
          int n_right = nr_base;
          if (n_left >= min_leaf && n_right >= min_leaf) {
            double gain = split_gain(gl + gm, hl + hm,
                                     leaf.sum_g - gl - gm,
                                     leaf.sum_h - hl - hm,
                                     leaf.sum_g, leaf.sum_h);
            if (gain > best.gain) {
              best = {gain, f, b, true};
            }
          }
        }
        // Option 2: missing goes right. Identical to option 1 when
        // this feature has no missing rows in the leaf, so skip it.
        if (nm > 0) {
          int n_left = nl;
          int n_right = nr_base + nm;
          if (n_left >= min_leaf && n_right >= min_leaf) {
            double gain = split_gain(gl, hl,
                                     leaf.sum_g - gl, leaf.sum_h - hl,
                                     leaf.sum_g, leaf.sum_h);
            if (gain > best.gain) {
              best = {gain, f, b, false};
            }
          }
        }
      }
      per_feature[f] = best;
    }
    detail::SplitCandidate best;
    for (int f = 0; f < p; ++f) {
      if (per_feature[f].gain > best.gain) best = per_feature[f];
    }
    return best;
  }

  Tree grow_tree(const std::vector<std::uint8_t>& binned,
                 const std::vector<double>& grad,
                 const std::vector<double>& hess,
                 const std::vector<int>& all_rows, int p, int nb,
                 std::vector<double>* pred_to_update = nullptr) const {
    const int n_train = static_cast<int>(grad.size());
    Tree tree;
    tree.nodes.reserve(static_cast<std::size_t>(2) *
                       params_.max_leaf_nodes);
    tree.nodes.emplace_back();

    std::vector<detail::LeafWork> leaves;
    leaves.reserve(params_.max_leaf_nodes);
    detail::LeafWork root;
    root.node_index = 0;
    root.rows = all_rows;
    build_histogram(binned, grad, hess, root.rows, p, nb, n_train, root);
    root.best = find_best_split(root, p, nb);
    leaves.push_back(std::move(root));

    // Best-first (leaf-wise) growth: always split the leaf whose best
    // split has the highest gain.
    while (static_cast<int>(leaves.size()) < params_.max_leaf_nodes) {
      int pick = -1;
      double pick_gain = params_.min_gain_to_split;
      for (int i = 0; i < static_cast<int>(leaves.size()); ++i) {
        if (leaves[i].best.feature >= 0 && leaves[i].best.gain > pick_gain) {
          pick_gain = leaves[i].best.gain;
          pick = i;
        }
      }
      if (pick < 0) break;

      detail::LeafWork parent = std::move(leaves[pick]);
      leaves.erase(leaves.begin() + pick);
      const detail::SplitCandidate s = parent.best;
      const int missing_bin = params_.max_bins;

      detail::LeafWork left, right;
      left.rows.reserve(parent.rows.size());
      right.rows.reserve(parent.rows.size());
      for (int r : parent.rows) {
        int b = binned[static_cast<std::size_t>(r) * p + s.feature];
        bool go_left = (b == missing_bin) ? s.missing_go_left : (b <= s.bin);
        (go_left ? left.rows : right.rows).push_back(r);
      }
      if (left.rows.empty() || right.rows.empty()) {
        leaves.push_back(std::move(parent));
        break;
      }

      Node& node = tree.nodes[parent.node_index];
      node.is_leaf = false;
      node.feature = s.feature;
      node.split_bin = s.bin;
      const std::vector<double>& th = thresholds_[s.feature];
      node.threshold = (s.bin < static_cast<int>(th.size()))
                           ? th[s.bin]
                           : std::numeric_limits<double>::infinity();
      node.missing_go_left = s.missing_go_left;
      // Child indices in locals before emplace_back: growing the
      // vector can reallocate it, which would leave the node
      // reference dangling. Reading node.left after the emplaces
      // was a heap-use-after-free that produced grossly wrong
      // predictions on macOS arm64 (R-universe, R 0.7.1).
      const int left_index = static_cast<int>(tree.nodes.size());
      const int right_index = left_index + 1;
      node.left = left_index;
      node.right = right_index;
      tree.nodes.emplace_back();
      tree.nodes.emplace_back();
      left.node_index = left_index;
      right.node_index = right_index;

      // Build the smaller child's histogram directly, subtract for the
      // larger sibling.
      if (left.rows.size() <= right.rows.size()) {
        build_histogram(binned, grad, hess, left.rows, p, nb, n_train, left);
        subtract_histogram(parent, left, right);
      } else {
        build_histogram(binned, grad, hess, right.rows, p, nb, n_train, right);
        subtract_histogram(parent, right, left);
      }
      left.best = find_best_split(left, p, nb);
      right.best = find_best_split(right, p, nb);
      leaves.push_back(std::move(left));
      leaves.push_back(std::move(right));
    }

    for (const detail::LeafWork& leaf : leaves) {
      Node& node = tree.nodes[leaf.node_index];
      node.is_leaf = true;
      node.value = leaf_value(leaf.sum_g, leaf.sum_h);
      if (pred_to_update != nullptr) {
        double delta = params_.learning_rate * node.value;
        for (int r : leaf.rows) (*pred_to_update)[r] += delta;
      }
    }
    return tree;
  }

  double tree_predict_binned(const Tree& tree,
                             const std::vector<std::uint8_t>& binned,
                             int row, int n_train) const {
    int idx = 0;
    while (!tree.nodes[idx].is_leaf) {
      const Node& node = tree.nodes[idx];
      int b = binned[static_cast<std::size_t>(row) * n_features_ + node.feature];
      (void)n_train;
      bool go_left;
      if (b == params_.max_bins) {
        go_left = node.missing_go_left;
      } else {
        go_left = b <= node.split_bin;
      }
      idx = go_left ? node.left : node.right;
    }
    return tree.nodes[idx].value;
  }

  double tree_predict_raw(const Tree& tree, const double* row) const {
    int idx = 0;
    while (!tree.nodes[idx].is_leaf) {
      const Node& node = tree.nodes[idx];
      double v = row[node.feature];
      bool go_left = detail::is_missing(v) ? node.missing_go_left
                                           : (v <= node.threshold);
      idx = go_left ? node.left : node.right;
    }
    return tree.nodes[idx].value;
  }
};

}  // namespace kogumo_hgb

// Minimal C ABI for ctypes / R .C / language wrappers. The handle is an
// opaque pointer to a HistGradientBoosting instance.
extern "C" {

inline void* hgb_create(int loss, int max_iter, double learning_rate,
                        int max_leaf_nodes, int min_samples_leaf,
                        double l2_regularization, int max_bins,
                        int early_stopping, double validation_fraction,
                        int n_iter_no_change, unsigned long long seed) {
  kogumo_hgb::Params p;
  p.loss = loss == 1 ? kogumo_hgb::Loss::kLogistic
                     : kogumo_hgb::Loss::kSquared;
  p.max_iter = max_iter;
  p.learning_rate = learning_rate;
  p.max_leaf_nodes = max_leaf_nodes;
  p.min_samples_leaf = min_samples_leaf;
  p.l2_regularization = l2_regularization;
  p.max_bins = max_bins;
  p.early_stopping = early_stopping != 0;
  p.validation_fraction = validation_fraction;
  p.n_iter_no_change = n_iter_no_change;
  p.seed = seed;
  return new kogumo_hgb::HistGradientBoosting(p);
}

inline int hgb_fit(void* handle, const double* X, const double* y,
                   int n, int p, const double* sample_weight,
                   const double* init_offset) {
  if (handle == nullptr) return 0;
  auto* model = static_cast<kogumo_hgb::HistGradientBoosting*>(handle);
  return model->fit(X, y, n, p, sample_weight, init_offset) ? 1 : 0;
}

inline int hgb_predict(void* handle, const double* X, int n, int p,
                       double* out) {
  if (handle == nullptr) return 0;
  auto* model = static_cast<kogumo_hgb::HistGradientBoosting*>(handle);
  return model->predict(X, n, p, out) ? 1 : 0;
}

inline int hgb_n_trees(void* handle) {
  if (handle == nullptr) return -1;
  return static_cast<kogumo_hgb::HistGradientBoosting*>(handle)->n_trees();
}

inline void hgb_free(void* handle) {
  delete static_cast<kogumo_hgb::HistGradientBoosting*>(handle);
}

}  // extern "C"

#endif  // KOGUMO_HGB_HPP
