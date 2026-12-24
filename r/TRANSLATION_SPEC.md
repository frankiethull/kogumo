# Kumo tabular backbone translation spec for R torch

Scope: precise inference translation of the sdm Kumo tabular backbone in
`sdm/models/kumo/tabular/` (`model.py`, `row_embedding.py`, `icl.py`,
`cell_embedding.py`, `block.py`, `batching.py`, `recipe.py`), the shared
modules it calls (`sdm/nn/attention.py`, `sdm/nn/set_transformer.py`,
`sdm/nn/scaling.py`, `sdm/nn/rope.py`, `sdm/nn/rms_norm.py`,
`sdm/models/tabfm/cell_embedding.py`, `sdm/models/base/icl.py`,
`sdm/models/base/ecoc.py`, `sdm/processing/execution.py`), and the recipe
processors named in the task plus the other processors the default recipe
actually runs. This spec is the numeric contract for an R torch port. It
assumes the plain `"torch"` attention backend, eval mode, no gradients, and
float32 model execution unless a section says otherwise. Other attention
backends (flash, fp8, sage) quantize or reorder arithmetic and are out of
scope for numeric parity.

Conventions:

- Shapes use Python order, last dimension innermost. `...` is an arbitrary
  leading batch shape. In ensemble execution the leading dimension is
  usually the estimator count `E`, either as a stacked batch dimension in
  one model call or as separate calls per estimator. The math is identical
  either way because no operation mixes leading batch elements.
- `R` is total rows in one model call, `R_train` is context rows,
  `R_query = R - R_train`, `C` is feature columns after preprocessing,
  `D` is cell channels, `K` is readout tokens, `M` is inducing points,
  `G` is cell group size, `F` is Fourier frequencies, `H` is attention
  heads, `dh = channels / H` is head dim.
- All indices in formulas are 0-based, matching Python. R code must add 1
  when indexing.
- `Linear(a, b)` is PyTorch `nn.Linear`: weight shape `[b, a]`, bias shape
  `[b]` unless `bias=False`, output `x %*% t(weight) + bias` over the last
  dimension.
- There is no dropout anywhere in this backbone. Attention dropout defaults
  to 0 and is never overridden, and there are no dropout modules in any
  MLP, gate, or head. Train versus eval changes only in-place buffer paths,
  query slicing shortcuts, and chunking, not the math. Inference is
  deterministic given the recipe random draws.

## 1. Top level assembly: model.py

### 1.1 KumoTabular wrapper

Constructor: `KumoTabular(task=None, size="large", pretrained=True,
attention_backend="torch", device=None)`.

- `task` is `None` (both tasks), one task string, or an iterable of task
  strings. Supported tasks are classification (categorical target) and
  regression (numerical target). Multi-target, context-only columns, and
  related tables are not supported. Supported feature stype after
  preprocessing is numerical only. Supported target stypes are numerical
  and categorical.
- If classification is among the tasks, `self.ecoc = ECOC(max_classes=10)`
  (no parameters).
- `self.models` is a `ModuleDict` keyed by task. Each entry is a
  `_KumoTabular` with `num_classes=10, num_quantiles=0` for classification
  or `num_classes=0, num_quantiles=999` for regression, plus the size
  kwargs from the table below. With `pretrained=True` the modules are built
  on the meta device and then loaded with `load_state_dict(ckpt,
  assign=True)`.
- Pretrained files are `{size}/classifier.pt` and `{size}/regressor.pt`
  from Hugging Face repo `nvidia/Kumo-Tabular`, revision `v1.0.1`, with a
  `config.json`. Before loading, every checkpoint key has the substring
  `.sdpa.query_scaling.` replaced by `.query_scaling.`. An R loader reading
  a raw upstream checkpoint must apply the same rename. Whether kogumo
  checkpoints already use the new names is not determined by these files.
- `attention_backend` is either one backend name for both layer groups or
  a mapping with keys `"icl"` and `"row_embedding"`; groups left out of a
  mapping use `"torch"`, and unknown group keys raise ValueError. This
  spec covers `"torch"` only.
- The constructor ends with `self.eval()`.

Size kwargs (`MODEL_KWARGS` in model.py):

| arg | small | medium | large |
|---|---|---|---|
| cell_channels `D` | 128 | 256 | 256 |
| num_embedding_layers | 4 | 6 | 6 |
| num_embedding_heads | 4 | 4 | 4 |
| num_inducing_points `M` | 128 | 256 | 256 |
| group_size `G` | 3 | 3 | 3 |
| num_frequencies `F` | 32 | 32 | 32 |
| num_readout_tokens `K` | 4 | 4 | 4 |
| icl_channels | 512 | 512 | 1024 |
| num_icl_layers | 12 | 24 | 24 |
| num_icl_heads | 8 | 8 | 16 |
| num_icl_key_value_heads_for_query | None | 2 | 2 |

Derived: embedding head dim is `D / 4` (32, 64, 64). ICL head dim is
`icl_channels / num_icl_heads` (64 in all three sizes).

These are the upstream sizes only. A kogumo checkpoint with different dims
must supply its own config; nothing in the tabular folder defines kogumo
tier dims. The generic constructor below is the contract.

### 1.2 _KumoTabular

Constructor args, with defaults:
`num_classes`, `num_quantiles` (both required, exactly one is nonzero in
practice), `cell_channels=128`, `num_embedding_layers=4`,
`num_embedding_heads=4`, `num_inducing_points=128`, `group_size=3`,
`num_frequencies=32`, `num_readout_tokens=4`, `icl_channels=512`,
`num_icl_layers=12`, `num_icl_heads=8`,
`num_icl_key_value_heads_for_query=None`,
`attention_backend="torch"`, `device=None`, `dtype=None`.

Submodules, in assignment order:

1. `row_embedding = RowEmbedding(num_classes, channels=cell_channels,
   num_layers=num_embedding_layers, num_heads=num_embedding_heads,
   group_size, num_frequencies, num_inducing_points, num_readout_tokens)`.
2. `row_project`: if `cell_channels * num_readout_tokens != icl_channels`,
   `Linear(cell_channels * num_readout_tokens, icl_channels)` with bias,
   weight `[icl_channels, K * D]`, bias `[icl_channels]`. Otherwise
   `Identity()` with no parameters. For upstream sizes: small is Identity
   (128 * 4 = 512), medium is Linear(1024, 512), large is Identity
   (256 * 4 = 1024). The condition is exact integer equality, nothing else.
3. `icl_block = ICLBlock(num_classes,
   out_channels = num_classes or num_quantiles, channels=icl_channels,
   num_layers=num_icl_layers, num_heads=num_icl_heads,
   num_key_value_heads_for_query=num_icl_key_value_heads_for_query)`.
   Note `num_classes or num_quantiles`: classification head width is 10,
   regression head width is 999.

Forward (`forward(x, y, categorical_mask, cache=None, offload=None)`):

```
h = row_embedding(x, y, categorical_mask, cache, offload)  # [..., R, K * D]
h = row_project(h)                                         # [..., R, icl_channels]
out = icl_block(x=h, y=y, cache=cache)                     # [..., R_query, out_channels]
```

`x` is `[..., R, C]` float, context rows first then query rows. `y` is
`[..., R_train]`, float for regression, integer codes for classification.
`categorical_mask` is bool `[..., C]`. The output has only query rows
because the last ICL layer queries only rows `R_train:` (section 6), except
in the padded training path `forward_train`, which also passes
`num_columns` and `train_size` tensors into row embedding and ICL and can
return all rows. Training path details that matter for inference are noted
where they change masking; the R port only needs the inference path.

### 1.3 KumoTabular._forward (one estimator batch)

Inputs are preprocessed tables. Exact flow:

1. Feature matrix `x`: if only context is present (fit recording), `x` is
   context numerical `[..., R_train, C]`. If only query is present (cache
   replay), `x` is query numerical `[..., R_query, C]`. Otherwise
   `x = cat([x_context.numerical, x_query.numerical], dim=-2)`, context
   rows first. There is no separator row and no row type embedding.
2. Target `y`: if `y_context` has a categorical block, `y` is its integer
   codes squeezed to `[..., R_train]` and `classes` is the category vector
   of the single target column. Else if it has a numerical block, `y` is
   that block squeezed to `[..., R_train]`, float. Else (cache replay) `y`
   is an empty tensor `[..., 0]`, dtype int64 if cached classes exist else
   the dtype of `x`, and `classes` comes from the cache.
3. `categorical_mask` is expanded to `x.shape[:-2] + (C,)`.
4. Regression (`classes is None`): call the regression `_KumoTabular` and
   return its `[..., R_query, 999]` output as numerical columns named
   `q001` through `q999` in order. No activation, no sorting, no
   monotonicity constraint inside the model.
5. Classification: call the classification model through ECOC (section 7)
   and return `[..., R_query, num_classes]` scores with columns named by
   the class values in `classes` order.

## 2. Shared primitives

### 2.1 RMSNorm

`sdm.nn.RMSNorm` subclasses `torch.nn.RMSNorm`. Two configurations occur:

- Affine: `RMSNorm(channels)` with `eps=None`, `elementwise_affine=True`.
  Parameter `weight` shape `[channels]`, initialized to ones. Formula over
  the last dimension: `y = x * rsqrt(mean(x^2) + eps) * weight`, no mean
  subtraction, no bias. With `eps=None`, PyTorch uses
  `torch.finfo(torch.float32).eps = 1.1920928955078125e-07` (the sdm CUDA
  kernel path substitutes exactly this value; for a float32 port use this
  constant). This is not 1e-5 or 1e-6.
- Head norm: `RMSNorm(dh, eps=1e-6, elementwise_affine=False)`. No
  parameter. Formula `y = x * rsqrt(mean(x^2) + 1e-6)` over the head dim,
  applied independently per head vector.

The sdm RMSNorm also accepts an optional RoPE module and applies it before
normalizing: `norm(rope(x))`. On CUDA with autocast it uses a fused kernel
with the same math. For float32 CPU parity, plain RoPE then RMSNorm is the
contract.

### 2.2 GELU

Every GELU is `torch.nn.GELU()` with default `approximate="none"`, the exact
error function form `0.5 * x * (1 + erf(x / sqrt(2)))`. Not the tanh
approximation. R torch `nn_gelu()` default matches; do not pass
`approximate = "tanh"`.

### 2.3 RotaryEmbedding (RoPE)

Constructor: `RotaryEmbedding(channels=dh, layout="split_half",
theta=100000, requires_grad=False)`. One instance is created in
RowEmbedding and shared by every row block, and within each row block the
same instance is used for both query and key transforms.

- Parameter `inv_freq`, shape `[dh / 2]`, `requires_grad=False`, values
  `inv_freq[j] = theta^(-2j / dh)` for `j = 0 .. dh/2 - 1`. Because it is a
  registered parameter with default persistence, it appears in the state
  dict under every path that reaches the shared module (section 3.3).
- Forward on `x` shape `[..., S, H, dh]`, positions `pos = 0 .. S-1` as
  float32 (no offset argument is ever passed in this backbone):
  `angle[s, j] = pos[s] * inv_freq[j]`, shape `[S, 1, dh/2]` broadcast over
  heads. Split-half layout: `x1 = x[..., :dh/2]`, `x2 = x[..., dh/2:]`,
  `out1 = x1 * cos(angle) - x2 * sin(angle)`,
  `out2 = x2 * cos(angle) + x1 * sin(angle)`, output `cat([out1, out2])`
  along the last dim. This is not the interleaved even/odd pairing.
- Query positions are `0 .. Q-1` and key positions are `0 .. KV-1`,
  independently. In row blocks the sequence is readout tokens first then
  column tokens, so readout tokens get positions `0 .. K-1` and column
  token `c` gets position `K + c`. In the last row block the query is only
  the `K` readout tokens (positions `0 .. K-1`) while keys cover all
  `K + C` tokens (positions `0 .. K + C - 1`).

### 2.4 Query scaling (length-aware scaling)

`sdm.nn.scaling` modules multiply projected, transformed query heads
`q` of shape `[..., S, H, dh]` before SDPA. `key_len` is the effective
number of keys (section 2.5). All logarithms are natural.

LogScale: parameter `head_scale`, shape `[H]`, initialized uniform in
`[0, 1)`. Forward:

```
q_tilde[..., s, h, i] = q[..., s, h, i] * head_scale[h] * log(max(key_len, 1))
```

`key_len` is converted to float32, clamped below at 1, logged, then cast to
the query dtype. `head_scale` is cast to the query dtype and reshaped to
broadcast over batch and sequence. Note `key_len = 1` gives a zero scale
and therefore zero logits; with one key the softmax is 1 anyway.

GatedLogScale: LogScale plus a gate MLP shared across heads:
`gate = Sequential(Linear(dh, 64), GELU(), Linear(64, dh))`. Hidden width
64 is hardcoded in RowEmbedding regardless of `D`. Forward:

```
q_scaled = LogScale(q, key_len)
g = gate(q)                       # input is q before LogScale multiplication
q_tilde = q_scaled * (1 + tanh(g))
```

The gate sees the query after RoPE and head RMSNorm but before the
log-length multiplication. Its last Linear is zero-initialized at
construction, so the gate factor starts at exactly 1; pretrained weights
override this.

Which blocks use which scaling:

- Column inducing block (inducing points attend to context cells):
  LogScale, `key_len = R_train`.
- Column output block (cells attend to inducing points): no scaling
  (`query_scaling=None`), even though `key_len` would be `M`.
- Row block: GatedLogScale, `key_len = K + C` (or `K + num_columns` in the
  padded training path).
- ICL layer: LogScale, `key_len = R_train`.

### 2.5 Attention

`sdm.nn.Attention` constructor args as used here: `channels`,
`num_query_heads=H`, `num_key_value_heads=None` (so `Hkv = H` at
construction; grouped-query behavior only appears later through KV head
slicing in ICL, section 6), `query_transform`, `key_transform`,
`query_scaling`, `gate=None`, `scale=None`, `dropout=0.0`, `bias=True`.

Parameters:

- `qkv_lin = Linear(channels, q_dim + 2 * kv_dim)` where
  `q_dim = H * dh = channels` and `kv_dim = Hkv * dh = channels`, so
  weight shape `[3 * channels, channels]`, bias `[3 * channels]`. Row
  blocks of the weight: rows `[0:channels]` are the query projection,
  `[channels:2*channels]` key, `[2*channels:3*channels]` value. Same split
  for the bias.
- `out_lin = Linear(channels, channels)`, weight `[channels, channels]`,
  bias `[channels]`, both zero-initialized at construction.
- `query_transform` and `key_transform` are Sequential modules described in
  section 2.6. `sdpa` has no parameters. `gate` is None.

Forward, given `query` `[..., Q, channels]`, `key_value`
`[..., KV, channels]` or a cached KV entry, optional `seqused_key_value`
int32 valid lengths, optional boolean `attn_mask`:

1. Query projection uses only the query rows of `qkv_lin`:
   `q = query_normed %*% t(W_q) + b_q`, shape `[..., Q, channels]`.
   Key and value projections use the remaining rows applied to the
   key/value input: `k = kv_normed %*% t(W_k) + b_k`,
   `v = kv_normed %*% t(W_v) + b_v`, each `[..., KV, channels]`. In this
   backbone `key_value` is always passed explicitly, even for self
   attention, so the fused `qkv_lin(x)` self-attention branch never runs.
   This matters because query and key/value inputs are normalized by
   different norms (section 2.6) before projection.
2. Head split is contiguous: reshape last dim to `[H, dh]`, head `h` takes
   channels `[h*dh, (h+1)*dh)`. Shapes `[..., Q, H, dh]`,
   `[..., KV, H, dh]` for key and value.
3. `query_transform` is applied to `q`, `key_transform` to `k`. Values get
   no transform and no norm. With cached KV, the key transform is skipped
   because cached keys are already transformed.
4. If `query_scaling` is present, `key_len` is determined as: if
   `seqused_key_value` is given, `key_len = seqused` per batch element
   (shape `[..., 1]`); else if a boolean `attn_mask` with `KV > 1` is
   given, `key_len` is the mask sum over keys per query; else
   `key_len = KV` as an integer. In the tabular inference path there is no
   mask and no seqused, so `key_len` is exactly the key sequence length of
   that attention call. Then `q` is scaled per section 2.4.
5. SDPA with `scale=None`, so the logit scale is `1 / sqrt(dh)`, applied
   in addition to query scaling:
   `logits[..., h, s, t] = (q_tilde[..., s, h, :] dot k[..., t, h, :]) / sqrt(dh)`.
   Softmax over the key axis `t`, dropout 0, `is_causal=False`. No causal
   mask anywhere in this backbone. If `seqused_key_value` is given (padded
   training only), a boolean mask `t < seqused` is built, True means the
   key participates, broadcast over heads and queries. If `Hkv < H` (ICL
   sliced KV, section 6), grouped-query attention is enabled: query head
   `h` uses KV head `floor(h / (H / Hkv))`, contiguous groups.
   Edge shortcuts in the wrapper: empty query returns empty; zero keys
   returns zeros; a single key with no mask and no grad returns that value
   broadcast (softmax over one key). These are mathematically standard.
6. Output heads are concatenated back to `[..., Q, channels]` in head
   order, then `out_lin` is applied. No output gate.

### 2.6 KumoTabularTransformerBlock (block.py)

Constructor: `KumoTabularTransformerBlock(channels, num_heads,
query_scaling, rope=None, attention_backend="torch")`. It builds a
`TransformerBlock` with:

- `mlp = Sequential(RMSNorm(channels), Linear(channels, 2*channels),
  GELU(), Linear(2*channels, channels))`. Indices: `mlp.0` norm with
  weight `[channels]`, `mlp.1` weight `[2*channels, channels]` and bias,
  `mlp.2` GELU no parameters, `mlp.3` weight `[channels, 2*channels]` and
  bias, both zero-initialized at construction.
- `query_norm = RMSNorm(channels)` affine, separate parameter.
- `key_value_norm = RMSNorm(channels)` affine, separate parameter.
- `post_attn_norm = None`.
- `attn = Attention(...)` with `query_transform` and `key_transform`:
  - If `rope` is None: each transform is `Sequential(RMSNorm(dh, eps=1e-6,
    elementwise_affine=False))`. Index 0 is the norm, no parameters, no
    state dict keys under `query_transform` or `key_transform`.
  - If `rope` is given: each transform is `_RoPERMSNorm(rope,
    RMSNorm(dh, eps=1e-6, elementwise_affine=False))`, a Sequential whose
    forward is `norm(input, rope=rope)`, i.e. RoPE first, then head
    RMSNorm. Index 0 is the shared RoPE (state dict key
    `query_transform.0.inv_freq` and `key_transform.0.inv_freq`), index 1
    is the parameter-free norm.

Forward (`TransformerBlock._forward`), given `query` `[..., Q, channels]`
and `key_value` `[..., KV, channels]` or cached KV:

1. `kv_in = key_value_norm(key_value)` if key_value is a tensor; skipped
   for cached KV. If key_value were None, `kv_in = key_value_norm(query)`
   using the original query tensor, since `key_value_norm` is not the same
   object as `query_norm`. This branch does not occur in the tabular path.
2. `attn_out = attn(query=query_norm(query), key_value=kv_in, ...)`.
   Query and key/value are normalized from their original inputs by
   separate norms. They are not normalized sequentially.
3. Residual: `tmp = query + attn_out`, using the original unnormalized
   query. Then `out = tmp + mlp(tmp)`. The MLP has its own leading RMSNorm
   inside, so this is a pre-norm MLP residual. There is no post-attention
   norm and no final norm inside the block.

### 2.7 InducedTransformerBlock (set transformer)

Constructor: `InducedTransformerBlock(channels, num_inducing_points=M,
inducing_block, output_block)`. Parameter `inducing_points`, shape
`[M, channels]`, initialized `trunc_normal_(std=0.02)`. The two sub-blocks
are full KumoTabularTransformerBlocks with their own parameters.

Forward, given `query` `[..., Q, channels]`, `key_value`
`[..., KV, channels]` or cached KV:

1. If key_value is not cached: `H = inducing_block(query=inducing_points,
   key_value=key_value)`. The inducing points `[M, channels]` broadcast
   over all leading batch dims of key_value, giving `H` shape
   `[..., M, channels]`. Inside that block, the residual stream starts
   from the inducing points themselves: `tmp = inducing_points +
   attn_out`, then MLP residual. The inducing block has LogScale query
   scaling with `key_len = KV` and no RoPE.
2. `out = output_block(query=query, key_value=H)`, shape
   `[..., Q, channels]`. The output block has no query scaling and no
   RoPE. Its residual stream starts from the query.
3. With cached KV (fit/predict), step 1 is skipped and the cached key/value
   projections of `H` through the output block are used directly. The
   recorded cache entry is the output block's K/V, shape per estimator and
   column `[..., M, H, dh]` for key and value.

The offload path (`summarize` / `induced_key_value`) computes the same `H`
by streaming context rows in chunks and merging partial attention outputs
by log-sum-exp. It is a memory optimization with identical math up to
rounding and does not need a separate R implementation.


## 3. State dict key patterns

Keys below are for one `_KumoTabular` (one task). In a full `KumoTabular`
state dict they are prefixed with `models.regression.` or
`models.classification.`. `i` indexes embedding stages
`0 .. num_embedding_layers-1`, `j` indexes ICL layers
`0 .. num_icl_layers-1`. All tensors are float32 in a standard checkpoint.

Cell embedding and row embedding head:

```
row_embedding.readout_token                         [K, D]
row_embedding.cell_embedding.num_freq               [G, F]
row_embedding.cell_embedding.cat_freq               [G, F]
row_embedding.cell_embedding.num_lin.weight         [D, 2F]
row_embedding.cell_embedding.num_lin.bias           [D]
row_embedding.cell_embedding.cat_lin.weight         [D, 2F]
row_embedding.cell_embedding.cat_lin.bias           [D]
row_embedding.cell_embedding.nan_lin.weight         [D, G]
row_embedding.y_lin.weight                          [D, 1]   regression, no bias
row_embedding.y_emb.weight                          [10, D]  classification
row_embedding.norm.weight                           [D]
```

Column blocks, for each stage `i`:

```
row_embedding.col_blocks.i.inducing_points          [M, D]
row_embedding.col_blocks.i.inducing_block.<block>   channels=D, heads=num_embedding_heads, LogScale
row_embedding.col_blocks.i.output_block.<block>     channels=D, heads=num_embedding_heads, no scaling
```

Row blocks, for each stage `i`:

```
row_embedding.row_blocks.i.<block>                  channels=D, heads=num_embedding_heads, GatedLogScale, RoPE
```

Row projection, only when `K * D != icl_channels`:

```
row_project.weight                                  [icl_channels, K * D]
row_project.bias                                    [icl_channels]
```

ICL:

```
icl_block.y_lin.weight                              [icl_channels, 1]   regression, no bias
icl_block.y_emb.weight                              [10, icl_channels]  classification
icl_block.layers.j.<block>                          channels=icl_channels, heads=num_icl_heads, LogScale, no RoPE
icl_block.norm.weight                               [icl_channels]
icl_block.head.0.weight                             [2 * icl_channels, icl_channels]
icl_block.head.0.bias                               [2 * icl_channels]
icl_block.head.2.weight                             [out_channels, 2 * icl_channels]
icl_block.head.2.bias                               [out_channels]
```

`<block>` expands to, for a block with channels `Ch` and heads `H`:

```
mlp.0.weight                                        [Ch]
mlp.1.weight                                        [2Ch, Ch]
mlp.1.bias                                          [2Ch]
mlp.3.weight                                        [Ch, 2Ch]
mlp.3.bias                                          [Ch]
query_norm.weight                                   [Ch]
key_value_norm.weight                               [Ch]
attn.qkv_lin.weight                                 [3Ch, Ch]
attn.qkv_lin.bias                                   [3Ch]
attn.query_transform.0.inv_freq                     [dh/2]  row blocks only
attn.key_transform.0.inv_freq                       [dh/2]  row blocks only
attn.query_scaling.head_scale                       [H]     when scaling present
attn.query_scaling.gate.0.weight                    [64, dh]  row blocks only
attn.query_scaling.gate.0.bias                      [64]      row blocks only
attn.query_scaling.gate.2.weight                    [dh, 64]  row blocks only
attn.query_scaling.gate.2.bias                      [dh]      row blocks only
attn.out_lin.weight                                 [Ch, Ch]
attn.out_lin.bias                                   [Ch]
```

Notes:

- There are no keys for GELU, SDPA, Identity row_project, head RMSNorms
  (no affine), or ECOC.
- `inv_freq` is one shared parameter object reached through
  `2 * num_embedding_layers` paths (query and key transform of every row
  block). Python `state_dict()` emits the same tensor under every path, so
  a checkpoint contains all of those duplicate keys with identical values.
  An R loader must either create the same duplicated names or explicitly
  accept and drop duplicates after checking they agree. It must not treat
  them as independent learned frequencies.
- Old checkpoints may name query scaling keys
  `attn.sdpa.query_scaling.*` instead of `attn.query_scaling.*`. The
  Python loader renames `.sdpa.query_scaling.` to `.query_scaling.`
  before strict loading (section 1.1).
- Parameter registration order in Python puts direct parameters before
  submodule parameters (for example `row_embedding.readout_token` precedes
  `row_embedding.cell_embedding.*`, and `inducing_points` precedes the two
  sub-blocks). Order does not matter for loading by name.

## 4. Cell embedding (cell_embedding.py plus TabFM base)

The Kumo `CellEmbedding` subclasses the TabFM cell embedding and adds a
missingness projection and context-mean imputation.

Constructor: `CellEmbedding(channels=D, group_size=G, num_frequencies=F)`.
Parameters:

- `num_freq` `[G, F]`, initialized standard normal. Learned frequencies for
  numerical columns, one row per group slot.
- `cat_freq` `[G, F]`, initialized standard normal. Same for categorical
  columns.
- `num_lin = Linear(2F, D)` with bias.
- `cat_lin = Linear(2F, D)` with bias.
- `nan_lin = Linear(G, D, bias=False)`, Kumo addition.

### 4.1 Imputation mean

Before grouping, compute per original column the mean over context rows
only, ignoring NaN:

```
observed = x[..., :R_train, :]              # context rows only
impute_mean = nanmean(observed, dim=-2, keepdim=True)   # [..., 1, C]
impute_mean[isnan(impute_mean)] = 0
```

Details: infinite values are not excluded from this mean. A column whose
context values are all NaN gets mean 0. A column with both +inf and -inf
context values gives NaN mean, replaced by 0. A column with a single +inf
gives +inf mean, and missing cells then impute to +inf. In the padded
training path, rows at or beyond `train_size` are masked to NaN before the
mean. In cache replay, the recorded `impute_mean` from fit is reused and
query rows never contribute. The mean is computed on the preprocessed
float32 matrix, after the recipe, not on raw data.

### 4.2 Grouping

Each output column token `n` (0-based, `n = 0 .. C-1` in the full call)
gathers `G` input columns at circular forward offsets:

```
shift[g] = 2^g - 1                         # G=3 gives offsets 0, 1, 3
index[n, g] = (n + shift[g]) mod C
x_grouped[..., r, n, g] = x[..., r, index[n, g]]
mask_grouped[..., n, g] = categorical_mask[..., index[n, g]]
mean_grouped[..., r, n, g] = impute_mean[..., 0, index[n, g]]
```

Groups overlap and wrap around the end of the column axis. Column order
therefore matters, which is why the recipe shuffles columns per estimator.
With `C = 1` all group slots read the same column. In the padded training
path the modulo is over each table's valid column count `num_columns`
instead of `C`. A `columns` slice argument exists for chunked calls and is
not used by the tabular forward.

### 4.3 Grouped Fourier features and projection

For each row `r`, output column `n`, group slot `g`:

1. Missing flag: `missing = isnan(x_grouped)`. Only NaN counts as missing,
   not inf. Imputed value: `v = where(missing, mean_grouped, x_grouped)`.
2. Frequency row selection by the grouped column's type:
   `freq[n, g, :] = cat_freq[g, :] if mask_grouped[n, g] else num_freq[g, :]`,
   cast to float32. Selection is per grouped element, so one token can mix
   numerical and categorical slots.
3. Angles in float32: `angle[r, n, g, f] = float32(v[r, n, g]) * freq[n, g, f]`.
   There is no `2 * pi` factor and no added phase. The learned frequencies
   absorb any scaling.
4. Fourier features, sin block first, then cos block:
   `fourier[r, n, g, :] = [sin(angle[r, n, g, :]), cos(angle[r, n, g, :])]`,
   length `2F`, cast to the projection weight dtype (float32 in the port).
5. Projection selection by type: `W[n, g] = cat_lin.weight if categorical
   else num_lin.weight`, shape `[D, 2F]`, and matching bias
   `b[n, g] = cat_lin.bias or num_lin.bias`, shape `[D]`.
6. Token value:

```
cell[r, n, :] = sum_g ( W[n, g] %*% fourier[r, n, g, :] )   # [D]
              + sum_g b[n, g]                               # bias summed over G slots
              + nan_lin.weight %*% missing[r, n, :]         # missing as 0/1 float, length G
```

The bias is added once per group slot, so with `G = 3` and all-numerical
slots the token includes `3 * num_lin.bias`. Mixed slots sum the respective
biases. The missingness term is `sum_g missing[r, n, g] * nan_lin.weight[:, g]`
with no bias. Output shape `[..., R, C, D]`, one token per row and output
column.

Implementation note from the source: the projection is computed as a
batched matmul over columns with the group and Fourier axes flattened in
g-major order (`g0 sin, g0 cos, g1 sin, g1 cos, ...` when `2F` blocks are
kept whole per slot). Any R implementation that computes the sum over `g`
above is mathematically identical.

## 5. Row embedding (row_embedding.py)

Constructor: `RowEmbedding(num_classes, channels=D, num_layers,
num_heads, group_size, num_frequencies, num_inducing_points=M,
num_readout_tokens=K)`. Members:

- `cell_embedding` as in section 4.
- Target embedding, exactly one of: `y_emb = Embedding(num_classes, D)` if
  `num_classes > 0`, else `y_lin = Linear(1, D, bias=False)`. No
  `padding_idx`. The unused attribute is None and has no parameters.
- `readout_token`, parameter shape `[K, D]`, initialized
  `trunc_normal_(std=0.02)`. One shared set of readout tokens for all rows.
- One shared `RotaryEmbedding(dh, layout="split_half", theta=100000,
  requires_grad=False)` passed to every row block.
- `col_blocks`: ModuleList of `num_layers` InducedTransformerBlocks,
  channels `D`, inducing points `M`, inducing block with LogScale, output
  block with no scaling, neither with RoPE, heads `num_heads`.
- `row_blocks`: ModuleList of `num_layers` KumoTabularTransformerBlocks,
  channels `D`, heads `num_heads`, GatedLogScale with gate hidden 64, RoPE
  shared as above.
- `norm = RMSNorm(D)` affine.

Forward, inference path (no grad, no offload, no padding tensors).
Notation: `x` `[..., R, C]`, `y` `[..., R_train]`,
`categorical_mask` `[..., C]`.

1. Target embedding for context rows, if `y` is nonempty:
   regression `y_emb = y[..., :, None] * y_lin.weight[:, 0]`, shape
   `[..., R_train, D]`; classification `y_emb = y_emb.weight[y]`, integer
   code lookup, shape `[..., R_train, D]`. In the padded training path,
   rows at or beyond `train_size` are zeroed after embedding.
2. Cell tokens: `cells = cell_embedding(x, categorical_mask,
   train_size=R_train)`, shape `[..., R, C, D]` (section 4). In the
   no-grad path the implementation writes cells into a preallocated buffer
   `[..., R, K + C, D]` whose first `K` slots hold `readout_token`
   broadcast over rows. The grad path keeps readout tokens separate and
   concatenates later. Same math.
3. Add target embedding to context cell tokens only:
   `cells[..., :R_train, :, :] += y_emb[..., :, None, :]`, broadcast over
   the column axis. Every cell token of a context row gets the same
   `y_emb` added. Query rows get nothing. Readout tokens do not get
   `y_emb` at this stage.
4. For each stage `i` in `0 .. num_layers-1`, column block then row block:
   a. Column block. Transpose cells to `[..., C, R, D]` so columns are the
      batch axis. Run the induced block with query = all rows' cells for
      that column, key_value = context rows only `cells[..., :R_train, :]`
      transposed to `[..., C, R_train, D]`. Inside, inducing points
      `[M, D]` attend to the `R_train` context cells of that one column
      (LogScale `key_len = R_train`), producing `H` `[..., C, M, D]`; then
      every row's cell for that column, context and query alike, attends
      to `H` (no query scaling). Query cells never attend to other query
      cells or directly to context cells, only through `H`. Readout tokens
      do not participate in the column block. Output transposed back to
      `[..., R, C, D]`. On cache recording, the output block K/V of `H` is
      recorded per column; on replay, step 4a uses that cached K/V and `H`
      is not recomputed.
   b. Row block. Form the token sequence per row:
      `tokens = cat([readout, cells], dim=-2)`, shape `[..., R, K + C, D]`,
      readout tokens first. Run the row block with key_value = all tokens.
      Query is all tokens in every stage except the last, where query is
      only the first `K` readout tokens. RoPE positions: keys `0 .. K+C-1`,
      queries `0 .. K+C-1` or `0 .. K-1` in the last stage. GatedLogScale
      `key_len = K + C`. The block output replaces the token sequence; in
      the last stage only the updated readout tokens `[..., R, K, D]`
      remain and cell tokens are discarded.
      Important state detail: in stages after the first, the readout tokens
      entering the row block are the updated readout tokens from the
      previous row block, while the cell tokens entering the column block
      are the cell outputs of the previous row block (the readout slots are
      split off before the column block and reattached after). The column
      block never sees readout tokens, and the row block is the only place
      readout and cell tokens mix.
5. Final norm and flatten: `out = norm(readout_tokens).flatten(-2)`, shape
   `[..., R, K * D]`. The affine RMSNorm over `D` is applied to each
   readout token independently, with the same weight, before flattening.
   Flatten order is token-major: `[token0 channels, token1 channels, ...]`.

Cache replay difference: `y` is empty, so step 1 and 3 are skipped, `x`
holds query rows only, the imputation mean and column block K/V come from
the cache, and steps 4b and 5 run on query rows. Fit recording difference:
`x` holds context rows only, `R = R_train`, and the output is discarded by
the caller after caches are recorded; the last row block still only
queries readout tokens.

Offload (`offload="cpu"`, CUDA only, no grad) streams rows through a CPU
buffer and builds each stage's inducing summary incrementally. Same math,
not needed in R.

## 6. ICL block and quantile head (icl.py)

Constructor: `ICLBlock(num_classes, out_channels, channels,
num_layers, num_heads, num_key_value_heads_for_query=None)`. Members:

- Target embedding, exactly one of `y_emb = Embedding(num_classes,
  channels)` or `y_lin = Linear(1, channels, bias=False)`. These are
  separate parameters from the row embedding target embedding. The target
  is embedded twice in the full model, once at cell level and once at row
  level, with different weights.
- `layers`: ModuleList of `num_layers` KumoTabularTransformerBlocks,
  channels `channels`, heads `num_heads`, LogScale query scaling, no RoPE.
- `norm = RMSNorm(channels)` affine.
- `head = Sequential(Linear(channels, 2*channels), GELU(),
  Linear(2*channels, out_channels))`. Indices 0, 1, 2. No norm inside the
  head, no output activation.

Forward, given row representations `x` `[..., R, channels]` (after
row_project) and `y` `[..., R_train]`:

1. If `y` is nonempty, embed it as in section 5 step 1 with this block's
   own `y_lin` or `y_emb`, shape `[..., R_train, channels]`, and add to
   context rows only: `x[..., :R_train, :] += y_emb`. Query rows unchanged.
   In the padded training path, embedded rows at or beyond `train_size`
   are zeroed first.
2. For each layer `j`, attention key/value source is always the context
   rows `x[..., :R_train, :]` as they stand at the start of that layer.
   Query rows never attend to query rows, to themselves, or to future
   context states. Context rows attend only to context rows. There is no
   causal mask. LogScale `key_len = R_train`.
   Query set per layer: all rows `x` in every layer except the last, where
   query is only `x[..., R_train:, :]` when `train_size is None` (the
   inference path). So after the last layer, `x` holds only query rows,
   shape `[..., R_query, channels]`. During fit recording `R = R_train`,
   so the last layer query is empty and only its K/V cache is recorded.
   During predict replay `y` is empty, so `R_train` as read from `y` is 0,
   `x` holds query rows only, every layer queries all of `x`, and the
   LogScale `key_len` is the cached key length, i.e. the original context
   row count, because key_len is read from the key tensor (section 2.5),
   not from `y`.
3. KV head slicing for query rows, when
   `num_key_value_heads_for_query` (`kv_heads`) is not None. This is the
   medium and large upstream configuration with `kv_heads = 2`. Two cases:
   - Uncached forward (no cache): each layer runs twice. First the context
     call: query = context rows (empty in the last layer), key_value =
     context rows, all `H` KV heads, returning also the K/V projections.
     Then the query call: query = query rows, key_value = the same K/V
     projections sliced to the first `kv_heads` heads,
     `key[..., :kv_heads, :]`, `value[..., :kv_heads, :]`, with
     grouped-query attention mapping query head `h` to KV head
     `floor(h / (H / kv_heads))`. Context outputs come from the full-head
     call, query outputs from the sliced-head call, concatenated along
     rows for the next layer. In the last layer only the query call output
     is kept.
   - Cached fit/predict: during fit recording, each layer runs the
     full-head context call and the recorded K/V is sliced to the first
     `kv_heads` heads before caching. During predict replay, query rows
     attend to the cached sliced K/V with grouped-query attention. This
     matches the uncached query call.
   When `kv_heads is None` (small upstream), query rows use all `H` KV
   heads and there is one call per layer. The slicing is intentional
   model behavior, not an approximation to remove: with `kv_heads = 2`,
   query outputs differ from a full-head computation because most query
   heads read key/value projections of heads 0 and 1 only.
4. Head: `out = head(norm(x))`, shape `[..., R_query, out_channels]`.
   For regression `out_channels = 999` raw quantile values in standardized
   target space (before recipe inversion), column `t` corresponding to
   nominal quantile level `(t + 1) / 1000`, named `q001` to `q999`. No
   sorting or monotonicity inside the model. For classification
   `out_channels = 10` logits over the (possibly ECOC-remapped) classes.

## 7. ECOC classification wrapper (ecoc.py)

`ECOC(max_classes=10)` wraps the classification model call.

- If `num_classes <= 10`: return model logits sliced to the first
  `num_classes` columns, `[..., R_query, num_classes]`. The model always
  emits 10 logits; unused class slots are dropped, not masked before any
  softmax (softmax happens later in the recipe output).
- If `num_classes > 10`: draw a codebook of `T` tasks, where
  `T = max(ceil(num_classes / 9), 4 * ceil(log_{10}(num_classes)))`.
  Each task assigns 9 classes their own codes `0..8` and merges all other
  classes into code `9` (the rest class). Codebook drawing: 50 candidate
  codebooks when `num_classes <= 200`, else 1. For each task in order,
  priority is coverage count so far plus `0.1 * U[0,1)` random per class;
  the 9 lowest-priority classes are chosen, and codes `0..8` are assigned
  to them in random order (argsort of 9 uniforms). Coverage counts how many
  tasks gave each class its own code. The winning candidate maximizes
  `min_pairwise_hamming_distance * (num_pairs * T + 1) +
  total_pairwise_hamming_distance` over class pairs, first maximum on
  ties. Each ensemble member draws its own codebook in member order.
- Execution: context labels are remapped through the codebook per task,
  the model is called once with tasks stacked as a leading batch dim
  (`x` expanded to `[T, ..., R, C]`, `y` remapped to `[T, ..., R_train]`),
  giving logits `[T, ..., R_query, 10]`. Scores are
  `log_softmax(logits, dim=-1)` gathered at each class's code, zeroed for
  tasks where the class is in the rest group, summed over tasks, and
  divided by the number of tasks where the class had its own code. Result
  `[..., R_query, num_classes]` is an averaged log probability, not a
  logit. The recipe output then averages over estimators and applies
  softmax.
- With caching, the codebook is recorded at fit and reused at predict.


## 8. Default recipe (recipe.py)

`default_recipe()` builds three pipelines. `numerical_processor()` is a
factory; each call creates fresh processor instances.

```
numerical_processor() = Sequential(
  Cast(float64),
  DropConstantColumns(),              # threshold=1
  Standardize(eps=1e-6),
  Clip(-100, 100),                    # hard
  Choice(
    Identity(),                                                     # option 0
    PowerTransform(),                                               # option 1, standardize=True
    [RobustScale(), Clip(-3, 3, method="saturate")],                # option 2, a Sequential
    RankGaussian(max_knots=8192),                                   # option 3
    method="round_robin",
  ),
  ClipSigma(threshold=4.0, method="log"),
)

features = [
  StypeDispatch(
    numerical = [numerical_processor(), FlipSign()],   # probability=0.5
    categorical = [
      AlignCategories(sort_by="value"),                # min_frequency=1
      AddCategoryCounts(min_cardinality=50),
      ToNumerical(),
      numerical_processor(),                           # no FlipSign on this route
    ],
  ),
  ShuffleColumns(method="latin"),
  SelectColumns(500, method="first"),
  Cast(float32),
]

target = [
  StypeDispatch(
    categorical = [
      AlignCategories(sort_by="value"),
      ShuffleCategories(method="shift"),
    ],
    numerical = [
      Standardize(),                  # eps=0.0
      FlipSign(),                     # probability=0.5
    ],
  ),
]

output = TaskDispatch(
  classification = [AverageEstimators(), Softmax()],            # trim_fraction=0
  regression = [SortQuantiles(), AverageEstimators(trim_fraction=0.2)],
)
```

Execution order in `RecipeExecution.fit_transform` (context) is: target
pipeline first, then feature pipeline. The task for `TaskDispatch` is
resolved from the transformed target: numerical single column means
regression, categorical single column means classification. Query rows go
through the fitted feature pipeline only (`transform`). Regression outputs
are inverted through the target pipeline per estimator before stacking,
then the output pipeline runs on the stacked `[E, R_query, 999]` tensor.
Classification outputs are not inverted; class order is reconstructed from
category labels (section 10).

Ensemble representation: with `num_estimators = E` and a plain 2D context
table, features start as one shared table `[1, R_train, C]` with `E`
logical members pointing at it, while the target starts expanded as
`[E, R_train, 1]` with distinct member positions. Ordinary processors are
adapted to ensembles by fitting one copy per group of compatible tables;
ensemble processors (FlipSign, ShuffleColumns, Choice, SelectColumns,
DropConstantColumns, AlignCategories, ShuffleCategories,
AverageEstimators) see all members. Consequences for a simplified R port
that replicates state per estimator:

- Fitted statistics that depend only on the shared context table
  (Standardize, PowerTransform, RobustScale, RankGaussian, ClipSigma,
  DropConstantColumns) have the same values for every estimator, except
  that the Choice option differs by member, so members in different option
  groups get different transform types. Replicating the fit per estimator
  with the member's option gives identical numbers.
- Random state differs per member: feature FlipSign signs, ShuffleColumns
  permutation, target FlipSign sign, target ShuffleCategories offset.
  Choice option is deterministic by member index. SelectColumns is
  deterministic given the shuffle.
- If inputs are supplied per estimator (leading dim `E`, `num_estimators`
  None), each member has its own table and all fits are per member. The R
  port can assume shared input unless it wants that generality.

Random draw order with a single generator, context fit: target pipeline
first (regression: one Bernoulli draw per member for the target sign, in
member order, each draw a `[1, 1]` tensor; classification:
ShuffleCategories offset draws, section 9.12), then feature pipeline:
numerical route (no draws until FlipSign: one Bernoulli tensor per member
of shape `[1, C_numerical_after_dropping]`, in member order), then
categorical route (no draws), then ShuffleColumns latin (two `randperm`
draws, section 9.10). ECOC codebook draws happen later, during the model
call, from the same generator if one was passed. Exact RNG stream parity
with R is not achievable without reimplementing the PyTorch generator;
section 12 lists this as an ambiguity. The draw shapes and order above are
what a parity implementation would need.

### 8.1 Column order and categorical_mask

StypeDispatch runs the numerical route and the categorical route separately
and concatenates route outputs in route definition order: numerical route
columns first, then categorical route columns, regardless of original
column order. Within the categorical route, AddCategoryCounts appends
count columns to a table that still has its categorical block, then
ToNumerical emits numerical columns (the counts) before categorical code
columns. So the combined pre-shuffle order is:

```
[original numerical columns that survived DropConstantColumns,
 count columns "<col>__count" for categorical cols with vocab > 50
   that survived the categorical route DropConstantColumns,
 categorical code columns that survived DropConstantColumns]
```

The categorical route numerical_processor runs after ToNumerical on the
combined count plus code columns, and its DropConstantColumns can drop
count or code columns, preserving the relative order above. The numerical
route DropConstantColumns similarly filters original numerical columns.
Choice, ClipSigma, and FlipSign do not change column count or order.

`categorical_mask` for the model is built after preprocessing, per member,
from the member's final numerical column names: mask entry is True iff the
column name maps to categorical in the raw input stypes. Therefore code
columns are True, count columns are False (their names are new), original
numerical columns are False. The mask follows the ShuffleColumns
permutation and SelectColumns truncation because it is built from the
final column list. A raw numerical column whose name collides with a
categorical column name, or with a generated `<col>__count` name, would
corrupt this mapping; the source does not guard against it.

## 9. Recipe processors, exact semantics

All feature statistics are fit on context rows only. Query transform reuses
fitted state. Unless stated, NaN is preserved by transforms and excluded
from fitted statistics, and infinities are excluded from fitted statistics
but transformed by the formula.

### 9.1 Cast(dtype)

Casts the numerical block to `dtype`. Feature pipeline casts to float64 at
the start of each numerical_processor (so all feature statistics and
transforms run in float64) and back to float32 after ShuffleColumns and
SelectColumns, so the model always receives float32 features. Exception:
on MPS, float64 becomes float32. The target pipeline has no Cast; target
dtype is whatever the input table carries, typically float32.

### 9.2 DropConstantColumns(threshold=1)

Fit on context: keep a column iff it has more than one distinct value,
with NaN counted as a distinct value. Exact test for threshold 1: keep iff
any value differs from the first row's value (NaN compares unequal to
everything, including NaN) and the column is not all NaN. Consequences:
constant finite column dropped; all-NaN dropped; `[1, NaN, 1]` kept;
`[NaN, 1, 1]` kept; `[inf, inf]` dropped. If context rows `<= 1`, all
columns are kept. The kept index set is shared across members for shared
input. Transform selects kept columns by position. There is no inverse.
If every column is dropped, the model receives `C = 0` columns; behavior
then depends on readout-only row blocks and is not guarded in the source.

### 9.3 Standardize(eps)

Fit per column over finite context values only (`count` = number finite):

```
mean = sum(finite values) / count, or 0 if count = 0
var = sum((finite values - mean)^2) / count     # population variance
scale = sqrt(var)
if eps == 0:
    constant mask: var <= count * finfo_eps * var + (count * mean * finfo_eps)^2
    scale[constant mask] = 1
else:
    scale = scale + eps
```

`finfo_eps` is `torch.finfo(dtype).eps` of the variance dtype (float64 in
the feature route, target dtype in the target route). Transform:
`(x - mean) / scale`. Inverse: `x * scale + mean`, with broadcasting over
extra output columns per target: the inverse unflattens the last dim into
`(num_target_columns, -1)` so each block of 999 quantiles uses its target
column's mean and scale. Feature use is `eps=1e-6`, so a constant column
that survived (only possible with at most 1 context row) gets scale
`sqrt(var) + 1e-6`, and an all-nonfinite column gets mean 0, scale 1e-6.
Target use is `eps=0`, so a constant target gets scale exactly 1.

### 9.4 Clip(min, max, method)

Hard (default): `clamp(x, min, max)`, NaN preserved, infinities map to the
bounds. Feature use `Clip(-100, 100)` after Standardize.
Saturate with symmetric bound `b = max = -min` (feature use `b = 3` after
RobustScale): `y = x / sqrt(1 + (x / b)^2)`, computed as
`u = clamp(x / b, -sqrt(finfo_max)/2, sqrt(finfo_max)/2)`,
`y = b * u / sqrt(1 + u^2)`. Interior values are also shrunk, infinities
map to `+/- b`, NaN preserved. Inverse transform is the identity for both
methods (declared invertible but does not undo clipping).

### 9.5 Choice(options, method="round_robin")

Member `e` (0-based) is routed to option `e mod 4`: 0 Identity,
1 PowerTransform, 2 RobustScale plus saturate Clip, 3 RankGaussian. A
single estimator always gets Identity. Only options with at least one
member are fitted. The same member index selects the same option in the
numerical route and the categorical route, but the two Choice instances
fit their options separately on their route's columns. No randomness in
round_robin mode.

### 9.6 PowerTransform(standardize=True): Yeo-Johnson

Fit per column on finite context values, in float64 on the feature route.
For a value `x` and parameter `lambda`, with `m = log1p(abs(x))`:

```
if x >= 0:  exponent = lambda
else:       exponent = 2 - lambda
if abs(exponent) < finfo_eps:  t = m
else:                          t = expm1(exponent * m) / exponent
transformed = sign(x) * t        # copysign, so -0 and negatives keep sign
```

This is the standard Yeo-Johnson transform. NaN stays NaN. Overflow gives
inf with the sign of `x`, later clamped (below).

Lambda fitting: maximize the profile log-likelihood
`-(count/2) * log(population variance of transformed finite values) +
(lambda - 1) * sum(sign(x) * log1p(abs(x)))` over finite values, where a
variance that is non-finite or below `finfo.tiny` gives log-likelihood
`-inf`. Optimization is a fixed 44-step golden-section search, vectorized
per column, not a generic optimizer. Bounds depend on the column:
with `a = max abs finite value` (NaN treated as 0), `L = log1p(20 * a)`
(replaced by 1 if `a = 0`), `log_eps = log(finfo.eps)`,
`lo0 = ((log(finfo.tiny) - log_eps) / 2) / L`,
`hi0 = ((log(finfo.max) + log_eps) / 2) / L`. Then:

- all values nonnegative (ignoring NaN): bounds `[lo0, hi0]`.
- some negative and some nonnegative: bounds
  `[max(2 - hi0, lo0), min(2 - max(2 - hi0, lo0), hi0)]`.
- all values negative or NaN, with at least one negative: bounds
  `[2 - hi0, 2 - lo0]`.
- `a = 0` (all zero or all NaN): bounds `[1, 1]`.

Constant columns (same constant mask as Standardize with eps 0, using
population variance of the raw finite values) have bounds forced to
`[1, 1]` and final lambda forced to 1. Golden section: `invphi =
(sqrt(5) - 1) / 2`, interior points `c = right - invphi * (right - left)`,
`d = left + invphi * (right - left)`, 44 iterations of the standard
update keeping the better interior point (choose right interval when
`f(c) < f(d)`), final lambda is the midpoint of the last interval. An R
port that wants bit-level agreement must replicate these 44 steps in
float64 rather than calling an optimizer.

After lambda fitting, because `standardize=True`, fit mean and population
scale of the transformed finite context values, with scale set to 1 on
constant columns (constant mask on transformed variance). Transform:
Yeo-Johnson, then `(t - mean) / scale`, then clamp to
`[-finfo_max, finfo_max]` of the output dtype. Inverse exists but is not
used in the feature pipeline.

### 9.7 RobustScale(quantile_range=(25, 75))

Fit per column on finite context values (non-finite treated as NaN):
`median` is the 0.5 nanquantile, `scale = q75 - q25` from nanquantiles at
0.25 and 0.75, with scale replaced by 1 where `q25 == q75`. Torch
`nanquantile` uses linear interpolation between closest ranks, the same
convention as R `quantile(type = 7)` on the finite values, but computed in
the promoted dtype (float64 on the feature route). Transform:
`(x - median) / scale`. A column with no finite context values would give
NaN median and scale, but DropConstantColumns and the preceding
Standardize plus Clip make that unreachable in the default recipe for
columns that reach this option with finite context values. Followed
immediately by saturate Clip(-3, 3) in option 2.

### 9.8 RankGaussian(max_knots=8192)

Fit per column on context values, dtype promoted to at least float32
(float64 on the feature route). Let `N` be the number of finite context
values in the column and `R_ctx` the number of context rows.

Mid-rank probabilities: sort finite values ascending. For a fitted value
`v`, `L` counts finite values strictly below `v`, `Rr` counts finite
values at or below `v`, probability `p(v) = (L + Rr) / (2 * N)`. Ties
share one probability. Probabilities are clamped above at
`1 - finfo_eps` of the fit dtype so the normal quantile stays finite. The
smallest distinct value has `p = Rr / (2N) > 0`, the largest has
`p = (L + N) / (2N)`, clamped.

Knot selection, at most `max_knots` value-probability pairs per column:

- If `R_ctx <= max_knots`: knots are all sorted context rows, positions
  `min(0..R_ctx-1, N-1)`. Non-finite values sort to the end as +inf and
  are replaced by repeating the largest finite value and its probability,
  so the knot list has length `R_ctx` with duplicates at the end. Duplicate
  values keep duplicate knots.
- If `R_ctx > max_knots` and the number of distinct finite values is at
  most `max_knots`: knots are the first occurrence of each distinct value
  in sorted order, padded by repeating the largest value to length
  `max_knots`.
- If `R_ctx > max_knots` and distinct values exceed `max_knots`: choose
  `max_knots` sorted positions whose mid-rank probabilities are closest to
  target probabilities `ndtr(lerp(ndtri(p_first), ndtri(p_last),
  s / (max_knots - 1)))` for `s = 0 .. max_knots-1`, where `p_first` is
  the probability of the smallest value and `p_last` of the largest
  (clamped). For each target, take the first position with probability at
  or above the target (`searchsorted` left, capped at `N-1`) and the
  position before it; choose the earlier one only if it is strictly closer
  in probability, else the later one. Then force the first knot position
  to 0 and the last to `N-1`. Selected positions can repeat only through
  the forced endpoints or ties in probability; values and probabilities at
  the selected positions become the knots.
- If `N = 0`: all knots are NaN value and NaN probability.

Transform: piecewise linear interpolation of probability as a function of
value over the knots, clamped to the endpoint probabilities outside the
knot range. Exact interpolation: find the interval by `searchsorted`
right on knot values, index clamped to `[1, num_knots - 1]`; weight
`(x - x0) / (x1 - x0)`, or 0 when `x1 == x0`; result `lerp(p0, p1,
weight)`; then `x <= first knot value` gives first probability and
`x >= last knot value` gives last probability. Output is
`ndtri(probability)`, the standard normal quantile function. NaN input
gives NaN output. +inf gives `ndtri(p_last)`, -inf gives `ndtri(p_first)`.
A constant column has all probabilities 0.5 and maps everything finite to
0. Interpolation and `ndtri` run in the knot dtype (float64 feature
route); R `qnorm` is the same function but last-bit differences are
possible.

### 9.9 ClipSigma(threshold=4.0, method="log")

Fit per column on context values after the Choice transform, finite values
only. Two passes:

```
pass 1: mean1, std1 over finite values, sample variance with denominator
        max(count - 1, 1), std clamped below at 1e-6
        bounds1 = mean1 +/- 4 * std1
keep = finite and bounds1[0] <= x <= bounds1[1]
pass 2: mean2, std2 over kept values, same sample variance and clamp;
        if no values kept, use mean1, std1
lower = mean - 4 * std, upper = mean + 4 * std   (from pass 2 if any kept)
```

Note the sample variance here (denominator `count - 1`), unlike
Standardize and PowerTransform population variance. Transform with
method log, per value `x`:

```
y = min( max(x, lower - log1p(abs(x))), upper + log1p(abs(x)) )
```

Values inside `[lower, upper]` are unchanged. Outside values are pulled
toward the bound but allowed to exceed it by `log1p(abs(x))`, so the clip
is soft and input-dependent. NaN stays NaN. This runs after every Choice
option, including Identity.

### 9.10 ShuffleColumns(method="latin") and SelectColumns(500, "first")

ShuffleColumns fit draws two permutations of `Cmax`, the maximum column
count across members (equal for shared input): `base_rank = randperm(Cmax)`
then `row_rank = randperm(Cmax)`, in that order, from the fit generator.
For member `e` with width `C_e`:

- If `C_e <= 1`: identity permutation. The two randperm draws still happen.
- Else, if `C_e < Cmax`, filter `base_rank` and `row_rank` to entries
  `< C_e`, preserving order, giving `base` and `rows` of length `C_e`.
  With `pattern = e mod C_e`, the permutation is
  `perm[j] = base[(pattern - rows[j]) mod C_e]` for output position `j`.
  Output column `j` is input column `perm[j]`, names permuted the same way.

For equal widths this couples members into Latin permutations: member `e`
and member `e + C` get the same permutation, and across any `C`
consecutive members each input column appears in each output position
exactly once. Transform applies the fitted permutation to context and
query alike. Inverse applies the inverse permutation; not used for
features.

SelectColumns with `method="first"` then keeps the first 500 columns of
the shuffled order, per stype block. After StypeDispatch and ShuffleColumns
there is a single numerical block, so this is simply the first 500
shuffled columns. If `C <= 500` it is a no-op. Because the shuffle differs
per member, different members keep different 500-column subsets when
`C > 500`. A warning is issued when `C > E * 500`, since some columns then
cannot be seen by any member. There is no randomness in SelectColumns
itself; subsampling comes entirely from shuffle then first. The
`round_robin` method of SelectColumns is not used in this recipe.

### 9.11 FlipSign(probability=0.5)

Fit per member: draw Bernoulli(0.5) per column, sign `= 1 - 2 * draw`, so
+1 with probability 0.5 and -1 with probability 0.5, shape `[1, C]` per
member (plus any leading batch dims). Transform multiplies each column by
its member's sign, context and query alike. Inverse is the same
multiplication. Feature use: numerical route only, after
numerical_processor, before ShuffleColumns, so signs are attached to
pre-shuffle columns and travel with them. Categorical route columns are
not sign-flipped. Target use: one sign per member for the single target
column, drawn after target Standardize fit; context target is multiplied
by the sign, and regression outputs are multiplied by the same sign during
inverse transform, before unstandardizing. With multiple output columns
per target (999 quantiles), the single sign broadcasts over all of them.

### 9.12 Categorical processors

AlignCategories(sort_by="value", min_frequency=1): fit learns, per
categorical column, the categories observed in context (count at least 1),
sorted ascending by category value. Unobserved vocabulary categories are
dropped. Transform remaps codes to positions in the fitted sorted list;
missing, unseen, and dropped categories get code -1. Applied to
categorical features and to the classification target. For the target this
defines the class order before ShuffleCategories. Sorting is by the stored
category tensor values: numeric categories sort numerically, string
categories sort by their tensor representation in sdm. An R port using
factor levels must sort levels the same way the Python side tensorized
them; this is an ambiguity to pin down with fixtures.

AddCategoryCounts(min_cardinality=50): for each categorical column whose
fitted vocabulary size exceeds 50, add a numerical column
`<name>__count` holding `log1p(count)` where count is the number of
context rows with the same code. Negative codes (missing or unseen) share
one count: the number of context rows with any negative code. A query row
with an unseen category therefore gets `log1p(context negative count)`,
which is 0 only if context had no negative codes. Columns with vocabulary
at most 50 get no count column. Counts are computed after AlignCategories,
so the vocabulary is the observed sorted one.

ToNumerical: moves categorical code columns into the numerical block as
floats, codes unchanged, missing stays -1. Column order: existing
numerical columns (the counts) first, then code columns. No scaling at
this step; the following numerical_processor standardizes codes like any
numerical column, and the categorical_mask later marks code columns so the
cell embedding uses categorical frequencies and projection for them.

ShuffleCategories(method="shift"), classification target only: per member
and per target column, draw a cyclic offset. Offsets for a given
(column name, num_classes) are drawn as a `randperm(num_classes)` sequence
and consumed in member order without replacement, refilling with a fresh
randperm when exhausted. Code remap: `new_code = (old_code - offset) mod
num_classes` for valid codes, negative codes unchanged. The category list
is permuted consistently (`categories[argsort(permutation)]` where
`permutation[old] = new`), so decoded labels are unchanged but the model
sees shifted class indices per member. Model output columns are labeled
with the member's permuted category order, and stacking relabels them back
to a common order before averaging. An R port must apply the inverse
permutation to each member's logits before AverageEstimators.

### 9.13 Output processors

SortQuantiles(num_quantiles=None): sort the last dimension ascending. In
the regression output pipeline the input is stacked `[E, R_query, 999]`
after per-member target inversion, so each member's 999 quantiles are
sorted ascending independently. NaN sorts to the end in PyTorch sort.
This is where monotonicity is enforced, after un-flipping and
unstandardizing, not inside the model.

AverageEstimators(trim_fraction): input stacked `[E, ...]`. If `E = 1`,
return unchanged. Else `cut = int(trim_fraction * E)` (truncation toward
zero). If `cut > 0`, sort each output coordinate independently over the
estimator axis ascending and drop the lowest `cut` and highest `cut`
values for that coordinate. Then mean over the remaining estimators.
Regression uses `trim_fraction=0.2`: cut is 0 for `E <= 4`, 1 for
`E = 5..9`, 2 for `E = 10..14`, and so on. Trimming is per coordinate, so
different estimators can be trimmed at different quantile levels, and the
averaged quantile curve can in principle cross again after trimming plus
averaging; no second sort is applied. Classification uses
`trim_fraction=0`, a plain mean of logits or ECOC scores over estimators.

Softmax(temperature=1.0): `softmax(x / 1.0, dim=-1)` over classes, after
AverageEstimators. For ECOC scores this normalizes averaged log
probabilities into probabilities.


## 10. Inference entry flow

### 10.1 One-shot forward

`ICLModel.forward(x_context, y_context, x_query, recipe=None,
num_estimators=None, estimator_batch_size=1, generator=None,
offload=None)`:

1. Recipe is the default recipe unless a custom one is passed; a passed
   recipe is deep-copied. Autocast is disabled for all recipe processing.
   Grad mode: inference mode when the model is in eval and inputs do not
   require grad; no_grad or grad otherwise. The R port should run the
   whole thing under `torch_no_grad` or inference mode in eval.
2. `fit_transform` on context: target pipeline fit and transform first
   (section 8), then feature pipeline fit and transform. This produces one
   transformed context per estimator member, each with its raw input
   stypes remembered for the categorical_mask.
3. `transform` on query features with the fitted feature pipeline. Query
   targets are never used or required.
4. Model calls per estimator batch. `estimator_batch_size=1` (default)
   calls the model once per member with no leading estimator dim. Larger
   batches stack consecutive members along a new leading dim, renaming
   columns to the first member's names so stacking is by position, not by
   name; members are split into separate calls when preprocessed shapes,
   dtypes, or target class sets differ, or when related tables are present
   (not supported here). Stacked outputs are unstacked and, for
   classification, relabeled from the first member's class order to each
   member's own class order. Batching does not change math.
5. Regression only: invert each member's output through the target
   pipeline (FlipSign multiply, then Standardize unstandardize, section
   9.3 and 9.11), still per member.
6. Stack member outputs to `[E, R_query, out]` aligning columns by name,
   run the output pipeline (section 9.13), return. Output dtype is cast
   to the query numerical dtype at the model call boundary (float32 after
   the recipe final Cast).
7. `num_estimators=None` with 2D inputs means `E = 1`. With inputs that
   already have a leading dim beyond rows and columns, that dim is the
   estimator dim and each member has its own context and query tables.

Per member model call is section 1.3: context and query features
concatenated along rows, context target as `y`, categorical_mask from
section 8.1, regression head 999 quantiles or classification through ECOC.

### 10.2 Fit then predict (cached context)

`fit(x, y, num_estimators, estimator_batch_size=1, generator, offload)`
runs the same recipe fit_transform on context, then for each estimator
batch calls the model with context only and a recording cache. Recorded
per batch: cell imputation mean `[E, 1, C]`, each column block's output
K/V of the inducing summary, each ICL layer's context K/V sliced to
`kv_heads` heads when configured, categorical_mask, class list, and the
ECOC codebook when applicable. The model output of the fit call is
discarded. `predict(x_query)` transforms query features with the fitted
recipe and calls the model with query rows only, empty `y`, and the
replaying cache. Mathematically this equals the one-shot forward,
including the ICL KV head slicing, up to dtype and kernel rounding. The R
port can implement one-shot only and still match numbers; caching is a
performance feature. Note predict requires eval mode and raises in train
mode.

### 10.3 What the model sees, summary for regression

For each estimator member `e`:

```
X_ctx_e, X_qry_e   float32 [R_train, C_e], [R_query, C_e], C_e <= 500
y_ctx_e            float [R_train], standardized then sign-flipped
mask_e             bool [C_e], True for categorical code columns
out_e              [R_query, 999] raw quantiles in standardized, flipped space
unflipped          out_e * sign_e
unstandardized     unflipped * scale_y + mean_y     (scale_y, mean_y from context y)
sorted             sort each row of unstandardized ascending
final              trimmed mean over e per coordinate, cut = int(0.2 * E)
```

`mean_y` and `scale_y` are the same for all members (shared context
target); only `sign_e` differs. Column count `C_e` can differ across
members only if per-member inputs differ; with shared input all members
have the same width after dropping and selection, but different column
subsets and orders when `C > 500`, and different Choice transforms,
signs, and permutations always.

## 11. Batching estimates (batching.py)

Signatures: `estimate_fit_batch_size(model, x, y, memory_budget,
num_estimators=1, dtype=float16)` and `estimate_predict_batch_size(model,
x, y, memory_budget, num_estimators=1, estimator_batch_size=1,
dtype=float16)`, where `x` and `y` are unprocessed context tables.
These functions only estimate memory for choosing batch sizes. They do not
change math and the R port can skip them or reimplement for its own
batching. Exact formulas, with `columns = min(2 * num_columns, 500)`
(the recipe can add count columns and caps at 500), `element_size` from
the execution dtype (default float16), `tasks` = ECOC task count when
classes exceed 10 else 1:

```
workspace_per_row = tasks * (4 * element_size * (columns + K) * D
                             + 8 * element_size * icl_channels)
cache_per_row     = tasks * element_size * 2 * icl_channels * num_icl_layers
member_bytes      = tasks * element_size * 2 * columns
                    * (sum of inducing points over col blocks) * D
estimate_fit_batch_size     = clamp( (memory_budget // 2)
                                     // max(R_train * (workspace + cache) + member, 1),
                                     1, num_estimators )
estimate_predict_batch_size = max(1, (memory_budget // 2)
                                     // max(workspace * estimator_batch_size
                                            + E * 8 * (8 * num_columns
                                                       + 4 * (num_classes or 999)), 1) )
```

The `8 * length * element_size * q_dim` peak-bytes term of a transformer
block is evaluated at query length 1 for the ICL layer. Half the budget is
used as a safety factor. The docstrings state the estimate does not
guarantee the batch fits.

## 12. Ambiguities and decisions the R port must pin down

1. Kogumo tier configs and recipe overrides are not in these files. The
   upstream sizes (section 1.1), SelectColumns 500, and RankGaussian
   max_knots 8192 are defaults of this code, not necessarily kogumo
   values. The port must read dims and recipe constants from kogumo
   config or checkpoint metadata, and the spec formulas are parameterized
   for that reason.
2. Checkpoint key naming: whether kogumo checkpoints use
   `attn.query_scaling.*` or the older `attn.sdpa.query_scaling.*`, whether
   they carry the `models.regression.` prefix, and whether duplicate
   `inv_freq` keys are present. The loader should normalize the sdpa
   rename, strip a known prefix, and verify duplicate inv_freq values
   agree before dropping them.
3. RNG parity: FlipSign Bernoulli draws, ShuffleColumns randperm pair,
   ShuffleCategories offsets, and ECOC codebook draws use the PyTorch
   generator on the data device. R seeds will not reproduce the same
   ensemble members. Options are reimplementing the PyTorch CPU generator
   and the exact draw order and shapes in section 8, or documenting
   statistical parity only with single-estimator exact parity. Note that
   with `E = 1` the Choice option is Identity and trimming is off, but
   FlipSign and ShuffleColumns still draw, so even single-estimator parity
   needs fixed signs and permutation injected or matched.
4. Estimator count default is a caller choice (`num_estimators`), not
   defined in the backbone. The port must choose and document its default;
   it changes Choice option mix, trim cut, and column coverage.
5. Dtype and autocast: recipe features are float32 into the model, target
   dtype follows the input table, weights are checkpoint dtype. Python
   callers may run the model under autocast float16 or bfloat16, which
   changes rounding everywhere, including the cell embedding projection
   dtype and RMSNorm kernel. Numeric parity fixtures should fix float32,
   no autocast, CPU. CUDA SDPA and fused RMSNorm kernels also round
   differently from CPU math attention.
6. RMSNorm eps: affine norms use `eps=None`, taken here as
   `finfo(float32).eps`. If R torch `nn_rms_norm` with no eps uses a
   different default, pass the constant explicitly. Head norms use
   `eps=1e-6` explicitly.
7. Categorical category ordering: AlignCategories sorts by stored category
   values. How sdm tensorizes string categories, and therefore their sort
   order, must be matched by the R factor level ordering, or classification
   and categorical feature codes will differ. Numeric category sorting is
   unambiguous.
8. Column name collisions: categorical_mask and count column naming assume
   unique raw names and no clash with `<name>__count`. The R port should
   either reject collisions or track column origin by position instead of
   name, noting that position tracking is a deliberate deviation that only
   matters on colliding inputs.
9. Degenerate inputs are mostly unguarded: zero context rows, zero query
   rows, zero columns after dropping, `R_train = 1` (LogScale factor
   `log(1) = 0` in column inducing and ICL attention), all-NaN columns or
   target, infinite feature values reaching the cell embedding (sin and
   cos of inf are NaN), and class codes outside `[0, 10)` after ECOC
   remapping. The recipe prevents some of these for finite inputs. Parity
   fixtures should state which degenerate cases are in scope.
10. Sort and quantile conventions: PyTorch sort puts NaN last, which
    affects SortQuantiles and AverageEstimators trimming when outputs
    contain NaN. Torch nanquantile linear interpolation matches R type 7
    on finite values, but the port should confirm against fixtures,
    especially with ties. `ndtri` versus R `qnorm` can differ in last bits.
11. PowerTransform lambda search must be replicated step for step in
    float64 for exact parity (section 9.6). A generic optimizer will land
    on a slightly different lambda and shift every transformed value.
12. Ensemble grouping state shapes: Python fits some processors once per
    group of members sharing a table or Choice option, with leading batch
    dims in fitted buffers. A per-member R replication gives the same
    values for shared input but different state shapes. If the port later
    supports per-member input tables, the grouping semantics in
    `sdm/processing/ensemble.py` and `common/ensemble.py` need a closer
    read; they are summarized, not fully specified, here.
13. ICL KV head slicing (`num_icl_key_value_heads_for_query`) is easy to
    mistake for a cache-only optimization. It changes query outputs in
    uncached forward too (section 6 step 3). Fixtures must cover a config
    with `kv_heads` set, not only the small config where it is None.
14. Training-only paths (`forward_train`, `train_size`, `num_columns`,
    seqused masks, offload streaming, partial attention merging) are
    described only where they clarify inference. They are not part of the
    R inference contract.

## 13. Parity checklist

A port claiming numeric parity should have fixtures for, at minimum:

- One KumoTabularTransformerBlock with and without RoPE, checking norm
  order, qkv row split, head split, query scaling key_len, and residual
  structure.
- Cell embedding with mixed numerical and categorical mask, NaN cells,
  group wrap at the last columns, and bias summed over group slots.
- One full row embedding stage and the full row embedding, checking
  readout token handling, y added to context cells only, column block
  context-only keys, and final norm plus flatten order.
- ICL block with `kv_heads = None` and with `kv_heads = 2`, checking
  context-only keys, last layer query slicing, and grouped-query head
  mapping.
- Each recipe processor on fixed context and query matrices: Standardize
  both eps modes, Clip hard and saturate, PowerTransform lambda and
  transform, RobustScale, RankGaussian with knots below and above the
  distinct count, ClipSigma log, FlipSign with injected signs,
  ShuffleColumns latin with injected ranks, SelectColumns after shuffle,
  AlignCategories, AddCategoryCounts above and below cardinality 50,
  ShuffleCategories shift, SortQuantiles, AverageEstimators trim at
  several `E`, Softmax.
- End to end single estimator with injected signs and permutation, then
  multi-estimator with injected per-member state, regression and
  classification including ECOC with more than 10 classes.
