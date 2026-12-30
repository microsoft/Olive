# ONNX Transformations

[ONNX](https://onnx.ai/) is an open graph format to represent machine learning models. [ONNX Runtime](https://onnxruntime.ai/docs/) is a cross-platform machine-learning model accelerator, with a flexible interface to integrate hardware-specific libraries.

Olive provides multiple transformations and optimizations based on various ONNX to improve model performance.

## Peeophole Optimizer

`OnnxPeepholeOptimizer` optimizes an ONNX model. The optimization process involves analyzing the structure of the ONNX model and identifying opportunities.

The `OnnxPeepholeOptimizer` leverages `onnxscript` (https://onnxscript.ai/tutorial/optimizer/optimize.html) and `onnxoptimizer`(https://github.com/onnx/optimizer) underneath.

| Optimization                      | Description                                                                 |
|------------------------------------|-----------------------------------------------------------------------------|
| **Constant Folding**              | Applies constant folding optimization to the model.                        |
| **Constant Propagation**          | Applies constant propagation optimization to the model. Applied as part of constant folding. |
| **Sequence Simplification**       | Simplifies Sequence-based ops (e.g., SequenceConstruct, ConcatFromSequence). Part of constant folding. |
| **Remove Unused Nodes**           | Removes unused nodes from the model.                                       |
| **Remove Unused Functions**       | Removes unused function protos from the model.                             |
| **Inline Functions with Unused Outputs** | Inlines function nodes with unused outputs.                                |
| **Inline Simple Functions**       | Inlines simple functions based on a node count threshold.                  |
| **Eliminate Nop Cast**            | Eliminates no-operation (nop) Casts.                                                |
| **Eliminate Nop Dropout**         | Eliminates no-operation Dropouts.                                                   |
| **Eliminate Nop Flatten**         | Eliminates no-operation Flattens.                                                   |
| **Extract Constant to Initializer** | Extracts constants to initializers.                                                 |
| **Eliminate If with Const Cond**  | Eliminates If nodes with constant conditions.                                       |
| **Eliminate Nop Monotone ArgMax** | Eliminates nop monotone ArgMax.                                                     |
| **Eliminate Nop Pad**             | Eliminates no-operation Pads.                                                       |
| **Eliminate Nop Concat**          | Eliminates no-operation Concats.                                                    |
| **Eliminate Nop Split**           | Eliminates no-operation Splits.                                                     |
| **Eliminate Nop Expand**          | Eliminates no-operation Expands.                                                    |
| **Eliminate Shape Gather**        | Eliminates Shape Gather operations.                                                 |
| **Eliminate Slice after Shape**   | Eliminates Slice nodes that occur after Shape nodes.                                |
| **Eliminate Nop Transpose**       | Eliminates no-operation Transposes.                                                |
| **Fuse Add Bias into Conv**       | Fuses Add operations as biases into Conv layers.                                    |
| **Fuse BN into Conv**             | Fuses BatchNormalization into Conv layers.                                          |
| **Fuse Consecutive Concats**      | Fuses consecutive Concat operations.                                                |
| **Fuse Consecutive LogSoftmax**   | Fuses consecutive LogSoftmax operations.                                            |
| **Fuse Consecutive Reduce+Unsqueeze** | Fuses consecutive Reduce and Unsqueeze operations.                                 |
| **Fuse Consecutive Squeezes**     | Fuses consecutive Squeeze operations.                                               |
| **Fuse Consecutive Transposes**   | Fuses consecutive Transpose operations.                                             |
| **Fuse MatMul+Add Bias into GEMM** | Fuses MatMul and Add operations into GEMM layers.                                   |
| **Fuse Pad into Conv**            | Fuses Pad operations into Conv layers.                                              |
| **Fuse Pad into Pool**            | Fuses Pad operations into Pool layers.                                              |
| **Fuse Transpose into GEMM**      | Fuses Transpose operations into GEMM layers.                                        |
| **Fuse Concat into Reshape**      | Fuses Concat operations into Reshape layers.                                        |
| **Eliminate Nop Reshape**         | Eliminates no-operation Reshapes.                                                   |
| **Eliminate Nop with Unit**       | Eliminates no-operation nodes with unit values.                                     |
| **Eliminate Common Subexpression** | Eliminates common sub-expressions.                                                 |
| **Fuse QKV**                      | Fuses query, key, and value layers in transformer models.                          |
| **Fuse Consecutive Unsqueezes**   | Fuses consecutive Unsqueeze operations.                                             |
| **Eliminate Deadend Nodes**       | Eliminates dead-end nodes.                                                          |
| **Eliminate Identity Nodes**      | Eliminates Identity nodes.                                                          |
| **Eliminate Shape Ops**           | Eliminates Shape operations where possible.                                         |
| **Fuse Consecutive Slices**       | Fuses consecutive Slice operations.                                                 |
| **Eliminate Unused Initializer**  | Eliminates unused initializers.                                                     |
| **Eliminate Duplicate Initializer** | Eliminates duplicate initializers.                                  |
| **Broadcast to MatMul**           | Converts broadcast patterns into MatMul operations for better efficiency.  |
| **Cast Constant of Shape**        | Simplifies constant casting for shape operations.                          |
| **GEMM to MatMul+Add**            | Converts GEMM operations into MatMul and Add for improved compatibility.   |
| **No-Op Removal**                 | Removes redundant or no-op operations in the computation graph.            |

Please refer to [OnnxPeepholeOptimizer](../reference/pass.rst#onnx_peephole_optimizer) for more details about the pass and its config parameters.

### Example Configuration

```json
{
    "type": "OnnxPeepholeOptimizer"
}
```

## ORT Transformers Optimization

While ONNX Runtime automatically applies most optimizations while loading transformer models, some of the latest optimizations that have not
yet been integrated into ONNX Runtime.
`OrtTransformersOptimization` provides an offline capability to optimize [transformers](https://huggingface.co/docs/transformers/index) models
in scenarios where ONNX Runtime does not apply the optimization at load time.
These optimizations are provided by onnxruntime through
[onnxruntime.transformers](https://github.com/microsoft/onnxruntime/tree/main/onnxruntime/python/tools/transformers). Please
refer to the [corresponding documentation](https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/python/tools/transformers/README.md)
for more details on the optimizations done by this tool.

Please refer to [OrtTransformersOptimization](../reference/pass.rst#ort_transformers_optimization) for more details about the pass and its config parameters.

### Example Configuration

```json
{
    "type": "OrtTransformersOptimization",
    "model_type": "bert"
}
```

## ONNX Surgeries

Olive provides ability to apply many graph `surgeries` on the ONNX model. In the examples, the `surgeries` Pass represents a list of surgeries to be applied sequentially on the ONNX model. You can combine multiple surgeries in the list to perform consecutive modifications in a single operation.

### Example

```json
"surgeries": {
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RenameInputs",
            "old_names": ["input1", "input2"],
            "new_names": ["renamed_input1", "renamed_input2"]
        },
        {
            "surgeon": "RenameOutputs",
            "old_names": ["output1", "output2"],
            "new_names": ["renamed_output1", "renamed_output2"]
        },
        {
            "surgeon": "InferShapes"
        }
    ]
}
```

### Transformer fusions and compatibility lowerings

The following surgeons accept ONNX graphs directly and do not depend on Mobius
or another exporter. They are registered automatically when `GraphSurgeries` is
loaded; no implementation-module imports are required.

These are explicit transformations, not an automatic execution-provider profile.
Choose the surgeries, their order, and the model component according to the
target runtime's operator and dtype support. A fusion that emits an ORT contrib
operator is not a portable standard-ONNX optimization.

| Surgeon | Transformation |
| --- | --- |
| `FuseGelu` | Exact or tanh-approximate Gelu decomposition to standard ONNX `Gelu`; requires opset 20 or newer. |
| `FuseBiasGelu` | Compatible 1-D bias Add followed by **exact** Gelu to `com.microsoft::BiasGelu`. Tanh Gelu is not equivalent and is left unchanged. |
| `FuseLayerNormalization` | Last-axis ReduceMean-based normalization to standard `LayerNormalization`, with or without bias. |
| `FuseSkipLayerNormalization` | Compatible residual Add and last-axis `LayerNormalization` to `com.microsoft::SkipLayerNormalization`. |
| `FuseSkipRMSNormalization` | Compatible residual Add and last-axis `RMSNormalization` to `com.microsoft::SkipSimplifiedLayerNormalization`. |
| `AttentionToGroupQueryAttention` | Recognized causal standard `Attention`, optionally with RoPE, to `com.microsoft::GroupQueryAttention`. |
| `PackQKVForGroupQueryAttention` | Separate constant-weight Q/K/V projections to a packed GQA projection, including unequal Q/KV widths and bias. |
| `SeparateGroupQueryAttentionRoPE` | Move supported GQA-integrated RoPE into separate standard `RotaryEmbedding` nodes. |
| `UnpackGroupQueryAttentionQKV` | Split supported packed GQA projections into separate Q/K/V projections. |
| `BlockDiagonalAttentionToPackedMHA` | Recognized block-diagonal mask and standard `Attention` to `com.microsoft::PackedMultiHeadAttention`. |
| `ClipToMinMax` | BF16 `Clip` with both bounds, only a lower bound, or only an upper bound to `Max`/`Min`. |
| `Rank4RMSNormToRank3` | Rank-4 last-axis RMSNorm with static head dimensions to rank-3 RMSNorm surrounded by reshapes. |
| `DecomposeOnnxRotaryEmbedding` | Standard rank-3, full-width, non-interleaved `RotaryEmbedding` to primitive rotate-half operations. |
| `TensorScatterToScatterND` | Linear rank-3 static-cache writes with batch size 1 and known cache capacity to `ScatterND`; an omitted write index starts at zero. |
| `DecomposeAttention` | Supported standard rank-3 `Attention` to scaled dot-product primitives, including GQA, cache outputs, and causal/nonpadding masks. |
| `StaticEmptyKV` | Recognized dynamic empty-KV construction to a static empty tensor for graph-capture compatibility. |
| `CompressToMaskedWhere` | Row-selecting `Compress` (with `axis`, 1-D condition) to `Where(condition, x, 0)`, so the output keeps the full input shape instead of a data-dependent length; matches `Compress` on the first rows when the condition is a prefix mask. |
| `ReplaceValueWithConstant` | Every use of a named runtime-computed tensor (for example a `OneHot` depth derived from the input) to a constant, removing the computation that produced it, so downstream shapes become static. |
| `FuseDenseMoEToQMoE` | Compatible `MatMulNBits` expert banks and routing to `com.microsoft::QMoE`. |
| `FuseBlockQuantizedMoE` | Compatible native block-quantized expert banks; requires a runtime implementing that operator. |

The pattern surgeons preserve graphs that do not match their supported forms.
In particular, `DecomposeAttention` leaves a fourth QK output, an explicit
`softmax_precision`, and masks whose full KV width cannot be established
unchanged. It is not a general-purpose decomposition of every legal Attention
configuration. Check the resulting graph for unsupported operators before
deploying to a runtime without an Attention kernel.

`CompressToMaskedWhere` and `ReplaceValueWithConstant` remove value-dependent
shapes that `DynamicToFixedShape` cannot fix, for runtimes that need static
shapes (for example QNN GPU context binaries). `CompressToMaskedWhere` zeros the
unselected rows instead of dropping them; it equals the original `Compress` on
the first `sum(condition)` rows only when the condition is a run of `True`
followed by `False` (for example a padding mask), so downstream consumers must
use the mask or tolerate the zero rows. `ReplaceValueWithConstant` fixes the
value for one input configuration (for example one image resolution).

```json
{"surgeon": "CompressToMaskedWhere"}
{"surgeon": "CompressToMaskedWhere", "node_names": ["node_Compress_123"]}
{"surgeon": "ReplaceValueWithConstant", "value_name": "v_vision_encoder.pooler.Squeeze_1716", "value": 100}
```

`ReplaceValueWithConstant` takes an optional `dtype`; by default it uses the
dtype of the replaced tensor (int64 when unknown). `value` may be a scalar or a
nested list. The target must not be a graph output.

`DecomposeOnnxRotaryEmbedding` is distinct from the existing
[`DecomposeRotaryEmbedding`](#decomposerotaryembedding), which accepts the
Microsoft-domain four-input ABI. Likewise, `BlockDiagonalAttentionToPackedMHA`
accepts a standard Attention subgraph, not the `custom::PackedAttention` input
expected by `PackedAttentionToPackedMHA`.

#### Ordering

`GraphSurgeries` runs the list in order, once per surgeon. For example, on a
runtime that supports GQA and packed QKV:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {"surgeon": "AttentionToGroupQueryAttention"},
        {"surgeon": "PackQKVForGroupQueryAttention"},
        {"surgeon": "FuseSkipRMSNormalization"},
        {"surgeon": "FuseSkipLayerNormalization"},
        {"surgeon": "FuseGelu"},
        {"surgeon": "FuseBiasGelu"}
    ]
}
```

`FuseGelu` must precede `FuseBiasGelu` when the source Gelu is decomposed.
Packing must follow GQA fusion. For a target requiring separate RoPE and Q/K/V,
apply `SeparateGroupQueryAttentionRoPE` followed by
`UnpackGroupQueryAttentionQKV` instead of packing. These lists are not universal
EP recipes: kernel availability also depends on the model dtype and component.
The surgeries do not implicitly run shape inference or a whole-model optimizer.
Projection packing may leave constant `Concat`/`Transpose` nodes, and traced
subgraphs may need unused-node cleanup; schedule an appropriate optimization
pass separately when required.

#### Weight-aware MoE surgeries

Run MoE surgeries **after** quantization or native-block import has supplied the
required weights. Both support loaded external initializers. `GraphSurgeries`
retains its normal external-data output options such as `save_as_external_data`.
The surgeries validate representable expert layouts before emitting replacements;
they do not silently drop an unrecognized expert.

`FuseBlockQuantizedMoE` defaults to `allow_dense_moe=false`: an identified
native-block MoE layer that cannot be fused raises `MoEGraphSurgeryError`, rather
than quietly retaining an expensive all-expert path. Setting
`allow_dense_moe=true` explicitly retains that path with a warning:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {"surgeon": "FuseBlockQuantizedMoE", "allow_dense_moe": false}
    ],
    "save_as_external_data": true
}
```

`FuseDenseMoEToQMoE` requires compatible 4-bit geometry, complete expert banks,
and consistent zero-point presence within each FC bank. FC1 and FC2 may
independently have zero points. Malformed recognized groups raise
`MoEGraphSurgeryError`; unsupported QMoE ABI geometry is left unchanged with a
warning. Neither surgeon chooses an execution provider or quantizes weights.

#### Adding a surgeon

Implement new transformations in a focused module under
`olive/passes/onnx/graph_surgery/`, importing `Surgeon` or
`RewriteRuleSurgeon` from `graph_surgery.base`. Export the class from the
package's `__init__.py` to register it for normal `GraphSurgeries` use.
Existing imports of the base classes from `graph_surgeries` remain supported.

### `RenameInputs`

#### Description

Renames specific inputs in the ONNX model.

#### Configurations

- `old_names`: List of original input names to rename.
- `new_names`: List of new input names.

#### Example

Initial ONNX model graph:

```
graph {
  input: "input1"
  input: "input2"
  node {
    op_type: "Add"
    input: ["input1", "input2"]
    output: ["add_output"]
  }
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RenameInputs",
            "old_names": ["input1", "input2"],
            "new_names": ["renamed_input1", "renamed_input2"]
        }
    ]
}
```

Transformed ONNX model graph:

```
graph {
  input: "renamed_input1"
  input: "renamed_input2"
  node {
    op_type: "Add"
    input: ["renamed_input1", "renamed_input2"]
    output: ["add_output"]
  }
}
```

### `RenameOutputs`

#### Description

Renames specific outputs in the ONNX model.

#### Configurations

- `old_names`: List of original output names to rename.
- `new_names`: List of new output names.

#### Example

Initial ONNX model graph:

```
graph {
  node {
    op_type: "Add"
    input: ["input1", "input2"]
    output: ["output1"]
  }
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RenameOutputs",
            "old_names": ["output1"],
            "new_names": ["renamed_output1"]
        }
    ]
}
```

Transformed ONNX model graph:

```
graph {
  node {
    op_type: "Add"
    input: ["input1", "input2"]
    output: ["renamed_output1"]
  }
}
```

### `InferShapes`

#### Description

Performs shape inference on the ONNX model to populate missing shape information.

#### Example

Initial ONNX model graph:

```
graph {
  input: "input1" (FLOAT) shape: [1]
  input: "input2" (FLOAT) shape: [1]
  node {
    op_type: "Add"
    input: ["input1", "input2"]
    output: ["add_output"]
  }
  output: "add_output" (FLOAT)
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "InferShapes"
        }
    ]
}
```

Transformed ONNX model graph (with inferred shapes):
```
graph {
  input: "input1" (FLOAT) shape: [1]
  input: "input2" (FLOAT) shape: [1]
  node {
    op_type: "Add"
    input: ["input1", "input2"]
    output: ["add_output"]
  }
  output: "add_output" (FLOAT) shape: [1]
}
```


### `RemoveShapes`

#### Description

Removes all shape information (`value_info`) from the ONNX model.

#### Example

Initial ONNX model graph:

```
graph test-model {
  # Inputs
  input: "input1" (FLOAT) shape: [1]
  input: "input2" (FLOAT) shape: [1]

  # Value Info
  value_info: "intermediate" (FLOAT) shape: [1]

  # Nodes
  node {
    op_type: "Add"
    name: "Add"
    input: ["input1", "input2"]
    output: ["intermediate"]
  }

  node {
    op_type: "Relu"
    name: "Relu"
    input: ["intermediate"]
    output: ["output1"]
  }

  # Outputs
  output: "output1" (FLOAT) shape: [1]
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RemoveShapes"
        }
    ]
}
```

Transformed ONNX model graph:

```
graph test-model {
  # Inputs
  input: "input1" (FLOAT) shape: [1]
  input: "input2" (FLOAT) shape: [1]

  # Nodes
  node {
    op_type: "Add"
    name: "Add"
    input: ["input1", "input2"]
    output: ["intermediate"]
  }

  node {
    op_type: "Relu"
    name: "Relu"
    input: ["intermediate"]
    output: ["output1"]
  }

  # Outputs
  output: "output1" (FLOAT) shape: [1]
}
```


### `ConstantAttributesToTensor`

#### Description

Rewrites `Constant` nodes so that their data is carried in the `value` (tensor) attribute.

The ONNX specification allows a `Constant` node to hold its data in any one of `value`, `value_int`,
`value_ints`, `value_float`, `value_floats`, `value_string`, `value_strings` or `sparse_value`. Some
consumers read only `value` and fail on the alternatives. In particular, onnxruntime's symbolic shape
inference raises `AttributeError: 'NoneType' object has no attribute 'HasField'`, which causes
quantization preprocessing (`OnnxStaticQuantization` with `quant_preprocess`) and model splitting
(`SplitModel`) to fail on otherwise valid models.

The rewrite is value-preserving. `sparse_value` has no dense equivalent and is left untouched.

#### Example

Initial ONNX model graph:

```
graph {
  node {
    op_type: "Constant"
    output: ["new_shape"]
    attribute { name: "value_ints" ints: [2, 3] type: INTS }
  }
  node {
    op_type: "Reshape"
    input: ["input1", "new_shape"]
    output: ["output1"]
  }
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "ConstantAttributesToTensor"
        }
    ]
}
```

Transformed ONNX model graph:

```
graph {
  node {
    op_type: "Constant"
    output: ["new_shape"]
    attribute {
      name: "value"
      t { data_type: INT64 dims: [2] int64_data: [2, 3] }
      type: TENSOR
    }
  }
  node {
    op_type: "Reshape"
    input: ["input1", "new_shape"]
    output: ["output1"]
  }
}
```


### `RemoveUnusedNodeOutputs`

#### Description

Clears node outputs that nothing consumes.

Contrib ops such as `SkipSimplifiedLayerNormalization` declare optional outputs (`mean`,
`inv_std_var`) that onnxruntime does not compute unless they are used, but exporters still emit
names for them. onnxruntime's static quantization calibrator instruments every tensor it finds, so
it appends `ReduceMin`/`ReduceMax` on those never-produced names and fails with
`Missing Input: <name>`.

Unused outputs are replaced with the empty name, which is how ONNX marks an optional output as
absent, so the positions of the outputs that are kept do not change. Only outputs that the op
schema declares optional are cleared, and optionality is resolved against the opset version the
model imports rather than the newest one onnx knows about. Outputs the schema marks as required
are left alone, as is any output of a variadic op such as `Split`, whose number of outputs
determines how its input is partitioned. Trailing empty outputs are then dropped under the same
rule.

Ops without a registered schema (contrib ops) are skipped unless listed in `op_types`, since
consumers may index their outputs positionally. Naming an op in `op_types` is an explicit opt in
and keeps the permissive behavior for it.

| Parameter | Description |
| --------- | ----------- |
| `op_types` | Optional list of op types to also process. Required to reach contrib ops, which have no registered schema and are skipped by default. |

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RemoveUnusedNodeOutputs",
            "op_types": ["SkipSimplifiedLayerNormalization"]
        }
    ]
}
```

Initial model graph:

```
[Root] --> SkipSimplifiedLayerNormalization --> output, mean, inv_std_var
                                                  |      (unconsumed)
                                                  v
```

Transformed model graph:

```
[Root] --> SkipSimplifiedLayerNormalization --> output
```


### `RemoveInitializerValueInfo`

#### Description

Drops `value_info` entries that describe initializers.

An initializer already carries its own element type and dims, so a matching `value_info` entry is
redundant and can contradict it. onnxruntime's float16 converter walks every `value_info` with
`tensor(float)` and rewrites it to `tensor(float16)`, but it only converts the initializers that are
actually consumed by float16 nodes. An initializer that keeps its float32 data while its
`value_info` claims float16 makes `onnx.shape_inference` fail with
`Inferred elem type differs from existing elem type: (1) vs (10)`, which breaks quantization.

Run before `OnnxFloatToFloat16` on models whose initializers have `value_info` entries.

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RemoveInitializerValueInfo"
        }
    ]
}
```


### `FuseDecomposedRMSNorm`

#### Description

Fuses a decomposed scale-free RMS normalization into a single `RMSNormalization` node.

The two forms are mathematically identical, but they do not survive quantization equally. A static
quantizer treats `RMSNormalization` as a single op, whereas it inserts a
QuantizeLinear/DequantizeLinear pair between *every* step of the decomposed chain. The
`ReduceMean`/`Add`/`Sqrt` intermediates then span a very narrow numeric range, so their calibrated
scales resolve only a handful of the available levels and the normalization loses most of its
precision.

`stash_type=1` keeps the variance accumulation in float32, which is the property the decomposed form
was written to guarantee (squaring activations above 256 overflows float16's 65504 maximum) and
which the interposed QDQ pairs silently take away.

Run **before** static quantization on models that export a parameterless per-head RMS normalization
as elementwise ops, e.g. the value path of Gemma-4 attention.

#### Example

Initial model graph:

```
[x] --> Mul(x, x) --> ReduceMean(axis=-1) --> Add(eps) --> Sqrt --> Div --> [out]
 |                                                                   ^
 +-------------------------------------------------------------------+
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "FuseDecomposedRMSNorm"
        }
    ]
}
```

Transformed model graph:

```
[x] --> RMSNormalization(x, ones, axis=-1, epsilon=eps, stash_type=1) --> [out]
```


### `RemoveInitializerFromInputs`

#### Description

Removes initializers from the input list (`graph.input`) of an ONNX model.

#### Example

Initial ONNX model graph:

```
graph {
  input: "input1"
  input: "input2"
  initializer {
    name: "input2"
    data_type: FLOAT
    dims: [1, 3]
    raw_data: "\000\000\200?\000\000\000@\000\000@@"
  }
  node {
    op_type: "Add"
    input: ["input1", "input2"]
    output: ["add_output"]
  }
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RemoveInitializerFromInputs"
        }
    ]
}
```

Transformed ONNX model graph:

```
graph {
  input: "input1"
  initializer {
    name: "input2"
    data_type: FLOAT
    dims: [1, 3]
    raw_data: "\000\000\200?\000\000\000@\000\000@@"
  }
  node {
    op_type: "Add"
    input: ["input1", "input2"]
    output: ["add_output"]
  }
}
```

### `ReorderInputs`

#### Description

Reorders the inputs of the ONNX model according to a specified permutation.

#### Configurations

- `permutation`: A list specifying the new order of inputs, as a permutation of the original indices.

#### Example

Initial ONNX model graph:

```
graph {
  input: "input1"
  input: "input2"
  node {
    op_type: "Add"
    input: ["input1", "input2"]
    output: ["add_output"]
  }
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "ReorderInputs",
            "permutation": [1, 0]
        }
    ]
}
```

Transformed ONNX model graph:

```
graph {
  input: "input2"
  input: "input1"
  node {
    op_type: "Add"
    input: ["input1", "input2"]
    output: ["add_output"]
  }
}
```

### `ReplaceErfWithTanh`

#### Description

Replaces `Erf` nodes in the ONNX model with an equivalent computation using `Tanh`. The replacement involves scaling the input and applying the `Tanh` function to produce a result that approximates the `Erf` behavior.

#### Example

Initial ONNX model graph:

```
graph {
  input: "input"
  output: "erf_output"
  node {
    op_type: "Erf"
    input: ["input"]
    output: ["erf_output"]
  }
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "ReplaceErfWithTanh"
        }
    ]
}
```

Transformed ONNX model graph:

```
graph {
  input: "input"
  initializer: "scale_0" (FLOAT, value: 1.203)
  node {
    op_type: "Mul"
    input: ["input", "scale_0"]
    output: ["mul_0"]
    name: "Sub_Mul_0"
  }
  node {
    op_type: "Tanh"
    input: ["mul_0"]
    output: ["erf_output"]
    name: "Sub_Tanh_0"
  }
  output: "erf_output"
}
```

### `ZeroOutInput`

#### Description

Replaces a specific input of a node with a constant tensor of zeros.

#### Configurations

- `node_name`: Name of the node whose input is to be replaced.
- `input_idx`: Index of the input to be replaced.

#### Example

Initial ONNX model graph:

```
graph {
  input: "input1"
  input: "input2"
  node {
    op_type: "Add"
    input: ["input1", "input2"]
    output: ["add_output"]
  }
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "ZeroOutInput",
            "node_name": "AddNode",
            "input_idx": 1
        }
    ]
}
```

Transformed ONNX model graph:

```
graph {
  input: "input1"
  node {
    op_type: "Constant"
    output: ["Add_zero_output_0"]
    value: [0.0]
  }
  node {
    op_type: "Add"
    input: ["input1", "Add_zero_output_0"]
    output: ["add_output"]
  }
}
```


### `RemoveInputs`

#### Description

Removes specific inputs from the ONNX model.

#### Configurations

- `names`: List of input names to remove.

#### Example

Initial ONNX model graph:

```
graph {
  input: "input1"
  input: "input2"
  node {
    op_type: "Add"
    input: ["input1", "input2"]
    output: ["add_output"]
  }
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RemoveInputs",
            "names": ["input2"]
        }
    ]
}
```

Transformed ONNX model graph:

```
graph {
  input: "input1"
  node {
    op_type: "Add"
    input: ["input1"]
    output: ["add_output"]
  }
}
```

### `ExposeOutputs`

#### Description

Exposes the outputs of specific nodes in the ONNX model as graph outputs.

#### Configurations

- `names`: List of node names whose outputs should be exposed as graph outputs.

#### Example

Initial ONNX model graph:

```
graph {
  node {
    op_type: "Relu"
    input: ["input1"]
    output: ["relu_output"]
  }
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "ExposeOutputs",
            "names": ["ReluNode"]
        }
    ]
}
```

Transformed ONNX model graph:

```
graph {
  node {
    op_type: "Relu"
    input: ["input1"]
    output: ["relu_output"]
  }
  output: "relu_output"
}
```


### `ExposeQuantizedOutput`

#### Description

Replaces a specified output with its quantized version and exposes its `scale` and `zero_point` as graph outputs.

#### Configurations

- `output_name`: Name of the output to replace with its quantized version.

#### Example

Initial ONNX model graph:

```
graph {
  node {
    op_type: "DequantizeLinear"
    input: ["quantized_tensor", "scale", "zero_point"]
    output: ["output1"]
  }
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "ExposeQuantizedOutput",
            "output_name": "output1"
        }
    ]
}
```


Transformed ONNX model graph:

```
graph {
  output: "quantized_tensor"
  output: "scale"
  output: "zero_point"
}
```

### `DecomposeQuickGelu`

#### Description

Replaces QuickGelu operators with equivalent standard ONNX operators. This surgery converts a single QuickGelu node into a subgraph composed of Mul, Sigmoid, and Mul operations.

The QuickGelu function is mathematically defined as: `QuickGelu(x) = x * sigmoid(alpha * x)`, where alpha defaults to 1.702.

Reference: https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/graph/contrib_ops/contrib_defs.cc

#### Example

Initial model graph:

```proto
graph {
  input: "input"
  node {
    op_type: "QuickGelu"
    input: ["input"]
    output: ["quickgelu_output"]
    name: "QuickGeluNode"
  }
  output: "quickgelu_output"
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "DecomposeQuickGelu"
        }
    ]
}
```

Transformed model graph:

```proto
graph {
  input: "input"
  initializer: "QuickGeluNode_alpha" (FLOAT, value: 1.702)
  node {
    op_type: "Mul"
    input: ["input", "QuickGeluNode_alpha"]
    output: ["QuickGeluNode_mul1_output"]
    name: "QuickGeluNode_mul1"
  }
  node {
    op_type: "Sigmoid"
    input: ["QuickGeluNode_mul1_output"]
    output: ["QuickGeluNode_sigmoid_output"]
    name: "QuickGeluNode_sigmoid"
  }
  node {
    op_type: "Mul"
    input: ["input", "QuickGeluNode_sigmoid_output"]
    output: ["QuickGeluNode_mul2_output"]
    name: "QuickGeluNode_mul2"
  }
  output: "QuickGeluNode_mul2_output"
}
```

Pattern transformation:

```
Original pattern:
[Input] --> QuickGelu --> [Output]

Replaced pattern:
[Input] --> Mul --> Sigmoid --> Mul --> [Output]
             |                    ^
             |                    |
             +--------------------+
             (alpha=1.702)
```

### `DecomposeRotaryEmbedding`

#### Description

Decomposes RotaryEmbedding operator to standard ONNX operators (RoPE). This surgery converts a single RotaryEmbedding node into a subgraph composed of multiple standard ONNX operators.

The RotaryEmbedding function applies rotary position encoding transformations to the real and imaginary parts of input vectors.

Reference: https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/core/graph/contrib_ops/contrib_defs.cc

#### Example

Initial model graph:

```proto
graph {
  input: "input"
  input: "position_ids"
  input: "cos_cache"
  input: "sin_cache"
  node {
    op_type: "RotaryEmbedding"
    input: ["input", "position_ids", "cos_cache", "sin_cache"]
    output: ["rotaryembedding_output"]
    name: "RotaryEmbeddingNode"
  }
  output: "rotaryembedding_output"
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "DecomposeRotaryEmbedding"
        }
    ]
}
```

Transformed model graph:

```proto
graph {
  input: "input"
  input: "position_ids"
  input: "cos_cache"
  input: "sin_cache"
  node {
    op_type: "Reshape"
    input: ["position_ids", "RotaryEmbeddingNode_pos_flat_shape"]
    output: ["RotaryEmbeddingNode_pos_flat_output"]
    name: "RotaryEmbeddingNode_pos_flat"
  }
  node {
    op_type: "Gather"
    input: ["cos_cache", "RotaryEmbeddingNode_pos_flat_output"]
    output: ["RotaryEmbeddingNode_cos_g_output"]
    name: "RotaryEmbeddingNode_cos_g"
    axis: 0
  }
  node {
    op_type: "Gather"
    input: ["sin_cache", "RotaryEmbeddingNode_pos_flat_output"]
    output: ["RotaryEmbeddingNode_sin_g_output"]
    name: "RotaryEmbeddingNode_sin_g"
    axis: 0
  }
  node {
    op_type: "Slice"
    input: ["input", "RotaryEmbeddingNode_slice_start", "RotaryEmbeddingNode_slice_half", "RotaryEmbeddingNode_slice_axes"]
    output: ["RotaryEmbeddingNode_real_output"]
    name: "RotaryEmbeddingNode_real"
  }
  node {
    op_type: "Slice"
    input: ["input", "RotaryEmbeddingNode_slice_half", "RotaryEmbeddingNode_slice_end", "RotaryEmbeddingNode_slice_axes"]
    output: ["RotaryEmbeddingNode_imag_output"]
    name: "RotaryEmbeddingNode_imag"
  }
  node {
    op_type: "Mul"
    input: ["RotaryEmbeddingNode_real_output", "RotaryEmbeddingNode_cos_r_output"]
    output: ["RotaryEmbeddingNode_real_cos_output"]
    name: "RotaryEmbeddingNode_real_cos"
  }
  node {
    op_type: "Mul"
    input: ["RotaryEmbeddingNode_imag_output", "RotaryEmbeddingNode_sin_r_output"]
    output: ["RotaryEmbeddingNode_imag_sin_output"]
    name: "RotaryEmbeddingNode_imag_sin"
  }
  node {
    op_type: "Sub"
    input: ["RotaryEmbeddingNode_real_cos_output", "RotaryEmbeddingNode_imag_sin_output"]
    output: ["RotaryEmbeddingNode_out_r_output"]
    name: "RotaryEmbeddingNode_out_r"
  }
  node {
    op_type: "Mul"
    input: ["RotaryEmbeddingNode_real_output", "RotaryEmbeddingNode_sin_r_output"]
    output: ["RotaryEmbeddingNode_real_sin_output"]
    name: "RotaryEmbeddingNode_real_sin"
  }
  node {
    op_type: "Mul"
    input: ["RotaryEmbeddingNode_imag_output", "RotaryEmbeddingNode_cos_r_output"]
    output: ["RotaryEmbeddingNode_imag_cos_output"]
    name: "RotaryEmbeddingNode_imag_cos"
  }
  node {
    op_type: "Add"
    input: ["RotaryEmbeddingNode_real_sin_output", "RotaryEmbeddingNode_imag_cos_output"]
    output: ["RotaryEmbeddingNode_out_i_output"]
    name: "RotaryEmbeddingNode_out_i"
  }
  node {
    op_type: "Concat"
    input: ["RotaryEmbeddingNode_out_r_output", "RotaryEmbeddingNode_out_i_output"]
    output: ["rotaryembedding_output"]
    name: "RotaryEmbeddingNode_concat"
    axis: -1
  }
  output: "rotaryembedding_output"
}
```

Pattern transformation:

```
Original pattern:
[Input] --> RotaryEmbedding --> [Output]
              ^      ^
              |      |
    [position_ids] [cos_cache, sin_cache]

Replaced pattern:
                                [position_ids]
                                     |
                                  Reshape
                                     |
                      +--------------+--------------+
                      |                             |
                      v                             v
                [cos_cache] --> Gather       [sin_cache] --> Gather
                                  |                             |
                                  v                             v
                               Reshape                       Reshape
                                  |                             |
[Input] --> Split ----------------+-----------------------------+
              |       |                             |
              v       v                             v
            real    imag                         cos, sin
              |       |                             |
              +-------+-----------------------------+
              |       |       |          |          |
              v       v       v          v          v
            Mul     Mul     Mul        Mul      (RoPE)
              |       |       |          |
              v       v       v          v
            Sub <-----+     Add <--------+
              |               |
              v               v
            real'           imag'
              |               |
              +-------+-------+
                      |
                   Concat
                      |
                      v
                  [Output]
```


### `RMSNormToL2Norm`

#### Description

Replace RMSNorm subgraph with L2Norm subgraph.

#### Example

Initial model graph:

```
RMSNorm pattern:
    +-----------------------------------------------+
    |                                               |
    |                                               v
[Root] --> Pow --> ReduceMean --> Add --> Sqrt --> Div --> Mul
          (y=2)     (axis=-1)   (B=E-6)
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RMSNormToL2Norm"
        }
    ]
}
```


Transformed model graph:

```
[Root] --> LpNormalization --> Mul
           (p=2, axis=-1)
```

### `SimplifiedLayerNormToL2Norm`

#### Description
Replace Skip/SimplifiedLayerNormalization nodes with L2Norm subgraph.

Note that the L2Norm form has no epsilon term, so this conversion is a small precision loss. Use
`op_types` to restrict it to the op types your target actually needs converted, rather than
converting normalizations the execution provider already supports.

| Parameter | Description |
| --------- | ----------- |
| `op_types` | Optional list of op types to convert. Defaults to all of `SimplifiedLayerNormalization`, `SkipSimplifiedLayerNormalization` and `RMSNormalization`. Any other value raises an error. |

#### Example
Initial model graph:

```
SimplifiedLayerNorm pattern:
[Root] --> SimplifiedLayerNormalization
             (axis=-1, epsilon=1e-6)

SkipSimpleLayerNorm pattern:
[Root1] ------------+
                    v
[Root2] --> SkipSimpleLayerNormalization
               (epsilon=1e-6)
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "SimplifiedLayerNormToL2Norm"
        }
    ]
}
```


Transformed model graph:

```
[Root] --> LpNormalization -> Mul
           (p=2, axis=-1)

[Root1] -------> Add
                  |
                  v
[Root2] --> LpNormalization --> Mul
            (p=2, axis=-1)
```

### `MatMulAddToGemm`

#### Description

Replace MatMul + Add with Gemm.

Second MatMul input must be a 2D tensor and the other input of the Add node must be a 1D tensor. If the first MatMul input is more than 2D and the shapes are static, it is reshaped to 2D before the Gemm node and reshaped back to the original shape after the Gemm node. If a Relu is present after the Add operation and reshaping is required, the post-reshape will be added after the Relu operation.

#### Example

Initial model graph:

```
Static/Dynamic shaped input:
             [2D weight]   [1D bias]
                 |            |
                 v            v
[2D Input] --> MatMul -----> Add

Static shaped input:
             [2D weight]    [1D bias]
                 |             |
                 v             v
[N-D Input] --> MatMul -----> Add

Static shaped input and ReLU post Add:
             [2D weight]    [1D bias]
                 |             |
                 v             v
[N-D Input] --> MatMul -----> Add -----> Relu
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "MatMulAddToGemm"
        }
    ]
}
```


Transformed model graph:

```
Static/Dynamic shaped inputs:
             [2D weight]
                 |
                 v
[2D Input] --> Gemm (alpha=1.0, beta=1.0)
                 ^
                 |
              [1D bias]

Static shaped inputs:
                          [2D weight]
                              |
                              v
[N-D Input] --> Reshape --> Gemm (alpha=1.0, beta=1.0) --> Reshape
                              ^
                              |
                          [1D bias]

Static shaped inputs and ReLU post Add:
                          [2D weight]
                              |
                              v
[N-D Input] --> Reshape --> Gemm (alpha=1.0, beta=1.0) --> ReLU --> Reshape
                              ^
                              |
                          [1D bias]
```

### `ReplaceAttentionMaskValue`

#### Description

Replace the value of extended attention mask with a new value. This surgery is useful if the default mask value does not quantize well due to numerical instability.

#### Example

Initial model graph:

```
graph {
  node {
    input: "input1"
    output: "output1"
    name: "ConstantOfShape"
    op_type: "ConstantOfShape"
    attribute {
      name: "value"
      t {
        dims: 1
        data_type: 1
        float_data: -3.4028234663852886e+38
        name: ""
      }
      type: TENSOR
    }
  }
  node {
    output: "Constant_output"
    name: "Constant"
    op_type: "Constant"
    attribute {
      name: "value"
      t {
        data_type: 1
        float_data: -3.4028234663852886e+38
        name: ""
      }
      type: TENSOR
    }
  }
  initializer {
    data_type: 1
    float_data: -3.4028234663852886e+38
    name: "init"
  }
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "ReplaceAttentionMaskValue"
        }
    ]
}
```


Transformed model graph:

```
graph {
  node {
    input: "input1"
    output: "output1"
    name: "ConstantOfShape"
    op_type: "ConstantOfShape"
    attribute {
      name: "value"
      t {
        dims: 1
        data_type: 1
        float_data: -10000.0
        name: ""
      }
      type: TENSOR
    }
  }
  node {
    output: "Constant_output"
    name: "Constant"
    op_type: "Constant"
    attribute {
      name: "value"
      t {
        data_type: 1
        float_data: -10000.0
        name: ""
      }
      type: TENSOR
    }
  }
  initializer {
    data_type: 1
    float_data: -10000.0
    name: "init"
  }
}
```

### `RemoveQDQ`

#### Description

Remove QuantizeLinear and DequantizeLinear node pairs from the graph. Finds Q->DQ patterns and removes them, directly connecting their inputs/outputs. Optionally keeps Clip nodes after graph inputs for value range constraints.

#### Configurations

- `keep_clip_after_inputs`: Whether to keep Clip nodes after graph inputs (default: false).

#### Example

Initial model graph:

```
graph {
  input: "input1"
  node {
    op_type: "QuantizeLinear"
    input: ["input1", "scale", "zero_point"]
    output: ["quantized"]
  }
  node {
    op_type: "DequantizeLinear"
    input: ["quantized", "scale", "zero_point"]
    output: ["dequantized"]
  }
  node {
    op_type: "Conv"
    input: ["dequantized", "weight"]
    output: ["output"]
  }
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RemoveQDQ",
            "keep_clip_after_inputs": false
        }
    ]
}
```

Transformed model graph:

```
graph {
  input: "input1"
  node {
    op_type: "Conv"
    input: ["input1", "weight"]
    output: ["output"]
  }
}
```

### `QDQToClip`

#### Description

Replace QuantizeLinear-DequantizeLinear pairs with Clip operations. Converts Q->DQ patterns to Clip nodes with computed min/max values based on quantization scale and zero point, maintaining the same value constraints.

#### Example

Initial model graph:

```
graph {
  node {
    op_type: "QuantizeLinear"
    input: ["input", "scale", "zero_point"]
    output: ["quantized"]
  }
  node {
    op_type: "DequantizeLinear"
    input: ["quantized", "scale", "zero_point"]
    output: ["output"]
  }
  initializer: "scale" (value: 0.1)
  initializer: "zero_point" (value: 128)
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "QDQToClip"
        }
    ]
}
```

Transformed model graph:

```
graph {
  node {
    op_type: "Clip"
    input: ["input", "clip_min", "clip_max"]
    output: ["output"]
  }
  initializer: "clip_min" (value: -12.8)
  initializer: "clip_max" (value: 12.7)
}
```

### `MatMulToTransposeConvTranspose`

#### Description

Replace 2D Gemm/MatMul with Transpose and 1x1 Conv. When C==1, convert it to 1x1 Conv using TRANSPOSE + CONV + TRANSPOSE sequence for better DLA compatibility.

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "MatMulToTransposeConvTranspose"
        }
    ]
}
```

### `RemoveIntermediarySqueezeAndUnsqueeze`

#### Description

Remove all Unsqueeze and Squeeze operations that aren't directly connected to model inputs. This optimization removes unnecessary dimension expansion operations in the middle of the graph.

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RemoveIntermediarySqueezeAndUnsqueeze"
        }
    ]
}
```

### `RemoveDeqLin`

#### Description

Remove DequantizeLinear nodes that operate on constant initializers. Dequantizes constant initializers at compile time and replaces DequantizeLinear nodes with the pre-computed float values, reducing runtime operations.

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RemoveDeqLin"
        }
    ]
}
```

### `Non4DModelInputs`

#### Description

Add Unsqueeze node to model inputs if input is 2D or 3D. Ensures all model inputs are 4D by adding Unsqueeze operations:
- 2D inputs: adds dimensions at positions [0, -1]
- 3D inputs: adds dimension at position [1]

Updates existing Unsqueeze nodes if present to maintain 4D output.

#### Example

Initial model graph:

```
graph {
  input: "input1" shape: [32, 64]  # 2D input
  input: "input2" shape: [8, 16, 32]  # 3D input
  node {
    op_type: "Conv"
    input: ["input1", "weight1"]
    output: ["conv1_out"]
  }
  node {
    op_type: "Add"
    input: ["input2", "bias"]
    output: ["add_out"]
  }
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "Non4DModelInputs"
        }
    ]
}
```

Transformed model graph:

```
graph {
  input: "input1" shape: [32, 64]  # 2D input
  input: "input2" shape: [8, 16, 32]  # 3D input
  node {
    op_type: "Unsqueeze"
    input: ["input1", "input1_unsqueeze_axes"]
    output: ["input1_unsqueeze_input"]
  }
  node {
    op_type: "Unsqueeze"
    input: ["input2", "input2_unsqueeze_axes"]
    output: ["input2_unsqueeze_input"]
  }
  node {
    op_type: "Conv"
    input: ["input1_unsqueeze_input", "weight1"]
    output: ["conv1_out"]
  }
  node {
    op_type: "Add"
    input: ["input2_unsqueeze_input", "bias"]
    output: ["add_out"]
  }
  initializer: "input1_unsqueeze_axes" (value: [0, -1])
  initializer: "input2_unsqueeze_axes" (value: [1])
}
```

### `Non4DModelOutputs`

#### Description

Add Squeeze to non 4D model outputs. Ensures model outputs match expected dimensions by adding Squeeze operations:
- For 2D outputs: squeeze dimensions [0, 3] or [0, 1]
- For 3D outputs: squeeze dimension [2]

Handles special case of Squeeze->Clip->Output pattern.

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "Non4DModelOutputs"
        }
    ]
}
```

### `StandaloneReduceSum`

#### Description

Modifies standalone ReduceSum operations (not already transformed) to:
- Set keepdims=1 to preserve dimensions
- Change reduction axis from [1] to [2] for DLA compatibility
- Skip if axes is already [-1] (reduce last dimension)

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "StandaloneReduceSum"
        }
    ]
}
```

### `Gather`

#### Description

Transforms Gather operations for DLA compatibility:
- Converts scalar indices to 1D vector format
- Updates axis attribute from 1 to 2 when needed
- Ensures indices are always in array format

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "Gather"
        }
    ]
}
```

### `GatherElements`

#### Description

Transforms GatherElements operations for DLA compatibility:
- Converts scalar indices to 1D vector format
- Reshapes 3D indices to 4D by adding dimension at front
- Ensures indices match expected tensor format

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "GatherElements"
        }
    ]
}
```

### `Non4DInitializers`

#### Description

Expand non-4D initializers to 4D format for DLA compatibility:
- 1D [K] → [1×1×1×K] for Div/Sub/Mul operations
- 2D [C×K] → [K×C×1×1] (transpose and reshape) for most operations
- 2D [K,C] → [1,1,K,C] for Gemm operations
- 3D → 4D by adding dimension at front

Skips MatMul inputs and only expands initializers used by specific operations.

#### Example

Initial model graph:

```
graph {
  node {
    op_type: "Mul"
    input: ["input", "scale"]
    output: ["scaled"]
  }
  node {
    op_type: "Conv"
    input: ["scaled", "weight"]
    output: ["output"]
  }
  initializer: "scale" shape: [64]  # 1D
  initializer: "weight" shape: [128, 64]  # 2D
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "Non4DInitializers"
        }
    ]
}
```

Transformed model graph:

```
graph {
  node {
    op_type: "Mul"
    input: ["input", "scale"]
    output: ["scaled"]
  }
  node {
    op_type: "Conv"
    input: ["scaled", "weight"]
    output: ["output"]
  }
  initializer: "scale" shape: [1, 1, 1, 64]  # 1D -> 4D
  initializer: "weight" shape: [64, 128, 1, 1]  # 2D -> 4D (transposed)
}
```

### `RemoveAllTensorValueShapes`

#### Description

Remove all tensor shape information from value_info. Clears shape fields from all value_info entries in the graph, useful for models where shape inference is not needed or causes issues.

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RemoveAllTensorValueShapes"
        }
    ]
}
```

### `Non4DReshape`

#### Description

Convert 3D Reshape operations to 4D for DLA compatibility. Updates Reshape nodes with 3D target shapes to 4D by inserting 1 at the appropriate position (e.g., [-1, 512, 768] -> [1, -1, 512, 768]).

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "Non4DReshape"
        }
    ]
}
```

### `Non4DExpand`

#### Description

Convert 3D Expand operations to 4D for DLA compatibility. Updates Expand nodes with 3D shapes to 4D by inserting 1 at dimension 0 (e.g., [2, 3, 4] -> [1, 2, 3, 4]).

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "Non4DExpand"
        }
    ]
}
```

### `Non4DTranspose`

#### Description

Update Transpose permutation attributes for non-4D tensors. Adjusts perm attribute of Transpose nodes to handle 4D tensors:
- 2D: [T0, T1] -> [0, 1, T0 + 2, T1 + 2]
- 3D: [T0, T1, T2] -> [0, T0 + 1, T1 + 1, T2 + 1]

Ensures transpose operations work correctly when tensors are expanded to 4D.

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "Non4DTranspose"
        }
    ]
}
```

### `Non4DSlice`

#### Description

Transform Slice axes of non4D tensors. Updates Slice operations to work with 4D tensors:
- Changes axes from specific dimensions to [-1] (last dimension)
- Only processes nodes not already transformed
- Ensures slicing operations remain valid after tensor expansion

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "Non4DSlice"
        }
    ]
}
```

### `Non4DLpNorm`

#### Description

Transform LpNormalization axes of non4D tensors. Updates LpNormalization operations for 4D tensor compatibility:
- Changes axis attribute to -1 (last dimension)
- Ensures normalization occurs along the correct dimension after tensor expansion to 4D

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "Non4DLpNorm"
        }
    ]
}
```

### `Flatten`

#### Description

Replace Flatten operations with Reshape operations using shape [1, 1, 1, -1]. This maintains compatibility with DLA which may not support Flatten directly, while preserving the flattening behavior.

#### Example

Initial model graph:

```
graph {
  node {
    op_type: "Flatten"
    input: ["input"]
    output: ["flattened"]
    axis: 1
  }
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "Flatten"
        }
    ]
}
```

Transformed model graph:

```
graph {
  node {
    op_type: "Reshape"
    input: ["input", "reshape_axes"]
    output: ["flattened"]
    name: "flatten_reshape"
  }
  initializer: "reshape_axes" (value: [1, 1, 1, -1])
}
```

### `AddIntermediateTensorsToOutputs`

#### Description

Debug function to add intermediate tensors to outputs. Exposes intermediate tensor values as model outputs for debugging:
- Can specify specific tensors to add via intermediate_tensor_to_add list
- If not specified, adds all intermediate tensors from node outputs
- Useful for inspecting values at different stages of the graph

#### Configurations

- `intermediate_tensor_to_add`: List of intermediate tensor names to expose as outputs.

#### Example

Initial model graph:

```
graph {
  input: "input"
  node {
    op_type: "Conv"
    input: ["input", "weight"]
    output: ["conv1_output"]
  }
  node {
    op_type: "Relu"
    input: ["conv1_output"]
    output: ["relu1_output"]
  }
  node {
    op_type: "Conv"
    input: ["relu1_output", "weight2"]
    output: ["final_output"]
  }
  output: "final_output"
}
```

After applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "AddIntermediateTensorsToOutputs",
            "intermediate_tensor_to_add": ["conv1_output", "relu1_output"]
        }
    ]
}
```

Transformed model graph:

```
graph {
  input: "input"
  node {
    op_type: "Conv"
    input: ["input", "weight"]
    output: ["conv1_output"]
  }
  node {
    op_type: "Relu"
    input: ["conv1_output"]
    output: ["relu1_output"]
  }
  node {
    op_type: "Conv"
    input: ["relu1_output", "weight2"]
    output: ["final_output"]
  }
  output: "final_output"
  output: "conv1_output"    # Added for debugging
  output: "relu1_output"     # Added for debugging
}
```

### `ReshapeReduceSum`

#### Description

Transform Reshape-ReduceSum pattern to parallel Slice-ReduceSum-Concat for DLA. Splits a Reshape-ReduceSum operation into parallel paths to improve DLA performance:
- Replaces single Reshape-ReduceSum with two parallel Slice operations
- Each slice processes part of the data with ReduceSum
- Results are concatenated to produce the same output
- Enables better parallelization on DLA hardware

#### Example

Initial pattern:
```
    x, shape
        |
    Reshape axes
        |   /
    ReduceSum
        |
    reducesum_output
```

after applying:


```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "ReshapeReduceSum"
        }
    ]
}
```

Transformed pattern:
```
        x
    /        \
    Slice      Slice
    |           |
    ReduceSum   ReduceSum
        \       /
        Concat
        |
    reducesum_output
```


### `ReshapeClipReduceSum`

#### Description

Transform Reshape-Clip-ReduceSum pattern to parallel paths for DLA optimization. Similar to ReshapeReduceSum but includes Clip operation:
- Splits Reshape-Clip-ReduceSum into two parallel processing paths
- Each path: Slice -> Clip -> ReduceSum
- Maintains numerical equivalence while improving DLA parallelization
- Useful for quantized models where Clip enforces value ranges

#### Example

Initial pattern:
```
        (x)
        |
    Reshape
        |
    Clip
        |
    ReduceSum
        |
    (reducesum_output)
```

after applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "ReshapeClipReduceSum"
        }
    ]
}
```

Transformed pattern:
```
        (x)
    /        \
    Slice      Slice
    |           |
    Clip        Clip
    |           |
    ReduceSum   ReduceSum
        \\       /
        Concat
        |
    (reducesum_output)
```


### `ReduceMax`

#### Description

Add Reshape after ReduceMax operations for DLA compatibility. Modifies ReduceMax operations to ensure output shape compatibility:
- Adds a Reshape node after ReduceMax with shape [1,1,1,3600]
- Updates axes to [3] and keepdims to 1
- Ensures ReduceMax output has the expected 4D shape for DLA
- Hardcoded output shape may need adjustment for different models

#### Example

Initial pattern:
```
    data   axes   keepdims
        |   /     /
    ReduceMax
        |
    reducemax_output
```

after applying:

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "ReduceMax"
        }
    ]
}
```

Transformed pattern:
```
    data   axes   keepdims
        |   /     /
    ReduceMax
        |    reshape_shape
        |   /
    Reshape
        |
    reducemax_output
```

### `TieWordEmbeddings`

#### Description

Tie the weights of word embedding and output projection layers.
Two cases are supported:
  - Both are unquantized: lm head MatMul is replaced with a Gemm with transB set to True. input activation is reshaped to 2D and the output is reshaped back to original rank. For CPU and CUDA at least, reshape on activation is just a metadata change so there is no overhead. This option was chosen over adding a transpose node on the shared weight since ORT constant folds the transpose and duplicates the initializer during session init.
  - Both are quantized with MatMulNBits and GatherBlockQuantized. A reshape node is added on the MatMulNBits qweight. This only saves disk space but not device memory because ORT constant folds the reshape and duplicates the initializer.

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "TieWordEmbeddings"
        }
    ]
}
```


## NVIDIA ModelOpt Graph Surgeries

`NVModelOptGraphSurgery` provides access to graph-level transformations from [NVIDIA ModelOpt](https://github.com/NVIDIA/TensorRT-Model-Optimizer). These surgeries are designed for optimizing LLM and encoder-decoder ONNX models for deployment with ONNX Runtime and TensorRT.

Available surgery types:

| Surgery | Description |
|---------|-------------|
| `replace-gqa` | Replace standard multi-head attention with ORT's GroupQueryAttention (GQA) operator |
| `transpose-dq` | Transpose DequantizeLinear weights for column-major storage optimization |
| `add-cross-kv` | Add cross-attention KV cache outputs to Whisper encoder models |
| `convert-bf16` | Convert FP16 model initializers and I/O to BF16 |

Please refer to [NVModelOptGraphSurgery](../reference/pass.rst#nvmodelopt_graph_surgery) for more details about the pass and its config parameters.

### Replace Attention with GQA

Replaces the native multi-head attention subgraph (Q/K/V projections, RoPE, KV cache, scaled dot-product attention) with ORT's fused `GroupQueryAttention` operator. Supports models exported via Optimum or similar tools.

```json
{
    "type": "NVModelOptGraphSurgery",
    "surgery_type": "replace-gqa",
    "surgery_params": {
        "hf_model_id": "meta-llama/Llama-2-7b-hf",
        "max_seq_len": 4096,
        "io_dtype": "float16"
    }
}
```

Key `surgery_params`:

- `hf_model_id`: HuggingFace model ID (used to compute RoPE caches and read model config).
- `max_seq_len`: Maximum sequence length for the KV cache.
- `io_dtype`: I/O data type. Use `"float16"` or `"bfloat16"`. If `"bfloat16"` is specified and the model has FP16 initializers, they are automatically converted to BF16.

### Transpose DequantizeLinear Weights

Transposes quantized weight initializers feeding `DequantizeLinear` nodes and inserts a `Transpose` node before `MatMul`. This enables column-major weight storage for improved memory access patterns.

```json
{
    "type": "NVModelOptGraphSurgery",
    "surgery_type": "transpose-dq",
    "surgery_params": {}
}
```

### Add Cross-Attention KV to Encoder

Adds cross-attention key/value cache outputs to a Whisper encoder model, making it compatible with ONNX Runtime GenAI pipelines.

```json
{
    "type": "NVModelOptGraphSurgery",
    "surgery_type": "add-cross-kv",
    "surgery_params": {
        "hf_model_id": "openai/whisper-large-v3-turbo"
    }
}
```

### Convert FP16 to BF16

Standalone precision conversion from FP16 to BF16 for all model initializers and I/O tensors.

```json
{
    "type": "NVModelOptGraphSurgery",
    "surgery_type": "convert-bf16",
    "surgery_params": {}
}
```

### `RenameOutputDims`

#### Description

Renames a dimension in an output tensor's shape. Useful for restoring meaningful symbolic dimension names after graph transformations that may have changed them (e.g. after `OrtTransformersOptimization`).

#### Configurations

- `output_idx`: Index of the output tensor to modify.
- `dim_idx`: Index of the dimension within the output's shape.
- `dim_name`: New symbolic name for the dimension.

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RenameOutputDims",
            "output_idx": 0,
            "dim_idx": 0,
            "dim_name": "num_logical_patches"
        }
    ]
}
```

### `RenameInputDims`

#### Description

Renames or promotes a dimension in an input tensor's shape to a named symbolic dimension. Useful when `torch.export` specializes a batch-like input dimension to a concrete value but ONNX Runtime needs to accept a variable-length tensor at inference time. The target input can be specified by name (preferred) or by index.

#### Configurations

- `dim_idx`: Index of the dimension within the input's shape.
- `dim_name`: New symbolic name for the dimension.
- `input_name` *(optional)*: Name of the input tensor to modify.
- `input_idx` *(optional)*: Index of the input tensor to modify. Either `input_name` or `input_idx` must be provided.

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RenameInputDims",
            "input_name": "image_grid_thw",
            "dim_idx": 0,
            "dim_name": "num_images"
        }
    ]
}
```

### `RemoveMemcpy`

#### Description

Removes `MemcpyToHost` and `MemcpyFromHost` nodes that are inserted by ORT's `OrtTransformersOptimization` pass when it pre-partitions a graph for a GPU execution provider. These nodes represent explicit GPU↔CPU data copies for tensors whose consumers require CPU memory (e.g. shape arguments to `Reshape`, start/end for `Slice`, trip counts for `Loop`).

Removing them is safe because ORT's runtime `MemcpyTransformer` will re-insert only the truly necessary copies when the session is created. The runtime also has a `GetCpuPreferredNodes` heuristic that may keep entire shape-computation subgraphs on CPU, potentially avoiding some copies entirely.

The surgery processes both the main graph and all Loop/If subgraphs recursively. After removal the graph nodes are topologically re-sorted to satisfy the ONNX requirement that every input is produced before use.

#### Configurations

No parameters required.

#### Example

```json
{
    "type": "GraphSurgeries",
    "surgeries": [
        {
            "surgeon": "RemoveMemcpy"
        }
    ]
}
```


## ORT Performance Tuning

ONNX Runtime provides high performance across a range of hardware options through its Execution Providers interface for different execution
environments.
For each model running with each execution provider, there are settings that can be tuned (e.g. thread number, execution mode, etc) to
improve performance.
`OrtSessionParamsTuning` covers basic knobs that can be leveraged to find the best performance for your model and hardware.

### Example Configuration

```json
{
    "type": "OrtSessionParamsTuning",
    "data_config": "session_params_tuning_data_config",
    "batch_size": 1,
    "providers_list" : [
        [
            "CUDAExecutionProvider",
            {
                "device_id": 0,
                "arena_extend_strategy": "kNextPowerOfTwo",
                "gpu_mem_limit": 2147483648, // 2 * 1024 * 1024 * 1024,
                "cudnn_conv_algo_search": "EXHAUSTIVE",
                "do_copy_in_default_stream": true,
            },
        ],
        "CPUExecutionProvider",
    ],
    "enable_profiling": false
}
```

Check out [this file](https://github.com/microsoft/olive-recipes/blob/main/intel-bert-base-uncased-mrpc/aitk/user_script.py)
for an example implementation of `"user_script.py"` and `"calib_data_config/dataloader_config/type"`.

[1]: <https://onnxruntime.ai/docs/performance/quantization.html> "ONNX Runtime Quantization"
[2]: <https://onnxruntime.ai/docs/performance/quantization.html#dynamic-quantization> "Dynamic Quantization"
[3]: <https://onnxruntime.ai/docs/performance/quantization.html#static-quantization> "Static Quantization"
