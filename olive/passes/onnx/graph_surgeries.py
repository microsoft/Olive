# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
#
# Modifications Copyright(C) 2025 Advanced Micro Devices, Inc. All rights reserved.
#
from __future__ import annotations

import fnmatch
import inspect
import itertools
import logging
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import ml_dtypes
import numpy as np
import onnx
import onnxscript
from onnx import ModelProto
from onnx_ir.passes.common import (
    DeduplicateHashedInitializersPass,
    InlinePass,
    RemoveUnusedNodesPass,
    RemoveUnusedOpsetsPass,
    ShapeInferencePass,
    TopologicalSortPass,
)
from onnxscript import ir, rewriter
from onnxscript.rewriter import pattern

from olive.constants import MSFT_DOMAIN, AccuracyLevel, OpType
from olive.model.utils import resolve_onnx_path
from olive.passes import Pass
from olive.passes.onnx.common import get_external_data_config, ir_model_to_olive_model
from olive.passes.onnx.graph_surgery import ProtoSurgeon, RewriteRuleSurgeon, Surgeon
from olive.passes.pass_config import BasePassConfig, PassConfigParam

if TYPE_CHECKING:
    from collections.abc import Sequence

    from olive.hardware.accelerator import AcceleratorSpec
    from olive.model import ONNXModelHandler


logger = logging.getLogger(__name__)


# pylint: disable=W0621


def _unique_value_name(graph: ir.Graph, base_name: str) -> str:
    """Return ``base_name``, or a numerically suffixed variant, that no value in ``graph`` uses.

    ONNX values share a single namespace: initializers, graph inputs, graph outputs and node
    outputs all draw from it. Checking only one of those categories lets a newly created value
    collide with an existing one of another category and produce a non-SSA graph.
    """
    taken = set(graph.initializers)
    taken.update(value.name for value in graph.inputs if value.name)
    taken.update(value.name for value in graph.outputs if value.name)
    for node in graph:
        taken.update(output.name for output in node.outputs if output.name)

    if base_name not in taken:
        return base_name
    index = 1
    while f"{base_name}_{index}" in taken:
        index += 1
    return f"{base_name}_{index}"


# TODO(anyone): This is incorrect, remove or fix
class RenameInputs(Surgeon):
    def __init__(self, old_names: list[str], new_names: list[str]):
        self.old_names = old_names
        self.new_names = new_names

    def call_ir(self, model: ir.Model) -> ir.Model:
        replacement = dict(zip(self.old_names, self.new_names))
        for inp in model.graph.inputs:
            if inp.name in replacement:
                inp.name = replacement[inp.name]
        return model


# TODO(anyone): This is incorrect, remove or fix
class RenameOutputs(Surgeon):
    def __init__(self, old_names: list[str], new_names: list[str]):
        self.old_names = old_names
        self.new_names = new_names

    def call_ir(self, model: ir.Model) -> ir.Model:
        replacement = dict(zip(self.old_names, self.new_names))
        for output in model.graph.outputs:
            if output.name in replacement:
                output.name = replacement[output.name]
        return model


class InferShapes(Surgeon):
    def call_ir(self, model: ir.Model) -> ir.Model:
        return ShapeInferencePass()(model).model


class RemoveShapes(Surgeon):
    def call_ir(self, model: ir.Model) -> ir.Model:
        # value_info is emitted for intermediate values that carry a type/shape;
        # clearing those on non-output node results empties value_info in the main
        # graph and every subgraph. Preserve declared outputs of all graphs.
        preserved = set(model.graph.outputs)
        for node in model.graph.all_nodes():
            for attr in node.attributes.values():
                if attr.type == ir.AttributeType.GRAPH:
                    preserved.update(attr.value.outputs)
                elif attr.type == ir.AttributeType.GRAPHS:
                    for subgraph in attr.value:
                        preserved.update(subgraph.outputs)
        for node in model.graph.all_nodes():
            for value in node.outputs:
                if value not in preserved:
                    value.shape = None
                    value.type = None
        return model


class RemoveInitializerValueInfo(ProtoSurgeon):
    """Drop ``value_info`` entries that describe initializers.

    An initializer already carries its own element type and dims, so a matching
    ``value_info`` entry is redundant and can contradict it. onnxruntime's
    float16 converter walks every ``value_info`` with ``tensor(float)`` and
    rewrites it to ``tensor(float16)``, but it only converts the initializers
    that are actually consumed by float16 nodes. An initializer that keeps its
    float32 data while its ``value_info`` claims float16 makes
    ``onnx.shape_inference`` fail with ``Inferred elem type differs from
    existing elem type: (1) vs (10)``, which breaks quantization.

    Run before ``OnnxFloatToFloat16`` on models whose initializers have
    ``value_info`` entries.
    """

    def __call__(self, model: ModelProto):
        graphs = [model.graph]
        while graphs:
            graph = graphs.pop()
            for node in graph.node:
                for attr in node.attribute:
                    if attr.HasField("g"):
                        graphs.append(attr.g)
                    graphs.extend(attr.graphs)

            initializer_names = {initializer.name for initializer in graph.initializer}
            kept = [vi for vi in graph.value_info if vi.name not in initializer_names]
            if len(kept) != len(graph.value_info):
                del graph.value_info[:]
                graph.value_info.extend(kept)
        return model


class RemoveUnusedNodeOutputs(ProtoSurgeon):
    """Clear node outputs that nothing consumes.

    Contrib ops such as ``SkipSimplifiedLayerNormalization`` declare optional
    outputs (mean, inv_std_var) that onnxruntime does not compute unless they
    are used. Exporters still emit names for them. onnxruntime's static
    quantization calibrator instruments every tensor it finds, so it appends
    ``ReduceMin``/``ReduceMax`` on those never-produced names and fails with
    ``Missing Input: <name>``.

    Surgeries that pattern match on output count are affected too: they treat an
    output as absent only when its name is already blank, so a named but dead
    output stops them recognising the node. ``SimplifiedLayerNormToL2Norm`` is
    one, which is why this surgery is meant to run first.

    Unused outputs are replaced with the empty name, which is how ONNX marks an
    optional output as absent, so the positions of the outputs that are kept do
    not change. Only outputs the op schema declares Optional may be blanked:
    blanking a required output (``TopK``'s indices, say) leaves a graph the ONNX
    checker rejects, and a variadic op such as ``Split`` derives its partitioning
    from how many outputs it carries, so its arity must be preserved. Trailing
    blank outputs are then dropped under the same rule.

    Schemas are resolved against the opset the model actually imports, since an
    output's optionality can change between opset versions.

    Ops without a registered schema (contrib ops) are skipped unless listed in
    ``op_types``. Naming one there is an explicit opt in, so the permissive
    behaviour is kept for it: there is no schema to consult, and the caller is
    asserting that the op's unused outputs are safe to drop.
    """

    def __init__(self, op_types: list[str] | None = None):
        super().__init__()
        self.op_types = set(op_types) if op_types else None

    def __call__(self, model: ModelProto):
        graphs = []
        pending = [model.graph]
        while pending:
            graph = pending.pop()
            graphs.append(graph)
            for node in graph.node:
                for attr in node.attribute:
                    if attr.HasField("g"):
                        pending.append(attr.g)
                    pending.extend(attr.graphs)

        # subgraphs can reference values from an enclosing graph, so a name is
        # only unused when no graph anywhere in the model consumes it
        used = {name for graph in graphs for node in graph.node for name in node.input if name}
        used.update(o.name for graph in graphs for o in graph.output)

        opsets = {opset.domain: opset.version for opset in model.opset_import}

        for graph in graphs:
            for node in graph.node:
                if self.op_types is not None:
                    if node.op_type not in self.op_types:
                        continue
                elif self._get_schema(node, opsets) is None:
                    continue

                for index, name in enumerate(node.output):
                    if name and name not in used and self._is_optional_output(node, index, opsets):
                        node.output[index] = ""

                while node.output and not node.output[-1] and self._can_drop_output(node, len(node.output) - 1, opsets):
                    del node.output[-1]
        return model

    @staticmethod
    def _get_schema(node, opsets: dict[str, int]):
        """Return the schema for ``node`` as of the opset the model imports, or None if it has none.

        ``get_schema`` defaults to the newest known version, which can disagree with the model
        about whether a given output is Optional.
        """
        version = opsets.get(node.domain)
        try:
            if version is None:
                return onnx.defs.get_schema(node.op_type, domain=node.domain)
            return onnx.defs.get_schema(node.op_type, max_inclusive_version=version, domain=node.domain)
        except Exception:
            return None

    @classmethod
    def _is_optional_output(cls, node, index: int, opsets: dict[str, int]) -> bool:
        """Whether the output at ``index`` may be left unnamed.

        Required outputs must keep their names: the ONNX checker rejects an empty name in a
        position the schema marks Single. An index past the declared outputs belongs to a
        trailing variadic, which is likewise not safe to blank.
        """
        schema = cls._get_schema(node, opsets)
        if schema is None:
            # only reachable for an op the caller named in ``op_types``; see the class docstring
            return True
        if index >= len(schema.outputs):
            return False
        return schema.outputs[index].option == onnx.defs.OpSchema.FormalParameterOption.Optional

    @classmethod
    def _can_drop_output(cls, node, index: int, opsets: dict[str, int]) -> bool:
        """Whether the trailing output at ``index`` can be dropped without changing semantics.

        ``min_output`` on its own is not a safe bound. A variadic op such as ``Split`` derives
        its partitioning from how many outputs the node carries, so dropping an unused trailing
        one silently changes the values of the outputs that are kept. Only outputs the schema
        declares Optional may be removed.

        Ops with no registered schema are only reached when the caller named them in
        ``op_types``, so the previous permissive bound is kept for them.
        """
        if cls._get_schema(node, opsets) is None:
            # no registered schema; every op produces at least one real output
            return len(node.output) > 1
        return cls._is_optional_output(node, index, opsets)


class ConstantAttributesToTensor(ProtoSurgeon):
    """Rewrite Constant nodes so their data lives in the ``value`` attribute.

    The ONNX spec lets a Constant node carry its data in any one of ``value``,
    ``value_int``, ``value_ints``, ``value_float``, ``value_floats``,
    ``value_string``, ``value_strings`` or ``sparse_value``. Several consumers
    read only ``value`` and fail on the alternatives -- onnxruntime's symbolic
    shape inference raises ``AttributeError: 'NoneType' object has no attribute
    'HasField'``, which breaks quantization preprocessing and model splitting.

    Rewriting to the tensor spelling is value-preserving. ``sparse_value`` has
    no dense equivalent and is left untouched.
    """

    # attribute name -> (proto field holding the value, tensor dtype, is the value a list)
    _CONVERTIBLE: ClassVar[dict[str, tuple[str, int, bool]]] = {
        "value_int": ("i", onnx.TensorProto.INT64, False),
        "value_ints": ("ints", onnx.TensorProto.INT64, True),
        "value_float": ("f", onnx.TensorProto.FLOAT, False),
        "value_floats": ("floats", onnx.TensorProto.FLOAT, True),
        "value_string": ("s", onnx.TensorProto.STRING, False),
        "value_strings": ("strings", onnx.TensorProto.STRING, True),
    }

    @classmethod
    def _iter_graphs(cls, graph):
        yield graph
        for node in graph.node:
            for attr in node.attribute:
                if attr.HasField("g"):
                    yield from cls._iter_graphs(attr.g)
                for subgraph in attr.graphs:
                    yield from cls._iter_graphs(subgraph)

    def __call__(self, model: ModelProto) -> ModelProto:
        converted = 0
        for graph in self._iter_graphs(model.graph):
            for node in graph.node:
                if node.op_type != "Constant" or any(attr.name == "value" for attr in node.attribute):
                    continue
                converted += self._convert_node(node)
        if converted:
            logger.debug("Converted %d Constant node(s) to use the value attribute.", converted)
        return model

    def _convert_node(self, node) -> int:
        for attr in node.attribute:
            spec = self._CONVERTIBLE.get(attr.name)
            if spec is None:
                continue
            field, data_type, is_sequence = spec
            values = list(getattr(attr, field)) if is_sequence else [getattr(attr, field)]
            tensor = onnx.helper.make_tensor(
                name=node.output[0],
                data_type=data_type,
                dims=[len(values)] if is_sequence else [],
                vals=values,
            )
            del node.attribute[:]
            node.attribute.append(onnx.helper.make_attribute("value", tensor))
            return 1
        return 0


class RemoveInitializerFromInputs(Surgeon):
    def call_ir(self, model: ir.Model) -> ir.Model:
        while model.graph.inputs and (model.graph.inputs[-1].name in model.graph.initializers):
            # Initializers are always at the end of the input list
            model.graph.inputs.pop()
        return model


class RemoveUnusedInitializers(Surgeon):
    """Drop initializers that are unreachable from graph inputs/outputs."""

    def call_ir(self, model: ir.Model) -> ir.Model:
        used_names: set[str] = set()
        for value in list(model.graph.inputs) + list(model.graph.outputs):
            if value is not None and value.name:
                used_names.add(value.name)
        for node in model.graph.all_nodes():
            for inp in node.inputs:
                if inp is not None and inp.name:
                    used_names.add(inp.name)
        for name in list(model.graph.initializers):
            if name not in used_names:
                del model.graph.initializers[name]
        return model


class ReorderInputs(Surgeon):
    """Reorder the inputs of the model according to the given permutation."""

    def __init__(self, permutation: Sequence[int]):
        self.permutation = permutation

    def call_ir(self, model: ir.Model) -> ir.Model:
        inputs = list(model.graph.inputs)
        num_inputs = len(inputs)

        if sorted(self.permutation) != list(range(num_inputs)):
            raise ValueError("Invalid permutation: permutation must be a rearrangement of input indices.")

        reordered_inputs = [inputs[idx] for idx in self.permutation]
        model.graph.inputs.clear()
        model.graph.inputs.extend(reordered_inputs)

        return model


class ReplaceErfWithTanh(RewriteRuleSurgeon):
    """Replace ``Erf(x)`` with ``Tanh(x * 605/503)``.

    ``605/503`` is the standard rational approximation that lets ``tanh`` stand in
    for ``erf``. The scale is emitted as an initializer of the input's
    floating-point dtype; non-floating-point inputs are left unchanged.
    """

    # ir.DataType -> numpy dtype for the emitted scale initializer.
    _DTYPE_MAP: ClassVar[dict] = {
        ir.DataType.FLOAT: np.float32,
        ir.DataType.FLOAT16: np.float16,
        ir.DataType.DOUBLE: np.float64,
        ir.DataType.BFLOAT16: ml_dtypes.bfloat16,
    }

    def rules(self) -> pattern.RewriteRuleSet:
        # Unique per-match initializer names (one scale per replaced Erf).
        counter = itertools.count()

        def _pattern(op, x):
            return op.Erf(x)

        def _condition(context, x) -> bool:
            return x.dtype in self._DTYPE_MAP

        def _replacement(op, x):
            scale = op.initializer(
                ir.tensor(
                    np.array(605 / 503, dtype=self._DTYPE_MAP[x.dtype]),
                    name=f"erf_tanh_scale_{next(counter)}",
                )
            )
            return op.Tanh(op.Mul(x, scale))

        return pattern.RewriteRuleSet([pattern.RewriteRule(_pattern, _replacement, _condition)])


class ZeroOutInput(Surgeon):
    def __init__(self, node_name, input_idx):
        self.node_name = node_name
        self.input_idx = input_idx

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph
        node = next((n for n in graph if n.name == self.node_name), None)
        if node is None:
            logger.warning("Node %s not found in the model.", self.node_name)
            return model

        target = node.inputs[self.input_idx]
        if target is None or target.shape is None or target.dtype is None:
            logger.warning("Cannot determine shape and type for input %d of node '%s'.", self.input_idx, self.node_name)
            return model

        # Concrete zero tensor matching the input's type; dynamic dims default to 1.
        dims = [int(d) if isinstance(d, int) else 1 for d in target.shape]
        zeros = np.zeros(dims, dtype=target.dtype.numpy())

        zero_node = ir.Node(
            "",
            "Constant",
            inputs=[],
            attributes=[ir.AttrTensor("value", ir.tensor(zeros))],
            num_outputs=1,
            name=f"{self.node_name}_zero",
        )
        zero_node.outputs[0].name = f"{self.node_name}_zero_output_0"
        graph.append(zero_node)
        node.replace_input_with(self.input_idx, zero_node.outputs[0])
        return model


class ReplaceTensorsWithConstants(Surgeon):
    """Replace main-graph tensor outputs with constants.

    ``replacements`` maps tensor names to objects containing an ONNX dtype name and
    a scalar or nested-list value. The value determines the constant's shape. For example::

        {"depth": {"dtype": "INT64", "value": 280},
         "bias": {"dtype": "FLOAT", "value": [1.0, 2.0]}}

    The dtype must match the target tensor, and concrete target dimensions must
    match the value's shape. Numeric and boolean dtypes are supported, but not STRING.
    """

    def __init__(self, replacements: dict[str, dict[str, Any]]):
        """Check replacement names and store the specs for validation when applied."""
        if (
            not isinstance(replacements, dict)
            or not replacements
            or any(not isinstance(name, str) or not name for name in replacements)
        ):
            raise ValueError("replacements must be a non-empty map of tensor names to dtype/value objects.")
        self.replacements = replacements

    def _find_targets(self, graph: ir.Graph) -> dict[str, tuple[ir.Node, ir.Value]]:
        matches: dict[str, list[tuple[ir.Node, ir.Value]]] = {name: [] for name in self.replacements}
        for node in graph:
            for output in node.outputs:
                if output.name in matches:
                    matches[output.name].append((node, output))

        targets = {}
        for name, found in matches.items():
            if len(found) != 1:
                raise ValueError(f"Expected exactly one node output named '{name}' in the main graph.")
            node, output = found[0]
            targets[name] = node, output
        return targets

    @staticmethod
    def _validate_scalar(name: str, item: Any, dtype: ir.DataType) -> None:
        if dtype == ir.DataType.BOOL:
            if not isinstance(item, bool):
                raise ValueError(f"Tensor '{name}' requires boolean values.")
        elif dtype.is_integer():
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(f"Tensor '{name}' requires integer values.")
            if not dtype.min <= item <= dtype.max:
                raise ValueError(f"Tensor '{name}' has an integer outside the {dtype} range.")
        elif isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"Tensor '{name}' requires numeric values.")
        else:
            try:
                if not math.isfinite(float(item)):
                    raise ValueError(f"Tensor '{name}' requires finite values.")
            except OverflowError as e:
                raise ValueError(f"Tensor '{name}' has a value outside the {dtype} range.") from e
            if dtype.is_floating_point():
                minimum, maximum = float(dtype.min), float(dtype.max)
            elif np.issubdtype(dtype.numpy(), np.complexfloating):
                limits = np.finfo(dtype.numpy())
                minimum, maximum = float(limits.min), float(limits.max)
            else:
                raise ValueError(f"Tensor '{name}' cannot be represented as {dtype}.")
            if not minimum <= item <= maximum:
                raise ValueError(f"Tensor '{name}' has a value outside the {dtype} range.")

    @classmethod
    def _make_constant(cls, name: str, replacement: dict[str, Any], output: ir.Value) -> ir.Tensor:
        """Validate a replacement against its target and create the constant tensor."""
        if not isinstance(replacement, dict) or set(replacement) != {"dtype", "value"}:
            raise ValueError(f"Tensor '{name}' requires a dtype and value.")
        dtype_name, value = replacement["dtype"], replacement["value"]
        if not isinstance(dtype_name, str):
            raise ValueError(f"Tensor '{name}' requires an ONNX dtype name.")
        try:
            dtype = ir.DataType[dtype_name.upper()]
        except KeyError as e:
            raise ValueError(f"Tensor '{name}' has unknown ONNX dtype '{dtype_name}'.") from e
        if dtype in (ir.DataType.STRING, ir.DataType.UNDEFINED):
            raise ValueError(f"Tensor '{name}' has unsupported dtype {dtype}.")
        if output.dtype is None:
            raise ValueError(f"Tensor '{name}' must have a resolved dtype.")
        if dtype != output.dtype:
            raise ValueError(f"Tensor '{name}' has dtype {output.dtype}, expected {dtype}.")

        try:
            original = np.asarray(value, dtype=object)
        except (TypeError, ValueError) as e:
            raise ValueError(f"Tensor '{name}' cannot be represented as {dtype}.") from e
        for item in original.flat:
            if isinstance(item, list):
                raise ValueError(f"Tensor '{name}' cannot be represented as {dtype}.")
            cls._validate_scalar(name, item, dtype)

        try:
            with np.errstate(over="raise", invalid="raise"):
                array = np.asarray(value, dtype=dtype.numpy())
        except (TypeError, ValueError, OverflowError, FloatingPointError) as e:
            raise ValueError(f"Tensor '{name}' cannot be represented as {dtype}.") from e
        if output.shape is not None and (
            len(array.shape) != len(output.shape)
            or any(isinstance(dim, int) and dim != actual for dim, actual in zip(output.shape, array.shape))
        ):
            raise ValueError(f"Tensor '{name}' has shape {array.shape}, expected {tuple(output.shape)}.")
        if dtype.is_integer() and any(int(actual) != expected for actual, expected in zip(array.flat, original.flat)):
            raise ValueError(f"Tensor '{name}' has an integer outside the {dtype} range.")
        if (dtype.is_floating_point() or np.issubdtype(array.dtype, np.complexfloating)) and not np.isfinite(
            array
        ).all():
            raise ValueError(f"Tensor '{name}' has a value outside the {dtype} range.")
        try:
            tensor = ir.tensor(array)
        except (TypeError, ValueError, OverflowError) as e:
            raise ValueError(f"Tensor '{name}' cannot be represented as {dtype}.") from e
        if tensor.dtype != dtype:
            raise ValueError(f"Tensor '{name}' cannot be represented as {dtype}.")
        return tensor

    def call_ir(self, model: ir.Model) -> ir.Model:
        targets = self._find_targets(model.graph)
        if any(output.dtype is None for _, output in targets.values()):
            model = ShapeInferencePass()(model).model
            targets = self._find_targets(model.graph)

        constants = [
            (node, output, self._make_constant(name, self.replacements[name], output))
            for name, (node, output) in targets.items()
        ]
        for node, output, tensor in constants:
            constant = ir.Node("", "Constant", inputs=[], attributes=[ir.AttrTensor("value", tensor)], num_outputs=1)
            constant.outputs[0].dtype = tensor.dtype
            constant.outputs[0].shape = ir.Shape(tensor.shape)
            model.graph.insert_before(node, constant)
            output.replace_all_uses_with(constant.outputs[0], replace_graph_outputs=True)
            name = output.name
            output.name = _unique_value_name(model.graph, f"{name}_unused")
            constant.outputs[0].name = name

        RemoveUnusedNodesPass()(model)
        return model


class RemoveInputs(Surgeon):
    def __init__(self, names):
        self.names = names

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph
        names = set(self.names)

        # Drop the matching graph inputs.
        for graph_input in list(graph.inputs):
            if graph_input.name in names:
                graph.inputs.remove(graph_input)

        # Drop references to the removed inputs from each node; remove nodes that
        # end up with no inputs (matching the original behavior).
        for node in list(graph):
            kept = [inp for inp in node.inputs if inp is None or inp.name not in names]
            if len(kept) == len(node.inputs):
                continue
            if not kept:
                graph.remove(node, safe=True)
            else:
                for idx, value in enumerate(kept):
                    node.replace_input_with(idx, value)
                node.resize_inputs(len(kept))
        return model


class CastOutputs(Surgeon):
    """Cast graph outputs to a different element type.

    Appends a Cast on each named output instead of converting the whole model, so
    a model whose weights live in external data is rewritten without rereading or
    rewriting those weights.
    """

    def __init__(self, names: Sequence[str], to: str):
        self.names = set(names)
        self.to = to

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph
        target = ir.DataType[self.to.upper()]

        graph_input_names = {value.name for value in graph.inputs if value.name}

        for idx, output in enumerate(list(graph.outputs)):
            if output.name not in self.names or output.dtype == target:
                continue

            source_name = output.name
            if source_name in graph_input_names:
                # renaming the IR value would silently rename the graph input as well, which
                # would change the model's interface rather than just its output type
                raise ValueError(
                    f"Cannot cast graph output '{source_name}': it is also a graph input."
                    " Insert an Identity node so the output has its own value before casting it."
                )

            # The producer keeps emitting the original type under a suffixed name;
            # the graph output name is reused for the Cast result so consumers of
            # this model see no interface change.
            base_name = f"{source_name}_{(output.dtype.name if output.dtype else 'src').lower()}"
            source_value_name = _unique_value_name(graph, base_name)
            output.name = source_value_name

            cast_node = ir.Node(
                "",
                "Cast",
                inputs=[output],
                attributes=[ir.AttrInt64("to", target.value)],
                num_outputs=1,
                name=f"Cast_{source_name}_{self.to}",
            )
            cast_output = cast_node.outputs[0]
            cast_output.name = source_name
            cast_output.dtype = target
            cast_output.shape = output.shape
            graph.append(cast_node)
            graph.outputs[idx] = cast_output
            logger.debug("Cast graph output %s to %s.", source_name, self.to)

        return model


class ExposeOutputs(Surgeon):
    def __init__(self, names: Sequence[str]):
        self.names = set(names)

    def call_ir(self, model: ir.Model) -> ir.Model:
        for node in model.graph:
            if node.name in self.names:
                model.graph.outputs.append(node.outputs[0])
        return model


class ExposeQuantizedOutput(Surgeon):
    def __init__(self, output_name):
        self.output_name = output_name

    def _make_name(self, name):
        return f"{self.output_name}_exposed_{name}"

    def _remove_output(self, graph: ir.Graph) -> int:
        for idx, output in enumerate(graph.outputs):
            if output.name == self.output_name:
                graph.outputs.pop(idx)
                return idx
        raise ValueError(f"Output '{self.output_name}' not found in model outputs.")

    def _remove_node(self, graph: ir.Graph, target: ir.Node) -> int:
        for idx, node in enumerate(graph):
            if node is target:
                graph.remove(node, safe=True)
                return idx
        raise ValueError(f"Node '{target.name}' not found in model nodes.")

    def _add_output_identity(self, graph: ir.Graph, name: str, array: np.ndarray, dtype: ir.DataType):
        initializer_name = f"{name}_value"
        initializer = ir.val(
            initializer_name,
            type=ir.TensorType(dtype),
            shape=ir.Shape(array.shape),
            const_value=ir.tensor(array, name=initializer_name),
        )
        graph.initializers[initializer_name] = initializer
        node = ir.Node("", "Identity", inputs=[initializer], num_outputs=1, name=name)
        node.outputs[0].name = f"{name}_output"
        node.outputs[0].type = ir.TensorType(dtype)
        node.outputs[0].shape = ir.Shape(array.shape)
        graph.append(node)
        graph.outputs.append(node.outputs[0])

    def _add_scale(self, graph: ir.Graph, scale_value):
        scale_array = np.array([scale_value], dtype=np.float32)
        self._add_output_identity(graph, self._make_name("scale"), scale_array, ir.DataType.FLOAT)

    def _add_zero_point(self, graph: ir.Graph, zero_point_value, dtype: ir.DataType):
        zero_point_array = np.array([zero_point_value], dtype=dtype.numpy())
        self._add_output_identity(graph, self._make_name("zero_point"), zero_point_array, dtype)

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph
        output_idx = self._remove_output(graph)

        dequantized_node = next(
            (node for node in graph for output in node.outputs if output.name == self.output_name), None
        )
        if dequantized_node is None:
            raise ValueError(f"Dequantized node producing output '{self.output_name}' not found.")

        quantized_tensor = dequantized_node.inputs[0]
        _ = self._remove_node(graph, dequantized_node)

        quantized_node = quantized_tensor.producer() if quantized_tensor is not None else None
        if quantized_node is None:
            tensor_name = quantized_tensor.name if quantized_tensor is not None else ""
            raise ValueError(f"Quantized node producing tensor '{tensor_name}' not found.")

        quantized_tensor.type = ir.TensorType(ir.DataType.UINT8)
        quantized_tensor.shape = ir.Shape([])
        graph.outputs.insert(output_idx, quantized_tensor)

        scale_initializer = quantized_node.inputs[1] if len(quantized_node.inputs) > 1 else None
        if scale_initializer is None or scale_initializer.name not in graph.initializers:
            raise ValueError("Scale initializer for the quantized node was not found.")
        scale_value = scale_initializer.const_value.numpy()[0]
        self._add_scale(graph, scale_value)

        zero_point_initializer = quantized_node.inputs[2] if len(quantized_node.inputs) > 2 else None
        if zero_point_initializer is None or zero_point_initializer.name not in graph.initializers:
            raise ValueError("Zero point initializer for the quantized node was not found.")
        zero_point_value = zero_point_initializer.const_value.numpy()[0]
        self._add_zero_point(graph, zero_point_value, zero_point_initializer.dtype)
        return model


class DecomposeQuickGelu(Surgeon):
    """Lower QuickGelu operator to standard ONNX operators.

    QuickGelu pattern:
    [Input] --> QuickGelu --> [Output]

    Replaced with:
    [Input] --> Mul --> Sigmoid --> Mul --> [Output]
                 |                    ^
                 |                    |
                 +--------------------+

    Where the first Mul multiplies by alpha (default 1.702).
    QuickGelu(x) = x * sigmoid(alpha * x)
    """

    ALPHA = 1.702  # QuickGelu default alpha

    def __init__(self):
        super().__init__()
        self._rule = pattern.RewriteRule(
            self._target_pattern,
            self._replacement_pattern,
        )

    def _target_pattern(self, op, x):
        return op.QuickGelu(x, _domain=MSFT_DOMAIN)

    def _replacement_pattern(self, op, x):
        # Create alpha constant
        x_dtype = x.dtype if x.dtype is not None else ir.DataType.FLOAT
        alpha = op.Constant(value=ir.tensor(self.ALPHA, dtype=x_dtype))

        # Compute: x * sigmoid(alpha * x)
        alpha_x = op.Mul(alpha, x)
        sigmoid_alpha_x = op.Sigmoid(alpha_x)
        return op.Mul(x, sigmoid_alpha_x)

    def call_ir(self, model: ir.Model) -> ir.Model:
        modified_model = rewriter.rewrite(model, pattern_rewrite_rules=[self._rule])
        logger.debug("Applied QuickGelu to Mul->Sigmoid->Mul rewrite rule")
        return modified_model


class DecomposeRotaryEmbedding(Surgeon):
    """Lower RotaryEmbedding operator to standard ONNX operators (RoPE).

    RotaryEmbedding pattern:
    [Input] --> RotaryEmbedding --> [Output]
                     ^    ^
                     |    |
          [position_ids] [cos_cache, sin_cache]

    Replaced with:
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
    [Input] --> (Scale) --> Split ----+-----------------------------+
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

    """

    def __init__(self):
        super().__init__()
        self._rule = pattern.RewriteRule(
            self._target_pattern,
            self._replacement_pattern,
        )

    def _target_pattern(self, op, x, position_ids, cos_cache, sin_cache):
        return op.RotaryEmbedding(
            x, position_ids, cos_cache, sin_cache, _domain=MSFT_DOMAIN, _outputs=["rotaryembedding_out"]
        )

    def _replacement_pattern(self, op, x, position_ids, cos_cache, sin_cache, rotaryembedding_out: ir.Value):
        node = rotaryembedding_out.producer()
        # attrs with defaults
        interleaved = node.attributes.get_int("interleaved", 0)
        num_heads = node.attributes.get_int("num_heads", 0)
        rotary_embedding_dim = node.attributes.get_int("rotary_embedding_dim", 0)
        scale = node.attributes.get_float("scale", 1.0)

        # constants (all 1D)
        minus_one_1d = op.Constant(value=ir.tensor([-1], dtype=ir.DataType.INT64))  # shape [1]
        zero_1d = op.Constant(value=ir.tensor([0], dtype=ir.DataType.INT64))
        one_1d = op.Constant(value=ir.tensor([1], dtype=ir.DataType.INT64))
        two_1d = op.Constant(value=ir.tensor([2], dtype=ir.DataType.INT64))

        # 1) gather cos/sin by position_ids
        pos_flat = op.Reshape(position_ids, minus_one_1d)
        cos_g = op.Gather(cos_cache, pos_flat, axis=0)
        sin_g = op.Gather(sin_cache, pos_flat, axis=0)

        # 2) apply scale if needed
        scaled = x
        if scale != 1.0:
            scale_t = op.Constant(value=ir.tensor(scale, dtype=ir.DataType.FLOAT))
            scaled = op.Mul(x, scale_t)

        # 3) compute reshape dims for cos/sin
        shape = op.Shape(scaled)  # [batch, seq, ...]
        batch_dim = op.Gather(shape, zero_1d, axis=0)
        if num_heads > 0:
            num_heads_dim = op.Gather(shape, one_1d, axis=0)
            seq_dim = op.Gather(shape, op.Constant(value=ir.tensor([2], dtype=ir.DataType.INT64)), axis=0)
        else:
            seq_dim = op.Gather(shape, one_1d, axis=0)

        # compute coverage dim
        if rotary_embedding_dim > 0:
            if interleaved:
                cov_dim = op.Constant(value=ir.tensor([rotary_embedding_dim], dtype=ir.DataType.INT64))
            else:
                cov_dim = op.Constant(value=ir.tensor([rotary_embedding_dim // 2], dtype=ir.DataType.INT64))
        else:
            last = op.Gather(shape, minus_one_1d, axis=0)
            cov_dim = op.Div(last, two_1d)  # still 1D

        # build reshape shape (1D of length 4 or 3)
        if num_heads > 0:
            reshape_dims = op.Concat(batch_dim, num_heads_dim, seq_dim, cov_dim, axis=0)
        else:
            reshape_dims = op.Concat(batch_dim, seq_dim, cov_dim, axis=0)

        cos_r = op.Reshape(cos_g, reshape_dims)
        sin_r = op.Reshape(sin_g, reshape_dims)

        # 4) split real/imag
        last_size = op.Gather(op.Shape(scaled), minus_one_1d, axis=0)  # [hidden_size]
        half_size = op.Div(last_size, two_1d)  # [hidden_size/2]
        axes_1d = minus_one_1d  # [-1] slice on last axis

        if interleaved:
            # produce scalars for Range
            zero_s = op.Squeeze(zero_1d, zero_1d)
            two_s = op.Squeeze(two_1d, zero_1d)
            last_s = op.Squeeze(last_size, zero_1d)
            idx_r = op.Range(zero_s, last_s, two_s)
            one_s = op.Squeeze(one_1d, zero_1d)
            idx_i = op.Range(one_s, last_s, two_s)
            in_r = op.Gather(scaled, idx_r, axis=-1)
            in_i = op.Gather(scaled, idx_i, axis=-1)
        else:
            # both starts/ends/axes are 1D
            in_r = op.Slice(scaled, zero_1d, half_size, axes_1d)
            in_i = op.Slice(scaled, half_size, last_size, axes_1d)

        # 5) apply RoPE
        real_cos = op.Mul(in_r, cos_r)
        imag_sin = op.Mul(in_i, sin_r)
        out_r = op.Sub(real_cos, imag_sin)
        real_sin = op.Mul(in_r, sin_r)
        imag_cos = op.Mul(in_i, cos_r)
        out_i = op.Add(real_sin, imag_cos)

        # 6) stitch back
        if interleaved:
            stacked_r = op.Unsqueeze(out_r, minus_one_1d)
            stacked_i = op.Unsqueeze(out_i, minus_one_1d)
            concat_ri = op.Concat(stacked_r, stacked_i, axis=-1)
            final = op.Reshape(concat_ri, op.Shape(x))
        else:
            final = op.Concat(out_r, out_i, axis=-1)

        return final

    def call_ir(self, model: ir.Model) -> ir.Model:
        mod = rewriter.rewrite(model, pattern_rewrite_rules=[self._rule])
        logger.debug("Applied RotaryEmbedding lowering rewrite rule")
        return mod


class RMSNormToL2Norm(Surgeon):
    """Replace RMSNorm subgraph with L2Norm subgraph.

    RMSNorm pattern:
        +-----------------------------------------------+
        |                                               |
        |                                               v
    [Root] --> Pow --> ReduceMean --> Add --> Sqrt --> Div --> Mul
              (y=2)     (axis=-1)   (B=E-6)

    Also handles the case where [Root] is multiplied with rsqrt leading to Div -> Mul
    instead of dividing by sqrt.

    L2Norm pattern:
    [Root] --> LpNormalization --> Mul
                (p=2, axis=-1)

    The weight of the Mul node is multiplied by sqrt(N) where N is equal to the reduced axis size.
    If the weight is all 1s, it is replaced with a 1D array of sqrt(N).
    """

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph
        modified = 0
        removed_nodes = set()
        replaced_initializers = set()
        for node in list(graph):
            if node in removed_nodes or node.op_type != "Pow":
                continue

            rmsnorm_nodes = self.get_rmsnorm_nodes(node, graph)
            if not rmsnorm_nodes:
                continue

            # name for the new L2Norm node
            l2norm_node_name = ProtoSurgeon.create_new_name(node.name, "Pow", "L2Norm")
            l2norm_node_output_name = f"{l2norm_node_name}_output_0"

            # create L2Norm node
            l2norm_node = ir.Node(
                "",
                "LpNormalization",
                inputs=[node.inputs[0]],
                attributes=[ir.AttrInt64("axis", -1), ir.AttrInt64("p", 2)],
                num_outputs=1,
                name=l2norm_node_name,
            )
            l2norm_node.outputs[0].name = l2norm_node_output_name

            # Muliply weight by sqrt(N)
            final_node_name = rmsnorm_nodes[-1]
            final_node_children = self.get_consumers(final_node_name.outputs[0], graph)
            if len(final_node_children) != 1 or final_node_children[0].op_type not in ["Cast", "Mul"]:
                logger.debug("RMSNorm Pattern does not end with Cast or Mul. Found %s", final_node_children)
                continue
            final_node_output = final_node_name.outputs[0]
            l2norm_node.outputs[0].shape = final_node_output.shape
            l2norm_node.outputs[0].type = final_node_output.type

            # Get the weight Mul node
            if final_node_children[0].op_type == "Mul":
                rmsnorm_mul_node_name = final_node_children[0]
            else:
                cast_node_children = self.get_consumers(final_node_children[0].outputs[0], graph)
                if len(cast_node_children) != 1 or cast_node_children[0].op_type != "Mul":
                    logger.debug("RMSNorm Pattern does not end with Cast -> Mul. Found %s", cast_node_children)
                    continue
                rmsnorm_mul_node_name = cast_node_children[0]

            # Get the weight Mul node inputs
            rmsnorm_weight = None
            for input_value in rmsnorm_mul_node_name.inputs:
                if input_value is not None and input_value.name in graph.initializers:
                    rmsnorm_weight = input_value
                    break
            if rmsnorm_weight is None:
                logger.debug("RMSNorm Mul node does not have initializer input")
                continue

            # update weight and replace initializer
            if rmsnorm_weight.name not in replaced_initializers:
                # rotated models have all 1s and might share initializer
                # don't want to multiply by sqrt(N) multiple times even though it is fine in all 1s case
                rmsnorm_weight_array = rmsnorm_weight.const_value.numpy()
                sqrt_n = np.sqrt(rmsnorm_weight_array.shape[-1]).astype(rmsnorm_weight_array.dtype)
                if np.all(rmsnorm_weight_array == 1):
                    # this is possible in a quarot/spinquant rotated model
                    # Multiplying by 1D is probably faster
                    rmsnorm_weight_array = np.array([1], dtype=rmsnorm_weight_array.dtype)
                rmsnorm_weight_array = sqrt_n * rmsnorm_weight_array

                rmsnorm_weight.const_value = ir.tensor(rmsnorm_weight_array, name=rmsnorm_weight.name)
                replaced_initializers.add(rmsnorm_weight.name)

            # add and replace nodes
            graph.append(l2norm_node)
            final_node_children[0].replace_input_with(
                final_node_children[0].inputs.index(final_node_output), l2norm_node.outputs[0]
            )
            for rms_node_name in rmsnorm_nodes[::-1]:
                graph.remove(rms_node_name)
                removed_nodes.add(rms_node_name)

            modified += 1

        if modified > 0:
            self.remove_unused_constants(graph)
            TopologicalSortPass()(model)
            logger.debug("Replaced %d RMSNorm nodes with L2Norm nodes", modified)

        return model

    @staticmethod
    def get_consumers(value: ir.Value, graph: ir.Graph) -> list[ir.Node]:
        return [node for node in graph if value in node.inputs]

    @classmethod
    def remove_unused_constants(cls, graph: ir.Graph):
        graph_outputs = set(graph.outputs)
        for node in list(graph):
            if node.op_type == "Constant" and all(
                not cls.get_consumers(output, graph) and output not in graph_outputs for output in node.outputs
            ):
                graph.remove(node)

    @classmethod
    def get_rmsnorm_nodes(cls, pow_node: ir.Node, graph: ir.Graph) -> list[ir.Node] | None:
        # Two possible patterns:
        # x / sqrt(mean(x^2) + epsilon): Pow -> ReduceMean -> Add -> Sqrt -> Div
        # x * 1 / sqrt(mean(x^2) + epsilon): Pow -> ReduceMean -> Add -> Sqrt -> Div -> Mul
        pattern = ["Pow", "ReduceMean", "Add", "Sqrt", "Div", "Mul"]
        pow_node_input = pow_node.inputs[0]
        current_node = pow_node
        rmsnorm_nodes = [current_node]
        for op_type in pattern[1:]:
            child_nodes = cls.get_consumers(current_node.outputs[0], graph)
            if len(child_nodes) != 1 or child_nodes[0].op_type != op_type:
                return []
            current_node = child_nodes[0]
            rmsnorm_nodes.append(current_node)
            if pow_node_input in current_node.inputs:
                # this can happen either at Div or Mul
                # early stopping if it is Div
                break

        return rmsnorm_nodes if len(rmsnorm_nodes) >= (len(pattern) - 1) else []


class SimplifiedLayerNormToRMSNorm(Surgeon):
    """Replace SimplifiedLayerNormalization or SkipSimplifiedLayerNormalization with an RMSNorm subgraph built from elementwise ops.

        RMS(x) = sqrt(mean(x^2, axis=-1, keepdims=1) + eps)
        y      = (x / RMS(x)) * gamma

    For SkipSimplifiedLayerNormalization, we first do:
        s = input + skip
    and use 's' as x for RMSNorm. If the original node exposes a second output
    (residual sum), we rewire its consumers to 's' to preserve graph behavior.

    IMPORTANT: ReduceMean schema change across opsets:
      - opset < 18: axes is an ATTRIBUTE
      - opset >=18: axes is an INPUT tensor (int64), keepdims remains an attribute.
    """

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph
        use_axes_input_for_reduce_mean = graph.opset_imports.get("", 13) >= 18
        modified = 0

        for node in list(graph):
            op_type = node.op_type
            if op_type not in {"SimplifiedLayerNormalization", "SkipSimplifiedLayerNormalization"}:
                continue

            inputs = list(node.inputs)
            outputs = [output for output in node.outputs if output.name]

            if op_type == "SkipSimplifiedLayerNormalization":
                # Expect inputs: [input, skip, gamma]
                if len(inputs) != 3:
                    continue
                root1, root2, gamma = inputs

                # Add(input, skip) => skip_add_out
                skip_add_name = ProtoSurgeon.create_new_name(node.name, op_type, "Add")
                skip_add_out = f"{skip_add_name}_out"
                skip_add_node = ir.Node(
                    "",
                    "Add",
                    inputs=[root1, root2],
                    num_outputs=1,
                    name=skip_add_name,
                )
                skip_add_node.outputs[0].name = skip_add_out
                graph.append(skip_add_node)

                ln_input = skip_add_node.outputs[0]
            else:
                # SimplifiedLayerNormalization: inputs = [x, gamma]
                if len(inputs) != 2:
                    continue
                ln_input, gamma = inputs

            # The original primary output (normalized tensor)
            ln_output = outputs[0]

            ln_np_dtype = inputs[0].dtype.numpy() if inputs[0].dtype is not None else np.float32

            pow_name = ProtoSurgeon.create_new_name(node.name, op_type, "Pow")
            pow_out = f"{pow_name}_out"
            pow_const = self.add_initializer(graph, f"{pow_name}_const", np.array([2.0], dtype=ln_np_dtype))
            pow_node = ir.Node(
                "",
                "Pow",
                inputs=[ln_input, pow_const],
                num_outputs=1,
                name=pow_name,
            )
            pow_node.outputs[0].name = pow_out
            graph.append(pow_node)

            mean_name = ProtoSurgeon.create_new_name(node.name, op_type, "ReduceMean")
            mean_out = f"{mean_name}_out"

            if use_axes_input_for_reduce_mean:
                axes_init = self.add_initializer(graph, f"{mean_name}_axes", np.array([-1], dtype=np.int64))
                mean_node = ir.Node(
                    "",
                    "ReduceMean",
                    inputs=[pow_node.outputs[0], axes_init],
                    attributes=[ir.AttrInt64("keepdims", 1)],
                    num_outputs=1,
                    name=mean_name,
                )
            else:
                # Older schema: axes is an attribute
                mean_node = ir.Node(
                    "",
                    "ReduceMean",
                    inputs=[pow_node.outputs[0]],
                    attributes=[ir.AttrInt64s("axes", [-1]), ir.AttrInt64("keepdims", 1)],
                    num_outputs=1,
                    name=mean_name,
                )
            mean_node.outputs[0].name = mean_out
            graph.append(mean_node)

            eps_value = 1e-06
            add_eps_name = ProtoSurgeon.create_new_name(node.name, op_type, "AddEps")
            add_eps_out = f"{add_eps_name}_out"
            eps_const = self.add_initializer(graph, f"{add_eps_name}_const", np.array([eps_value], dtype=ln_np_dtype))
            add_eps_node = ir.Node(
                "",
                "Add",
                inputs=[mean_node.outputs[0], eps_const],
                num_outputs=1,
                name=add_eps_name,
            )
            add_eps_node.outputs[0].name = add_eps_out
            graph.append(add_eps_node)

            sqrt_name = ProtoSurgeon.create_new_name(node.name, op_type, "Sqrt")
            sqrt_out = f"{sqrt_name}_out"
            sqrt_node = ir.Node(
                "",
                "Sqrt",
                inputs=[add_eps_node.outputs[0]],
                num_outputs=1,
                name=sqrt_name,
            )
            sqrt_node.outputs[0].name = sqrt_out
            graph.append(sqrt_node)

            div_name = ProtoSurgeon.create_new_name(node.name, op_type, "Div")
            div_out = f"{div_name}_out"
            div_node = ir.Node(
                "",
                "Div",
                inputs=[ln_input, sqrt_node.outputs[0]],
                num_outputs=1,
                name=div_name,
            )
            div_node.outputs[0].name = div_out
            graph.append(div_node)

            mul_name = ProtoSurgeon.create_new_name(node.name, op_type, "Mul")
            mul_out = f"{mul_name}_out"
            mul_node = ir.Node(
                "",
                "Mul",
                inputs=[div_node.outputs[0], gamma],
                num_outputs=1,
                name=mul_name,
            )
            mul_node.outputs[0].name = mul_out
            graph.append(mul_node)

            ln_output.replace_all_uses_with(mul_node.outputs[0], replace_graph_outputs=True)

            if op_type == "SkipSimplifiedLayerNormalization" and len(outputs) == 2:
                outputs[1].replace_all_uses_with(skip_add_node.outputs[0], replace_graph_outputs=True)

            graph.remove(node)
            modified += 1

        if modified > 0:
            TopologicalSortPass()(model)
            logger.debug(
                "Replaced %d Simplified/SkipSimplifiedLayerNormalization nodes with RMSNorm subgraphs", modified
            )

        return model

    @staticmethod
    def add_initializer(graph: ir.Graph, name: str, array: np.ndarray) -> ir.Value:
        value = ir.Value(name=name, const_value=ir.tensor(array, name=name))
        graph.initializers[name] = value
        return value


class SimplifiedLayerNormToL2Norm(Surgeon):
    """Replace Skip/SimplifiedLayerNormalization or RMSNormalization node with L2Norm subgraph.

    SimplifiedLayerNormalization and RMSNormalization are replaced with:
    [Root] --> LpNormalization --> Mul
               (p=2, axis=-1)

    SkipSimplifiedLayerNormalization is replaced with:
    [Root1] -------> Add
                      |
                      v
    [Root2] --> LpNormalization --> Mul
                (p=2, axis=-1)

    Second input to Mul is the weight of the layer norm multiplied by sqrt(N) where N is equal to the hidden size.
    If the weight is all 1s, it is replaced with a 1D array of sqrt(N).

    ``op_types`` restricts which of the supported op types are converted. This matters when a
    model mixes normalization spellings and only some of them need lowering: L2Norm drops the
    epsilon term, so converting a node an execution provider already supports natively is a
    needless loss of precision. All supported op types are converted when it is not set.
    """

    _SUPPORTED_OP_TYPES: ClassVar[set[str]] = {
        "SimplifiedLayerNormalization",
        "SkipSimplifiedLayerNormalization",
        "RMSNormalization",
    }

    def __init__(self, op_types: list[str] | None = None):
        super().__init__()
        if op_types:
            unsupported = sorted(set(op_types) - self._SUPPORTED_OP_TYPES)
            if unsupported:
                raise ValueError(
                    f"SimplifiedLayerNormToL2Norm cannot convert {unsupported}."
                    f" Supported op types are {sorted(self._SUPPORTED_OP_TYPES)}."
                )
            self.op_types = set(op_types)
        else:
            self.op_types = set(self._SUPPORTED_OP_TYPES)

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph
        modified = 0
        scaled_weights: dict[tuple[str, int], ir.Value] = {}
        for node in list(graph):
            op_type = node.op_type
            if op_type not in self.op_types:
                continue
            is_skip = op_type == "SkipSimplifiedLayerNormalization"

            if op_type == "RMSNormalization" and not self._normalizes_last_axis(node):
                logger.debug("Skipping %s: RMSNormalization does not normalize the last axis.", node.name)
                continue

            inputs = list(node.inputs)
            outputs = [output for output in node.outputs if output.name]
            if len(inputs) != 2 + int(is_skip):
                # SimplifiedLayerNormalization: X, scale supported
                # SkipSimplifiedLayerNormalization: input, skip, gamma supported
                continue
            if len(outputs) > 1 + int(is_skip):
                # SimplifiedLayerNormalization: output supported
                # SkipSimplifiedLayerNormalization: output, input_skip_bias_sum (optional) supported
                continue

            # Checked before the graph is touched. Validating it further down, after the Add and
            # LpNormalization nodes have been appended, leaves them orphaned in the graph and the
            # original node in place when the check fails.
            mul_weight = inputs[-1]
            if mul_weight is None or mul_weight.name not in graph.initializers or mul_weight.const_value is None:
                logger.debug(
                    "Skipping %s: scale input %s is not a constant initializer.",
                    node.name,
                    None if mul_weight is None else mul_weight.name,
                )
                continue

            norm_size = self._normalized_size(inputs[0], mul_weight.const_value.numpy())
            if norm_size is None:
                logger.debug("Skipping %s: cannot determine the length of the axis being normalized.", node.name)
                continue

            if is_skip:
                # SimplifiedLayerNormalization preceded by an Add node
                add_node_name = ProtoSurgeon.create_new_name(node.name, op_type, "Add")
                add_node_output_name = f"{add_node_name}_output_0"
                add_node = ir.Node(
                    "",
                    "Add",
                    inputs=inputs[:2],
                    num_outputs=1,
                    name=add_node_name,
                )
                add_node.outputs[0].name = add_node_output_name
                graph.append(add_node)

                # input_skip_bias_sum is used downstream
                if len(outputs) == 2:
                    add_node.outputs[0].shape = outputs[1].shape
                    add_node.outputs[0].type = outputs[1].type
                    outputs[1].replace_all_uses_with(add_node.outputs[0], replace_graph_outputs=True)

                l2norm_node_input = add_node.outputs[0]
            else:
                l2norm_node_input = inputs[0]

            layernorm_node_output = outputs[0]

            # add L2Norm node
            l2norm_node_name = ProtoSurgeon.create_new_name(node.name, op_type, "L2Norm")
            l2norm_node_output_name = f"{l2norm_node_name}_output_0"
            l2norm_node = ir.Node(
                "",
                "LpNormalization",
                inputs=[l2norm_node_input],
                attributes=[ir.AttrInt64("axis", -1), ir.AttrInt64("p", 2)],
                num_outputs=1,
                name=l2norm_node_name,
            )
            l2norm_node.outputs[0].name = l2norm_node_output_name
            l2norm_node.outputs[0].shape = layernorm_node_output.shape
            # LpNormalization returns its input's type. RMSNormalization lets the scale (and so
            # the output) use a different one, so this is not always the original output's type.
            l2norm_node.outputs[0].type = l2norm_node_input.type or layernorm_node_output.type
            graph.append(l2norm_node)

            mul_input = l2norm_node.outputs[0]
            in_dtype = mul_input.dtype
            # the scale is the Mul's other input, so its type is what has to be matched. The
            # original output's declared type can be absent for an intermediate value.
            out_dtype = mul_weight.const_value.dtype or layernorm_node_output.dtype
            if in_dtype is not None and out_dtype is not None and in_dtype != out_dtype:
                # Mul requires both inputs to share a type, and the scale carries the output's.
                # Labelling the result is not enough, the values have to actually be converted.
                cast_node_name = ProtoSurgeon.create_new_name(node.name, op_type, "Cast")
                cast_node = ir.Node(
                    "",
                    "Cast",
                    inputs=[mul_input],
                    attributes=[ir.AttrInt64("to", out_dtype.value)],
                    num_outputs=1,
                    name=cast_node_name,
                )
                cast_node.outputs[0].name = f"{cast_node_name}_output_0"
                cast_node.outputs[0].shape = layernorm_node_output.shape
                cast_node.outputs[0].type = ir.TensorType(out_dtype)
                graph.append(cast_node)
                mul_input = cast_node.outputs[0]

            # add Mul node
            scaled_weight = scaled_weights.get((mul_weight.name, norm_size))
            if scaled_weight is None:
                mul_weight_array = mul_weight.const_value.numpy()
                sqrt_n = np.sqrt(norm_size).astype(mul_weight_array.dtype)
                if np.all(mul_weight_array == 1):
                    # this is possible in a quarot/spinquant rotated model
                    # Multiplying by 1D is probably faster
                    mul_weight_array = np.array([1], dtype=mul_weight_array.dtype)
                mul_weight_array = sqrt_n * mul_weight_array
                # a new initializer rather than an in place edit: ``op_types`` can leave another
                # node that shares this scale unconverted, and that node still needs the original
                # unscaled value
                scaled_name = _unique_value_name(graph, f"{mul_weight.name}_l2norm_scaled")
                scaled_weight = ir.Value(name=scaled_name, const_value=ir.tensor(mul_weight_array, name=scaled_name))
                graph.initializers[scaled_name] = scaled_weight
                scaled_weights[(mul_weight.name, norm_size)] = scaled_weight

            mul_node_name = ProtoSurgeon.create_new_name(node.name, op_type, "Mul")
            mul_node_output_name = f"{mul_node_name}_output_0"
            mul_node = ir.Node(
                "",
                "Mul",
                inputs=[mul_input, scaled_weight],
                num_outputs=1,
                name=mul_node_name,
            )
            mul_node.outputs[0].name = mul_node_output_name
            mul_node.outputs[0].shape = layernorm_node_output.shape
            mul_node.outputs[0].type = layernorm_node_output.type
            graph.append(mul_node)

            layernorm_node_output.replace_all_uses_with(mul_node.outputs[0], replace_graph_outputs=True)

            # remove node
            graph.remove(node)

            modified += 1

        # the original scale is dead once every node that consumed it has been converted
        for original_name in {name for name, _ in scaled_weights}:
            original = graph.initializers.get(original_name)
            # uses() is a generator, so it is truthy even when empty
            if original is not None and not any(original.uses()) and not original.is_graph_output():
                del graph.initializers[original_name]

        if modified > 0:
            TopologicalSortPass()(model)
            logger.debug("Replaced %d Skip/SimplifiedLayerNormalization nodes with L2Norm nodes", modified)

        return model

    @staticmethod
    def _normalized_size(value: ir.Value, scale: np.ndarray) -> int | None:
        """Length of the axis being normalized, or None when it cannot be determined.

        L2Norm divides by the vector's norm where RMSNorm divides by its root mean square, so
        the replacement has to fold in a factor of sqrt(N). N describes the data being
        normalized, not the scale. The scale only coincides with it when it spans the whole
        axis: RMSNormalization also permits a broadcast or scalar scale, whose shape says
        nothing about N and whose last dimension would silently give the wrong factor.
        """
        shape = value.shape if value is not None else None
        if shape is not None and len(shape) > 0:
            dim = shape[-1]
            dim = getattr(dim, "value", dim)
            if isinstance(dim, int):
                return dim
        # the input shape is unknown or dynamic; a 1-D scale wider than a broadcast still pins it
        if scale.ndim == 1 and scale.shape[0] > 1:
            return int(scale.shape[0])
        return None

    @staticmethod
    def _normalizes_last_axis(node: ir.Node) -> bool:
        """Whether an RMSNormalization node reduces over the last dimension.

        The replacement always emits ``LpNormalization(axis=-1)``, so a node normalizing any
        other axis cannot be lowered this way.
        """
        attr = node.attributes.get("axis")
        axis = -1 if attr is None else attr.value
        if axis == -1:
            return True
        shape = node.inputs[0].shape if node.inputs and node.inputs[0] is not None else None
        return shape is not None and axis == len(shape) - 1


class PowReduceSumPowDiv2LpNorm(Surgeon):
    """Merge Pow ReduceSum Pow Div pattern to L2Norm.

    Below pattern is replaced with LpNormalization (p=2, axis=-1):
    [Root] --> Pow --> ReduceSum --> Pow -- Div
        |                                    |
        +------------------------------------+
    """

    def find_lp_norm_pattern(self, graph: ir.Graph):
        matches = []
        for node in graph:
            if node.op_type != "Div":
                continue

            div_node = node
            pow2_node = None
            sum_node = None
            pow_half_node = None

            # Find Pow node input to Div (norm)
            if len(div_node.inputs) < 2 or div_node.inputs[1] is None:
                continue
            norm_input = div_node.inputs[1]
            for node2 in graph:
                if node2.outputs and node2.outputs[0] is norm_input and node2.op_type == "Pow":
                    pow_half_node = node2
                    break

            if not pow_half_node:
                continue

            sum_input = pow_half_node.inputs[0]
            for node3 in graph:
                if node3.outputs and node3.outputs[0] is sum_input and node3.op_type == "ReduceSum":
                    sum_node = node3
                    break

            if not sum_node:
                continue

            pow_input = sum_node.inputs[0]
            for node4 in graph:
                if node4.outputs and node4.outputs[0] is pow_input and node4.op_type == "Pow":
                    pow2_node = node4
                    break

            if not pow2_node:
                continue

            # Confirm constant exponents: 2 and 0.5
            def is_const_pow(node, exp_val):
                if node.op_type != "Pow" or len(node.inputs) < 2:
                    return False
                exponent = node.inputs[1]
                if exponent is None or exponent.const_value is None:
                    return False
                return exp_val in [exponent.const_value.numpy().item()]

            if not (is_const_pow(pow2_node, 2.0) and is_const_pow(pow_half_node, 0.5)):
                continue

            # Save matched nodes
            matches.append((div_node, pow_half_node, sum_node, pow2_node))

        return matches

    def replace_with_lp_normalization(self, model: ir.Model):
        graph = model.graph
        matches = self.find_lp_norm_pattern(graph)
        logger.info("Replacing %d instance of the pattern with LpNorm", len(matches))
        for div_node, pow_half_node, sum_node, pow2_node in matches:
            input_value = pow2_node.inputs[0]
            output_value = div_node.outputs[0]

            lp_node = ir.Node(
                "",
                "LpNormalization",
                inputs=[input_value],
                attributes=[ir.AttrInt64("p", 2), ir.AttrInt64("axis", -1)],
                num_outputs=1,
                name=div_node.name + "_lp_norm",
            )
            lp_node.outputs[0].name = output_value.name
            lp_node.outputs[0].shape = output_value.shape
            lp_node.outputs[0].type = output_value.type
            graph.append(lp_node)
            output_value.replace_all_uses_with(lp_node.outputs[0], replace_graph_outputs=True)

            # Remove old nodes
            graph.remove([div_node, pow_half_node, sum_node, pow2_node])

        if matches:
            TopologicalSortPass()(model)
        return model

    def call_ir(self, model: ir.Model) -> ir.Model:
        return self.replace_with_lp_normalization(model)


class FuseDecomposedRMSNorm(RewriteRuleSurgeon):
    """Fuse a decomposed scale-free RMS normalization into a single ``RMSNormalization``.

    Before::

        [x] --> Mul(x, x) --> ReduceMean(axis=-1) --> Add(eps) --> Sqrt --> Div --> [out]
         |                                                                   ^
         +-------------------------------------------------------------------+

    After::

        [x] --> RMSNormalization(x, ones, axis=-1, epsilon=eps, stash_type=1) --> [out]

    Why this is needed:
        The two forms are mathematically identical, but they do not survive
        quantization equally. A static quantizer treats ``RMSNormalization`` as a
        single op, whereas it inserts a QuantizeLinear/DequantizeLinear pair
        between *every* step of the decomposed chain. The ``ReduceMean``/``Add``/
        ``Sqrt`` intermediates then span a very narrow numeric range, so their
        calibrated scales resolve only a handful of the available levels and the
        normalization loses most of its precision.

        ``stash_type=1`` keeps the variance accumulation in float32, which is the
        property the decomposed form was written to guarantee (squaring
        activations above 256 overflows float16's 65504 maximum) and which the
        interposed QDQ pairs silently take away.

    When to use:
        Run **before** static quantization on models that export a parameterless
        per-head RMS normalization as elementwise ops, e.g. the value path of
        Gemma-4 attention.
    """

    # ir.DataType -> numpy dtype for the emitted unit-scale initializer.
    _DTYPE_MAP: ClassVar[dict] = {
        ir.DataType.FLOAT: np.float32,
        ir.DataType.FLOAT16: np.float16,
        ir.DataType.DOUBLE: np.float64,
        ir.DataType.BFLOAT16: ml_dtypes.bfloat16,
    }

    # RMSNormalization was added to the standard (default) domain in opset 23.
    _MIN_OPSET = 23

    def call_ir(self, model: ir.Model) -> ir.Model:
        opset = model.opset_imports.get("", 0)
        if opset < self._MIN_OPSET:
            raise ValueError(
                f"FuseDecomposedRMSNorm emits RMSNormalization, which requires opset {self._MIN_OPSET} or"
                f" later, but the model imports opset {opset} for the default domain. Run"
                " OnnxOpVersionConversion before this surgery."
            )
        return super().call_ir(model)

    def rules(self) -> pattern.RewriteRuleSet:
        # Unique per-match initializer names (one unit scale per fused chain).
        counter = itertools.count()

        def _normalized_width(x):
            """Last dimension of ``x`` when it is statically known, else None."""
            shape = x.shape
            if shape is None or len(shape) == 0:
                return None
            width = shape[-1]
            return int(width) if isinstance(width, int) else None

        def _pattern(op, x, axes, eps):
            mean_square = op.ReduceMean(op.Mul(x, x), axes, keepdims=1)
            return op.Div(x, op.Sqrt(op.Add(mean_square, eps)))

        def _condition(context, x, axes, eps, **__) -> bool:
            if x.dtype not in self._DTYPE_MAP or _normalized_width(x) is None:
                return False
            if axes.const_value is None or eps.const_value is None:
                return False
            # A single epsilon, reduced over the last axis only.
            reduced = axes.const_value.numpy().ravel()
            if reduced.size != 1 or eps.const_value.numpy().size != 1:
                return False
            return int(reduced[0]) in (-1, len(x.shape) - 1)

        def _replacement(op, x, axes, eps, **__):
            scale = op.initializer(
                ir.tensor(
                    np.ones(_normalized_width(x), dtype=self._DTYPE_MAP[x.dtype]),
                    name=f"fused_rms_scale_{next(counter)}",
                )
            )
            return op.RMSNormalization(
                x,
                scale,
                axis=-1,
                epsilon=float(eps.const_value.numpy().ravel()[0]),
                stash_type=1,
            )

        return pattern.RewriteRuleSet([pattern.RewriteRule(_pattern, _replacement, _condition)], commute=True)


class MatMulAddToGemm(Surgeon):
    """Replace MatMul + Add with Gemm.

    Second MatMul input must be a 2D tensor and the other input of the Add node must be a 1D tensor.
    If the first MatMul input is more than 2D and the shapes are static, it is reshaped to 2D before the Gemm
    node and reshaped back to the original shape after the Gemm node.
    If a Relu is present after the Add operation and reshaping is required, the post-reshape will be added
    after the Relu operation.
    """

    def call_ir(self, model: ir.Model) -> ir.Model:
        try:
            model = ShapeInferencePass()(model).model
        except Exception as e:
            logger.debug("Shape inference failed. Will try to continue without it. Error: %s", e)

        modified = 0
        removed_nodes = set()
        graph = model.graph
        for node in list(graph):
            if node in removed_nodes or node.op_type != "MatMul":
                continue
            matmul_node = node
            matmul_name = matmul_node.name or matmul_node.outputs[0].name or "MatMul"

            matmul_output = matmul_node.outputs[0]
            matmul_consumers = [use.node for use in matmul_output.uses()]
            if len(matmul_consumers) != 1 or matmul_consumers[0].op_type != "Add":
                continue
            add_node = matmul_consumers[0]

            out = add_node.outputs[0]
            out_consumers = [use.node for use in out.uses()]
            if out in graph.outputs:
                continue

            # check matmul input shapes
            matmul_inputs = list(matmul_node.inputs)
            if len(matmul_inputs) != 2 or matmul_inputs[0] is None or matmul_inputs[1] is None:
                continue
            matmul_input_shapes = [self._shape_as_list(input_value.shape) for input_value in matmul_inputs]
            if matmul_input_shapes[0] is None or matmul_input_shapes[1] is None or len(matmul_input_shapes[1]) != 2:
                continue
            matmul_output_shape = self._shape_as_list(matmul_output.shape)
            elem_type = matmul_output.dtype
            if matmul_output_shape is None or elem_type is None:
                continue

            # check add input shapes
            bias_input = None
            for input_value in add_node.inputs:
                if input_value is not matmul_output:
                    bias_input = input_value
                    break
            bias_shape = self._shape_as_list(bias_input.shape) if bias_input is not None else None
            if bias_input is None or bias_shape is None or len(bias_shape) != 1:
                continue

            gemm_name = ProtoSurgeon.create_new_name(matmul_name, "MatMul", "Gemm")
            gemm_inputs = [*matmul_inputs, bias_input]

            # check if there's a Relu after the Add
            has_relu = len(out_consumers) == 1 and out_consumers[0].op_type == "Relu"
            relu_node = out_consumers[0] if has_relu else None

            matmul_a_shape = matmul_input_shapes[0]
            gemm_output_shape = matmul_output_shape
            reshape_needed = len(matmul_a_shape) != 2
            if reshape_needed:
                # need to reshape the first input to 2D
                # only support static shapes for now, otherwise we need to add shape related ops
                if any(
                    not isinstance(dim_value, int) for dim_value in [*matmul_input_shapes[0], *matmul_input_shapes[1]]
                ):
                    continue

                pre_reshape_name = ProtoSurgeon.create_new_name(gemm_name, "Gemm", "Reshape_pre")
                gemm_inputs[0] = self.add_reshape_node(
                    graph,
                    pre_reshape_name,
                    matmul_inputs[0],
                    [math.prod(matmul_a_shape[:-1]), matmul_a_shape[-1]],
                    elem_type,
                )
                gemm_output_shape = [math.prod(matmul_output_shape[:-1]), matmul_output_shape[-1]]

            gemm_output_name = f"{gemm_name}_output"
            gemm_node = ir.Node(
                "",
                "Gemm",
                inputs=gemm_inputs,
                attributes=[
                    ir.AttrFloat32("alpha", 1.0),
                    ir.AttrFloat32("beta", 1.0),
                    ir.AttrInt64("transA", 0),
                    ir.AttrInt64("transB", 0),
                ],
                num_outputs=1,
                name=gemm_name,
            )
            gemm_node.outputs[0].name = gemm_output_name
            gemm_node.outputs[0].shape = ir.Shape(gemm_output_shape)
            gemm_node.outputs[0].type = ir.TensorType(elem_type)
            graph.append(gemm_node)
            final_output = gemm_node.outputs[0]

            if reshape_needed:
                if has_relu:
                    out = relu_node.outputs[0]
                    out_consumers = [use.node for use in out.uses()]
                    # Connect Gemm output to Relu input
                    relu_node.replace_input_with(0, gemm_node.outputs[0])
                    # Update Relu output value info
                    relu_node.outputs[0].shape = ir.Shape(gemm_output_shape)
                    relu_node.outputs[0].type = ir.TensorType(elem_type)
                    final_output = relu_node.outputs[0]

                # need to reshape the output to original shape
                post_reshape_name = ProtoSurgeon.create_new_name(gemm_name, "Gemm", "Reshape_post")
                final_output = self.add_reshape_node(
                    graph,
                    post_reshape_name,
                    final_output,
                    matmul_output_shape,
                    elem_type,
                )

            # point all of the consumers of the original add/relu to the final output
            for consumer in out_consumers:
                for idx, input_value in enumerate(consumer.inputs):
                    if input_value is out:
                        consumer.replace_input_with(idx, final_output)

            # remove the original add and matmul nodes
            for to_remove in [add_node, matmul_node]:
                graph.remove(to_remove, safe=True)
                removed_nodes.add(to_remove)
            modified += 1

        if modified > 0:
            logger.debug("Replaced %d MatMul + Add nodes with Gemm nodes", modified)
            TopologicalSortPass()(model)

        return model

    @staticmethod
    def _shape_as_list(shape: ir.Shape | None) -> list[Any] | None:
        return None if shape is None else list(shape)

    @staticmethod
    def add_reshape_node(
        graph: ir.Graph,
        node_name: str,
        input_value: ir.Value,
        target_shape: list[int],
        output_elem_type: ir.DataType,
    ) -> ir.Value:
        """Add a reshape node to the graph."""
        reshape_shape_name = _unique_value_name(graph, f"{node_name}_shape")
        reshape_shape = ir.Value(
            name=reshape_shape_name,
            const_value=ir.tensor(np.array(target_shape, dtype=np.int64), name=reshape_shape_name),
        )
        graph.initializers[reshape_shape_name] = reshape_shape
        reshape_output_name = f"{node_name}_output"

        reshape_node = ir.Node("", "Reshape", inputs=[input_value, reshape_shape], num_outputs=1, name=node_name)
        reshape_node.outputs[0].name = reshape_output_name
        reshape_node.outputs[0].shape = ir.Shape(target_shape)
        reshape_node.outputs[0].type = ir.TensorType(output_elem_type)
        graph.append(reshape_node)
        return reshape_node.outputs[0]


class GemmToMatMulAdd(Surgeon):
    """Replace Gemm with MatMul (+ Add) for INT4 quantization compatibility.

    The INT4 RTN quantizer only recognizes MatMul nodes.  This surgeon converts
    Gemm nodes back to MatMul+Add so that the weight matrices become eligible
    for block-wise quantization.

    Handles transB by transposing constant weights in-place or inserting a
    Transpose node for non-constant weights.  Skips Gemm nodes whose alpha/beta
    are not 1.0 or whose transA is set.
    """

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph
        initializer_map = graph.initializers
        existing_names = (
            set(graph.initializers)
            | {value.name for value in graph.inputs if value.name}
            | {value.name for value in graph.outputs if value.name}
            | {output.name for node in graph for output in node.outputs if output.name}
        )
        nodes_to_remove = []
        nodes_to_add = []
        gemm_rewrite_idx = 0

        for node in list(graph):
            if node.op_type != "Gemm":
                continue

            alpha = beta = 1.0
            trans_a = trans_b = 0
            for attr_name, attr in node.attributes.items():
                if attr_name == "alpha":
                    alpha = attr.value
                elif attr_name == "beta":
                    beta = attr.value
                elif attr_name == "transA":
                    trans_a = attr.value
                elif attr_name == "transB":
                    trans_b = attr.value

            if alpha != 1.0 or beta != 1.0 or trans_a != 0:
                continue

            inp_a, inp_b = node.inputs[0], node.inputs[1]
            if inp_a is None or inp_b is None:
                continue
            inp_c = node.inputs[2] if len(node.inputs) > 2 else None
            out_y = node.outputs[0]

            # Derive a stable base name for new nodes/tensors.
            base_name = node.name or out_y.name or f"gemm_rewrite_{gemm_rewrite_idx}"

            if trans_b:
                if inp_b.name in initializer_map and inp_b.const_value is not None:
                    # Create a new transposed initializer to avoid mutating
                    # a potentially shared initializer in-place.
                    w_t = inp_b.const_value.numpy().T.copy()
                    new_name = f"{inp_b.name}_transposed"
                    suffix = 0
                    while new_name in existing_names:
                        suffix += 1
                        new_name = f"{inp_b.name}_transposed_{suffix}"
                    new_init = ir.Value(name=new_name, const_value=ir.tensor(w_t, name=new_name))
                    graph.initializers[new_name] = new_init
                    existing_names.add(new_name)
                    matmul_rhs = new_init
                else:
                    transpose_node = ir.Node(
                        "",
                        "Transpose",
                        inputs=[inp_b],
                        attributes=[ir.AttrInt64s("perm", [1, 0])],
                        num_outputs=1,
                        name=f"{base_name}_Transpose",
                    )
                    transpose_node.outputs[0].name = f"{base_name}_transpose_B"
                    nodes_to_add.append(transpose_node)
                    matmul_rhs = transpose_node.outputs[0]
            else:
                matmul_rhs = inp_b

            if inp_c is not None:
                matmul_node = ir.Node(
                    "", "MatMul", inputs=[inp_a, matmul_rhs], num_outputs=1, name=f"{base_name}_MatMul"
                )
                matmul_node.outputs[0].name = f"{base_name}_matmul_out"
                nodes_to_add.append(matmul_node)
                add_node = ir.Node(
                    "",
                    "Add",
                    inputs=[matmul_node.outputs[0], inp_c],
                    num_outputs=1,
                    name=f"{base_name}_Add",
                )
                add_node.outputs[0].name = out_y.name
                add_node.outputs[0].shape = out_y.shape
                add_node.outputs[0].type = out_y.type
                nodes_to_add.append(add_node)
                final_output = add_node.outputs[0]
            else:
                matmul_node = ir.Node(
                    "", "MatMul", inputs=[inp_a, matmul_rhs], num_outputs=1, name=f"{base_name}_MatMul"
                )
                matmul_node.outputs[0].name = out_y.name
                matmul_node.outputs[0].shape = out_y.shape
                matmul_node.outputs[0].type = out_y.type
                nodes_to_add.append(matmul_node)
                final_output = matmul_node.outputs[0]

            out_y.replace_all_uses_with(final_output, replace_graph_outputs=True)
            nodes_to_remove.append(node)
            gemm_rewrite_idx += 1

        for node in nodes_to_remove:
            graph.remove(node, safe=True)
        for node in nodes_to_add:
            graph.append(node)

        if nodes_to_remove:
            logger.debug("Replaced %d Gemm nodes with MatMul + Add nodes", len(nodes_to_remove))
            TopologicalSortPass()(model)

        return model


class RemoveRopeMultiCache(Surgeon):
    """Remove the multi rope cache from the model."""

    def __init__(self, use_large_cache: bool = False):
        self.use_large_cache = use_large_cache

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph
        supported_consumer_ops = {"GroupQueryAttention", "RotaryEmbedding"}
        if not any(node.op_type in supported_consumer_ops for node in graph):
            return model

        # get the first GQA/RotaryEmbedding node
        first_node = next((node for node in graph if node.op_type in supported_consumer_ops), None)
        first_node_inputs = first_node.inputs

        # check if the GQA node has cos_cache and sin_cache inputs
        # GQA can have 9 inputs (onnxruntime-genai <= 0.9.0) or 11 inputs (onnxruntime-genai > 0.9.0)
        if first_node.op_type == "GroupQueryAttention" and len(first_node_inputs) < 9:
            return model

        # check if cos_cache and sin_cache come from an If node
        # cos_cache and sin_cache are at positions 7 and 8
        cache_values = {"cos_cache": first_node_inputs[7], "sin_cache": first_node_inputs[8]}
        for cache_value in cache_values.values():
            if cache_value in graph.inputs or cache_value.name in graph.initializers:
                return model
            if cache_value.producer() is None or cache_value.producer().op_type != "If":
                return model

        for key, cache_value in cache_values.items():
            cache_to_use = f"{key}_large" if self.use_large_cache else f"{key}_small"
            new_cache_name = f"{key}_single"
            source_value = self._get_value(graph, cache_to_use)
            if source_value is None:
                continue

            cache_tensor = ir.convenience.get_const_tensor(source_value)
            if cache_tensor is None:
                raise ValueError(f"Expected constant value for {source_value.name}")
            cache_array = cache_tensor.numpy().copy()

            cache_initializer = ir.val(
                new_cache_name,
                type=ir.TensorType(source_value.dtype),
                shape=ir.Shape(cache_array.shape),
                const_value=ir.tensor(cache_array, name=new_cache_name),
            )
            graph.initializers[new_cache_name] = cache_initializer
            for node in graph:
                for idx, node_input in enumerate(node.inputs):
                    if node_input is cache_value or (node_input is not None and node_input.name == cache_value.name):
                        node.replace_input_with(idx, cache_initializer)

        # remove the Greater -> If nodes
        if_node = cache_values["cos_cache"].producer()
        condition = if_node.inputs[0] if if_node.inputs else None
        graph.remove(if_node, safe=True)
        # The If condition is produced by a Greater comparison; drop it too, but only
        # once it is confirmed to be a Greater with no remaining consumers.
        greater_node = condition.producer() if condition is not None else None
        if greater_node is not None and greater_node.op_type == "Greater" and not any(greater_node.outputs[0].uses()):
            graph.remove(greater_node, safe=True)

        logger.debug("Removed rope multi cache")
        return model

    @staticmethod
    def _get_value(graph: ir.Graph, name: str) -> ir.Value | None:
        if name in graph.initializers:
            return graph.initializers[name]
        for value in itertools.chain(graph.inputs, graph.outputs):
            if value.name == name:
                return value
        for node in graph:
            for value in node.outputs:
                if value.name == name:
                    return value
            for attr in node.attributes.values():
                if attr.type == ir.AttributeType.GRAPH:
                    value = RemoveRopeMultiCache._get_value(attr.value, name)
                    if value is not None:
                        return value
                if attr.type == ir.AttributeType.GRAPHS:
                    for subgraph in attr.value:
                        value = RemoveRopeMultiCache._get_value(subgraph, name)
                        if value is not None:
                            return value
        return None


class AttentionMaskToSequenceLengths(Surgeon):
    """Replace attention_mask subgraph in GQA model with past_seq_len and total_seq_len."""

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph

        if not any(node.op_type == "GroupQueryAttention" for node in graph):
            return model

        # get first GQA node
        first_node = None
        for node in graph:
            if node.op_type == "GroupQueryAttention":
                first_node = node
                break
        first_node_inputs = first_node.inputs

        seq_len_names = {"past_seq_len": first_node_inputs[5], "total_seq_len": first_node_inputs[6]}
        # check that both are not already inputs
        for seq_len_value in seq_len_names.values():
            if seq_len_value in graph.inputs:
                return model

        input_ids = next((graph_input for graph_input in graph.inputs if graph_input.name == "input_ids"), None)
        # Default the batch dim to 1 when input_ids is missing or its shape is unknown
        # (common for dynamic models where shape inference did not populate it).
        batch_size = 1
        if input_ids is not None and input_ids.shape is not None and len(input_ids.shape) > 0:
            dim = input_ids.shape[0]
            if isinstance(dim, int):
                batch_size = dim
        seq_len_shapes = {"past_seq_len": [batch_size, 1], "total_seq_len": []}
        for key, seq_len_value in seq_len_names.items():
            graph_input = ir.val(
                key,
                shape=ir.Shape(seq_len_shapes[key]),
                type=ir.TensorType(ir.DataType.INT32),
            )
            graph.inputs.insert(0, graph_input)
            for use in list(seq_len_value.uses()):
                use.node.replace_input_with(use.idx, graph_input)

        # remove attention mask subgraph
        nodes_to_remove = []
        attention_mask = next(graph_input for graph_input in graph.inputs if graph_input.name == "attention_mask")
        visit_stack = [use.node for use in attention_mask.uses()]
        visited = set()
        while visit_stack:
            node = visit_stack.pop(0)
            if node in visited:
                continue
            visited.add(node)
            assert not any(output in graph.outputs for output in node.outputs), "Unexpected graph structure"
            for node_output in node.outputs:
                for use in list(node_output.uses()):
                    consumer = use.node
                    if consumer.op_type == "GroupQueryAttention":
                        assert use.idx in {5, 6}, "Rope multi cache not supported"
                        continue
                    visit_stack.append(consumer)
            nodes_to_remove.append(node)
        for node in nodes_to_remove[::-1]:
            graph.remove(node, safe=True)

        graph.inputs.remove(attention_mask)

        logger.debug("atttention mask replaced with sequence length inputs")
        return model


class ReplaceAttentionMaskValue(Surgeon):
    """Replace the value of extended attention mask with a new value.

    This surgery is useful if the default mask value does not quantize well due to numerical instability.
    """

    ALLOWED_CONSUMER_OPS: ClassVar[set[str]] = {"Add", "Mul", "Expand", "Where", "Shape", "Cast", "CastLike"}

    def __init__(self, threshold: float = -3e30, replacement: float = -1e4):
        self.threshold = threshold
        self.replacement = replacement

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph
        modified = 0

        # Update Constant / ConstantOfShape nodes whose float value has entries below the threshold.
        for node in graph:
            if node.op_type not in ("Constant", "ConstantOfShape"):
                continue
            attr = node.attributes.get("value")
            if (
                attr is None
                or attr.type != ir.AttributeType.TENSOR
                or attr.value.dtype != ir.DataType.FLOAT
                or not self.valid_consumers(node.outputs[0])
            ):
                continue
            new_value = self.new_tensor_value(attr.value.numpy())
            if new_value is not None:
                node.attributes["value"] = ir.AttrTensor("value", ir.tensor(new_value))
                modified += 1

        # Update float initializers with entries below the threshold.
        for value in list(graph.initializers.values()):
            if (
                value.const_value is None
                or value.const_value.dtype != ir.DataType.FLOAT
                or not self.valid_consumers(value)
            ):
                continue
            new_value = self.new_tensor_value(value.const_value.numpy())
            if new_value is not None:
                value.const_value = ir.tensor(new_value, name=value.name)
                modified += 1

        if modified > 0:
            logger.debug("Replaced %d values below threshold with replacement.", modified)
        return model

    def valid_consumers(self, value: ir.Value) -> bool:
        """Check that every consumer of *value* is an allowed op.

        This avoids materializing large tensors that are not attention masks.
        """
        return all(use.node.op_type in self.ALLOWED_CONSUMER_OPS for use in value.uses())

    def new_tensor_value(self, tensor_value: np.ndarray) -> np.ndarray | None:
        """Replace values below the threshold with the replacement value."""
        if np.any(tensor_value < self.threshold):
            tensor_value_new = tensor_value.copy()
            tensor_value_new[tensor_value_new < self.threshold] = self.replacement
            return tensor_value_new
        return None


class RemoveGidxFromMatMulNBits(Surgeon):
    """Drop sorted ``g_idx`` inputs from nodes (e.g. ``MatMulNBits``).

    A ``g_idx`` that is monotonically non-decreasing is an identity channel
    permutation, so it can be removed and the node falls back to the default
    channel order. The now-unused ``g_idx`` initializer is pruned.
    """

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph
        removed = 0
        for node in list(graph):
            drop = None
            for inp in node.inputs:
                if (
                    inp is not None
                    and inp.name
                    and inp.name.endswith("g_idx")
                    and inp.const_value is not None
                    and np.all(np.diff(inp.const_value.numpy().ravel()) >= 0)
                ):
                    drop = inp
                    break
            if drop is None:
                continue

            # Rebuild the node's inputs without the g_idx entry (shifting later inputs left).
            new_inputs = [inp for inp in node.inputs if inp is not drop]
            for idx, value in enumerate(new_inputs):
                node.replace_input_with(idx, value)
            node.resize_inputs(len(new_inputs))

            if drop.name in graph.initializers and next(iter(drop.uses()), None) is None:
                del graph.initializers[drop.name]
            removed += 1

        if removed:
            logger.debug("Removed g_idx from %d nodes", removed)
        return model


class MatMulToMatMulNBits(ProtoSurgeon):
    """Replace dense MatMul weights with the ONNX Runtime MatMulNBits kernel.

    This is a generic graph surgery version of the ONNX k-quant pass: it quantizes
    a 2D weight initializer in-place and rewrites a plain MatMul node to the
    ``com.microsoft::MatMulNBits`` custom op while preserving the original output
    names and cleaning up dead initializers.

    The resolved block size, including per-node overrides, must be a power of
    two and at least 16, as required by ONNX Runtime.
    """

    def __init__(
        self,
        bits: int = 4,
        block_size: int | None = None,
        accuracy_level: int | AccuracyLevel = AccuracyLevel.unset,
        nodes_to_exclude: list[str] | None = None,
        customized_weight_config: dict[str, dict[str, int]] | None = None,
        heartbeat_interval: float = 30.0,
        group_size: int | None = None,
    ):
        self.bits = int(bits)
        self.block_size = int(group_size if group_size is not None else block_size if block_size is not None else 32)
        self.accuracy_level = int(accuracy_level) if accuracy_level is not None else 0
        self.nodes_to_exclude = nodes_to_exclude or []
        self.customized_weight_config = customized_weight_config or {}
        self.heartbeat_interval = float(heartbeat_interval)

    def _resolve_node_config(self, node_name: str | None) -> tuple[int, int]:
        node_cfg = self.customized_weight_config.get(node_name, {}) if node_name else {}
        node_bits = int(node_cfg.get("bits", self.bits))
        node_block_size = int(node_cfg.get("group_size", node_cfg.get("block_size", self.block_size)))
        if node_block_size < 16 or (node_block_size & (node_block_size - 1)) != 0:
            raise ValueError(
                "com.microsoft::MatMulNBits requires block_size (group_size) to be a power of 2 and >= 16, "
                f"got {node_block_size} for node {node_name or '<unnamed>'}."
            )
        return node_bits, node_block_size

    @staticmethod
    def _kquant_block_quant(
        fp32weight: np.ndarray, bits: int, block_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from olive.passes.onnx.kquant_quantization import OnnxKQuantQuantization

        return OnnxKQuantQuantization._kquant_block_quant(fp32weight, bits, block_size)  # pylint: disable=protected-access

    def __call__(self, model: ModelProto) -> ModelProto:
        graph = model.graph
        exclude_exact = set(self.nodes_to_exclude)
        exclude_globs = [pattern for pattern in self.nodes_to_exclude if "*" in pattern or "?" in pattern]

        matmul_nodes = []
        for node in list(graph.node):
            node_name = node.name
            if node_name in exclude_exact or any(
                fnmatch.fnmatchcase(node_name or "", pattern) for pattern in exclude_globs
            ):
                logger.debug("Exclude quantization of %s as specified by nodes_to_exclude.", node_name)
                continue
            if node.op_type == "MatMul":
                matmul_nodes.append(node)

        logger.info(
            "MatMulToMatMulNBits starting: %d MatMul nodes, bits=%d, block_size=%d, excluded=%d, heartbeat_interval=%.1fs",
            len(matmul_nodes),
            self.bits,
            self.block_size,
            len(self.nodes_to_exclude),
            self.heartbeat_interval,
        )

        processed = 0
        total_started = time.perf_counter()
        last_heartbeat = total_started
        qparam_names: dict[tuple[str, int, int], tuple[str, str, str]] = {}
        reserved_names = {value.name for value in [*graph.initializer, *graph.input, *graph.output]}
        reserved_names.update(output for node in graph.node for output in node.output)

        for node in matmul_nodes:
            node_name = node.name
            if len(node.input) < 2:
                logger.debug("Skip quantization of %s: missing weight input.", node_name)
                continue
            weight_name = node.input[1]
            if any(graph_input.name == weight_name for graph_input in graph.input):
                logger.debug("Skip quantization of %s: weight is an overridable graph input.", node_name)
                continue
            weight = None
            for initializer in graph.initializer:
                if initializer.name == weight_name:
                    weight = initializer
                    break
            if weight is None:
                logger.debug("Skip quantization of %s: weight is not an initializer.", node_name)
                continue

            weight_array = onnx.numpy_helper.to_array(weight)
            if len(weight_array.shape) != 2:
                logger.debug("MatMul weight is not 2D. Skip quantization of %s.", node_name)
                continue

            node_bits, node_block_size = self._resolve_node_config(node_name)
            start = time.perf_counter()
            logger.info(
                "Quantizing MatMul %s (%s x %s) with bits=%d block_size=%d",
                node_name or "<unnamed>",
                weight_array.shape[0],
                weight_array.shape[1],
                node_bits,
                node_block_size,
            )
            if (weight_name, node_bits, node_block_size) not in qparam_names:
                packed, scales, zero_points = self._kquant_block_quant(weight_array, node_bits, node_block_size)
                elapsed = time.perf_counter() - start
                logger.info(
                    "Finished qparam pack for %s in %.3fs (packed_shape=%s, scales=%d, zero_points=%d)",
                    node_name or "<unnamed>",
                    elapsed,
                    list(packed.shape),
                    len(scales),
                    len(zero_points),
                )
            processed += 1
            current_time = time.perf_counter()
            if current_time - last_heartbeat >= self.heartbeat_interval:
                logger.info(
                    "MatMulToMatMulNBits heartbeat: processed=%d/%d MatMul weights in %.1fs, current=%s, last_layer=%.3fs",
                    processed,
                    len(matmul_nodes),
                    current_time - total_started,
                    node_name or "<unnamed>",
                    elapsed,
                )
                last_heartbeat = current_time

            quantization_key = (weight_name, node_bits, node_block_size)
            if quantization_key not in qparam_names:
                names = (f"{weight_name}_Q{node_bits}", f"{weight_name}_scales", f"{weight_name}_zero_point")
                suffix_index = 0
                while any(name in reserved_names for name in names):
                    suffix_index += 1
                    prefix = f"{weight_name}_Q{node_bits}_B{node_block_size}"
                    if suffix_index > 1:
                        prefix = f"{prefix}_{suffix_index}"
                    names = (f"{prefix}_Q{node_bits}", f"{prefix}_scales", f"{prefix}_zero_point")
                for name, array in zip(names, (packed, scales, zero_points)):
                    graph.initializer.append(
                        onnx.helper.make_tensor(
                            name,
                            onnx.helper.np_dtype_to_tensor_dtype(array.dtype),
                            list(array.shape),
                            array.flatten().tolist(),
                        )
                    )
                reserved_names.update(names)
                qparam_names[quantization_key] = names
            b_quant_name, scales_name, zero_point_name = qparam_names[quantization_key]
            old_output_name = node.output[0]
            is_graph_output = any(output.name == old_output_name for output in graph.output)
            new_output_name = old_output_name
            if not is_graph_output:
                output_base_name = f"{old_output_name}_Q{node_bits}"
                new_output_name = output_base_name
                output_suffix_index = 1
                while new_output_name in reserved_names:
                    new_output_name = f"{output_base_name}_{output_suffix_index}"
                    output_suffix_index += 1
                reserved_names.add(new_output_name)
            new_node_name = f"{node.name}_Q{node_bits}" if node.name else ""
            new_node = onnx.helper.make_node(
                "MatMulNBits",
                inputs=[node.input[0], b_quant_name, scales_name, zero_point_name],
                outputs=[new_output_name],
                name=new_node_name,
                domain=MSFT_DOMAIN,
                K=weight_array.shape[0],
                N=weight_array.shape[1],
                bits=node_bits,
                block_size=node_block_size,
            )
            if self.accuracy_level > 0:
                new_node.attribute.append(onnx.helper.make_attribute("accuracy_level", int(self.accuracy_level)))

            node.CopyFrom(new_node)

            if not is_graph_output:
                for downstream in graph.node:
                    for i, downstream_input in enumerate(downstream.input):
                        if downstream_input == old_output_name:
                            downstream.input[i] = new_output_name

        used_names: set[str] = set()
        pending_graphs = [graph]
        while pending_graphs:
            current_graph = pending_graphs.pop()
            used_names.update(value.name for value in [*current_graph.input, *current_graph.output])
            for node in current_graph.node:
                used_names.update(name for name in node.input if name)
                for attribute in node.attribute:
                    if attribute.HasField("g"):
                        pending_graphs.append(attribute.g)
                    pending_graphs.extend(attribute.graphs)
        for initializer in list(graph.initializer):
            if initializer.name not in used_names:
                graph.initializer.remove(initializer)

        total_elapsed = time.perf_counter() - total_started
        logger.info(
            "MatMulToMatMulNBits complete: processed=%d/%d MatMul weights in %.3fs",
            processed,
            len(matmul_nodes),
            total_elapsed,
        )
        if processed and not any(opset.domain == MSFT_DOMAIN for opset in model.opset_import):
            model.opset_import.append(onnx.helper.make_opsetid(MSFT_DOMAIN, 1))
        return model


class RemoveQDQ(ProtoSurgeon):
    """Remove QuantizeLinear and DequantizeLinear node pairs from the graph.

    Finds Q->DQ patterns and removes them, directly connecting their inputs/outputs.
    Optionally keeps Clip nodes after graph inputs for value range constraints.
    """

    def __init__(self, keep_clip_after_inputs: bool = False):
        self.keep_clip_after_inputs = keep_clip_after_inputs

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_remove_qdq

        transform_remove_qdq(model, keep_clip_after_inputs=self.keep_clip_after_inputs)
        return model


class MatMulToTransposeConvTranspose(ProtoSurgeon):
    """Replace 2D Gemm/MatMul with Transpose and 1x1 Conv.

    Modification requirement:
    When C==1, convert it to 1x1 Conv using TRANSPOSE + CONV + TRANSPOSE sequence
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_matmul_to_transpose_conv_transpose

        transform_matmul_to_transpose_conv_transpose(model)
        return model


class RemoveIntermediarySqueezeAndUnsqueeze(ProtoSurgeon):
    """Remove all Unsqueeze and Squeeze operations that aren't directly connected to model inputs.

    This optimization removes unnecessary dimension expansion operations in the middle of the graph.
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_remove_intermediary_squeeze_and_unsqueeze

        transform_remove_intermediary_squeeze_and_unsqueeze(model)
        return model


class QDQToClip(ProtoSurgeon):
    """Replace QuantizeLinear-DequantizeLinear pairs with Clip operations.

    Converts Q->DQ patterns to Clip nodes with computed min/max values based on
    quantization scale and zero point, maintaining the same value constraints.
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_qdq_to_clip

        transform_qdq_to_clip(model)
        return model


class RemoveDeqLin(ProtoSurgeon):
    """Remove DequantizeLinear nodes that operate on constant initializers.

    Dequantizes constant initializers at compile time and replaces DequantizeLinear
    nodes with the pre-computed float values, reducing runtime operations.
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_remove_deqlin

        transform_remove_deqlin(model)
        return model


class Non4DModelInputs(ProtoSurgeon):
    """Add Unsqueeze node to model inputs if input is 2D or 3D. Special case is if there's already an Unsqueeze node.

    Ensures all model inputs are 4D by adding Unsqueeze operations:
    - 2D inputs: adds dimensions at positions [0, -1]
    - 3D inputs: adds dimension at position [1]
    Updates existing Unsqueeze nodes if present to maintain 4D output.
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_non4d_model_inputs

        transform_non4d_model_inputs(model)
        return model


class Non4DModelOutputs(ProtoSurgeon):
    """Add Squeeze to non 4D model outputs.

    Ensures model outputs match expected dimensions by adding Squeeze operations:
    - For 2D outputs: squeeze dimensions [0, 3] or [0, 1]
    - For 3D outputs: squeeze dimension [2]
    Handles special case of Squeeze->Clip->Output pattern.
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_non4d_model_outputs

        transform_non4d_model_outputs(model)
        return model


class StandaloneReduceSum(ProtoSurgeon):
    """Set keepdims=1 in the ReduceSum attributes, and increment the axes from [1] to [2].

    Modifies standalone ReduceSum operations (not already transformed) to:
    - Set keepdims=1 to preserve dimensions
    - Change reduction axis from [1] to [2] for DLA compatibility
    - Skip if axes is already [-1] (reduce last dimension)

    TODO: use -axes instead of fixed value
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_standalone_reducesum

        transform_standalone_reducesum(model)
        return model


class Gather(ProtoSurgeon):
    """Change Gather indices from scalar to vector, may need to update axis.

    Transforms Gather operations for DLA compatibility:
    - Converts scalar indices to 1D vector format
    - Updates axis attribute from 1 to 2 when needed
    - Ensures indices are always in array format
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_gather

        transform_gather(model)
        return model


class GatherElements(ProtoSurgeon):
    """Change Gather indices from scalar to vector, may need to update axis.

    Transforms GatherElements operations for DLA compatibility:
    - Converts scalar indices to 1D vector format
    - Reshapes 3D indices to 4D by adding dimension at front
    - Ensures indices match expected tensor format
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_gatherelements

        transform_gatherelements(model)
        return model


class Non4DInitializers(ProtoSurgeon):
    """Expand non-4D initializers to 4D format for DLA compatibility.

    Transforms:
    - 1D [K] → [1x1x1xK] for Div/Sub/Mul operations
    - 2D [CxK] → [KxCx1x1] (transpose and reshape) for most operations
    - 2D [K,C] → [1,1,K,C] for Gemm operations
    - 3D → 4D by adding dimension at front

    Skips MatMul inputs and only expands initializers used by specific operations.
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_non4d_initializers

        transform_non4d_initializers(model)
        return model


class RemoveAllTensorValueShapes(ProtoSurgeon):
    """Remove all tensor shape information from value_info.

    Clears shape fields from all value_info entries in the graph, useful for
    models where shape inference is not needed or causes issues.
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_remove_all_tensor_value_shapes

        transform_remove_all_tensor_value_shapes(model)
        return model


class Non4DReshape(ProtoSurgeon):
    """Convert 3D Reshape operations to 4D for DLA compatibility.

    Updates Reshape nodes with 3D target shapes to 4D by inserting 1 at the
    appropriate position (e.g., [-1, 512, 768] -> [1, -1, 512, 768]).
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_non4d_reshape

        transform_non4d_reshape(model)
        return model


class Non4DExpand(ProtoSurgeon):
    """Convert 3D Expand operations to 4D for DLA compatibility.

    Updates Expand nodes with 3D shapes to 4D by inserting 1 at dimension 0
    (e.g., [2, 3, 4] -> [1, 2, 3, 4]).
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_non4d_expand

        transform_non4d_expand(model)
        return model


class Non4DTranspose(ProtoSurgeon):
    """Update Transpose permutation attributes for non-4D tensors.

    Adjusts perm attribute of Transpose nodes to handle 4D tensors:
    - 2D: [T0, T1] -> [0, 1, T0 + 2, T1 + 2]
    - 3D: [T0, T1, T2] -> [0, T0 + 1, T1 + 1, T2 + 1]

    Ensures transpose operations work correctly when tensors are expanded to 4D.
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_non4d_transpose

        transform_non4d_transpose(model)
        return model


class Non4DSlice(ProtoSurgeon):
    """Transform Slice axes of non4D tensors.

    Updates Slice operations to work with 4D tensors:
    - Changes axes from specific dimensions to [-1] (last dimension)
    - Only processes nodes not already transformed
    - Ensures slicing operations remain valid after tensor expansion
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_non4d_slice

        transform_non4d_slice(model)
        return model


class Non4DLpNorm(ProtoSurgeon):
    """Transform LpNormalization axes of non4D tensors.

    Updates LpNormalization operations for 4D tensor compatibility:
    - Changes axis attribute to -1 (last dimension)
    - Ensures normalization occurs along the correct dimension
    after tensor expansion to 4D
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_non4d_lpnorm

        transform_non4d_lpnorm(model)
        return model


class Flatten(ProtoSurgeon):
    """Flatten to Reshape.

    Replaces Flatten operations with Reshape operations using shape [1, 1, 1, -1].
    This maintains compatibility with DLA which may not support Flatten directly,
    while preserving the flattening behavior.
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_flatten

        transform_flatten(model)
        return model


class AddIntermediateTensorsToOutputs(ProtoSurgeon):
    """Debug function to add intermediate tensors to outputs.

    Exposes intermediate tensor values as model outputs for debugging:
    - Can specify specific tensors to add via intermediate_tensor_to_add list
    - If not specified, adds all intermediate tensors from node outputs
    - Useful for inspecting values at different stages of the graph
    """

    def __init__(self, intermediate_tensor_to_add: list = None):
        self.intermediate_tensor_to_add = intermediate_tensor_to_add

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_add_intermediate_tensors_to_outputs

        transform_add_intermediate_tensors_to_outputs(model, intermediate_tensor_to_add=self.intermediate_tensor_to_add)
        return model


class ReshapeReduceSum(ProtoSurgeon):
    """Transform Reshape-ReduceSum pattern to parallel Slice-ReduceSum-Concat for DLA.

    Splits a Reshape-ReduceSum operation into parallel paths to improve DLA performance:
    - Replaces single Reshape-ReduceSum with two parallel Slice operations
    - Each slice processes part of the data with ReduceSum
    - Results are concatenated to produce the same output
    - Enables better parallelization on DLA hardware
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_reshape_reducesum

        transform_reshape_reducesum(model)
        return model


class ReshapeClipReduceSum(ProtoSurgeon):
    """Transform Reshape-Clip-ReduceSum pattern to parallel paths for DLA optimization.

    Similar to ReshapeReduceSum but includes Clip operation:
    - Splits Reshape-Clip-ReduceSum into two parallel processing paths
    - Each path: Slice -> Clip -> ReduceSum
    - Maintains numerical equivalence while improving DLA parallelization
    - Useful for quantized models where Clip enforces value ranges
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_reshape_clip_reducesum

        transform_reshape_clip_reducesum(model)
        return model


class ReduceMax(ProtoSurgeon):
    """Add Reshape after ReduceMax operations for DLA compatibility.

    Modifies ReduceMax operations to ensure output shape compatibility:
    - Adds a Reshape node after ReduceMax with shape [1,1,1,3600]
    - Updates axes to [3] and keepdims to 1
    - Ensures ReduceMax output has the expected 4D shape for DLA
    - Hardcoded output shape may need adjustment for different models
    """

    def __call__(self, model: ModelProto):
        from olive.passes.onnx.dla_transforms import transform_reducemax

        transform_reducemax(model)
        return model


class TieWordEmbeddings(Surgeon):
    """Tie word embeddings.

    Only supports when the embeddings are not quantized or when both are quantized
    using GatherBlockQuantized and MatMulNBits
    """

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph

        # support both "input_ids" and "input_embeds"/"inputs_embeds" as input names
        graph_inputs = {value.name: value for value in graph.inputs}
        input_value = None
        for candidate in ("input_ids", "input_embeds", "inputs_embeds"):
            if candidate in graph_inputs:
                input_value = graph_inputs[candidate]
                break

        logits_value = None
        for output in graph.outputs:
            if output.name == "logits":
                logits_value = output
                break

        if input_value is None or logits_value is None:
            return model

        embed_node, embed_op_type = self.get_node_op_type(
            [use.node for use in input_value.uses()], ["Gather", "GatherBlockQuantized"], 0
        )
        if embed_node is None:
            return model

        logits_producer = logits_value.producer()
        lm_head_node, lm_head_op_type = self.get_node_op_type(
            [logits_producer] if logits_producer is not None else [], ["MatMul", "MatMulNBits"], 1
        )
        if lm_head_node is None:
            return model

        # skip if one is quantized and the other is not
        if (embed_op_type, lm_head_op_type) not in [
            ("Gather", "MatMul"),
            ("GatherBlockQuantized", "MatMulNBits"),
        ]:
            return model

        if embed_op_type == "Gather" and lm_head_op_type == "MatMul":
            return self.handle_unquantized(model, embed_node, lm_head_node)
        return self.handle_quantized(model, embed_node, lm_head_node)

    def get_node_op_type(
        self, candidates: list[ir.Node], supported_ops: list[str], input_idx: int
    ) -> tuple[ir.Node | None, str | None]:
        for node in candidates:
            if node is None or node.op_type not in supported_ops:
                continue
            if input_idx >= len(node.inputs):
                continue
            weight = node.inputs[input_idx]
            if weight is None or weight.const_value is None:
                continue
            return node, node.op_type
        return None, None

    def handle_unquantized(self, model: ir.Model, embed_node: ir.Node, lm_head_node: ir.Node) -> ir.Model:
        graph = model.graph
        embed_weight = embed_node.inputs[0]
        lm_head_weight = lm_head_node.inputs[1]

        if not self.equal_weights(embed_weight, lm_head_weight, transpose=True):
            logger.debug("Weights are not the same, cannot tie them")
            return model

        logger.debug("Tying weights")
        out_feat, in_feat = self.get_shape_ints(embed_weight)

        logits_output = lm_head_node.outputs[0]
        lm_head_input = lm_head_node.inputs[0]

        # add a reshape before the lm head to make the input 2D
        prereshape_name = ProtoSurgeon.create_new_name(lm_head_node.name, "MatMul", "Reshape_pre")
        prereshape_output = self.add_reshape_node(graph, prereshape_name, lm_head_input, [-1, in_feat])

        # add gemm node to replace matmul
        gemm_name = lm_head_node.name.replace("MatMul", "Gemm")
        gemm_output_name = f"{gemm_name}_output"
        gemm_node = ir.node(
            "Gemm",
            inputs=[prereshape_output, embed_weight],
            attributes={"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 1},
            name=gemm_name,
        )
        gemm_node.outputs[0].name = gemm_output_name
        graph.append(gemm_node)

        # need to get the original input shape to reshape back
        input_shape_name = lm_head_node.name.replace("MatMul", "Shape")
        input_shape_output_name = f"{input_shape_name}_output"
        shape_node = ir.node("Shape", inputs=[lm_head_input], name=input_shape_name)
        shape_node.outputs[0].name = input_shape_output_name
        graph.append(shape_node)

        # get all but the last dimension from the input shape
        slice_name = ProtoSurgeon.create_new_name(lm_head_node.name, "MatMul", "Slice")
        slice_output_name = f"{slice_name}_output"
        slice_inputs = [shape_node.outputs[0]]
        for key, value in {
            "start": np.array([0], dtype=np.int64),
            "ends": np.array([-1], dtype=np.int64),
            "axes": np.array([0], dtype=np.int64),
            "steps": np.array([1], dtype=np.int64),
        }.items():
            initializer_name = f"{slice_name}_{key}"
            slice_inputs.append(self.add_initializer(graph, initializer_name, value))
        slice_node = ir.node("Slice", inputs=slice_inputs, name=slice_name)
        slice_node.outputs[0].name = slice_output_name
        graph.append(slice_node)

        # output shape is concat of sliced shape and out_feat
        concat_name = ProtoSurgeon.create_new_name(lm_head_node.name, "MatMul", "Concat")
        concat_output_name = f"{concat_name}_output"
        out_feat_init = self.add_initializer(graph, f"{concat_name}_out_feat", np.array([out_feat], dtype=np.int64))
        concat_node = ir.node(
            "Concat",
            inputs=[slice_node.outputs[0], out_feat_init],
            attributes={"axis": 0},
            name=concat_name,
        )
        concat_node.outputs[0].name = concat_output_name
        graph.append(concat_node)

        # add reshape after gemm to restore original shape
        post_reshape_name = ProtoSurgeon.create_new_name(lm_head_node.name, "MatMul", "Reshape_post")
        post_reshape_output = self.add_reshape_node(
            graph, post_reshape_name, gemm_node.outputs[0], concat_node.outputs[0]
        )
        # carry over the value info from the original lm head output
        post_reshape_output.type = logits_output.type
        post_reshape_output.shape = logits_output.shape

        # redirect consumers of lm head output to post reshape output
        for use in list(logits_output.uses()):
            use.node.replace_input_with(use.idx, post_reshape_output)

        # swap the graph output from the lm head output to the post reshape output
        logits_name = logits_output.name
        output_idx = list(graph.outputs).index(logits_output)
        graph.outputs[output_idx] = post_reshape_output
        # remove the now-unused lm head node and rename post reshape output to logits
        graph.remove(lm_head_node, safe=True)
        post_reshape_output.name = logits_name

        RemoveUnusedNodesPass()(model)
        TopologicalSortPass()(model)
        return model

    def handle_quantized(self, model: ir.Model, embed_node: ir.Node, lm_head_node: ir.Node) -> ir.Model:
        graph = model.graph
        embed_inputs = list(embed_node.inputs)
        lm_head_inputs = list(lm_head_node.inputs)
        if len(embed_inputs) != len(lm_head_inputs):
            logger.debug("Different number of inputs. Cannot tie embeddings.")
            return model

        # align embedding (data, scales, zero_points, ...) and lm head (weight, scales, zero_points, ...) inputs
        embed_aligned = embed_inputs[0:1] + embed_inputs[2:]
        lm_head_aligned = lm_head_inputs[1:]

        for embed_init, lm_head_init in zip(embed_aligned, lm_head_aligned):
            # won't support old gatherblockquantized which uses uint4 data, it has different packing
            if not self.equal_weights(embed_init, lm_head_init):
                logger.debug(
                    "Initializer %s and %s are not equal. Cannot tie embeddings.",
                    embed_init.name,
                    lm_head_init.name,
                )
                return model

        logger.debug("Tying quantized weights")

        # point both to the same scales and zero points, use the embedding ones since it has 2D shapes
        # some matmulnbits quantizers still use old 1D scales/zero points
        for embed_init, lm_head_init in zip(embed_aligned[1:], lm_head_aligned[1:]):
            if embed_init is lm_head_init or embed_init.name == lm_head_init.name:
                continue
            for idx, value in enumerate(lm_head_node.inputs):
                if value is lm_head_init:
                    lm_head_node.replace_input_with(idx, embed_init)
                    break

        # need a reshape for the qweight, MatNBits expects 3D weights but GatherBlockQuantized uses 2D weights
        # doesn't matter which one since ORT constant folds the reshape and duplicates the initializer during session creation
        lm_head_weight = lm_head_inputs[1]
        reshape_output = self.add_reshape_node(
            graph,
            ProtoSurgeon.create_new_name(lm_head_node.name, "MatMulNBits", "Reshape_tied"),
            embed_aligned[0],
            self.get_shape_ints(lm_head_weight),
            lm_head_weight.type.dtype if lm_head_weight.type is not None else None,
        )
        lm_head_node.replace_input_with(1, reshape_output)

        RemoveUnusedNodesPass()(model)
        TopologicalSortPass()(model)
        return model

    @staticmethod
    def add_initializer(graph: ir.Graph, name: str, array: np.ndarray) -> ir.Value:
        value = ir.Value(name=name, const_value=ir.tensor(array, name=name))
        graph.register_initializer(value)
        return value

    @staticmethod
    def add_reshape_node(
        graph: ir.Graph,
        node_name: str,
        input_value: ir.Value,
        target_shape: list[int] | ir.Value,
        output_elem_type: ir.DataType | None = None,
    ) -> ir.Value:
        """Add a reshape node to the graph.

        :param graph: The IR graph.
        :param node_name: The name of the reshape node.
        :param input_value: The input value to reshape.
        :param target_shape: The target shape, either a list of ints or an existing IR value.
        :param output_elem_type: The element type of the output tensor. If None, value info will not be added.
        :return: The output value after reshaping.
        """
        if isinstance(target_shape, ir.Value):
            shape_value = target_shape
            static_shape = None
        else:
            static_shape = list(target_shape)
            shape_value = TieWordEmbeddings.add_initializer(
                graph, f"{node_name}_shape", np.array(static_shape, dtype=np.int64)
            )
        reshape_output_name = f"{node_name}_output"
        reshape_node = ir.node("Reshape", inputs=[input_value, shape_value], name=node_name)
        reshape_node.outputs[0].name = reshape_output_name
        if static_shape is not None and output_elem_type is not None:
            reshape_node.outputs[0].shape = ir.Shape(static_shape)
            reshape_node.outputs[0].type = ir.TensorType(output_elem_type)
        graph.append(reshape_node)
        return reshape_node.outputs[0]

    @staticmethod
    def get_shape_ints(value: ir.Value) -> list[int]:
        return [dim.value if isinstance(dim, ir.SymbolicDim) else dim for dim in value.shape]

    def equal_weights(self, init0: ir.Value, init1: ir.Value, transpose: bool = False) -> bool:
        shape0, shape1 = self.get_shape_ints(init0), self.get_shape_ints(init1)
        if np.prod(shape0) != np.prod(shape1):
            # this will fail if GatherBlockQuantized uses uint4 packing, our quantizer doesn't use that
            # only case is the onnx default mnb quantizer but it uses different algos for gather vs matmul
            # so weight don't match anyway
            return False

        arr0 = init0.const_value.numpy()
        arr1 = init1.const_value.numpy()
        if transpose:
            arr0 = arr0.T
        return np.array_equal(arr0.ravel(), arr1.ravel())


class QuantizeEmbeddingInt8(Surgeon):
    """Quantize FP16 embedding to INT8 using GatherBlockQuantized.

    Replaces the Gather op for embed_tokens with a GatherBlockQuantized op
    that uses per-block INT8 quantization (block_size=32).
    """

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph

        # Find embedding Gather node
        gather = next(
            (node for node in graph if node.op_type == "Gather" and "embed_tokens" in (node.name or "")), None
        )
        if gather is None:
            logger.warning("No embed_tokens Gather node found, skipping QuantizeEmbeddingInt8")
            return model

        embed_weight = gather.inputs[0]
        if embed_weight is None or embed_weight.name not in graph.initializers or embed_weight.const_value is None:
            logger.warning("Embedding weight initializer not found, skipping QuantizeEmbeddingInt8")
            return model

        # Check if already quantized
        if embed_weight.const_value.dtype not in (ir.DataType.FLOAT16, ir.DataType.FLOAT):
            logger.info("Embedding is not FP16/FP32, skipping QuantizeEmbeddingInt8")
            return model

        embed = embed_weight.const_value.numpy().astype(np.float32)
        vocab_size, hidden_size = embed.shape
        block_size = 32

        if hidden_size % block_size != 0:
            logger.warning("hidden_size %d not divisible by block_size %d, skipping", hidden_size, block_size)
            return model

        num_blocks = hidden_size // block_size

        # Preserve the model's float dtype for scales so downstream ops (LayerNorm, MatMul, ...)
        # receive the dtype they expect. FP16 model -> FP16 scales; FP32 model -> FP32 scales.
        scales_dtype = np.float16 if embed_weight.const_value.dtype == ir.DataType.FLOAT16 else np.float32

        logger.info(
            "Quantizing embedding %s (%dx%d) from %s to INT8 (block_size=%d)",
            embed_weight.name,
            vocab_size,
            hidden_size,
            "FP16" if scales_dtype == np.float16 else "FP32",
            block_size,
        )

        # Per-block INT8 quantization (asymmetric with zero_point=128 for GatherBlockQuantized)
        blocked = embed.reshape(vocab_size, num_blocks, block_size)
        scales = (np.abs(blocked).max(axis=2) / 127.0).astype(scales_dtype)
        scales_f32 = scales.astype(np.float32)
        # Avoid division by zero
        scales_f32 = np.where(scales_f32 == 0, 1.0, scales_f32)
        q = np.clip(np.round(blocked / scales_f32[:, :, None]), -128, 127).astype(np.int8)
        # GatherBlockQuantized expects unsigned uint8 with zero_point offset
        q_uint8 = (q.astype(np.int16) + 128).astype(np.uint8)
        q_flat = q_uint8.reshape(vocab_size, hidden_size)
        # Zero point tensor: 128 for all blocks (symmetric around 128)
        zero_points = np.full((vocab_size, num_blocks), 128, dtype=np.uint8)

        old_size_mb = embed.nbytes / (1024 * 1024)
        new_size_mb = (q_flat.nbytes + scales.nbytes + zero_points.nbytes) / (1024 * 1024)
        logger.info(
            "Embedding: %.0f MB -> %.0f MB (saved %.0f MB)", old_size_mb, new_size_mb, old_size_mb - new_size_mb
        )

        # Create new initializers
        qweight_name = embed_weight.name + "_Q8"
        scales_name = embed_weight.name + "_scales"
        zp_name = embed_weight.name + "_zp"
        qweight = ir.Value(name=qweight_name, const_value=ir.tensor(q_flat, name=qweight_name))
        scales_value = ir.Value(name=scales_name, const_value=ir.tensor(scales, name=scales_name))
        zp_value = ir.Value(name=zp_name, const_value=ir.tensor(zero_points, name=zp_name))
        graph.initializers[qweight_name] = qweight
        graph.initializers[scales_name] = scales_value
        graph.initializers[zp_name] = zp_value

        # Ensure com.microsoft opset is declared without downgrading an existing version
        model.opset_imports[MSFT_DOMAIN] = max(model.opset_imports.get(MSFT_DOMAIN, 0), 1)

        # Create GatherBlockQuantized node
        gather_output = gather.outputs[0]
        gbq_output = gather_output.name + "_gbq"
        gbq_name = gather.name.replace("Gather", "GatherBlockQuantized") if gather.name else ""
        gbq_node = ir.Node(
            MSFT_DOMAIN,
            "GatherBlockQuantized",
            inputs=[qweight, gather.inputs[1], scales_value, zp_value],
            attributes=[
                ir.AttrInt64("bits", 8),
                ir.AttrInt64("block_size", block_size),
                ir.AttrInt64("gather_axis", 0),
                ir.AttrInt64("quantize_axis", 1),
            ],
            num_outputs=1,
            name=gbq_name,
        )
        gbq_node.outputs[0].name = gbq_output
        if gather_output.type is not None and gather_output.dtype is not None:
            gbq_node.outputs[0].type = gather_output.type
        if gather_output.shape is not None and gather_output.dtype is not None:
            gbq_node.outputs[0].shape = gather_output.shape
        graph.append(gbq_node)

        # Rewire consumers from old Gather output to new GBQ output and remove old node
        gather_output.replace_all_uses_with(gbq_node.outputs[0], replace_graph_outputs=False)
        graph.remove(gather, safe=True)
        # Old FP16 embedding weight is auto-cleaned since no consumers remain
        if embed_weight.name in graph.initializers and next(iter(embed_weight.uses()), None) is None:
            del graph.initializers[embed_weight.name]

        TopologicalSortPass()(model)
        logger.info("Replaced Gather with GatherBlockQuantized (INT8)")
        return model


class ShareEmbeddingLmHead(Surgeon):
    """Share INT8 embedding weight with lm_head by converting lm_head to INT8 MatMulNBits.

    Must be applied AFTER QuantizeEmbeddingInt8. Replaces the lm_head's INT4
    MatMulNBits with an INT8 MatMulNBits that references the same quantized
    weight as the embedding's GatherBlockQuantized, eliminating duplicate storage.
    """

    def call_ir(self, model: ir.Model) -> ir.Model:
        graph = model.graph

        # Find embedding GatherBlockQuantized
        gbq = next(
            (node for node in graph if node.op_type == "GatherBlockQuantized" and "embed_tokens" in (node.name or "")),
            None,
        )
        if gbq is None:
            logger.warning("No embed_tokens GatherBlockQuantized node found, skipping ShareEmbeddingLmHead")
            return model

        gbq_bits = gbq.attributes["bits"].value if "bits" in gbq.attributes else 8
        gbq_block_size = gbq.attributes["block_size"].value if "block_size" in gbq.attributes else 32

        if gbq_bits != 8:
            logger.warning("Embedding is not INT8, cannot share with lm_head")
            return model

        # Get embedding weight, scales, zero_points names
        embed_weight = gbq.inputs[0]
        embed_scales = gbq.inputs[2]
        embed_zp = gbq.inputs[3] if len(gbq.inputs) > 3 else None

        # Get embedding weight shape to determine K and N
        if embed_weight is None or embed_weight.name not in graph.initializers or embed_weight.const_value is None:
            logger.warning("Could not find embedding weight initializer")
            return model

        embed_weight_array = embed_weight.const_value.numpy()

        vocab_size, hidden_size = embed_weight_array.shape  # [V, H] for INT8
        num_blocks = hidden_size // gbq_block_size

        # Find lm_head MatMulNBits node
        lm_head = next(
            (node for node in graph if node.op_type == "MatMulNBits" and "lm_head" in (node.name or "")), None
        )
        if lm_head is None:
            logger.warning("No lm_head MatMulNBits found")
            return model

        # Check if already shared (idempotency): lm_head weight input references embedding weight
        lm_head_weight_name = lm_head.inputs[1].name if lm_head.inputs[1] is not None else ""
        lm_head_scales_name = lm_head.inputs[2].name if lm_head.inputs[2] is not None else ""
        if embed_weight.name in lm_head_weight_name or lm_head_scales_name == embed_scales.name:
            logger.info("lm_head already shares weights with embedding, skipping ShareEmbeddingLmHead")
            return model

        # Get old lm_head attributes
        logger.info(
            "Sharing embedding with lm_head: lm_head INT%d (%dx%d, bs=%d) -> INT8 (shared with embedding)",
            lm_head.attributes["bits"].value if "bits" in lm_head.attributes else 0,
            lm_head.attributes["N"].value if "N" in lm_head.attributes else 0,
            lm_head.attributes["K"].value if "K" in lm_head.attributes else 0,
            lm_head.attributes["block_size"].value if "block_size" in lm_head.attributes else 0,
        )

        # MatMulNBits needs [N, K_blocks, block_size] but GBQ weight is [V, H].
        # Add a Reshape node to convert, referencing the SAME embedding weight.
        reshape_shape_name = "lm_head.MatMulNBits.reshape_shape"
        reshape_shape = np.array([vocab_size, num_blocks, gbq_block_size], dtype=np.int64)
        reshape_shape_value = ir.Value(
            name=reshape_shape_name, const_value=ir.tensor(reshape_shape, name=reshape_shape_name)
        )
        graph.initializers[reshape_shape_name] = reshape_shape_value

        reshape_output = "lm_head.MatMulNBits.reshaped_weight"
        reshape_node = ir.Node(
            "",
            "Reshape",
            inputs=[embed_weight, reshape_shape_value],
            num_outputs=1,
            name="lm_head/Reshape_shared_weight",
        )
        reshape_node.outputs[0].name = reshape_output
        graph.append(reshape_node)

        # Scales and zp: reuse embedding's directly
        inputs = [lm_head.inputs[0], reshape_node.outputs[0], embed_scales]
        if embed_zp is not None:
            inputs.append(embed_zp)

        # Ensure com.microsoft opset is declared without downgrading an existing version
        model.opset_imports[MSFT_DOMAIN] = max(model.opset_imports.get(MSFT_DOMAIN, 0), 1)

        # Create new INT8 MatMulNBits node
        lm_head_output = lm_head.outputs[0]
        new_lm_head_output = lm_head_output.name + "_shared"
        new_lm_head_name = lm_head.name + "_shared" if lm_head.name else ""
        attributes = [
            ir.AttrInt64("bits", 8),
            ir.AttrInt64("block_size", gbq_block_size),
            ir.AttrInt64("K", hidden_size),
            ir.AttrInt64("N", vocab_size),
        ]
        # Copy accuracy_level if present
        if "accuracy_level" in lm_head.attributes:
            attributes.append(ir.AttrInt64("accuracy_level", lm_head.attributes["accuracy_level"].value))
        new_lm_head = ir.Node(
            MSFT_DOMAIN,
            "MatMulNBits",
            inputs=inputs,
            attributes=attributes,
            num_outputs=1,
            name=new_lm_head_name,
        )
        new_lm_head.outputs[0].name = new_lm_head_output
        if lm_head_output.type is not None and lm_head_output.dtype is not None:
            new_lm_head.outputs[0].type = lm_head_output.type
        if lm_head_output.shape is not None and lm_head_output.dtype is not None:
            new_lm_head.outputs[0].shape = lm_head_output.shape
        graph.append(new_lm_head)

        # Copy value info from old output to new output (needed for graph output serialization)
        if lm_head_output.type is not None and lm_head_output.dtype is not None:
            new_lm_head.outputs[0].type = lm_head_output.type
        if lm_head_output.shape is not None and lm_head_output.dtype is not None:
            new_lm_head.outputs[0].shape = lm_head_output.shape

        # Rewire consumers and remove old node
        old_inputs = [inp for inp in lm_head.inputs if inp is not None]
        if lm_head_output in graph.outputs:
            graph.outputs.remove(lm_head_output)
            lm_head_output.replace_all_uses_with(new_lm_head.outputs[0], replace_graph_outputs=False)
            graph.remove(lm_head, safe=True)
            new_lm_head.outputs[0].name = lm_head_output.name
            graph.outputs.append(new_lm_head.outputs[0])
        else:
            lm_head_output.replace_all_uses_with(new_lm_head.outputs[0], replace_graph_outputs=False)
            graph.remove(lm_head, safe=True)
        # Old lm_head initializers are auto-cleaned since no consumers remain
        for value in old_inputs:
            if value.name in graph.initializers and next(iter(value.uses()), None) is None:
                del graph.initializers[value.name]

        TopologicalSortPass()(model)
        logger.info("lm_head now uses INT8 MatMulNBits (shared quantization with embedding)")
        return model


class ReciprocalMulToDiv(RewriteRuleSurgeon):
    """Replace Reciprocal(x) * a  with  Div(a, x).

    Before:
        [x] --> Reciprocal --> Mul --> [out]
                               ^
                               |
                              [a]

    After:
        [a] --> Div --> [out]
                 ^
                 |
                [x]

    Why this is needed:
        PyTorch's ``torch.rsqrt()`` (used by Qwen2.5-VL's ``Qwen2RMSNorm``) decomposes to
        ``Sqrt -> Reciprocal -> Mul`` in ONNX.  ORT's ``SimplifiedLayerNormFusion`` only
        matches the pattern ``Pow -> ReduceMean -> Add -> Sqrt -> Div -> Mul`` — it does
        **not** recognize the ``Reciprocal -> Mul`` variant (confirmed on ORT main as of
        2025-06).  This pass canonicalizes the graph so that the fusion fires, replacing
        decomposed RMSNorm with a single ``SimplifiedLayerNormalization`` op.

    When to use:
        Run **before** ``OrtTransformersOptimization`` on models whose normalization layers
        export ``rsqrt`` as ``Reciprocal`` (e.g. HuggingFace models using ``torch.rsqrt``).
    """

    def rules(self) -> pattern.RewriteRuleSet:
        def _pattern(op, x, a):
            # Match a * Reciprocal(x); commute=True also matches Reciprocal(x) * a.
            return op.Mul(a, op.Reciprocal(x))

        def _replacement(op, x, a):
            return op.Div(a, x)

        return pattern.RewriteRuleSet([pattern.RewriteRule(_pattern, _replacement)], commute=True)


class DeduplicateSubgraphInitializers(ProtoSurgeon):
    """Remove duplicate initializers in Loop / If / Scan subgraphs.

    Why this is needed:
        ORT's graph optimizer (constant folding, shape inference, etc.) may copy
        initializers into subgraphs that already contain them, creating entries with
        identical names.  ORT's ``ConstantSharing`` pass explicitly skips subgraph
        usage (``constant_sharing.cc``: "If usage is from subgraph, skip it now"),
        so these duplicates are never cleaned up.  Duplicate initializers violate
        the ONNX spec's unique-name requirement and can cause validation failures
        or silent data corruption.

    What it does:
        For every ``Loop`` / ``If`` / ``Scan`` subgraph, keeps the first initializer
        with a given name and removes all subsequent duplicates.

    When to use:
        Run **after** ``OrtTransformersOptimization`` (which introduces the duplicates)
        and **before** any pass that serializes or validates the model.
    """

    def __call__(self, model: ModelProto):
        removed = 0
        for node in model.graph.node:
            for attr in node.attribute:
                if attr.g and attr.g.initializer:
                    seen = set()
                    to_remove = []
                    for init in attr.g.initializer:
                        if init.name in seen:
                            to_remove.append(init)
                        else:
                            seen.add(init.name)
                    for init in to_remove:
                        attr.g.initializer.remove(init)
                        removed += 1
        if removed > 0:
            logger.debug("Removed %d duplicate subgraph initializers", removed)
        return model


class DeduplicateNodes(ProtoSurgeon):
    """Remove nodes whose output tensors are already produced by an earlier node.

    Before (invalid — two nodes define the same tensor ``/Cast_output_0``):
        NodeA  -->  Cast  --> /Cast_output_0
        NodeB  -->  Cast  --> /Cast_output_0   (duplicate, removed)

    After:
        NodeA  -->  Cast  --> /Cast_output_0

    Why this is needed:
        ORT's ``convert_float_to_float16`` (``float16.py``) may insert identical
        ``Cast`` nodes in parallel branches that each declare the same output tensor
        name.  The ONNX spec requires every tensor to have a unique producer; loading
        a model with duplicate producers causes ``onnxruntime.InferenceSession`` to
        fail with a duplicate-definition error.

    What it does:
        Scans nodes in graph order and records each output tensor name.  If a later
        node produces a tensor name that was already seen, the entire node is removed.

    When to use:
        Run **after** ``OnnxFloatToFloat16`` as a cleanup step.
    """

    def __call__(self, model: ModelProto):
        output_seen: set[str] = set()
        indices_to_remove: list[int] = []
        for i, node in enumerate(model.graph.node):
            dup = False
            for o in node.output:
                if o and o in output_seen:
                    dup = True
                    break
                if o:
                    output_seen.add(o)
            if dup:
                indices_to_remove.append(i)
        for i in reversed(indices_to_remove):
            del model.graph.node[i]
        if indices_to_remove:
            logger.debug("Removed %d duplicate nodes", len(indices_to_remove))
        return model


class PackedAttentionToLoopMHA(Surgeon):
    """Replace custom::PackedAttention with a loop calling com.microsoft::MultiHeadAttention.

    This surgery expands the custom PackedAttention operation into a loop that processes
    each sequence segment separately using MultiHeadAttention.

    Input shapes:
        - query_states, key_states, value_states: [B, num_heads, seq_len, head_dim]
        - cu_seqlens: [num_segments + 1] cumulative sequence lengths

    Output shape:
        - attn_output: [B, seq_len, num_heads, head_dim]
    """

    def call_ir(self, model: ir.Model) -> ir.Model:
        # Get the opset version from the model
        opset_version = model.opset_imports.get("", 20)

        custom = onnxscript.values.Opset(OpType.Custom, 1)
        op = onnxscript.values.Opset("", opset_version)
        msft_op = onnxscript.values.Opset(MSFT_DOMAIN, 1)

        @onnxscript.script(opset=custom)
        def PackedAttention(  # noqa: N802
            query_states,
            key_states,
            value_states,
            cu_seqlens,
            scale: float,
            num_heads: int,
        ):
            # Shapes of input Q/K/V: [B, num_heads, seq_len, head_dim]

            # Convert Q/K/V to shape [B, seq_len, num_heads*head_dim]
            to_3d_shape = op.Constant(value_ints=[0, 0, -1])
            query_transposed = op.Transpose(query_states, perm=[0, 2, 1, 3])
            output_shape = op.Shape(query_transposed)
            query_3d = op.Reshape(query_transposed, to_3d_shape)
            value_3d = op.Reshape(op.Transpose(value_states, perm=[0, 2, 1, 3]), to_3d_shape)
            key_3d = op.Reshape(op.Transpose(key_states, perm=[0, 2, 1, 3]), to_3d_shape)

            num_patches = op.Size(cu_seqlens) - 1
            seq_axis = op.Constant(value_ints=[1])
            seq_axis_int32 = op.Cast(seq_axis, to=onnx.TensorProto.INT32)
            attn_output = op.Slice(value_3d, [0], [0], seq_axis)  # Initialize empty output
            for i in range(num_patches):
                i_1d = op.Reshape(i, [1])
                i_plus_1_1d = i_1d + 1
                start = op.Gather(cu_seqlens, i_1d, axis=0)
                end = op.Gather(cu_seqlens, i_plus_1_1d, axis=0)

                query_i = op.Slice(query_3d, start, end, seq_axis_int32)
                key_i = op.Slice(key_3d, start, end, seq_axis_int32)
                value_i = op.Slice(value_3d, start, end, seq_axis_int32)

                mha_output = msft_op.MultiHeadAttention(
                    query_i,
                    key_i,
                    value_i,
                    num_heads=num_heads,
                    scale=scale,
                )
                attn_output = op.Concat(attn_output, mha_output, axis=1)
            return op.Reshape(attn_output, output_shape)  # [B, seq_len, num_heads, head_dim]

        # Update the functions into the model
        irfunctions: list[ir.Function] = [ir.from_proto(PackedAttention.to_function_proto())]
        model_functions = model.functions

        if len(model_functions) != 0:
            raise ValueError("Input model cannot have model-local functions.")
        for func in irfunctions:
            model_functions[func.identifier()] = func

        InlinePass()(model)
        RemoveUnusedOpsetsPass()(model)
        return model


class PackedAttentionToPackedMHA(Surgeon):
    """Replace custom::PackedAttention with com.microsoft::PackedMultiHeadAttention.

    This surgery expands the custom PackedAttention operation into a single
    PackedMultiHeadAttention call with computed token offsets.

    Input shapes:
        - query, key, value: [B=1, num_heads, seq_len, head_dim]
        - cu_seqlens: [num_segments + 1] cumulative sequence lengths

    Output shape:
        - attn_output: [B, seq_len, num_heads, head_dim]
    """

    def call_ir(self, model: ir.Model) -> ir.Model:
        # Get the opset version from the model
        opset_version = model.opset_imports.get("", 20)

        custom = onnxscript.values.Opset(OpType.Custom, 1)
        op = onnxscript.values.Opset("", opset_version)
        msft_op = onnxscript.values.Opset(MSFT_DOMAIN, 1)

        @onnxscript.script(opset=custom)
        def PackedAttention(query, key, value, cu_seqlens, scale: float, num_heads: int):  # noqa: N802
            # Shapes of input Q/K/V: [B=1, num_heads, seq_len, head_dim]
            num_patches = op.Cast(op.Size(cu_seqlens), to=onnx.TensorProto.INT32) - 1
            # Identify lengths of each patch and max length
            starts = op.Slice(cu_seqlens, [0], [-1], [0])  # [num_patches]
            ends = op.Slice(cu_seqlens, [1], [9223372036854775807], [0])  # [num_patches]
            lengths = ends - starts  # [num_patches]
            max_length = op.ReduceMax(lengths, [0], keepdims=0)  # [1]
            # Create token_offset required by the PackedMultiHeadAttention op
            # First create matrix: [
            #    [0, 1, 2, ..., max_length-1],
            #    [max_length, max_length+1, ..., 2*max_length-1],
            #    ... ]
            rows = op.Range(0, num_patches, 1)  # [num_patches]
            rows_2d = op.Unsqueeze(rows, [1])  # [num_patches, 1]
            cols = op.Range(0, max_length, 1)  # [max_length]
            cols_2d = op.Unsqueeze(cols, [0])  # [1, max_length]
            position_matrix = rows_2d * max_length + cols_2d  # [num_patches, max_length]
            position_matrix_shape = op.Shape(position_matrix)
            # Now find positions of valid tokens and padding tokens
            # Position at column j in row i is valid if j < lengths[i]
            token_mask = cols_2d < op.Unsqueeze(lengths, [1])  # [num_patches, max_length]
            token_mask_1d = op.Reshape(token_mask, [-1])  # [num_patches * max_length]
            # All other positions are padding
            padded_mask_1d = op.Not(token_mask_1d)
            valid_token_positions = op.Compress(position_matrix, token_mask)  # [total_valid_tokens]
            padded_token_positions = op.Compress(position_matrix, padded_mask_1d)  # [total_padded_tokens]
            token_offset_1d = op.Concat(
                valid_token_positions, padded_token_positions, axis=0
            )  # [num_patches * max_length]
            token_offset = op.Reshape(token_offset_1d, position_matrix_shape)  # [num_patches, max_length]

            # Convert query/key/value to shape (seq_len, num_heads* head_dim)
            # squeeze(0) => transpose(0,1) => reshape([0, -1])
            query_3d = op.Transpose(op.Squeeze(query, [0]), perm=[1, 0, 2])
            shape_3d = op.Shape(query_3d)
            query_2d = op.Reshape(query_3d, [0, -1])
            key_2d = op.Reshape(op.Transpose(op.Squeeze(key, [0]), perm=[1, 0, 2]), [0, -1])
            value_2d = op.Reshape(op.Transpose(op.Squeeze(value, [0]), perm=[1, 0, 2]), [0, -1])

            packed_attn_output_2d = msft_op.PackedMultiHeadAttention(
                query_2d,
                key_2d,
                value_2d,
                None,
                token_offset,
                cu_seqlens,
                scale=scale,
                num_heads=num_heads,
            )
            packed_attn_output_3d = op.Reshape(packed_attn_output_2d, shape_3d)
            return op.Unsqueeze(packed_attn_output_3d, [0])  # [B, seq_len, num_heads, head_dim]

        # Update the functions into the model
        irfunctions: list[ir.Function] = [ir.from_proto(PackedAttention.to_function_proto())]
        model_functions = model.functions

        if len(model_functions) != 0:
            raise ValueError("Input model cannot have model-local functions.")
        for func in irfunctions:
            model_functions[func.identifier()] = func

        InlinePass()(model)
        RemoveUnusedOpsetsPass()(model)
        return model


class RenameOutputDims(Surgeon):
    """Rename dynamic dimension names in output shapes.

    This surgery renames the dimension name at a specific index in an output's shape.
    Useful for restoring meaningful dimension names after graph transformations
    that may have changed them.

    Example usage:
        {
            "surgeon": "RenameOutputDims",
            "output_idx": 0,
            "dim_idx": 0,
            "dim_name": "num_logical_patches"
        }
    """

    def __init__(self, output_idx: int, dim_idx: int, dim_name: str):
        super().__init__()
        self.output_idx = output_idx
        self.dim_idx = dim_idx
        self.dim_name = dim_name

    def call_ir(self, model: ir.Model) -> ir.Model:
        outputs = model.graph.outputs
        if self.output_idx >= len(outputs):
            raise ValueError(f"output_idx {self.output_idx} is out of range. Model has {len(outputs)} outputs.")

        output = outputs[self.output_idx]
        if output.shape is None:
            raise ValueError(f"Output at index {self.output_idx} has no shape information.")

        if self.dim_idx >= len(output.shape):
            raise ValueError(f"dim_idx {self.dim_idx} is out of range. Output has {len(output.shape)} dimensions.")

        # Create a new shape with the modified dimension name
        new_dims = list(output.shape)
        new_dims[self.dim_idx] = self.dim_name
        output.shape = ir.Shape(new_dims)
        return model


class RemoveMemcpy(Surgeon):
    """Remove MemcpyToHost and MemcpyFromHost nodes from the graph.

    These nodes are inserted by ORT's ``OrtTransformersOptimization`` when it
    pre-partitions the graph for a GPU execution provider.  They represent
    explicit GPU↔CPU data copies for tensors whose consumers require CPU memory
    (e.g. shape arguments to Reshape, start/end for Slice, trip counts for Loop).

    Removing them is safe because ORT's runtime ``MemcpyTransformer`` will
    re-insert only the truly necessary copies when the session is created.
    The runtime also has a ``GetCpuPreferredNodes`` heuristic that may keep
    entire shape-computation subgraphs on CPU, potentially avoiding some
    copies entirely.

    This surgery processes both the main graph and all Loop/If subgraphs
    recursively.  After removal the graph nodes are topologically re-sorted
    to satisfy the ONNX requirement that every input is produced before use.

    When to use:
        Run **after** ``OrtTransformersOptimization`` to remove pre-baked memcpy
        nodes and let ORT's runtime re-partition optimally.
    """

    def call_ir(self, model: ir.Model) -> ir.Model:
        total = self._remove_from_graph(model.graph)
        if total:
            # Bypassing Memcpy nodes can leave the graph out of topological order.
            TopologicalSortPass()(model)
            logger.debug("Removed %d Memcpy nodes total", total)
        return model

    @classmethod
    def _remove_from_graph(cls, graph: ir.Graph) -> int:
        """Bypass and remove 1-in/1-out MemcpyToHost/MemcpyFromHost nodes, recursively."""
        removed = 0
        for node in list(graph):
            # Recurse into Loop/If/Scan subgraphs first.
            for attr in node.attributes.values():
                if attr.type == ir.AttributeType.GRAPH:
                    removed += cls._remove_from_graph(attr.value)
                elif attr.type == ir.AttributeType.GRAPHS:
                    for subgraph in attr.value:
                        removed += cls._remove_from_graph(subgraph)

            if (
                node.op_type not in ("MemcpyToHost", "MemcpyFromHost")
                or len(node.inputs) != 1
                or len(node.outputs) != 1
                or node.inputs[0] is None
            ):
                continue

            src = node.inputs[0]
            memcpy_out = node.outputs[0]
            if memcpy_out in graph.outputs:
                # Memcpy on the output boundary: preserve the public output name by
                # moving it onto the upstream producer's value.
                output_name = memcpy_out.name
                memcpy_out.replace_all_uses_with(src, replace_graph_outputs=True)
                src.name = output_name
            else:
                memcpy_out.replace_all_uses_with(src)
            graph.remove(node, safe=True)
            removed += 1
        return removed


class RenameInputDims(Surgeon):
    """Rename / promote a dimension in an input tensor's shape to a named symbolic dim.

    This surgery replaces a concrete dim_value (e.g. ``1``) with a symbolic
    dim_param string (e.g. ``"num_images"``).  Useful when torch.export
    specialises a batch-like input dimension to a concrete value because its
    shape is algebraically derived from another symbolic dimension, yet ONNX
    Runtime must accept a variable-length tensor at inference time.

    Specify the target input either by name (preferred) or by index.

    Example usage:
        {
            "surgeon": "RenameInputDims",
            "input_name": "image_grid_thw",
            "dim_idx": 0,
            "dim_name": "num_images"
        }
    """

    def __init__(
        self,
        dim_idx: int,
        dim_name: str,
        input_name: str | None = None,
        input_idx: int | None = None,
    ):
        super().__init__()
        if input_name is None and input_idx is None:
            raise ValueError("Either 'input_name' or 'input_idx' must be provided.")
        self.input_name = input_name
        self.input_idx = input_idx
        self.dim_idx = dim_idx
        self.dim_name = dim_name

    def call_ir(self, model: ir.Model) -> ir.Model:
        inputs = list(model.graph.inputs)

        if self.input_name is not None:
            target = next((v for v in inputs if v.name == self.input_name), None)
            if target is None:
                available = [v.name for v in inputs]
                raise ValueError(f"Input '{self.input_name}' not found in graph. Available inputs: {available}")
        else:
            if self.input_idx >= len(inputs):
                raise ValueError(f"input_idx {self.input_idx} is out of range. Model has {len(inputs)} inputs.")
            target = inputs[self.input_idx]

        if target.shape is None:
            raise ValueError(f"Input '{target.name}' has no shape information; cannot rename dimensions.")

        if self.dim_idx >= len(target.shape):
            raise ValueError(
                f"dim_idx {self.dim_idx} is out of range. Input '{target.name}' has {len(target.shape)} dimensions."
            )

        new_dims = list(target.shape)
        new_dims[self.dim_idx] = self.dim_name
        target.shape = ir.Shape(new_dims)
        return model


class GraphSurgeries(Pass):
    """ONNX graph surgeries collections.

    This pass applies a list of surgeries to the ONNX model.
    Each surgery is a transformation on the ONNX graph.

    Example:
        surgeries: {
            type: "GraphSurgeries",
            surgeries: [
                {
                    "surgeon": "RenameInputs",
                    "old_names": ["input1", "input2"]
                    "new_names": ["renamed_input1", "renamed_input2"]
                },
                {
                    "surgeon": "RenameOutputs",
                    "old_names": ["output1", "output2"]
                    "new_names": ["renamed_output1", "renamed_output2"]
                }
            ]
        }

    """

    @classmethod
    def _default_config(cls, accelerator_spec: AcceleratorSpec) -> dict[str, PassConfigParam]:
        return {
            "surgeries": PassConfigParam(
                type_=list[dict[str, Any]],
                default_value=[],
                required=True,
                description="List of surgeries to apply, each with its type and parameters",
            ),
            "remove_duplicate_initializers": PassConfigParam(
                type_=bool,
                default_value=True,
                description="""
                   Apply DeduplicateHashedInitializersPass after graph surgeries in case graph surgeries add duplicated initializers
                """,
            ),
            **get_external_data_config(),
        }

    def _run_for_config(
        self, model: ONNXModelHandler, config: type[BasePassConfig], output_model_path: str
    ) -> ONNXModelHandler:
        output_model_path = resolve_onnx_path(output_model_path, Path(model.model_path).name)
        Path(output_model_path).parent.mkdir(parents=True, exist_ok=True)

        surgeries = config.surgeries
        onnx_model = model.load_model()
        for surgery in surgeries:
            logger.info("Applying surgery: %s", surgery)
            surgeon_instance = self.init_surgeon_instance(surgery)
            onnx_model = surgeon_instance(onnx_model)

        ir_model = ir.from_proto(onnx_model)
        if config.remove_duplicate_initializers:
            ir_model = DeduplicateHashedInitializersPass()(ir_model).model
        return ir_model_to_olive_model(ir_model, output_model_path, config)

    def init_surgeon_instance(self, surgery):
        surgeon_name = surgery.get("surgeon").lower()
        if not surgeon_name:
            raise ValueError("Surgeon is not specified")

        surgeon_class = Surgeon.registry.get(surgeon_name)
        if not surgeon_class:
            raise ValueError(f"Surgeon '{surgeon_name}' does not exist. Available surgeons: {Surgeon.registry.keys()}")

        required_params, optional_params = self.get_surgeon_parameters(surgeon_class)
        provided_params = set(surgery.keys()) - {"surgeon"}
        missing_params = set(required_params) - provided_params
        extra_params = provided_params - set(required_params) - set(optional_params)

        if missing_params:
            raise ValueError(f"Missing parameters for surgery '{surgeon_name}': {missing_params}")
        if extra_params:
            logger.warning("Ignoring extra parameters for surgery '%s': %s", surgeon_name, extra_params)

        init_params = {param: surgery[param] for param in required_params}
        init_params.update({param: surgery[param] for param in optional_params if param in surgery})
        return surgeon_class(**init_params)

    @staticmethod
    def get_surgeon_parameters(surgeon_class: type[Surgeon]) -> tuple[list[str], list[str]]:
        parameters = inspect.signature(surgeon_class.__init__).parameters

        positional_args = [
            name
            for name, param in parameters.items()
            if param.default == param.empty and param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
        ]
        positional_args.remove("self")
        keyword_args = [
            name
            for name, param in parameters.items()
            if param.default != param.empty or param.kind == param.KEYWORD_ONLY
        ]
        return positional_args, keyword_args
