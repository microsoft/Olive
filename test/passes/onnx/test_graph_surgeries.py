# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
import json
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import onnx
import onnx_ir as ir
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxruntime import InferenceSession

from olive.constants import MSFT_DOMAIN, OpType
from olive.model import HfModelHandler, ONNXModelHandler
from olive.passes.olive_pass import create_pass_from_dict
from olive.passes.onnx.conversion import OnnxConversion
from olive.passes.onnx.graph_surgeries import GraphSurgeries, MatMulToMatMulNBits
from olive.passes.onnx.kquant_quantization import OnnxKQuantQuantization
from olive.passes.onnx.model_builder import ModelBuilder
from olive.passes.pytorch.rtn import Rtn
from test.utils import get_tiny_phi3, make_local_tiny_llama


class GraphInspector:
    """Read-only onnx_ir-backed helper for inspecting saved ONNX models in tests."""

    def __init__(self, model_path):
        self._model = ir.load(str(model_path))
        self.nodes = list(self._model.graph.all_nodes())
        # Assign a stable unique name to every node, mirroring OnnxDAG's handling of
        # unnamed or duplicate node names, so lookups by name are always well-defined.
        self._names = {}
        self._nodes_by_name = {}
        counter = 0
        for node in self.nodes:
            name = node.name
            while not name or name in self._nodes_by_name:
                name = f"{node.op_type}_{counter}"
                counter += 1
            self._names[id(node)] = name
            self._nodes_by_name[name] = node
        # Build a mapping from value names to Value objects for producer/consumer lookups
        self._values = {}
        for node in self.nodes:
            for out in node.outputs:
                if out.name:
                    self._values[out.name] = out
        for inp in self._model.graph.inputs:
            if inp.name:
                self._values[inp.name] = inp
        for init_name, init_value in self._model.graph.initializers.items():
            self._values[init_name] = init_value

    @classmethod
    def from_model_path(cls, model_path):
        return cls(model_path)

    def get_node_op_types(self):
        return [node.op_type for node in self.nodes]

    def get_node_names(self):
        return [self._names[id(node)] for node in self.nodes]

    def get_node_op_type(self, name):
        return self._nodes_by_name[name].op_type

    def get_node_inputs(self, name):
        return [inp.name if inp is not None else "" for inp in self._nodes_by_name[name].inputs]

    def is_initializer(self, name):
        return name in self._model.graph.initializers

    def get_initializer_np_array(self, name):
        return self._model.graph.initializers[name].const_value.numpy()

    def get_producer(self, value_name):
        value = self._values[value_name]
        prod = value.producer()
        return self._names[id(prod)] if prod else None

    def get_consumers(self, name):
        node = self._nodes_by_name[name]
        consumers = []
        for out in node.outputs:
            consumers.extend(self._names[id(consumer)] for consumer in out.consumers())
        return consumers


def get_onnx_model(model_path):
    input1 = helper.make_tensor_value_info("input1", TensorProto.FLOAT, [1])
    input2 = helper.make_tensor_value_info("input2", TensorProto.FLOAT, [1])

    helper.make_tensor_value_info("intermediate", TensorProto.FLOAT, [None])

    output = helper.make_tensor_value_info("output1", TensorProto.FLOAT, [None])

    node1 = helper.make_node("Add", ["input1", "input2"], ["intermediate"], name="Add")
    node2 = helper.make_node("Relu", ["intermediate"], ["output1"], name="Relu")

    graph_def = helper.make_graph(
        [node1, node2],
        "test-model",
        [input1, input2],
        [output],
    )

    model = helper.make_model(graph_def, producer_name="onnx-example")
    onnx.save(model, model_path)
    return ONNXModelHandler(model_path=str(model_path))


def get_quantized_model(model_path):
    input1 = helper.make_tensor_value_info("input1", TensorProto.FLOAT, [1])
    output = helper.make_tensor_value_info("output1", TensorProto.FLOAT, [1])

    scale_initializer = numpy_helper.from_array(np.array([0.1], dtype=np.float32), name="scale")
    zero_point_initializer = numpy_helper.from_array(np.array([128], dtype=np.uint8), name="zero_point")

    helper.make_tensor_value_info("quantized_output", TensorProto.UINT8, [1])
    quantize_node = helper.make_node(
        "QuantizeLinear", inputs=["input1", "scale", "zero_point"], outputs=["quantized_output"], name="QuantizeNode"
    )
    dequantize_node = helper.make_node(
        "DequantizeLinear",
        inputs=["quantized_output", "scale", "zero_point"],
        outputs=["output1"],
        name="DequantizeNode",
    )

    graph_def = helper.make_graph(
        [quantize_node, dequantize_node],
        "quantized-test-model",
        [input1],
        [output],
        initializer=[scale_initializer, zero_point_initializer],
    )

    model = helper.make_model(graph_def, producer_name="onnx-example")
    onnx.save(model, model_path)
    return ONNXModelHandler(model_path=str(model_path))


def test_rename_inputs(tmp_path):
    # setup
    renamed_input = "renamed_input"
    input_model = get_onnx_model(tmp_path / "model.onnx")
    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RenameInputs", "old_names": ["input1"], "new_names": [renamed_input]}]},
        disable_search=True,
    )

    # execute
    onnx_model = p.run(input_model, output_folder)

    # assert
    model_def = onnx_model.load_model()
    assert renamed_input in [graph_input.name for graph_input in model_def.graph.input]


def test_rename_outputs(tmp_path):
    # setup
    renamed_output = "renamed_output"
    input_model = get_onnx_model(tmp_path / "model.onnx")
    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RenameOutputs", "old_names": ["output1"], "new_names": [renamed_output]}]},
        disable_search=True,
    )

    # execute
    onnx_model = p.run(input_model, output_folder)

    # assert
    model_def = onnx_model.load_model()
    assert renamed_output in [output.name for output in model_def.graph.output]


@pytest.mark.parametrize("save_as_external_data", [False, True])
@pytest.mark.parametrize("remove_duplicate_initializers", [False, True])
@pytest.mark.parametrize("output_name", ["onnx", "onnx/encoder.onnx"])
def test_graph_surgeries_preserves_weights_when_saving(
    tmp_path, save_as_external_data, remove_duplicate_initializers, output_name
):
    model_path = tmp_path / "model.onnx"
    input_model = get_onnx_model(model_path)
    model_def = input_model.load_model()
    weights = np.arange(1000, dtype=np.float32)
    initializer = helper.make_tensor("big_initializer", TensorProto.FLOAT, [1000], weights)
    model_def.graph.initializer.append(initializer)
    onnx.save(model_def, model_path)

    output_path = tmp_path / output_name
    p = create_pass_from_dict(
        GraphSurgeries,
        {
            "surgeries": [{"surgeon": "RenameInputs", "old_names": ["input1"], "new_names": ["renamed_input1"]}],
            "save_as_external_data": save_as_external_data,
            "external_data_name": "weights.data",
            "remove_duplicate_initializers": remove_duplicate_initializers,
        },
        disable_search=True,
    )

    onnx_model = p.run(ONNXModelHandler(model_path=str(model_path)), str(output_path))

    expected_path = output_path if output_path.suffix == ".onnx" else output_path / "model.onnx"
    assert Path(onnx_model.model_path) == expected_path
    assert (expected_path.parent / "weights.data").exists() == save_as_external_data
    saved_model = onnx.load_model(str(expected_path), load_external_data=False)
    assert "renamed_input1" in [graph_input.name for graph_input in saved_model.graph.input]
    assert all(
        tensor.data_location == (TensorProto.EXTERNAL if save_as_external_data else TensorProto.DEFAULT)
        for tensor in saved_model.graph.initializer
    )
    np.testing.assert_array_equal(numpy_helper.to_array(onnx_model.load_model().graph.initializer[0]), weights)


def test_remove_shapes(tmp_path):
    # setup
    model_path = tmp_path / "model.onnx"
    input_model = get_onnx_model(model_path)
    output_folder = str(tmp_path / "onnx")
    input_model = onnx.shape_inference.infer_shapes(input_model.load_model())
    assert len(input_model.graph.value_info) > 0
    onnx.save(input_model, model_path)
    p = create_pass_from_dict(GraphSurgeries, {"surgeries": [{"surgeon": "RemoveShapes"}]}, disable_search=True)

    # execute
    onnx_model = p.run(ONNXModelHandler(model_path=str(model_path)), output_folder)

    # assert
    assert len(onnx_model.load_model().graph.value_info) == 0


def test_infer_shapes(tmp_path):
    # setup
    input_model = get_onnx_model(tmp_path / "model.onnx")
    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(GraphSurgeries, {"surgeries": [{"surgeon": "InferShapes"}]}, disable_search=True)

    # execute
    onnx_model = p.run(input_model, output_folder)

    # assert
    for output in onnx_model.load_model().graph.output:
        if output.name == "output1":
            tensor_type = output.type.tensor_type
            shape = tensor_type.shape
            dims = [dim.dim_value for dim in shape.dim]
            assert dims == [1]


@pytest.mark.parametrize("keep_shared_max", [False, True])
def test_replace_tensors_with_constants_prunes_only_unused_depth_branch(tmp_path, keep_shared_max):
    nodes = [
        helper.make_node("Constant", [], ["one"], value_ints=[1]),
        helper.make_node("ReduceMax", ["limits"], ["max"], name="max_node", axes=[0], keepdims=1),
        helper.make_node("Add", ["max", "one"], ["sum"], name="depth_add"),
        helper.make_node("Div", ["sum", "one"], ["quotient"], name="depth_div"),
        helper.make_node("Mul", ["quotient", "one"], ["capacity"], name="depth_mul"),
        helper.make_node("Constant", [], ["axes"], name="depth_axes", value_ints=[0]),
        helper.make_node("Squeeze", ["capacity", "axes"], ["depth"], name="depth_squeeze"),
        helper.make_node("Constant", [], ["values"], value_floats=[0.0, 1.0]),
        helper.make_node("OneHot", ["indices", "depth", "values"], ["output"], name="pooler_onehot"),
    ]
    outputs = [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3])]
    if keep_shared_max:
        outputs.append(helper.make_tensor_value_info("max", TensorProto.INT64, [1]))
        outputs.append(helper.make_tensor_value_info("depth", TensorProto.INT64, []))
    graph = helper.make_graph(
        nodes,
        "pooler",
        [
            helper.make_tensor_value_info("indices", TensorProto.INT64, [2]),
            helper.make_tensor_value_info("limits", TensorProto.INT64, [3]),
        ],
        outputs,
    )
    model_path = tmp_path / "model.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)], ir_version=10), model_path)
    graph_surgeries = create_pass_from_dict(
        GraphSurgeries,
        {
            "surgeries": [
                {"surgeon": "ReplaceTensorsWithConstants", "replacements": {"depth": {"dtype": "INT64", "value": 3}}},
                {"surgeon": "InferShapes"},
            ]
        },
        disable_search=True,
    )
    output_model = graph_surgeries.run(ONNXModelHandler(model_path), tmp_path / "output")
    result = output_model.load_model()
    onnx.checker.check_model(result)
    remaining = {node.name for node in result.graph.node}
    assert not remaining.intersection({"depth_add", "depth_div", "depth_mul", "depth_axes"})
    assert ("max_node" in remaining) == keep_shared_max
    onehot = next(node for node in result.graph.node if node.name == "pooler_onehot")
    assert onehot.input[1] == "depth"
    depth = next(node for node in result.graph.node if onehot.input[1] in node.output)
    assert depth.op_type == "Constant"
    assert "depth_squeeze" not in remaining
    assert depth.attribute[0].name == "value"
    np.testing.assert_array_equal(numpy_helper.to_array(helper.get_attribute_value(depth.attribute[0])), np.array(3))

    session = InferenceSession(output_model.model_path, providers=["CPUExecutionProvider"])
    outputs = session.run(
        None, {"indices": np.array([0, 2], dtype=np.int64), "limits": np.array([1, 2, 2], dtype=np.int64)}
    )
    np.testing.assert_array_equal(outputs[0], np.array([[1, 0, 0], [0, 0, 1]], dtype=np.float32))
    if keep_shared_max:
        np.testing.assert_array_equal(outputs[1], [2])
        np.testing.assert_array_equal(outputs[2], 3)


@pytest.mark.parametrize("tensor_name", ["missing", "input"])
def test_replace_tensors_with_constants_requires_produced_tensor(tensor_name):
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"], name="not_onehot")],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])],
    )
    with pytest.raises(ValueError, match="Expected exactly one node output"):
        ReplaceTensorsWithConstants({tensor_name: {"dtype": "FLOAT", "value": 3}})(helper.make_model(graph))


def test_replace_tensors_with_constants_rejects_mismatched_shape():
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])],
    )
    with pytest.raises(ValueError, match="has shape \\(\\), expected \\(1,\\)"):
        ReplaceTensorsWithConstants({"output": {"dtype": "FLOAT", "value": 3}})(helper.make_model(graph))


@pytest.mark.parametrize(
    ("dtype", "value", "message"),
    [
        ("FLOAT", [True, False], "requires numeric values"),
        ("INT64", [1, 2], "has dtype FLOAT, expected INT64"),
    ],
)
def test_replace_tensors_with_constants_rejects_unannotated_invalid_intermediate(dtype, value, message):
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["input"], ["intermediate"]),
            helper.make_node("Add", ["intermediate", "input"], ["output"]),
        ],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2])],
    )
    model = helper.make_model(graph)
    assert not model.graph.value_info
    with pytest.raises(ValueError, match=message):
        ReplaceTensorsWithConstants({"intermediate": {"dtype": dtype, "value": value}})(model)


def test_replace_tensors_with_constants_infers_unannotated_intermediate():
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["input"], ["intermediate"]),
            helper.make_node("Identity", ["intermediate"], ["output"]),
        ],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)], ir_version=10)
    result = ReplaceTensorsWithConstants({"intermediate": {"dtype": "FLOAT", "value": [3.0, 4.0]}})(model)
    onnx.checker.check_model(result)
    session = InferenceSession(result.SerializeToString(), providers=["CPUExecutionProvider"])
    np.testing.assert_array_equal(session.run(None, {"input": np.zeros(2, dtype=np.float32)})[0], [3.0, 4.0])


def test_replace_tensors_with_constants_supports_opset_11():
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["depth"])],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.INT64, [])],
        [helper.make_tensor_value_info("depth", TensorProto.INT64, [])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 11)], ir_version=10)
    result = ReplaceTensorsWithConstants({"depth": {"dtype": "INT64", "value": 280}})(model)
    onnx.checker.check_model(result)
    constant = result.graph.node[0]
    assert constant.op_type == "Constant"
    assert constant.attribute[0].name == "value"
    np.testing.assert_array_equal(
        numpy_helper.to_array(helper.get_attribute_value(constant.attribute[0])), np.array(280, dtype=np.int64)
    )
    session = InferenceSession(result.SerializeToString(), providers=["CPUExecutionProvider"])
    np.testing.assert_array_equal(session.run(None, {"input": np.array(1, dtype=np.int64)})[0], 280)


@pytest.mark.parametrize(
    ("value", "message"),
    [(True, "requires integer"), (2.5, "requires integer"), ("3", "requires integer"), (2**63, "outside")],
)
def test_replace_tensors_with_constants_requires_int64_value(value, message):
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["depth"])],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.INT64, [])],
        [helper.make_tensor_value_info("depth", TensorProto.INT64, [])],
    )
    with pytest.raises(ValueError, match=message):
        ReplaceTensorsWithConstants({"depth": {"dtype": "INT64", "value": value}})(helper.make_model(graph))


def test_replace_tensors_with_constants_handles_mixed_types_and_shapes():
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    specs = [
        ("depth", TensorProto.INT32, [], 280),
        ("weights", TensorProto.FLOAT, [2, 2], [[1.5, 2.5], [3.5, 4.5]]),
        ("enabled", TensorProto.BOOL, [], True),
    ]
    graph = helper.make_graph(
        [helper.make_node("Identity", [f"{name}_input"], [name], name=f"{name}_node") for name, *_ in specs],
        "graph",
        [helper.make_tensor_value_info(f"{name}_input", dtype, shape) for name, dtype, shape, _ in specs],
        [helper.make_tensor_value_info(name, dtype, shape) for name, dtype, shape, _ in specs],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)], ir_version=10)
    result = ReplaceTensorsWithConstants(
        {name: {"dtype": TensorProto.DataType.Name(dtype), "value": value} for name, dtype, _, value in specs}
    )(model)
    onnx.checker.check_model(result)
    assert not {node.name for node in result.graph.node}.intersection({f"{name}_node" for name, *_ in specs})
    assert all(node.op_type == "Constant" for node in result.graph.node)

    session = InferenceSession(result.SerializeToString(), providers=["CPUExecutionProvider"])
    outputs = session.run(
        None,
        {
            "depth_input": np.array(0, dtype=np.int32),
            "weights_input": np.zeros((2, 2), dtype=np.float32),
            "enabled_input": np.array(False),
        },
    )
    for output, (_, dtype, _, value) in zip(outputs, specs):
        np.testing.assert_array_equal(output, np.array(value, dtype=onnx.helper.tensor_dtype_to_np_dtype(dtype)))


def test_replace_tensors_with_constants_rejects_batch_without_partial_mutation():
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["first"]), helper.make_node("Identity", ["input"], ["second"])],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.INT64, [])],
        [
            helper.make_tensor_value_info("first", TensorProto.INT64, []),
            helper.make_tensor_value_info("second", TensorProto.INT64, []),
        ],
    )
    model = ir.from_proto(helper.make_model(graph))
    with pytest.raises(ValueError, match="has shape"):
        ReplaceTensorsWithConstants(
            {"first": {"dtype": "INT64", "value": 1}, "second": {"dtype": "INT64", "value": [2]}}
        ).call_ir(model)
    assert all(node.op_type == "Identity" for node in model.graph)


def test_replace_tensors_with_constants_uses_value_shape_for_symbolic_output():
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["N"])],
    )
    model = ir.from_proto(helper.make_model(graph))
    result = ReplaceTensorsWithConstants({"output": {"dtype": "FLOAT", "value": [1.0]}}).call_ir(model)
    assert next(iter(model.graph)).op_type == "Constant"
    assert tuple(result.graph.outputs[0].shape) == (1,)


def test_replace_tensors_with_constants_uses_value_shape_without_target_shape():
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["input"], ["intermediate"]),
            helper.make_node("Identity", ["intermediate"], ["output"]),
        ],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N"])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["N"])],
        value_info=[helper.make_tensor_value_info("intermediate", TensorProto.FLOAT, None)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)], ir_version=10)
    result = ReplaceTensorsWithConstants({"intermediate": {"dtype": "FLOAT", "value": [2.0, 3.0]}})(model)
    onnx.checker.check_model(result)
    np.testing.assert_array_equal(
        InferenceSession(result.SerializeToString(), providers=["CPUExecutionProvider"]).run(
            None, {"input": np.zeros(2, dtype=np.float32)}
        )[0],
        [2.0, 3.0],
    )


def test_replace_tensors_with_constants_rejects_unknown_dtype_without_mutation():
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [
            helper.make_node("Opaque", ["input"], ["intermediate"], domain="custom"),
            helper.make_node("Identity", ["intermediate"], ["output"]),
        ],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])],
    )
    model = ir.from_proto(
        helper.make_model(
            graph,
            opset_imports=[helper.make_operatorsetid("", 17), helper.make_operatorsetid("custom", 1)],
            ir_version=10,
        )
    )
    with pytest.raises(ValueError, match="resolved dtype"):
        ReplaceTensorsWithConstants({"intermediate": {"dtype": "FLOAT", "value": [1.0]}}).call_ir(model)
    assert next(iter(model.graph)).op_type == "Opaque"


def test_replace_tensors_with_constants_rejects_mismatched_dtype():
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])],
    )
    with pytest.raises(ValueError, match="has dtype FLOAT, expected INT64"):
        ReplaceTensorsWithConstants({"output": {"dtype": "INT64", "value": [1]}})(helper.make_model(graph))


@pytest.mark.parametrize("replace_right", [False, True])
def test_replace_tensors_with_constants_preserves_other_outputs_of_producer(replace_right):
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [helper.make_node("Split", ["input"], ["left", "right"], axis=0)],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [4])],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [2]) for name in ("left", "right")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)], ir_version=10)
    replacements = {"left": {"dtype": "FLOAT", "value": [7.0, 8.0]}}
    if replace_right:
        replacements["right"] = {"dtype": "FLOAT", "value": [9.0, 10.0]}
    result = ReplaceTensorsWithConstants(replacements)(model)
    onnx.checker.check_model(result)
    assert [value.name for value in result.graph.output] == ["left", "right"]
    assert {node.op_type for node in result.graph.node} == ({"Constant"} if replace_right else {"Constant", "Split"})
    outputs = InferenceSession(result.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {"input": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)}
    )
    np.testing.assert_array_equal(outputs, [[7.0, 8.0], [9.0, 10.0] if replace_right else [3.0, 4.0]])


@pytest.mark.parametrize(
    ("dtype", "value", "message"),
    [
        (TensorProto.STRING, "text", "unsupported dtype"),
        (TensorProto.UINT8, -1, "outside"),
        (TensorProto.UINT8, 256, "outside"),
        (TensorProto.INT4, 2.5, "requires integer"),
        (TensorProto.INT4, 17, "outside"),
        (TensorProto.FLOAT8E4M3FN, 1e30, "outside"),
        (TensorProto.FLOAT8E4M3FN, 449, "outside"),
        (TensorProto.FLOAT4E2M1, 7, "outside"),
        (TensorProto.FLOAT4E2M1, -7, "outside"),
        (TensorProto.FLOAT4E2M1, 1e30, "outside"),
        (TensorProto.COMPLEX64, 3.4028235e38, "outside"),
        (TensorProto.BOOL, 1, "requires boolean"),
        (TensorProto.FLOAT16, 1e100, "outside"),
    ],
)
def test_replace_tensors_with_constants_rejects_incompatible_values(dtype, value, message):
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "graph",
        [helper.make_tensor_value_info("input", dtype, [])],
        [helper.make_tensor_value_info("output", dtype, [])],
    )
    with pytest.raises(ValueError, match=message):
        ReplaceTensorsWithConstants({"output": {"dtype": TensorProto.DataType.Name(dtype), "value": value}})(
            helper.make_model(graph)
        )


def test_replace_tensors_with_constants_rejects_ragged_array():
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 2])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 2])],
    )
    with pytest.raises(ValueError, match="cannot be represented"):
        ReplaceTensorsWithConstants({"output": {"dtype": "FLOAT", "value": [[1.0], [2.0, 3.0]]}})(
            helper.make_model(graph)
        )


@pytest.mark.parametrize(
    ("dtype", "value", "expected"),
    [
        (TensorProto.INT4, [2, -8, 7], [2, -8, 7]),
        (TensorProto.FLOAT8E4M3FN, [0.1, 1.5, 2.5], [0.1015625, 1.5, 2.5]),
        (TensorProto.COMPLEX64, [1.5, 2.0, 3.0], [1.5, 2.0, 3.0]),
    ],
)
def test_replace_tensors_with_constants_supports_other_representable_dtypes(dtype, value, expected):
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "graph",
        [helper.make_tensor_value_info("input", dtype, [3])],
        [helper.make_tensor_value_info("output", dtype, [3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 23)], ir_version=10)
    result = ReplaceTensorsWithConstants({"output": {"dtype": TensorProto.DataType.Name(dtype), "value": value}})(model)
    onnx.checker.check_model(result)
    constant = result.graph.node[0]
    tensor = helper.get_attribute_value(constant.attribute[0])
    assert tensor.data_type == dtype
    actual = numpy_helper.to_array(tensor)
    np.testing.assert_array_equal(
        actual.astype(np.complex128 if dtype == TensorProto.COMPLEX64 else np.float64), expected
    )


def test_replace_tensors_with_constants_replaces_dependent_targets():
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["first"]), helper.make_node("Identity", ["first"], ["second"])],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.INT32, [])],
        [helper.make_tensor_value_info(name, TensorProto.INT32, []) for name in ("first", "second")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)], ir_version=10)
    result = ReplaceTensorsWithConstants(
        {"first": {"dtype": "INT32", "value": 1}, "second": {"dtype": "INT32", "value": 2}}
    )(model)
    onnx.checker.check_model(result)
    session = InferenceSession(result.SerializeToString(), providers=["CPUExecutionProvider"])
    outputs = session.run(None, {"input": np.array(0, dtype=np.int32)})
    np.testing.assert_array_equal(outputs, [1, 2])


def test_replace_tensors_with_constants_supports_bfloat16():
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.BFLOAT16, [2])],
        [helper.make_tensor_value_info("output", TensorProto.BFLOAT16, [2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 17)], ir_version=10)
    result = ReplaceTensorsWithConstants({"output": {"dtype": "BFLOAT16", "value": [1.5, 2.5]}})(model)
    onnx.checker.check_model(result)
    constant = result.graph.node[0]
    np.testing.assert_array_equal(
        numpy_helper.to_array(helper.get_attribute_value(constant.attribute[0])), np.array([1.5, 2.5])
    )
    assert result.graph.output[0].type.tensor_type.elem_type == TensorProto.BFLOAT16


@pytest.mark.parametrize(
    ("replacements", "message"),
    [
        ({}, "non-empty map"),
        ({"": {"dtype": "FLOAT", "value": 2}}, "non-empty map"),
        ({"depth": None}, "requires a dtype and value"),
        ({"depth": {"dtype": "FLOAT"}}, "requires a dtype and value"),
        ({"depth": {"dtype": "UNKNOWN", "value": 2}}, "unknown ONNX dtype"),
    ],
)
def test_replace_tensors_with_constants_rejects_invalid_map(replacements, message):
    from olive.passes.onnx.graph_surgeries import ReplaceTensorsWithConstants

    if not replacements or "" in replacements:
        with pytest.raises(ValueError, match=message):
            ReplaceTensorsWithConstants(replacements)
        return

    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["depth"])],
        "graph",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [])],
        [helper.make_tensor_value_info("depth", TensorProto.FLOAT, [])],
    )
    with pytest.raises(ValueError, match=message):
        ReplaceTensorsWithConstants(replacements)(helper.make_model(graph))


def test_remove_initializer_from_inputs(tmp_path):
    # setup
    model_path = tmp_path / "model.onnx"
    input_tensor = helper.make_tensor_value_info("input1", TensorProto.FLOAT, [1, 3])
    initializer_tensor = helper.make_tensor(
        name="const1",
        data_type=TensorProto.FLOAT,
        dims=[1, 3],
        vals=[1.0, 2.0, 3.0],
    )
    node = helper.make_node(
        "Add",
        inputs=["input1", "const1"],
        outputs=["output1"],
    )
    output_tensor = helper.make_tensor_value_info("output1", TensorProto.FLOAT, [1, 3])
    graph = helper.make_graph(
        nodes=[node],
        name="TestGraph",
        inputs=[input_tensor, helper.make_tensor_value_info("const1", TensorProto.FLOAT, [1, 3])],
        outputs=[output_tensor],
        initializer=[initializer_tensor],
    )
    model = helper.make_model(graph)
    onnx.save(model, model_path)

    p = create_pass_from_dict(
        GraphSurgeries, {"surgeries": [{"surgeon": "RemoveInitializerFromInputs"}]}, disable_search=True
    )

    # execute
    output_model = p.run(ONNXModelHandler(model_path=str(model_path)), str(tmp_path / "onnx"))

    # assert
    assert Path(output_model.model_path).exists()
    output_model = output_model.load_model()
    assert "const1" not in {graph_input.name for graph_input in output_model.graph.input}


def test_constant_attributes_to_tensor(tmp_path):
    # setup: Constant nodes using the non-tensor spellings allowed by the ONNX spec
    model_path = tmp_path / "model.onnx"
    nodes = [
        helper.make_node("Constant", [], ["shape1"], name="c_ints", value_ints=[1, 2, 3]),
        helper.make_node("Constant", [], ["scalar1"], name="c_int", value_int=7),
        helper.make_node("Constant", [], ["floats1"], name="c_floats", value_floats=[1.5, 2.5]),
        helper.make_node(
            "Constant",
            [],
            ["tensor1"],
            name="c_value",
            value=helper.make_tensor("t", TensorProto.FLOAT, [2], [1.0, 2.0]),
        ),
        helper.make_node("Identity", ["shape1"], ["output1"], name="identity"),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[],
        outputs=[helper.make_tensor_value_info("output1", TensorProto.INT64, [3])],
    )
    onnx.save(helper.make_model(graph), model_path)

    p = create_pass_from_dict(
        GraphSurgeries, {"surgeries": [{"surgeon": "ConstantAttributesToTensor"}]}, disable_search=True
    )

    # execute
    output_model = p.run(ONNXModelHandler(model_path=str(model_path)), str(tmp_path / "onnx"))

    # assert: every Constant now carries a single `value` attribute, values preserved
    model_def = output_model.load_model()
    constants = {node.name: node for node in model_def.graph.node if node.op_type == "Constant"}
    assert len(constants) == 4
    for node in constants.values():
        assert [attr.name for attr in node.attribute] == ["value"]

    values = {name: numpy_helper.to_array(node.attribute[0].t) for name, node in constants.items()}
    assert values["c_ints"].tolist() == [1, 2, 3]
    assert values["c_ints"].dtype == np.int64
    assert values["c_int"].tolist() == 7
    assert values["c_int"].shape == ()
    assert values["c_floats"].tolist() == [1.5, 2.5]
    assert values["c_value"].tolist() == [1.0, 2.0]


def test_constant_attributes_to_tensor_supports_symbolic_shape_inference(tmp_path):
    # setup: some onnxruntime versions cannot infer shapes for Constant nodes without a `value` attribute
    from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference

    model_path = tmp_path / "model.onnx"
    nodes = [
        helper.make_node("Constant", [], ["new_shape"], name="c_ints", value_ints=[2, 3]),
        helper.make_node("Reshape", ["input1", "new_shape"], ["output1"], name="reshape"),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[helper.make_tensor_value_info("input1", TensorProto.FLOAT, [6])],
        outputs=[helper.make_tensor_value_info("output1", TensorProto.FLOAT, [2, 3])],
    )
    onnx.save(helper.make_model(graph), model_path)

    p = create_pass_from_dict(
        GraphSurgeries, {"surgeries": [{"surgeon": "ConstantAttributesToTensor"}]}, disable_search=True
    )

    # execute
    output_model = p.run(ONNXModelHandler(model_path=str(model_path)), str(tmp_path / "onnx"))

    # assert
    assert SymbolicShapeInference.infer_shapes(output_model.load_model(), auto_merge=True) is not None


def test_matmul_to_matmulnbits_uses_customized_weight_config(tmp_path):
    model_path = tmp_path / "matmul_model.onnx"
    input_x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    w1 = helper.make_tensor(
        name="W1",
        data_type=TensorProto.FLOAT,
        dims=[4, 4],
        vals=np.random.randn(4, 4).astype(np.float32).flatten().tolist(),
    )
    w2 = helper.make_tensor(
        name="W2",
        data_type=TensorProto.FLOAT,
        dims=[4, 4],
        vals=np.random.randn(4, 4).astype(np.float32).flatten().tolist(),
    )
    output = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    graph = helper.make_graph(
        nodes=[
            helper.make_node("MatMul", ["X", "W1"], ["hidden"], name="MatMul_1"),
            helper.make_node("MatMul", ["hidden", "W2"], ["Y"], name="MatMul_2"),
        ],
        name="matmul-custom-config",
        inputs=[input_x],
        outputs=[output],
        initializer=[w1, w2],
    )
    onnx.save(helper.make_model(graph), model_path)

    p = create_pass_from_dict(
        GraphSurgeries,
        {
            "surgeries": [
                {
                    "surgeon": "MatMulToMatMulNBits",
                    "bits": 4,
                    "block_size": 32,
                    "customized_weight_config": {"MatMul_1": {"bits": 4, "group_size": 64}},
                }
            ]
        },
        disable_search=True,
    )

    out = p.run(ONNXModelHandler(model_path=str(model_path)), str(tmp_path / "onnx"))
    model = out.load_model()
    nodes = [n for n in model.graph.node if n.op_type == "MatMulNBits"]
    assert len(nodes) == 2
    by_name = {n.name: n for n in nodes}
    attrs_1 = {a.name: a.i for a in by_name["MatMul_1_Q4"].attribute}
    attrs_2 = {a.name: a.i for a in by_name["MatMul_2_Q4"].attribute}
    assert attrs_1["block_size"] == 64
    assert attrs_2["block_size"] == 32


def test_matmul_to_matmulnbits_matches_kquant_naming(tmp_path):
    model_path = tmp_path / "kquant_naming_model.onnx"
    input_x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    w = helper.make_tensor(
        name="W",
        data_type=TensorProto.FLOAT,
        dims=[4, 4],
        vals=np.random.randn(4, 4).astype(np.float32).flatten().tolist(),
    )
    output = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    graph = helper.make_graph(
        nodes=[
            helper.make_node("MatMul", ["X", "W"], ["hidden"], name="MatMul_1"),
            helper.make_node("Add", ["hidden", "hidden"], ["Y"], name="Add_1"),
        ],
        name="kquant-name-check",
        inputs=[input_x],
        outputs=[output],
        initializer=[w],
    )
    onnx.save(helper.make_model(graph), model_path)

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "MatMulToMatMulNBits", "bits": 4, "block_size": 32}]},
        disable_search=True,
    )

    out = p.run(ONNXModelHandler(model_path=str(model_path)), str(tmp_path / "onnx"))
    model = out.load_model()
    matmul_node = next(node for node in model.graph.node if node.op_type == "MatMulNBits")
    assert matmul_node.name == "MatMul_1_Q4"
    assert matmul_node.output[0] == "hidden_Q4"
    assert any(init.name == "W_Q4" for init in model.graph.initializer)
    assert any(init.name == "W_scales" for init in model.graph.initializer)
    assert any(init.name == "W_zero_point" for init in model.graph.initializer)


def test_remove_unused_initializers_surgery(tmp_path):
    model_path = tmp_path / "unused_init_model.onnx"
    input_x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    used_w = helper.make_tensor(
        name="W_used",
        data_type=TensorProto.FLOAT,
        dims=[4, 4],
        vals=np.random.randn(4, 4).astype(np.float32).flatten().tolist(),
    )
    unused_w = helper.make_tensor(
        name="W_unused",
        data_type=TensorProto.FLOAT,
        dims=[4, 4],
        vals=np.random.randn(4, 4).astype(np.float32).flatten().tolist(),
    )
    output = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    graph = helper.make_graph(
        nodes=[helper.make_node("MatMul", ["X", "W_used"], ["hidden"], name="MatMul_used")],
        name="unused-init-surgery",
        inputs=[input_x],
        outputs=[output],
        initializer=[used_w, unused_w],
    )
    onnx.save(helper.make_model(graph), model_path)

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RemoveUnusedInitializers"}]},
        disable_search=True,
    )

    out = p.run(ONNXModelHandler(model_path=str(model_path)), str(tmp_path / "onnx2"))
    model = out.load_model()
    init_names = {init.name for init in model.graph.initializer}
    assert "W_unused" not in init_names
    assert "W_used" in init_names


def test_reorder_inputs(tmp_path):
    # setup
    input_model = get_onnx_model(tmp_path / "model.onnx")
    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries, {"surgeries": [{"surgeon": "ReorderInputs", "permutation": [1, 0]}]}, disable_search=True
    )

    # execute
    onnx_model = p.run(input_model, output_folder)

    # assert
    model_def = onnx_model.load_model()
    assert [graph_input.name for graph_input in model_def.graph.input] == ["input2", "input1"]


def test_replace_erf_with_tanh(tmp_path):
    # setup
    model_path = tmp_path / "model.onnx"
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])
    output_tensor = helper.make_tensor_value_info("erf_output", TensorProto.FLOAT, [1, 3])
    erf_node = helper.make_node("Erf", inputs=["input"], outputs=["erf_output"], name="ErfNode")
    graph_def = helper.make_graph(nodes=[erf_node], name="ErfTestGraph", inputs=[input_tensor], outputs=[output_tensor])
    model = helper.make_model(graph_def, producer_name="onnx-example")
    onnx.save(model, model_path)
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "ReplaceErfWithTanh"}]},
        disable_search=True,
    )

    # execute
    onnx_model = p.run(ONNXModelHandler(model_path=str(model_path)), str(tmp_path / "onnx"))

    # assert
    model_def = onnx_model.load_model()
    tanh_node = next(node for node in model_def.graph.node if node.op_type == "Tanh")
    mul_node = next(node for node in model_def.graph.node if node.op_type == "Mul")

    scale_initializer = next(init for init in model_def.graph.initializer if init.name == mul_node.input[1])
    scale_value = numpy_helper.to_array(scale_initializer).astype(np.float32)
    assert np.isclose(scale_value, 605 / 503, atol=1e-6), "Scale value mismatch"
    assert tanh_node.input[0] == mul_node.output[0], "Tanh input should match Mul output"
    assert tanh_node.output[0] == "erf_output", "Tanh output should replace Erf output"


def test_zero_out_input(tmp_path):
    # setup
    input_model_path = tmp_path / "model.onnx"
    input_model = get_onnx_model(input_model_path)
    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "ZeroOutInput", "node_name": "Add", "input_idx": 1}]},
        disable_search=True,
    )

    # execute
    onnx_model = p.run(input_model, output_folder)

    # assert
    model_def = onnx_model.load_model()
    add_node = next(node for node in model_def.graph.node if node.name == "Add")
    zero_node = next(node for node in model_def.graph.node if node.name == "Add_zero")
    assert add_node.input[1] == zero_node.output[0]

    zero_tensor = zero_node.attribute[0].t
    zero_values = numpy_helper.to_array(zero_tensor)
    assert np.all(zero_values == 0), "Zero tensor should contain all zeros."


def test_remove_inputs(tmp_path):
    # setup
    input_model = get_onnx_model(tmp_path / "model.onnx")
    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries, {"surgeries": [{"surgeon": "RemoveInputs", "names": ["input1"]}]}, disable_search=True
    )

    # execute
    onnx_model = p.run(input_model, output_folder)

    # assert
    model_def = onnx_model.load_model()
    assert [graph_input.name for graph_input in model_def.graph.input] == ["input2"]
    for node in model_def.graph.node:
        assert "input1" not in node.input


def test_expose_outputs(tmp_path):
    # setup
    input_model = get_onnx_model(tmp_path / "model.onnx")
    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries, {"surgeries": [{"surgeon": "ExposeOutputs", "names": ["Add"]}]}, disable_search=True
    )

    # execute
    onnx_model = p.run(input_model, output_folder)

    # assert
    model_def = onnx_model.load_model()
    assert [output.name for output in model_def.graph.output] == ["output1", "intermediate"]


def test_expose_quantized_output(tmp_path):
    # setup
    input_model_path = tmp_path / "quantized_model.onnx"
    input_model = get_quantized_model(input_model_path)
    output_folder = str(tmp_path / "onnx")

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "ExposeQuantizedOutput", "output_name": "output1"}]},
        disable_search=True,
    )

    # execute
    onnx_model = p.run(input_model, output_folder)

    # assert
    output_model = onnx_model.load_model()

    # Retrieve the quantized output name from the original model
    dequantized_node = next(node for node in input_model.load_model().graph.node if node.op_type == "DequantizeLinear")
    quantized_output_name = dequantized_node.input[0]

    # Retrieve the scale and zero_point initializer names from the original model
    quantized_node = next(node for node in input_model.load_model().graph.node if quantized_output_name in node.output)
    scale_name_in_original_model = quantized_node.input[1]
    zero_point_name_in_original_model = quantized_node.input[2]

    # Retrieve the scale and zero_point values from the original model
    original_scale_initializer = next(
        init for init in input_model.load_model().graph.initializer if init.name == scale_name_in_original_model
    )
    original_scale_value = numpy_helper.to_array(original_scale_initializer)[0]

    original_zero_point_initializer = next(
        init for init in input_model.load_model().graph.initializer if init.name == zero_point_name_in_original_model
    )
    original_zero_point_value = numpy_helper.to_array(original_zero_point_initializer)[0]
    zero_point_dtype = helper.tensor_dtype_to_np_dtype(original_zero_point_initializer.data_type)

    # Validate that the quantized output is exposed in the modified model
    exposed_outputs = [output.name for output in output_model.graph.output]
    assert quantized_output_name in exposed_outputs, "Quantized output not exposed."
    assert "output1" not in exposed_outputs, "Original output should be removed."

    # Construct expected node names for scale and zero_point
    output_name = "output1"
    scale_node_name = f"{output_name}_exposed_scale"
    zero_point_node_name = f"{output_name}_exposed_zero_point"

    # Validate that the scale node and its initializer exist in the modified model
    scale_node = next((node for node in output_model.graph.node if node.name == scale_node_name), None)
    assert scale_node is not None, "Scale node not added."
    # After deduplication, the node may reference the original initializer, so get the actual input name
    scale_initializer_name = scale_node.input[0]
    scale_initializer = next(init for init in output_model.graph.initializer if init.name == scale_initializer_name)
    assert np.allclose(numpy_helper.to_array(scale_initializer), np.array([original_scale_value], dtype=np.float32)), (
        "Scale value mismatch."
    )

    # Validate that the zero_point node and its initializer exist in the modified model
    zero_point_node = next((node for node in output_model.graph.node if node.name == zero_point_node_name), None)
    assert zero_point_node is not None, "Zero point node not added."
    # After deduplication, the node may reference the original initializer, so get the actual input name
    zero_point_initializer_name = zero_point_node.input[0]
    zero_point_initializer = next(
        init for init in output_model.graph.initializer if init.name == zero_point_initializer_name
    )
    assert np.allclose(
        numpy_helper.to_array(zero_point_initializer), np.array([original_zero_point_value], dtype=zero_point_dtype)
    ), "Zero point value mismatch."


def test_remove_unused_node_outputs(tmp_path):
    # setup: LayerNormalization declares Y (required) plus optional Mean and InvStdDev.
    # "mean" sits in the middle and has no consumer, so it should be blanked in place rather
    # than shifting the position of "invstd", which is used. A Split node covers the opposite
    # case: its outputs are variadic, so an unused one must be left alone because the node's
    # arity determines how the tensor is partitioned. Also include a node whose optional Mean
    # output is already blank, to confirm an omitted optional output is preserved as is.
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])]
    outputs = [
        helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4]),
        helper.make_tensor_value_info("graph_output", TensorProto.FLOAT, [1, 4]),
        helper.make_tensor_value_info("invstd_out", TensorProto.FLOAT, [1, 1]),
    ]
    nodes = [
        helper.make_node(
            "LayerNormalization",
            inputs=["x", "scale"],
            outputs=["normed", "mean", "invstd"],
            name="layernorm",
            axis=-1,
        ),
        helper.make_node("Identity", inputs=["normed"], outputs=["y"], name="identity"),
        helper.make_node("Identity", inputs=["invstd"], outputs=["invstd_out"], name="invstd_identity"),
        helper.make_node(
            "Split",
            inputs=["x"],
            outputs=["split_used", "split_dead", "graph_output"],
            name="split",
            axis=1,
            num_outputs=3,
        ),
        helper.make_node("Identity", inputs=["split_used"], outputs=["split_y"], name="split_identity"),
        # a node whose optional Mean output is already blank
        helper.make_node(
            "LayerNormalization",
            inputs=["x", "scale"],
            outputs=["normed2", ""],
            name="prepared_layernorm",
            axis=-1,
        ),
    ]
    initializer = [numpy_helper.from_array(np.ones([4], dtype=np.float32), name="scale")]
    graph = helper.make_graph(nodes=nodes, name="TestGraph", inputs=inputs, outputs=outputs, initializer=initializer)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    input_model_path = tmp_path / "input_model.onnx"
    onnx.save(model, str(input_model_path))
    input_model = ONNXModelHandler(model_path=str(input_model_path))

    output_folder = str(tmp_path / "output")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RemoveUnusedNodeOutputs"}], "remove_duplicate_initializers": False},
        disable_search=True,
    )

    # execute
    onnx_model = p.run(input_model, output_folder)

    # assert
    output_model = onnx_model.load_model()
    layernorm_node = next(node for node in output_model.graph.node if node.name == "layernorm")
    # the dead (middle) optional output is blanked in place; the used one keeps its position
    assert list(layernorm_node.output) == ["normed", "", "invstd"]
    split_node = next(node for node in output_model.graph.node if node.name == "split")
    # Split's outputs are variadic, so the unused one must survive to preserve the partitioning
    assert list(split_node.output) == ["split_used", "split_dead", "graph_output"]
    # graph outputs and consumed values are untouched
    assert [output.name for output in output_model.graph.output] == ["y", "graph_output", "invstd_out"]
    prepared_node = next(node for node in output_model.graph.node if node.name == "prepared_layernorm")
    # the required Y survives. A trailing blank may be dropped entirely by the IR round trip,
    # which is equivalent, but no named output may appear after it
    assert next(iter(prepared_node.output)) == "normed2"
    assert all(name == "" for name in list(prepared_node.output)[1:])
    # the result must still be a valid ONNX graph
    onnx.checker.check_model(output_model)


def test_remove_unused_node_outputs_keeps_required_outputs(tmp_path):
    # setup: TopK's indices output is required by the schema, so blanking it would produce a
    # graph the ONNX checker rejects, even though nothing consumes it.
    inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8]),
        helper.make_tensor_value_info("k", TensorProto.INT64, [1]),
    ]
    outputs = [helper.make_tensor_value_info("values", TensorProto.FLOAT, [1, 3])]
    nodes = [helper.make_node("TopK", inputs=["x", "k"], outputs=["values", "indices"], name="topk")]
    graph = helper.make_graph(nodes=nodes, name="TestGraph", inputs=inputs, outputs=outputs, initializer=[])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    input_model_path = tmp_path / "input_model.onnx"
    onnx.save(model, str(input_model_path))
    input_model = ONNXModelHandler(model_path=str(input_model_path))

    output_folder = str(tmp_path / "output")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RemoveUnusedNodeOutputs"}], "remove_duplicate_initializers": False},
        disable_search=True,
    )

    # execute
    onnx_model = p.run(input_model, output_folder)

    # assert
    output_model = onnx_model.load_model()
    topk_node = next(node for node in output_model.graph.node if node.name == "topk")
    assert list(topk_node.output) == ["values", "indices"]
    onnx.checker.check_model(output_model)


class RMSNorm(torch.nn.Module):
    def __init__(self, hidden_size, eps=1e-6, use_rsqrt=True, use_cast=True, all_ones=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size) if all_ones else torch.randn(hidden_size))
        self.variance_epsilon = eps
        self.use_rsqrt = use_rsqrt
        self.use_cast = use_cast

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        if self.use_cast:
            hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        if self.use_rsqrt:
            hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        else:
            hidden_states = hidden_states / torch.sqrt(variance + self.variance_epsilon)
        return self.weight * (hidden_states.to(input_dtype) if self.use_cast else hidden_states)


def check_l2norm(
    original_model_path: str,
    modified_model_path: str,
    hidden_size: int,
    expected_num_nodes: int,
    check_all_ones: int,
    has_skip: bool = False,
):
    # check output values match
    input_session = InferenceSession(original_model_path)
    output_session = InferenceSession(modified_model_path)
    input_feed = {"x": np.random.randn(1, hidden_size).astype(np.float32)}
    if has_skip:
        input_feed["skip"] = np.random.randn(1, hidden_size).astype(np.float32)
    input_result = input_session.run(None, input_feed)
    output_result = output_session.run(None, input_feed)
    for i_r, o_r in zip(input_result, output_result):
        np.testing.assert_allclose(i_r, o_r, rtol=1e-3, atol=1e-3)

    # count nodes
    dag = GraphInspector.from_model_path(modified_model_path)
    assert len(dag.nodes) == expected_num_nodes
    assert "LpNormalization" in dag.get_node_op_types()

    # check all ones case
    if check_all_ones:
        mul_name = None
        for node in dag.get_node_names():
            if dag.get_node_op_type(node) == "Mul":
                mul_name = node
                break
        mul_weight_name = None
        for input_name in dag.get_node_inputs(mul_name):
            if dag.is_initializer(input_name):
                mul_weight_name = input_name
                break
        mul_weight = dag.get_initializer_np_array(mul_weight_name)
        assert mul_weight.shape == (1,)
        assert np.allclose(mul_weight, np.sqrt(hidden_size))


@pytest.mark.parametrize("use_rsqrt", [True, False])
@pytest.mark.parametrize("use_cast", [True, False])
@pytest.mark.parametrize("all_ones", [True, False])
def test_rmsnorm_to_l2norm(tmp_path, use_rsqrt, use_cast, all_ones):
    # setup
    hidden_size = 3
    module = RMSNorm(hidden_size, use_rsqrt=use_rsqrt, use_cast=use_cast, all_ones=all_ones)
    input_model_path = tmp_path / "input_model.onnx"
    # Use TorchScript export because the RMSNormToL2Norm surgery pattern relies on
    # TorchScript-specific graph structure which differs from dynamo export
    torch.onnx.export(
        module,
        torch.randn(1, hidden_size),
        input_model_path,
        input_names=["x"],
        output_names=["y"],
        opset_version=20,
        dynamo=False,
    )
    input_model = ONNXModelHandler(input_model_path)

    output_folder = str(tmp_path / "output")

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RMSNormToL2Norm"}]},
        disable_search=True,
    )

    # execute
    onnx_model = p.run(input_model, output_folder)

    # assert
    check_l2norm(
        str(input_model_path),
        onnx_model.model_path,
        hidden_size,
        2 + 2 * int(use_cast),
        all_ones,
    )


@pytest.mark.parametrize("all_ones", [True, False])
def test_simplifiedlayernorm_to_l2norm(tmp_path, all_ones):
    # setup
    hidden_size = 3
    inputs = [
        onnx.helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, hidden_size]),
    ]
    outputs = [
        onnx.helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, hidden_size]),
    ]
    weight = (np.ones(hidden_size) if all_ones else np.random.randn(hidden_size)).astype(np.float32)
    initializers = [onnx.numpy_helper.from_array(weight, name="weight")]
    nodes = [
        onnx.helper.make_node(
            "SimplifiedLayerNormalization",
            inputs=["x", "weight"],
            outputs=["layernorm_output"],
            name="layernorm/LayerNorm",
        ),
        onnx.helper.make_node("Identity", inputs=["layernorm_output"], outputs=["y"], name="Identity"),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=inputs,
        outputs=outputs,
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    onnx.save(model, str(tmp_path / "input_model.onnx"))
    input_model = ONNXModelHandler(model_path=str(tmp_path / "input_model.onnx"))

    output_folder = str(tmp_path / "output")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "SimplifiedLayerNormToL2Norm"}]},
        disable_search=True,
    )

    # execute
    onnx_model = p.run(input_model, output_folder)

    # assert
    check_l2norm(str(tmp_path / "input_model.onnx"), onnx_model.model_path, hidden_size, 3, all_ones)


@pytest.mark.parametrize(
    ("scale_shape", "description"),
    [([1], "broadcast"), ([], "scalar"), ([4], "full")],
)
def test_simplifiedlayernorm_to_l2norm_rmsnorm_scale_shapes(tmp_path, scale_shape, description):
    # setup: RMSNormalization permits a scale that does not span the normalized axis, so the
    # sqrt(N) factor folded into the Mul has to come from the input rather than the scale.
    hidden_size = 4
    inputs = [onnx.helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, hidden_size])]
    outputs = [onnx.helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, hidden_size])]
    scale = np.full(scale_shape, 2.0, dtype=np.float32)
    initializers = [onnx.numpy_helper.from_array(scale, name="scale")]
    nodes = [
        onnx.helper.make_node(
            "RMSNormalization",
            inputs=["x", "scale"],
            outputs=["rmsnorm_output"],
            name="rmsnorm",
            axis=-1,
            epsilon=0.0,
        ),
        onnx.helper.make_node("Identity", inputs=["rmsnorm_output"], outputs=["y"], name="Identity"),
    ]
    graph = helper.make_graph(nodes=nodes, name="TestGraph", inputs=inputs, outputs=outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    onnx.save(model, str(tmp_path / "input_model.onnx"))
    input_model = ONNXModelHandler(model_path=str(tmp_path / "input_model.onnx"))

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "SimplifiedLayerNormToL2Norm"}]},
        disable_search=True,
    )

    # execute
    onnx_model = p.run(input_model, str(tmp_path / "output"))

    # assert
    output_model = onnx_model.load_model()
    onnx.checker.check_model(output_model)
    x = np.arange(1, hidden_size + 1, dtype=np.float32).reshape(1, hidden_size)
    expected = x / np.sqrt((x**2).mean(axis=-1, keepdims=True)) * scale
    session = InferenceSession(onnx_model.model_path, providers=["CPUExecutionProvider"])
    actual = session.run(None, {"x": x})[0]
    assert np.allclose(actual, expected, atol=1e-5), f"{description} scale: {actual} != {expected}"


def test_simplifiedlayernorm_to_l2norm_rmsnorm_mixed_precision(tmp_path):
    # setup: RMSNormalization types its input and its scale separately, so a float16 input with
    # a float32 scale is valid. Mul requires both of its inputs to share a type, so the
    # replacement has to convert the normalized values rather than just relabel them.
    hidden_size = 4
    inputs = [onnx.helper.make_tensor_value_info("x", TensorProto.FLOAT16, [1, hidden_size])]
    outputs = [onnx.helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, hidden_size])]
    scale = np.full([hidden_size], 2.0, dtype=np.float32)
    initializers = [onnx.numpy_helper.from_array(scale, name="scale")]
    nodes = [
        onnx.helper.make_node(
            "RMSNormalization",
            inputs=["x", "scale"],
            outputs=["rmsnorm_output"],
            name="rmsnorm",
            axis=-1,
            epsilon=0.0,
        ),
        onnx.helper.make_node("Identity", inputs=["rmsnorm_output"], outputs=["y"], name="Identity"),
    ]
    graph = helper.make_graph(nodes=nodes, name="TestGraph", inputs=inputs, outputs=outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 23)])
    model.ir_version = 10
    onnx.save(model, str(tmp_path / "input_model.onnx"))
    input_model = ONNXModelHandler(model_path=str(tmp_path / "input_model.onnx"))

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "SimplifiedLayerNormToL2Norm"}]},
        disable_search=True,
    )

    # execute
    onnx_model = p.run(input_model, str(tmp_path / "output"))

    # assert
    output_model = onnx_model.load_model()
    onnx.checker.check_model(output_model)
    assert any(node.op_type == "Cast" for node in output_model.graph.node), "expected a Cast before the Mul"
    x = np.arange(1, hidden_size + 1, dtype=np.float16).reshape(1, hidden_size)
    x32 = x.astype(np.float32)
    expected = x32 / np.sqrt((x32**2).mean(axis=-1, keepdims=True)) * scale
    session = InferenceSession(onnx_model.model_path, providers=["CPUExecutionProvider"])
    actual = session.run(None, {"x": x})[0]
    assert actual.dtype == np.float32
    assert np.allclose(actual, expected, atol=1e-2)


@pytest.mark.parametrize("all_ones", [True, False])
@pytest.mark.parametrize("output_skip_sum", [True, False])
def test_simplifiedlayernorm_to_l2norm_skip(tmp_path, all_ones, output_skip_sum):
    # setup
    hidden_size = 3
    inputs = [
        onnx.helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, hidden_size]),
        onnx.helper.make_tensor_value_info("skip", TensorProto.FLOAT, [1, hidden_size]),
    ]
    outputs = [
        onnx.helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, hidden_size]),
    ]
    if output_skip_sum:
        outputs.append(
            onnx.helper.make_tensor_value_info("skip_sum", TensorProto.FLOAT, [1, hidden_size]),
        )
    initializers = [
        onnx.numpy_helper.from_array(
            (np.ones(hidden_size) if all_ones else np.random.randn(hidden_size)).astype(np.float32), name="weight"
        )
    ]
    nodes = [
        onnx.helper.make_node(
            "SkipSimplifiedLayerNormalization",
            inputs=["x", "skip", "weight"],
            outputs=["layernorm_output"] if not output_skip_sum else ["layernorm_output", "", "", "layernorm_skip_sum"],
            name="layernorm/LayerNorm",
            domain=MSFT_DOMAIN,
        ),
        onnx.helper.make_node("Identity", inputs=["layernorm_output"], outputs=["y"], name="Identity"),
    ]
    if output_skip_sum:
        nodes.append(
            onnx.helper.make_node(
                "Identity", inputs=["layernorm_skip_sum"], outputs=["skip_sum"], name="Identity_skip_sum"
            )
        )
    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=inputs,
        outputs=outputs,
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    onnx.save(model, str(tmp_path / "input_model.onnx"))
    input_model = ONNXModelHandler(model_path=str(tmp_path / "input_model.onnx"))

    output_folder = str(tmp_path / "output")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "SimplifiedLayerNormToL2Norm"}]},
        disable_search=True,
    )

    # execute
    output_model = p.run(input_model, output_folder)

    # assert
    check_l2norm(
        str(tmp_path / "input_model.onnx"),
        output_model.model_path,
        hidden_size,
        4 + int(output_skip_sum),
        all_ones,
        has_skip=True,
    )


def check_rmsnorm(
    original_model_path: str,
    modified_model_path: str,
    hidden_size: int,
    expected_num_nodes: int,
    has_skip: bool = False,
):
    # check output values match
    input_session = InferenceSession(original_model_path)
    output_session = InferenceSession(modified_model_path)
    input_feed = {"x": np.random.randn(1, hidden_size).astype(np.float32)}
    if has_skip:
        input_feed["skip"] = np.random.randn(1, hidden_size).astype(np.float32)
    input_result = input_session.run(None, input_feed)
    output_result = output_session.run(None, input_feed)
    for i_r, o_r in zip(input_result, output_result):
        np.testing.assert_allclose(i_r, o_r, rtol=1e-3, atol=1e-3)

    # count nodes and verify expected op types are present
    dag = GraphInspector.from_model_path(modified_model_path)
    assert len(dag.nodes) == expected_num_nodes
    op_types = dag.get_node_op_types()
    assert "Pow" in op_types
    assert "ReduceMean" in op_types
    assert "Sqrt" in op_types
    assert "Div" in op_types
    assert "Mul" in op_types
    assert "SimplifiedLayerNormalization" not in op_types
    assert "SkipSimplifiedLayerNormalization" not in op_types


@pytest.mark.parametrize("all_ones", [True, False])
def test_simplifiedlayernorm_to_rmsnorm(tmp_path, all_ones):
    # setup
    hidden_size = 3
    inputs = [
        onnx.helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, hidden_size]),
    ]
    outputs = [
        onnx.helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, hidden_size]),
    ]
    weight = (np.ones(hidden_size) if all_ones else np.random.randn(hidden_size)).astype(np.float32)
    initializers = [onnx.numpy_helper.from_array(weight, name="weight")]
    nodes = [
        onnx.helper.make_node(
            "SimplifiedLayerNormalization",
            inputs=["x", "weight"],
            outputs=["layernorm_output"],
            name="layernorm/LayerNorm",
        ),
        onnx.helper.make_node("Identity", inputs=["layernorm_output"], outputs=["y"], name="Identity"),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=inputs,
        outputs=outputs,
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    onnx.save(model, str(tmp_path / "input_model.onnx"))
    input_model = ONNXModelHandler(model_path=str(tmp_path / "input_model.onnx"))

    output_folder = str(tmp_path / "output")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "SimplifiedLayerNormToRMSNorm"}]},
        disable_search=True,
    )

    # execute
    onnx_model = p.run(input_model, output_folder)

    # assert
    # Pow, ReduceMean, Add(eps), Sqrt, Div, Mul, Identity = 7 nodes
    check_rmsnorm(str(tmp_path / "input_model.onnx"), onnx_model.model_path, hidden_size, 7)


@pytest.mark.parametrize("all_ones", [True, False])
@pytest.mark.parametrize("output_skip_sum", [True, False])
def test_simplifiedlayernorm_to_rmsnorm_skip(tmp_path, all_ones, output_skip_sum):
    # setup
    hidden_size = 3
    inputs = [
        onnx.helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, hidden_size]),
        onnx.helper.make_tensor_value_info("skip", TensorProto.FLOAT, [1, hidden_size]),
    ]
    outputs = [
        onnx.helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, hidden_size]),
    ]
    if output_skip_sum:
        outputs.append(
            onnx.helper.make_tensor_value_info("skip_sum", TensorProto.FLOAT, [1, hidden_size]),
        )
    initializers = [
        onnx.numpy_helper.from_array(
            (np.ones(hidden_size) if all_ones else np.random.randn(hidden_size)).astype(np.float32), name="weight"
        )
    ]
    nodes = [
        onnx.helper.make_node(
            "SkipSimplifiedLayerNormalization",
            inputs=["x", "skip", "weight"],
            outputs=["layernorm_output"] if not output_skip_sum else ["layernorm_output", "", "", "layernorm_skip_sum"],
            name="layernorm/LayerNorm",
            domain=MSFT_DOMAIN,
        ),
        onnx.helper.make_node("Identity", inputs=["layernorm_output"], outputs=["y"], name="Identity"),
    ]
    if output_skip_sum:
        nodes.append(
            onnx.helper.make_node(
                "Identity", inputs=["layernorm_skip_sum"], outputs=["skip_sum"], name="Identity_skip_sum"
            )
        )
    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=inputs,
        outputs=outputs,
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    onnx.save(model, str(tmp_path / "input_model.onnx"))
    input_model = ONNXModelHandler(model_path=str(tmp_path / "input_model.onnx"))

    output_folder = str(tmp_path / "output")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "SimplifiedLayerNormToRMSNorm"}]},
        disable_search=True,
    )

    # execute
    output_model = p.run(input_model, output_folder)

    # assert
    # Add(skip), Pow, ReduceMean, Add(eps), Sqrt, Div, Mul, Identity[, Identity_skip_sum] = 8 or 9 nodes
    check_rmsnorm(
        str(tmp_path / "input_model.onnx"),
        output_model.model_path,
        hidden_size,
        8 + int(output_skip_sum),
        has_skip=True,
    )


@pytest.mark.parametrize("use_large_cache", [True, False])
def test_remove_rope_multi_cache(tmp_path, use_large_cache):
    # setup
    tiny_model = get_tiny_phi3()
    local_tiny_path = tmp_path / "input_model"
    tiny_model.load_model().save_pretrained(local_tiny_path)
    tiny_model.save_metadata(local_tiny_path)
    config_json_path = local_tiny_path / "config.json"
    with config_json_path.open() as f:
        config = json.load(f)
    # change the max position embedding to 10000
    config["max_position_embeddings"] = 10000
    config["rope_scaling"] = {
        "long_factor": [1] * 12,
        "short_factor": [1] * 12,
        "type": "longrope",
    }
    del config["auto_map"]
    with config_json_path.open("w") as f:
        json.dump(config, f)

    input_model = create_pass_from_dict(
        ModelBuilder,
        {"precision": "fp32"},
        disable_search=True,
    ).run(HfModelHandler(local_tiny_path), str(tmp_path / "onnx"))

    output_folder = str(tmp_path / "output")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RemoveRopeMultiCache", "use_large_cache": use_large_cache}]},
        disable_search=True,
    )

    # execute
    output_model = p.run(input_model, output_folder)

    # assert
    dag = GraphInspector.from_model_path(output_model.model_path)
    assert "If" not in dag.get_node_op_types()
    assert dag.get_initializer_np_array("cos_cache_single").shape[0] == 10000 if use_large_cache else 4096


def test_attention_mask_to_sequence_lengths(tmp_path):
    # setup
    input_model = create_pass_from_dict(
        ModelBuilder,
        {"precision": "fp32"},
        disable_search=True,
    ).run(make_local_tiny_llama(tmp_path), str(tmp_path / "onnx"))

    output_folder = str(tmp_path / "output")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "AttentionMaskToSequenceLengths"}]},
        disable_search=True,
    )

    # execute
    output_model = p.run(input_model, output_folder)

    # assert
    output_model_input_names = output_model.io_config["input_names"]
    assert "attention_mask" not in output_model_input_names
    assert "past_seq_len" in output_model_input_names
    assert "total_seq_len" in output_model_input_names


def test_replace_attention_mask_value(tmp_path):
    # setup
    min_value = float(np.finfo(np.float32).min)
    input_tensors = [
        helper.make_tensor_value_info("input1", TensorProto.INT64, [1]),
        helper.make_tensor_value_info("input2", TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("input3", TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("input4", TensorProto.FLOAT, [1]),
    ]
    output_tensors = [
        helper.make_tensor_value_info("output1", TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("output2", TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("output3", TensorProto.FLOAT, [1]),
        helper.make_tensor_value_info("output4", TensorProto.FLOAT, [4, 1, 2, 2]),
        helper.make_tensor_value_info("output5", TensorProto.FLOAT, [1, 1, 2, 2]),
    ]
    expand_init = np.array([[[[0, min_value], [min_value, min_value]]]], dtype=np.float32)
    initializers = [
        helper.make_tensor("init", TensorProto.FLOAT, [], [min_value]),
        numpy_helper.from_array(expand_init, name="add_init"),
        helper.make_tensor("expand_shape", TensorProto.INT64, [4], [4, 1, 2, 2]),
    ]
    nodes = [
        helper.make_node(
            "ConstantOfShape",
            inputs=["input1"],
            outputs=["output1"],
            name="ConstantOfShape",
            value=helper.make_tensor("", TensorProto.FLOAT, [1], [min_value]),
        ),
        helper.make_node(
            "Constant",
            inputs=[],
            outputs=["Constant_output"],
            name="Constant",
            value=helper.make_tensor("", TensorProto.FLOAT, [], [min_value]),
        ),
        helper.make_node(
            "Mul",
            inputs=["input2", "Constant_output"],
            outputs=["output2"],
            name="Mul_constant",
        ),
        helper.make_node(
            "Mul",
            inputs=["input3", "init"],
            outputs=["output3"],
            name="Mul_init",
        ),
        helper.make_node(
            "Constant",
            inputs=[],
            outputs=["expand_constant"],
            name="Constant_expand",
            value=numpy_helper.from_array(expand_init, name=""),
        ),
        helper.make_node(
            "Expand",
            inputs=["expand_constant", "expand_shape"],
            outputs=["output4"],
            name="Expand_constant",
        ),
        helper.make_node(
            "Add",
            inputs=["input4", "add_init"],
            outputs=["output5"],
            name="Add_init",
        ),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=input_tensors,
        outputs=output_tensors,
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "ReplaceAttentionMaskValue"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    onnx.checker.check_model(output_model.load_model())
    output_session = output_model.prepare_session()
    outputs = output_session.run(
        None,
        {
            "input1": np.array([1], dtype=np.int64),
            "input2": np.array([1], dtype=np.float32),
            "input3": np.array([1], dtype=np.float32),
            "input4": np.array([0], dtype=np.float32),
        },
    )
    assert all(o == -1e4 for o in outputs[:3])
    expected_output_4 = np.repeat(expand_init, 4, axis=0)
    expected_output_4[expected_output_4 == min_value] = -1e4
    assert np.array_equal(outputs[3], expected_output_4)
    expected_output_5 = expand_init.copy()
    expected_output_5[expected_output_5 == min_value] = -1e4
    assert np.array_equal(outputs[4], expected_output_5)


def test_matmul_add_to_gemm(tmp_path):
    # setup input and output tensors
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 3])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3, 3])

    constant1_data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
    constant2_data = np.array([1, 2, 3], dtype=np.float32)
    # Create constant tensors
    initializers = [
        helper.make_tensor("constant1", TensorProto.FLOAT, [3, 3], constant1_data),
        helper.make_tensor("constant2", TensorProto.FLOAT, [3], constant2_data),
    ]

    nodes = [
        helper.make_node("MatMul", inputs=["input", "constant1"], outputs=["matmul_output"]),
        helper.make_node("Add", inputs=["matmul_output", "constant2"], outputs=["inter"]),
        helper.make_node("Identity", inputs=["inter"], outputs=["output"]),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "MatMulAddToGemm"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # Matmul->Add->Identity will be replaced with Reshape->Gemm->Reshape->Identity
    expected_num_nodes = 4
    dag = GraphInspector.from_model_path(output_model.model_path)
    assert len(dag.nodes) == expected_num_nodes
    assert "MatMul" not in dag.get_node_op_types()

    # assert
    onnx.checker.check_model(output_model.load_model())
    output_session = output_model.prepare_session()

    # Define the input data
    input_data = np.array([[[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]]], dtype=np.float32)

    outputs = output_session.run(None, {"input": input_data})

    matmul_output = np.matmul(input_data, constant1_data)
    expected_output = matmul_output + constant2_data
    assert np.allclose(outputs[0], expected_output)


def test_matmul_add_to_gemm_with_relu(tmp_path):
    # setup input and output tensors
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 3])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3, 3])

    constant1_data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
    constant2_data = np.array([1, 2, 3], dtype=np.float32)
    # Create constant tensors
    initializers = [
        helper.make_tensor("constant1", TensorProto.FLOAT, [3, 3], constant1_data),
        helper.make_tensor("constant2", TensorProto.FLOAT, [3], constant2_data),
    ]

    nodes = [
        helper.make_node("MatMul", inputs=["input", "constant1"], outputs=["matmul_output"]),
        helper.make_node("Add", inputs=["matmul_output", "constant2"], outputs=["add_output"]),
        helper.make_node("Relu", inputs=["add_output"], outputs=["relu_output"]),
        helper.make_node("Identity", inputs=["relu_output"], outputs=["output"]),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "MatMulAddToGemm"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # Matmul->Add->Relu->Identity will be replaced with Reshape->Gemm->Relu->Reshape->Identity
    expected_num_nodes = 5
    dag = GraphInspector.from_model_path(output_model.model_path)
    assert len(dag.nodes) == expected_num_nodes
    assert "MatMul" not in dag.get_node_op_types()
    gemm_node = None
    for node_name in dag.get_node_names():
        if dag.get_node_op_type(node_name) == "Gemm":
            gemm_node = node_name
            break
    assert dag.get_node_op_type(dag.get_consumers(gemm_node)[0]) == "Relu"

    # assert
    onnx.checker.check_model(output_model.load_model())
    output_session = output_model.prepare_session()

    # Define the input data
    input_data = np.array([[[1, 2, 3], [4, 5, 6], [7, 8, 9]], [[1, 2, 3], [4, 5, 6], [7, 8, 9]]], dtype=np.float32)

    outputs = output_session.run(None, {"input": input_data})

    matmul_output = np.matmul(input_data, constant1_data)
    add_output = matmul_output + constant2_data
    expected_output = np.maximum(add_output, 0)
    assert np.allclose(outputs[0], expected_output)


@pytest.mark.parametrize("keep_clip_after_inputs", [True, False])
def test_remove_qdq(tmp_path, keep_clip_after_inputs):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 224, 224])

    scale_initializer = numpy_helper.from_array(np.array([0.1], dtype=np.float32), name="scale")
    zero_point_initializer = numpy_helper.from_array(np.array([128], dtype=np.uint8), name="zero_point")

    nodes = [
        helper.make_node("QuantizeLinear", inputs=["input", "scale", "zero_point"], outputs=["quantized"]),
        helper.make_node("DequantizeLinear", inputs=["quantized", "scale", "zero_point"], outputs=["dequantized"]),
        helper.make_node("Relu", inputs=["dequantized"], outputs=["relu_output"]),
        helper.make_node("QuantizeLinear", inputs=["relu_output", "scale", "zero_point"], outputs=["quantized2"]),
        helper.make_node("DequantizeLinear", inputs=["quantized2", "scale", "zero_point"], outputs=["output"]),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[scale_initializer, zero_point_initializer],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RemoveQDQ", "keep_clip_after_inputs": keep_clip_after_inputs}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert - check the model was modified
    output_model_def = output_model.load_model()
    op_types = [node.op_type for node in output_model_def.graph.node]
    assert "QuantizeLinear" not in op_types
    assert "DequantizeLinear" not in op_types
    if keep_clip_after_inputs:
        assert "Clip" in op_types


def test_matmul_to_transpose_conv_transpose(tmp_path):
    # setup
    batch_size, seq_len, hidden_size = 2, 128, 768
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch_size, seq_len, hidden_size])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch_size, seq_len, 3072])

    weight_data = np.random.randn(hidden_size, 3072).astype(np.float32)
    weight_initializer = numpy_helper.from_array(weight_data, name="weight")

    nodes = [
        helper.make_node("MatMul", inputs=["input", "weight"], outputs=["output"]),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[weight_initializer],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "MatMulToTransposeConvTranspose"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert - just check that the transform modified the graph
    dag = GraphInspector.from_model_path(output_model.model_path)
    # The transform should have replaced MatMul with Conv
    assert "Conv" in dag.get_node_op_types()
    assert "MatMul" not in dag.get_node_op_types()


def test_remove_intermediary_squeeze_and_unsqueeze(tmp_path):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 1, 224])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 1, 224])

    # For ONNX opset 13+, axes should be an input, not an attribute
    squeeze_axes = numpy_helper.from_array(np.array([2], dtype=np.int64), name="squeeze_axes")
    unsqueeze_axes = numpy_helper.from_array(np.array([2], dtype=np.int64), name="unsqueeze_axes")

    nodes = [
        # Add an Identity node so Squeeze is not directly connected to input
        helper.make_node("Identity", inputs=["input"], outputs=["identity_output"]),
        helper.make_node("Squeeze", inputs=["identity_output", "squeeze_axes"], outputs=["squeezed"]),
        helper.make_node("Relu", inputs=["squeezed"], outputs=["relu_output"]),
        helper.make_node("Unsqueeze", inputs=["relu_output", "unsqueeze_axes"], outputs=["output"]),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[squeeze_axes, unsqueeze_axes],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RemoveIntermediarySqueezeAndUnsqueeze"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    dag = GraphInspector.from_model_path(output_model.model_path)
    assert "Squeeze" not in dag.get_node_op_types()
    assert "Unsqueeze" not in dag.get_node_op_types()
    assert "Relu" in dag.get_node_op_types()


def test_qdq_to_clip(tmp_path):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 224, 224])

    scale_initializer = numpy_helper.from_array(np.array([0.01], dtype=np.float32), name="scale")
    zero_point_initializer = numpy_helper.from_array(np.array([0], dtype=np.uint8), name="zero_point")

    nodes = [
        helper.make_node("QuantizeLinear", inputs=["input", "scale", "zero_point"], outputs=["quantized"]),
        helper.make_node("DequantizeLinear", inputs=["quantized", "scale", "zero_point"], outputs=["output"]),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[scale_initializer, zero_point_initializer],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "QDQToClip"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    dag = GraphInspector.from_model_path(output_model.model_path)
    assert "Clip" in dag.get_node_op_types()
    assert "QuantizeLinear" not in dag.get_node_op_types()
    assert "DequantizeLinear" not in dag.get_node_op_types()


def test_remove_deqlin(tmp_path):
    # setup - RemoveDeqLin expects the DequantizeLinear output to feed into a Transpose
    input_tensor = helper.make_tensor_value_info("input", TensorProto.UINT8, [1, 3, 224, 224])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 224, 224, 3])

    scale_initializer = numpy_helper.from_array(np.array([0.1], dtype=np.float32), name="scale")
    zero_point_initializer = numpy_helper.from_array(np.array([128], dtype=np.uint8), name="zero_point")

    nodes = [
        helper.make_node("DequantizeLinear", inputs=["input", "scale", "zero_point"], outputs=["dequant_output"]),
        helper.make_node("Transpose", inputs=["dequant_output"], outputs=["output"], perm=[0, 2, 3, 1]),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[scale_initializer, zero_point_initializer],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RemoveDeqLin"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert - RemoveDeqLin removes DequantizeLinear when followed by Transpose
    dag = GraphInspector.from_model_path(output_model.model_path)
    # The transform removes the DequantizeLinear node
    assert "Transpose" in dag.get_node_op_types()


def test_non4d_model_inputs(tmp_path):
    # setup - create model with 3D input
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [10, 20, 30])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [10, 20, 30])

    nodes = [
        helper.make_node("Relu", inputs=["input"], outputs=["output"]),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "Non4DModelInputs"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert - should have Unsqueeze nodes added to make inputs 4D
    model_def = output_model.load_model()
    op_types = [node.op_type for node in model_def.graph.node]
    assert "Unsqueeze" in op_types

    # The original input should still be 3D, but there should be an Unsqueeze node after it
    input_shape = model_def.graph.input[0].type.tensor_type.shape
    assert len(input_shape.dim) == 3

    # Check that the Unsqueeze node is connected to the input
    unsqueeze_nodes = [node for node in model_def.graph.node if node.op_type == "Unsqueeze"]
    assert len(unsqueeze_nodes) > 0
    assert any(node.input[0] == "input" for node in unsqueeze_nodes)


def test_non4d_model_outputs(tmp_path):
    # setup - create model with 3D output
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 150528])  # flattened

    nodes = [
        helper.make_node("Flatten", inputs=["input"], outputs=["output"], axis=1),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "Non4DModelOutputs"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert - should have Reshape nodes added
    dag = GraphInspector.from_model_path(output_model.model_path)
    op_types = dag.get_node_op_types()
    assert "Reshape" in op_types or len(dag.nodes) > 1


def test_standalone_reducesum(tmp_path):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 1, 1])

    # For ONNX opset 13+, axes should be an input, not an attribute
    axes_tensor = numpy_helper.from_array(np.array([2, 3], dtype=np.int64), name="axes")

    nodes = [
        helper.make_node("ReduceSum", inputs=["input", "axes"], outputs=["output"], keepdims=1),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[axes_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "StandaloneReduceSum"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    onnx.checker.check_model(output_model.load_model())


def test_gather_transform(tmp_path):
    # setup
    data_tensor = helper.make_tensor_value_info("data", TensorProto.FLOAT, [10, 20])
    indices_tensor = helper.make_tensor_value_info("indices", TensorProto.INT64, [5])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [5, 20])

    nodes = [
        helper.make_node("Gather", inputs=["data", "indices"], outputs=["output"], axis=0),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[data_tensor, indices_tensor],
        outputs=[output_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "Gather"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    onnx.checker.check_model(output_model.load_model())


def test_gatherelements_transform(tmp_path):
    # setup
    data_tensor = helper.make_tensor_value_info("data", TensorProto.FLOAT, [3, 4])
    indices_tensor = helper.make_tensor_value_info("indices", TensorProto.INT64, [3, 2])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [3, 2])

    nodes = [
        helper.make_node("GatherElements", inputs=["data", "indices"], outputs=["output"], axis=1),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[data_tensor, indices_tensor],
        outputs=[output_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "GatherElements"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    onnx.checker.check_model(output_model.load_model())


def test_non4d_initializers(tmp_path):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 224, 224])

    # 3D initializer
    bias_data = np.random.randn(3, 224, 224).astype(np.float32)
    bias_initializer = numpy_helper.from_array(bias_data, name="bias")

    nodes = [
        helper.make_node("Add", inputs=["input", "bias"], outputs=["output"]),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[bias_initializer],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "Non4DInitializers"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    onnx.checker.check_model(output_model.load_model())
    dag = GraphInspector.from_model_path(output_model.model_path)
    # check that bias is now 4D
    bias_init = dag.get_initializer_np_array("bias")
    assert len(bias_init.shape) == 4


def test_remove_all_tensor_value_shapes(tmp_path):
    # setup
    model_path = tmp_path / "model.onnx"
    input_model = get_onnx_model(model_path)
    # Add shape inference first
    input_model_with_shapes = onnx.shape_inference.infer_shapes(input_model.load_model())
    assert len(input_model_with_shapes.graph.value_info) > 0
    onnx.save(input_model_with_shapes, model_path)

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RemoveAllTensorValueShapes"}]},
        disable_search=True,
    )

    output_model = p.run(ONNXModelHandler(model_path=str(model_path)), output_folder)

    # assert - the transform removes shape information from value_info tensors
    model_def = output_model.load_model()
    # Check that shape information has been cleared
    for value_info in model_def.graph.value_info:
        tensor_type = value_info.type.tensor_type
        assert not tensor_type.HasField("shape") or len(tensor_type.shape.dim) == 0


def test_non4d_reshape(tmp_path):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 4])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 12])
    shape_tensor = numpy_helper.from_array(np.array([2, 12], dtype=np.int64), name="shape")

    nodes = [
        helper.make_node("Reshape", inputs=["input", "shape"], outputs=["output"]),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[shape_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "Non4DReshape"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    onnx.checker.check_model(output_model.load_model())


def test_non4d_expand(tmp_path):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [3, 1])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [3, 4])
    shape_tensor = numpy_helper.from_array(np.array([3, 4], dtype=np.int64), name="shape")

    nodes = [
        helper.make_node("Expand", inputs=["input", "shape"], outputs=["output"]),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[shape_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "Non4DExpand"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    onnx.checker.check_model(output_model.load_model())


def test_non4d_transpose(tmp_path):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 4])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [4, 3, 2])

    nodes = [
        helper.make_node("Transpose", inputs=["input"], outputs=["output"], perm=[2, 1, 0]),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "Non4DTranspose"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    onnx.checker.check_model(output_model.load_model())


def test_non4d_slice(tmp_path):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [10, 20, 30])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [5, 10, 15])

    starts = numpy_helper.from_array(np.array([0, 0, 0], dtype=np.int64), name="starts")
    ends = numpy_helper.from_array(np.array([5, 10, 15], dtype=np.int64), name="ends")

    nodes = [
        helper.make_node("Slice", inputs=["input", "starts", "ends"], outputs=["output"]),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[starts, ends],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "Non4DSlice"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    onnx.checker.check_model(output_model.load_model())


def test_non4d_lpnorm(tmp_path):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 4])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3, 4])

    nodes = [
        helper.make_node("LpNormalization", inputs=["input"], outputs=["output"], axis=-1, p=2),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "Non4DLpNorm"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    onnx.checker.check_model(output_model.load_model())


def test_flatten_transform(tmp_path):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 4, 5])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 60])

    nodes = [
        helper.make_node("Flatten", inputs=["input"], outputs=["output"], axis=1),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "Flatten"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    onnx.checker.check_model(output_model.load_model())
    dag = GraphInspector.from_model_path(output_model.model_path)
    # Flatten might be replaced with Reshape
    assert "Flatten" in dag.get_node_op_types() or "Reshape" in dag.get_node_op_types()


def test_add_intermediate_tensors_to_outputs(tmp_path):
    # setup
    input_model = get_onnx_model(tmp_path / "model.onnx")

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "AddIntermediateTensorsToOutputs", "intermediate_tensor_to_add": ["intermediate"]}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    model_def = output_model.load_model()
    output_names = [output.name for output in model_def.graph.output]
    assert "intermediate" in output_names
    assert "output1" in output_names


def test_reshape_reducesum(tmp_path):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 4])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [6, 1])

    shape_tensor = numpy_helper.from_array(np.array([6, 4], dtype=np.int64), name="shape")

    # For ONNX opset 13+, axes should be an input, not an attribute
    reduce_axes = numpy_helper.from_array(np.array([1], dtype=np.int64), name="reduce_axes")

    nodes = [
        helper.make_node("Reshape", inputs=["input", "shape"], outputs=["reshaped"]),
        helper.make_node("ReduceSum", inputs=["reshaped", "reduce_axes"], outputs=["output"], keepdims=1),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[shape_tensor, reduce_axes],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "ReshapeReduceSum"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    onnx.checker.check_model(output_model.load_model())


def test_reshape_clip_reducesum(tmp_path):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 4])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [6, 1])

    shape_tensor = numpy_helper.from_array(np.array([6, 4], dtype=np.int64), name="shape")

    # For ONNX opset 13+, axes should be an input for ReduceSum, and min/max for Clip
    reduce_axes = numpy_helper.from_array(np.array([1], dtype=np.int64), name="reduce_axes")
    clip_min = numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="clip_min")
    clip_max = numpy_helper.from_array(np.array(6.0, dtype=np.float32), name="clip_max")

    nodes = [
        helper.make_node("Reshape", inputs=["input", "shape"], outputs=["reshaped"]),
        helper.make_node("Clip", inputs=["reshaped", "clip_min", "clip_max"], outputs=["clipped"]),
        helper.make_node("ReduceSum", inputs=["clipped", "reduce_axes"], outputs=["output"], keepdims=1),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[shape_tensor, reduce_axes, clip_min, clip_max],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "ReshapeClipReduceSum"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    onnx.checker.check_model(output_model.load_model())


def test_reducemax_transform(tmp_path):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 3, 4, 5])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3, 1, 1])

    nodes = [
        helper.make_node("ReduceMax", inputs=["input"], outputs=["output"], axes=[2, 3], keepdims=1),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "ReduceMax"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    onnx.checker.check_model(output_model.load_model())


def test_quickgelu_to_sigmoid(tmp_path):
    # setup
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 224, 224])

    nodes = [
        helper.make_node(
            OpType.QuickGelu, inputs=["input"], outputs=["output"], name="quickgelu_node", domain=MSFT_DOMAIN
        ),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14), helper.make_opsetid(MSFT_DOMAIN, 1)])
    model.ir_version = 10

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "DecomposeQuickGelu"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # assert
    ir_model = output_model.load_ir_model()

    # Check that QuickGelu is replaced with Mul->Sigmoid->Mul
    op_types = [node.op_type for node in ir_model.graph.all_nodes()]
    assert OpType.QuickGelu not in op_types
    assert OpType.Mul in op_types
    assert OpType.Sigmoid in op_types
    assert op_types.count(OpType.Mul) == 2


def test_decompose_rotary_embedding(tmp_path):
    # setup
    batch_size, seq_len, hidden_size = 2, 8, 64
    max_seq_len = 128
    rotary_dim = hidden_size // 2

    # Generate position embeddings for cos/sin caches
    position = np.arange(max_seq_len)[:, np.newaxis]
    div_term = np.exp(np.arange(0, rotary_dim, 2) * -(np.log(10000.0) / rotary_dim))

    cos_cache = np.zeros((max_seq_len, rotary_dim), dtype=np.float32)
    sin_cache = np.zeros((max_seq_len, rotary_dim), dtype=np.float32)
    cos_cache[:, 0::2] = np.cos(position * div_term)
    cos_cache[:, 1::2] = np.cos(position * div_term)
    sin_cache[:, 0::2] = np.sin(position * div_term)
    sin_cache[:, 1::2] = np.sin(position * div_term)

    cos_initializer = numpy_helper.from_array(cos_cache, name="cos_cache")
    sin_initializer = numpy_helper.from_array(sin_cache, name="sin_cache")

    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch_size, seq_len, hidden_size])
    position_ids_tensor = helper.make_tensor_value_info("position_ids", TensorProto.INT64, [batch_size, seq_len])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch_size, seq_len, hidden_size])

    nodes = [
        helper.make_node(
            OpType.RotaryEmbedding,
            inputs=["input", "position_ids", "cos_cache", "sin_cache"],
            outputs=["output"],
            name="rotary_embedding_node",
            domain=MSFT_DOMAIN,
            interleaved=0,
            num_heads=0,
            rotary_embedding_dim=hidden_size,
            scale=1.0,
        ),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[input_tensor, position_ids_tensor],
        outputs=[output_tensor],
        initializer=[cos_initializer, sin_initializer],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(MSFT_DOMAIN, 1)])
    model.ir_version = 10

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    input_model = ONNXModelHandler(model_path=str(model_path))

    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "DecomposeRotaryEmbedding"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)

    # Check that the RotaryEmbedding node was replaced with expected nodes
    transformed_model = onnx.load(output_model.model_path)
    node_types = {node.op_type for node in transformed_model.graph.node}

    assert OpType.RotaryEmbedding not in node_types

    expected_nodes = {
        OpType.Reshape,
        OpType.Gather,
        OpType.Shape,
        OpType.Constant,
        OpType.Slice,
        OpType.Mul,
        OpType.Sub,
        OpType.Add,
        OpType.Concat,
        OpType.Div,
    }

    for node_type in expected_nodes:
        assert node_type in node_types, f"Expected node type {node_type} not found in transformed model"

    # Prepare test inputs
    np.random.seed(42)
    input_data = np.random.randn(batch_size, seq_len, hidden_size).astype(np.float32)
    position_ids = np.arange(seq_len)[np.newaxis, :].repeat(batch_size, axis=0).astype(np.int64)

    # Compute expected output (reference implementation)
    position_ids_flat = position_ids.flatten()
    cos_gathered = cos_cache[position_ids_flat].reshape(batch_size, seq_len, rotary_dim)
    sin_gathered = sin_cache[position_ids_flat].reshape(batch_size, seq_len, rotary_dim)

    x_real = input_data[:, :, :rotary_dim]
    x_imag = input_data[:, :, rotary_dim:]

    output_real = x_real * cos_gathered - x_imag * sin_gathered
    output_imag = x_real * sin_gathered + x_imag * cos_gathered
    expected_output = np.concatenate([output_real, output_imag], axis=-1)

    # Run inference on lowered model
    sess = InferenceSession(output_model.model_path, providers=["CPUExecutionProvider"])
    outputs = sess.run(None, {"input": input_data, "position_ids": position_ids})
    actual_output = outputs[0]

    # Verify outputs match
    np.testing.assert_allclose(actual_output, expected_output, rtol=1e-5, atol=1e-6)


@patch("olive.passes.onnx.graph_surgeries.DeduplicateHashedInitializersPass")
def test_deduplicate_hashed_initializers_pass_called(mock_dedup_pass, tmp_path):
    # setup
    input_model = get_onnx_model(tmp_path / "model.onnx")
    output_folder = str(tmp_path / "onnx")

    # Create a pass with a simple surgery
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RenameInputs", "old_names": ["input1"], "new_names": ["renamed_input"]}]},
        disable_search=True,
    )

    ir_model = input_model.load_ir_model()
    mock_result = MagicMock()
    mock_result.model = ir_model
    mock_instance = MagicMock(return_value=mock_result)
    mock_dedup_pass.return_value = mock_instance

    # execute
    p.run(input_model, output_folder)

    # assert
    mock_dedup_pass.assert_called_once()
    mock_instance.assert_called_once()


# Skip: Both dynamo (TorchExportError) and TorchScript (RuntimeError: unordered_map::at)
# fail to export this model due to transformers/PyTorch version incompatibility
@pytest.mark.skip(reason="ONNX export fails for tiny-random-phi3 model in current environment")
@pytest.mark.parametrize("quantized", [True, False])
def test_tie_word_embeddings(tmp_path, quantized):
    # setup
    tiny_model = get_tiny_phi3()
    local_tiny_path = tmp_path / "input_model"
    tiny_model_loaded = tiny_model.load_model()
    tiny_model_loaded.tie_weights()
    tiny_model_loaded.config.tie_word_embeddings = True
    tiny_model_loaded.save_pretrained(local_tiny_path)
    tiny_model.save_metadata(local_tiny_path)
    input_model = HfModelHandler(local_tiny_path)

    if quantized:
        input_model = create_pass_from_dict(
            Rtn,
            {"bits": 4, "group_size": 16, "sym": False, "lm_head": True, "embeds": True},
            disable_search=True,
        ).run(input_model, str(tmp_path / "quantized_model"))
    # Use TorchScript exporter because dynamo fails to export this model with TorchExportError
    input_model = create_pass_from_dict(
        OnnxConversion,
        {"torch_dtype": "float32", "use_dynamo_exporter": False},
        disable_search=True,
    ).run(input_model, str(tmp_path / "onnx"))

    output_folder = str(tmp_path / "output")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "TieWordEmbeddings"}]},
        disable_search=True,
    )

    # execute
    output_model = p.run(input_model, output_folder)

    # assert
    original_counts = Counter()
    original_dag = GraphInspector.from_model_path(input_model.model_path)
    for node in original_dag.get_node_names():
        original_counts[original_dag.get_node_op_type(node)] += 1
    new_counts = Counter()
    new_dag = GraphInspector.from_model_path(output_model.model_path)
    for node in new_dag.get_node_names():
        new_counts[new_dag.get_node_op_type(node)] += 1
    if not quantized:
        assert original_counts["MatMul"] == new_counts["MatMul"] + 1
        assert original_counts["Reshape"] == new_counts["Reshape"] - 2
        assert original_counts["Gemm"] == new_counts["Gemm"] - 1
        assert new_dag.get_node_op_type(new_dag.get_producer("logits")) == "Reshape"
    else:
        assert original_counts["Reshape"] == new_counts["Reshape"] - 1
        assert (
            new_dag.get_node_op_type(new_dag.get_producer(new_dag.get_node_inputs(new_dag.get_producer("logits"))[1]))
            == "Reshape"
        )


def test_pow_reducesum_pow_div_to_lpnorm(tmp_path):
    # setup: Pow(x, 2) -> ReduceSum -> Pow(_, 0.5) -> Div(x, _) (an L2-norm)
    model_path = tmp_path / "model.onnx"
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4])
    exp2 = numpy_helper.from_array(np.array(2.0, dtype=np.float32), name="exp2")
    exp_half = numpy_helper.from_array(np.array(0.5, dtype=np.float32), name="exp_half")
    nodes = [
        helper.make_node("Pow", ["x", "exp2"], ["p2"], name="Pow2"),
        helper.make_node("ReduceSum", ["p2"], ["s"], name="ReduceSumNode"),
        helper.make_node("Pow", ["s", "exp_half"], ["ph"], name="PowHalf"),
        helper.make_node("Div", ["x", "ph"], ["out"], name="DivNode"),
    ]
    graph = helper.make_graph(nodes, "lpnorm-graph", [x], [out], initializer=[exp2, exp_half])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, model_path)
    p = create_pass_from_dict(
        GraphSurgeries, {"surgeries": [{"surgeon": "PowReduceSumPowDiv2LpNorm"}]}, disable_search=True
    )

    # execute
    output_model = p.run(ONNXModelHandler(model_path=str(model_path)), str(tmp_path / "onnx"))

    # assert: the Pow/ReduceSum/Pow/Div chain becomes a single LpNormalization
    op_types = [node.op_type for node in output_model.load_model().graph.node]
    assert "LpNormalization" in op_types
    assert "Div" not in op_types
    assert "ReduceSum" not in op_types
    assert "Pow" not in op_types


def test_quantize_embedding_int8(tmp_path):
    # setup: an embed_tokens Gather over an FP16 weight (hidden divisible by 32)
    model_path = tmp_path / "model.onnx"
    vocab, hidden = 6, 32
    embed = numpy_helper.from_array(np.random.randn(vocab, hidden).astype(np.float16), name="model.embed_tokens.weight")
    input_ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 3])
    output = helper.make_tensor_value_info("embeds", TensorProto.FLOAT16, [1, 3, hidden])
    gather = helper.make_node(
        "Gather", ["model.embed_tokens.weight", "input_ids"], ["gather_out"], name="model.embed_tokens/Gather"
    )
    # A downstream consumer so the Gather output is intermediate (as in a real decoder).
    identity = helper.make_node("Identity", ["gather_out"], ["embeds"], name="Identity")
    graph = helper.make_graph([gather, identity], "embed-graph", [input_ids], [output], initializer=[embed])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    onnx.save(model, model_path)
    p = create_pass_from_dict(
        GraphSurgeries, {"surgeries": [{"surgeon": "QuantizeEmbeddingInt8"}]}, disable_search=True
    )

    # execute
    output_model = p.run(ONNXModelHandler(model_path=str(model_path)), str(tmp_path / "onnx"))

    # assert: the Gather is replaced by an INT8 GatherBlockQuantized
    model_def = output_model.load_model()
    op_types = [node.op_type for node in model_def.graph.node]
    assert "GatherBlockQuantized" in op_types
    assert "Gather" not in op_types
    gbq = next(node for node in model_def.graph.node if node.op_type == "GatherBlockQuantized")
    bits = next(a.i for a in gbq.attribute if a.name == "bits")
    assert bits == 8
    # the FP16 weight is replaced by a uint8 quantized table
    qweight = next(init for init in model_def.graph.initializer if init.name == gbq.input[0])
    assert qweight.data_type == TensorProto.UINT8


def test_remove_gidx_from_matmulnbits(tmp_path):
    # setup
    a_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3])

    b_tensor = numpy_helper.from_array(np.random.randint(0, 255, (3, 3), dtype=np.uint8), name="MatMulNBits.qweight")
    g_idx_sorted = numpy_helper.from_array(np.array([0, 0, 1], dtype=np.int32), name="layers.1.MatMulNBits.g_idx")
    g_idx_random = numpy_helper.from_array(np.array([2, 1, 0], dtype=np.int32), name="layers.2.MatMulNBits.g_idx")
    scale = numpy_helper.from_array(np.array([0.1, 0.15, 0.26], dtype=np.float32), name="MatMulNBits.scales")
    zero_point = numpy_helper.from_array(np.array([128, 128, 128], dtype=np.uint8), name="MatMulNBits.qzeros")

    nodes = [
        # case 1: no gidx provided
        helper.make_node(
            "MatMulNBits",
            name="/layers.0/MatMulNBits",
            inputs=["input", "MatMulNBits.qweight", "MatMulNBits.scales", "MatMulNBits.qzeros"],
            outputs=["output_1"],
            domain="com.microsoft",
            bits=4,
            accuracy_level=4,
            block_size=32,
            K=3,
            N=3,
        ),
        # case 2: sorted gidx provided
        helper.make_node(
            "MatMulNBits",
            name="/layers.1/MatMulNBits",
            inputs=[
                "output_1",
                "MatMulNBits.qweight",
                "MatMulNBits.scales",
                "MatMulNBits.qzeros",
                "layers.1.MatMulNBits.g_idx",
            ],
            outputs=["output_2"],
            domain="com.microsoft",
            bits=4,
            accuracy_level=4,
            block_size=32,
            K=3,
            N=3,
        ),
        # case 3: random gidx provided
        helper.make_node(
            "MatMulNBits",
            name="/layers.2/MatMulNBits",
            inputs=[
                "output_2",
                "MatMulNBits.qweight",
                "MatMulNBits.scales",
                "MatMulNBits.qzeros",
                "layers.2.MatMulNBits.g_idx",
            ],
            outputs=["output"],
            domain="com.microsoft",
            bits=4,
            accuracy_level=4,
            block_size=32,
            K=3,
            N=3,
        ),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="TestGraph",
        inputs=[a_tensor],
        outputs=[output_tensor],
        initializer=[b_tensor, scale, zero_point, g_idx_sorted, g_idx_random],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)

    input_model = ONNXModelHandler(model_path=str(model_path))
    output_folder = str(tmp_path / "onnx")

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RemoveGidxFromMatMulNBits"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)
    output_model_def = output_model.load_model()
    case_1_ips, case_2_ips, case_3_ips = [node.input for node in output_model_def.graph.node]

    # case 1: No gidx was provided
    assert len(case_1_ips) == 4

    # case 2: Sorted gidx was provided, so it must be removed from node
    assert len(case_2_ips) == 4
    assert "layers.1.MatMulNBits.g_idx" not in case_2_ips

    # case 3: Random gidx was provided, so it should not be removed
    assert len(case_3_ips) == 5
    assert "layers.2.MatMulNBits.g_idx" in case_3_ips


def test_graph_surgeries_matmul_to_matmulnbits(tmp_path):
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 16])
    weight = numpy_helper.from_array(np.arange(32, dtype=np.float32).reshape(16, 2), name="weight")
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 2])

    node = helper.make_node("MatMul", inputs=["input", "weight"], outputs=["output"], name="matmul")
    graph = helper.make_graph(
        nodes=[node],
        name="matmul_graph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[weight],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(MSFT_DOMAIN, 1)],
    )
    model.ir_version = 10

    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)

    input_model = ONNXModelHandler(model_path=str(model_path))
    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "MatMulToMatMulNBits", "bits": 4, "block_size": 16, "accuracy_level": 4}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)
    output_model_def = output_model.load_model()

    scales = next(init for init in output_model_def.graph.initializer if init.name.endswith("_scales"))
    zero_points = next(init for init in output_model_def.graph.initializer if init.name.endswith("_zero_point"))

    expected_weight = numpy_helper.to_array(weight).astype(np.float32)
    expected_packed, expected_scales, expected_zero_points = OnnxKQuantQuantization._kquant_block_quant(  # pylint: disable=protected-access
        expected_weight, 4, 16
    )
    packed = next(init for init in output_model_def.graph.initializer if init.name == "weight_Q4")
    np.testing.assert_array_equal(numpy_helper.to_array(packed), expected_packed)
    np.testing.assert_allclose(np.asarray(scales.float_data), expected_scales, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(numpy_helper.to_array(zero_points), expected_zero_points)

    assert any(node.op_type == "MatMulNBits" for node in output_model_def.graph.node)
    assert any(init.name.endswith("_scales") for init in output_model_def.graph.initializer)
    assert any(init.name.endswith("_zero_point") for init in output_model_def.graph.initializer)
    session = InferenceSession(output_model_def.SerializeToString(), providers=["CPUExecutionProvider"])
    assert session.run(None, {"input": np.ones((2, 16), dtype=np.float32)})[0].shape == (2, 2)


def test_graph_surgeries_matmul_to_matmulnbits_preserves_canonical_qparam_names(tmp_path):
    input_1 = helper.make_tensor_value_info("input_1", TensorProto.FLOAT, [2, 16])
    input_2 = helper.make_tensor_value_info("input_2", TensorProto.FLOAT, [2, 16])
    weight = numpy_helper.from_array(np.arange(32, dtype=np.float32).reshape(16, 2), name="weight")
    output_1 = helper.make_tensor_value_info("output_1", TensorProto.FLOAT, [2, 2])
    output_2 = helper.make_tensor_value_info("output_2", TensorProto.FLOAT, [2, 2])

    node_1 = helper.make_node("MatMul", inputs=["input_1", "weight"], outputs=["output_1"], name="matmul_1")
    node_2 = helper.make_node("MatMul", inputs=["input_2", "weight"], outputs=["output_2"], name="matmul_2")
    graph = helper.make_graph(
        nodes=[node_1, node_2],
        name="shared_weight_graph",
        inputs=[input_1, input_2],
        outputs=[output_1, output_2],
        initializer=[weight],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(MSFT_DOMAIN, 1)],
    )
    model.ir_version = 10

    model_path = tmp_path / "shared_weight_model.onnx"
    onnx.save(model, model_path)

    input_model = ONNXModelHandler(model_path=str(model_path))
    output_folder = str(tmp_path / "onnx")
    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "MatMulToMatMulNBits", "bits": 4, "block_size": 16, "accuracy_level": 4}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)
    output_model_def = output_model.load_model()
    qparam_names = [init.name for init in output_model_def.graph.initializer if init.name.startswith("weight_")]

    assert qparam_names == ["weight_Q4", "weight_scales", "weight_zero_point"]
    assert all(node.input[1] == "weight_Q4" for node in output_model_def.graph.node if node.op_type == "MatMulNBits")


@pytest.mark.parametrize("block_size", [-16, 0, 4, 8, 24, 48])
@pytest.mark.parametrize("config_source", ["block_size", "group_size", "node_block_size", "node_group_size", "unnamed"])
def test_matmul_to_matmulnbits_rejects_invalid_resolved_block_size(block_size, config_source):
    node_name = "" if config_source == "unnamed" else "matmul"
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["input", "weight"], ["output"], name=node_name)],
        "invalid_block_size",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 32])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])],
        initializer=[numpy_helper.from_array(np.ones((32, 2), dtype=np.float32), name="weight")],
    )
    model = helper.make_model(graph)
    if config_source.startswith("node_"):
        surgeon = MatMulToMatMulNBits(
            customized_weight_config={node_name: {config_source.removeprefix("node_"): block_size}}
        )
    elif config_source == "group_size":
        surgeon = MatMulToMatMulNBits(block_size=32, group_size=block_size)
    else:
        surgeon = MatMulToMatMulNBits(block_size=block_size)

    with patch.object(surgeon, "_kquant_block_quant") as quantize:
        with pytest.raises(ValueError, match=f"power of 2 and >= 16, got {block_size}"):
            surgeon(model)
        quantize.assert_not_called()
    assert model.graph.node[0].op_type == "MatMul"
    assert [tensor.name for tensor in model.graph.initializer] == ["weight"]


@pytest.mark.parametrize("block_size", [16, 32, 64, 128])
@pytest.mark.parametrize("override_key", ["block_size", "group_size"])
def test_matmul_to_matmulnbits_accepts_valid_override_of_invalid_default(block_size, override_key):
    override = {"block_size": 24, override_key: block_size}
    surgeon = MatMulToMatMulNBits(block_size=4, customized_weight_config={"matmul": override})
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["input", "weight"], ["output"], name="matmul")],
        "valid_block_size_override",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 128])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])],
        initializer=[
            numpy_helper.from_array(np.random.default_rng(0).normal(size=(128, 2)).astype(np.float32), name="weight")
        ],
    )
    result = surgeon(helper.make_model(graph))
    node = result.graph.node[0]
    assert node.op_type == "MatMulNBits"
    assert next(attr.i for attr in node.attribute if attr.name == "block_size") == block_size


@pytest.mark.parametrize(("override_bits", "override_block_size"), [(4, 32), (4, 64), (8, 32)])
def test_matmul_to_matmulnbits_reuses_shared_weight_only_when_config_matches(
    tmp_path, override_bits, override_block_size
):
    weight_array = np.random.default_rng(0).normal(size=(64, 8)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["input", "weight"], [f"output_{index}"], name=f"matmul_{index}")
            for index in range(3)
        ],
        "shared_weight_configs",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 64])],
        [helper.make_tensor_value_info(f"output_{index}", TensorProto.FLOAT, [1, 8]) for index in range(3)],
        initializer=[numpy_helper.from_array(weight_array, name="weight")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(MSFT_DOMAIN, 1)])
    model.ir_version = 10
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    override = {"bits": override_bits, "group_size": override_block_size}
    surgery_pass = create_pass_from_dict(
        GraphSurgeries,
        {
            "surgeries": [
                {
                    "surgeon": "MatMulToMatMulNBits",
                    "bits": 4,
                    "block_size": 32,
                    "customized_weight_config": {"matmul_1": override, "matmul_2": override},
                }
            ],
            "remove_duplicate_initializers": False,
        },
        disable_search=True,
    )
    result = surgery_pass.run(ONNXModelHandler(model_path=str(model_path)), str(tmp_path / "output"))
    saved_model = result.load_model()
    nodes = list(saved_model.graph.node)
    initializers = {tensor.name: numpy_helper.to_array(tensor) for tensor in saved_model.graph.initializer}
    assert nodes[0].input[1:] == ["weight_Q4", "weight_scales", "weight_zero_point"]
    assert nodes[1].input[1:] == nodes[2].input[1:]
    if (override_bits, override_block_size) == (4, 32):
        assert nodes[0].input[1:] == nodes[1].input[1:]
        assert len(initializers) == 3
    else:
        assert set(nodes[0].input[1:]).isdisjoint(nodes[1].input[1:])
        assert len(initializers) == 6
    for node, bits, block_size in zip(
        nodes, [4, override_bits, override_bits], [32, override_block_size, override_block_size]
    ):
        expected = (
            OnnxKQuantQuantization._kquant_block_quant(weight_array, bits, block_size)  # pylint: disable=protected-access
        )
        for name, expected_tensor in zip(node.input[1:], expected):
            np.testing.assert_array_equal(initializers[name], expected_tensor)


def test_matmul_to_matmulnbits_preserves_connections_when_nodes_are_unnamed():
    weight_array = np.random.default_rng(0).normal(size=(32, 32)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["input", "weight"], ["hidden"]),
            helper.make_node("MatMul", ["hidden", "weight"], ["output"]),
        ],
        "unnamed_matmuls",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 32])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 32])],
        initializer=[numpy_helper.from_array(weight_array, name="weight")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(MSFT_DOMAIN, 1)])
    model.ir_version = 10

    result = MatMulToMatMulNBits(bits=4, block_size=32)(model)

    assert [node.op_type for node in result.graph.node] == ["MatMulNBits", "MatMulNBits"]
    first_node, second_node = result.graph.node
    assert first_node.input[0] == "input"
    assert first_node.output == ["hidden_Q4"]
    assert second_node.input[0] == "hidden_Q4"
    assert second_node.output == ["output"]
    onnx.checker.check_model(result)


@pytest.mark.parametrize("control_flow", ["if", "nested_if", "loop"])
@pytest.mark.parametrize("convert_matmul", [False, True])
def test_matmul_to_matmulnbits_preserves_outer_initializers_when_captured_by_subgraphs(control_flow, convert_matmul):
    value_info = helper.make_tensor_value_info("value", TensorProto.FLOAT, [1])
    branch = helper.make_graph([helper.make_node("Identity", ["captured"], ["value"])], "branch", [], [value_info])
    if control_flow == "nested_if":
        branch = helper.make_graph(
            [helper.make_node("If", ["condition"], ["value"], then_branch=branch, else_branch=branch)],
            "nested_branch",
            [],
            [value_info],
        )
    initializers = [
        numpy_helper.from_array(np.array([2.0], dtype=np.float32), name="captured"),
        numpy_helper.from_array(np.array([3.0], dtype=np.float32), name="unused"),
    ]
    inputs = [helper.make_tensor_value_info("condition", TensorProto.BOOL, [])]
    outputs = [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])]
    if control_flow == "loop":
        body = helper.make_graph(
            [
                helper.make_node("Identity", ["body_condition"], ["next_condition"]),
                helper.make_node("Identity", ["captured"], ["value"]),
            ],
            "body",
            [
                helper.make_tensor_value_info("iteration", TensorProto.INT64, []),
                helper.make_tensor_value_info("body_condition", TensorProto.BOOL, []),
            ],
            [helper.make_tensor_value_info("next_condition", TensorProto.BOOL, []), value_info],
        )
        initializers.append(numpy_helper.from_array(np.array(1, dtype=np.int64), name="trip_count"))
        nodes = [helper.make_node("Loop", ["trip_count", "condition"], ["output"], body=body)]
        outputs = [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1])]
    else:
        nodes = [helper.make_node("If", ["condition"], ["output"], then_branch=branch, else_branch=branch)]
    if convert_matmul:
        nodes.append(helper.make_node("MatMul", ["input", "weight"], ["matmul_output"]))
        inputs.append(helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 32]))
        outputs.append(helper.make_tensor_value_info("matmul_output", TensorProto.FLOAT, [1, 1]))
        initializers.append(numpy_helper.from_array(np.arange(32, dtype=np.float32).reshape(32, 1), name="weight"))
    model = helper.make_model(
        helper.make_graph(nodes, "captured_initializers", inputs, outputs, initializer=initializers),
        opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(MSFT_DOMAIN, 1)],
    )
    model.ir_version = 10
    onnx.checker.check_model(model)

    result = MatMulToMatMulNBits(bits=4, block_size=32)(model)

    names = {initializer.name for initializer in result.graph.initializer}
    assert "captured" in names
    assert "unused" not in names
    assert sum(node.op_type == "MatMulNBits" for node in result.graph.node) == int(convert_matmul)
    onnx.checker.check_model(result)


def test_rename_output_dims(tmp_path):
    # setup: create a model with a dynamic dimension in output shape
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", 3, 4])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["old_dim_name", 3, 4])

    node = helper.make_node("Identity", inputs=["input"], outputs=["output"], name="Identity")

    graph = helper.make_graph(
        nodes=[node],
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)

    input_model = ONNXModelHandler(model_path=str(model_path))
    output_folder = str(tmp_path / "onnx")

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RenameOutputDims", "output_idx": 0, "dim_idx": 0, "dim_name": "new_dim_name"}]},
        disable_search=True,
    )

    # execute
    output_model = p.run(input_model, output_folder)
    output_model_def = output_model.load_model()

    # assert
    output_shape = output_model_def.graph.output[0].type.tensor_type.shape
    dim_names = [dim.dim_param for dim in output_shape.dim]
    assert dim_names[0] == "new_dim_name"


def test_rename_output_dims_invalid_output_idx(tmp_path):
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3])

    node = helper.make_node("Identity", inputs=["input"], outputs=["output"])

    graph = helper.make_graph(
        nodes=[node],
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)

    input_model = ONNXModelHandler(model_path=str(model_path))
    output_folder = str(tmp_path / "onnx")

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RenameOutputDims", "output_idx": 5, "dim_idx": 0, "dim_name": "new_name"}]},
        disable_search=True,
    )

    with pytest.raises(ValueError, match="output_idx 5 is out of range"):
        p.run(input_model, output_folder)


def test_packed_attention_to_loop_mha(tmp_path):
    # setup: create model with custom::PackedAttention node
    batch_size, num_heads, seq_len, head_dim = 1, 2, 6, 4

    query = helper.make_tensor_value_info("query", TensorProto.FLOAT, [batch_size, num_heads, seq_len, head_dim])
    key = helper.make_tensor_value_info("key", TensorProto.FLOAT, [batch_size, num_heads, seq_len, head_dim])
    value = helper.make_tensor_value_info("value", TensorProto.FLOAT, [batch_size, num_heads, seq_len, head_dim])
    cu_seqlens = helper.make_tensor_value_info("cu_seqlens", TensorProto.INT32, [3])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch_size, seq_len, num_heads, head_dim])

    packed_attn_node = helper.make_node(
        OpType.PackedAttention,
        inputs=["query", "key", "value", "cu_seqlens"],
        outputs=["output"],
        name="packed_attention",
        domain=OpType.Custom,
        scale=0.5,
        num_heads=num_heads,
    )

    graph = helper.make_graph(
        nodes=[packed_attn_node],
        name="TestGraph",
        inputs=[query, key, value, cu_seqlens],
        outputs=[output],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid(OpType.Custom, 1)])
    model.ir_version = 10
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)

    input_model = ONNXModelHandler(model_path=str(model_path))
    output_folder = str(tmp_path / "onnx")

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "PackedAttentionToLoopMHA"}]},
        disable_search=True,
    )

    # execute
    output_model = p.run(input_model, output_folder)
    output_model_def = output_model.load_model()

    # assert: PackedAttention should be replaced with Loop and MultiHeadAttention
    op_types = [node.op_type for node in output_model_def.graph.node]
    assert OpType.PackedAttention not in op_types
    assert OpType.Loop in op_types

    # MultiHeadAttention is in the Loop's body subgraph
    loop_node = next(node for node in output_model_def.graph.node if node.op_type == OpType.Loop)
    body_graph = loop_node.attribute[0].g
    body_op_types = [node.op_type for node in body_graph.node]
    assert OpType.MultiHeadAttention in body_op_types


def test_packed_attention_to_packed_mha(tmp_path):
    # setup: create model with custom::PackedAttention node
    batch_size, num_heads, seq_len, head_dim = 1, 2, 6, 4

    query = helper.make_tensor_value_info("query", TensorProto.FLOAT, [batch_size, num_heads, seq_len, head_dim])
    key = helper.make_tensor_value_info("key", TensorProto.FLOAT, [batch_size, num_heads, seq_len, head_dim])
    value = helper.make_tensor_value_info("value", TensorProto.FLOAT, [batch_size, num_heads, seq_len, head_dim])
    cu_seqlens = helper.make_tensor_value_info("cu_seqlens", TensorProto.INT32, [3])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch_size, seq_len, num_heads, head_dim])

    packed_attn_node = helper.make_node(
        OpType.PackedAttention,
        inputs=["query", "key", "value", "cu_seqlens"],
        outputs=["output"],
        name="packed_attention",
        domain=OpType.Custom,
        scale=0.5,
        num_heads=num_heads,
    )

    graph = helper.make_graph(
        nodes=[packed_attn_node],
        name="TestGraph",
        inputs=[query, key, value, cu_seqlens],
        outputs=[output],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20), helper.make_opsetid(OpType.Custom, 1)])
    model.ir_version = 10
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)

    input_model = ONNXModelHandler(model_path=str(model_path))
    output_folder = str(tmp_path / "onnx")

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "PackedAttentionToPackedMHA"}]},
        disable_search=True,
    )

    # execute
    output_model = p.run(input_model, output_folder)
    output_model_def = output_model.load_model()

    # assert: PackedAttention should be replaced with PackedMultiHeadAttention
    op_types = [node.op_type for node in output_model_def.graph.node]
    assert OpType.PackedAttention not in op_types
    assert OpType.PackedMultiHeadAttention in op_types


# ── GemmToMatMulAdd ──────────────────────────────────────────────────────


def test_gemm_to_matmul_add(tmp_path):
    """Gemm(A, B, C) with transB=1 → MatMul(A, B^T) + Add(C)."""
    input_tensor = helper.make_tensor_value_info("A", TensorProto.FLOAT, [2, 3])
    output_tensor = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 4])

    b_data = np.random.randn(4, 3).astype(np.float32)  # transB shape
    c_data = np.random.randn(4).astype(np.float32)

    initializers = [
        numpy_helper.from_array(b_data, name="B"),
        numpy_helper.from_array(c_data, name="C"),
    ]

    gemm_node = helper.make_node("Gemm", ["A", "B", "C"], ["Y"], name="Gemm0", transB=1, alpha=1.0, beta=1.0)

    graph = helper.make_graph([gemm_node], "test", [input_tensor], [output_tensor], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "gemm.onnx"
    onnx.save(model, str(model_path))
    input_model = ONNXModelHandler(model_path=str(model_path))

    p = create_pass_from_dict(GraphSurgeries, {"surgeries": [{"surgeon": "GemmToMatMulAdd"}]}, disable_search=True)
    output_model = p.run(input_model, str(tmp_path / "out"))
    out_proto = output_model.load_model()

    op_types = [n.op_type for n in out_proto.graph.node]
    assert "Gemm" not in op_types
    assert "MatMul" in op_types
    assert "Add" in op_types

    # Numerical check
    a = np.random.randn(2, 3).astype(np.float32)
    expected = a @ b_data.T + c_data

    sess = InferenceSession(output_model.model_path, providers=["CPUExecutionProvider"])
    actual = sess.run(None, {"A": a})[0]
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_gemm_to_matmul_add_no_bias(tmp_path):
    """Gemm(A, B) without bias → MatMul only."""
    input_tensor = helper.make_tensor_value_info("A", TensorProto.FLOAT, [2, 3])
    output_tensor = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])

    b_data = np.eye(3, dtype=np.float32)
    initializers = [numpy_helper.from_array(b_data, name="B")]

    gemm_node = helper.make_node("Gemm", ["A", "B"], ["Y"], name="Gemm0")

    graph = helper.make_graph([gemm_node], "test", [input_tensor], [output_tensor], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "gemm_no_bias.onnx"
    onnx.save(model, str(model_path))
    input_model = ONNXModelHandler(model_path=str(model_path))

    p = create_pass_from_dict(GraphSurgeries, {"surgeries": [{"surgeon": "GemmToMatMulAdd"}]}, disable_search=True)
    output_model = p.run(input_model, str(tmp_path / "out"))
    out_proto = output_model.load_model()

    op_types = [n.op_type for n in out_proto.graph.node]
    assert "Gemm" not in op_types
    assert "MatMul" in op_types
    assert "Add" not in op_types


def test_gemm_to_matmul_add_skips_non_unit_alpha(tmp_path):
    """Gemm with alpha != 1.0 should be left unchanged."""
    input_tensor = helper.make_tensor_value_info("A", TensorProto.FLOAT, [2, 3])
    output_tensor = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3])

    b_data = np.eye(3, dtype=np.float32)
    initializers = [numpy_helper.from_array(b_data, name="B")]

    gemm_node = helper.make_node("Gemm", ["A", "B"], ["Y"], name="Gemm0", alpha=2.0)

    graph = helper.make_graph([gemm_node], "test", [input_tensor], [output_tensor], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10

    model_path = tmp_path / "gemm_alpha.onnx"
    onnx.save(model, str(model_path))
    input_model = ONNXModelHandler(model_path=str(model_path))

    p = create_pass_from_dict(GraphSurgeries, {"surgeries": [{"surgeon": "GemmToMatMulAdd"}]}, disable_search=True)
    output_model = p.run(input_model, str(tmp_path / "out"))
    out_proto = output_model.load_model()

    op_types = [n.op_type for n in out_proto.graph.node]
    assert "Gemm" in op_types, "Gemm with alpha != 1.0 should be preserved"


# ── ReciprocalMulToDiv ───────────────────────────────────────────────────


def test_reciprocal_mul_to_div(tmp_path):
    """Reciprocal(x) * a  →  Div(a, x)."""
    input_x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 4])
    input_a = helper.make_tensor_value_info("A", TensorProto.FLOAT, [2, 4])
    output_tensor = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 4])

    nodes = [
        helper.make_node("Reciprocal", ["X"], ["recip_out"], name="Recip"),
        helper.make_node("Mul", ["A", "recip_out"], ["Y"], name="MulRecip"),
    ]

    graph = helper.make_graph(nodes, "test", [input_x, input_a], [output_tensor])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    model_path = tmp_path / "recip_mul.onnx"
    onnx.save(model, str(model_path))
    input_model = ONNXModelHandler(model_path=str(model_path))

    p = create_pass_from_dict(GraphSurgeries, {"surgeries": [{"surgeon": "ReciprocalMulToDiv"}]}, disable_search=True)
    output_model = p.run(input_model, str(tmp_path / "out"))
    out_proto = output_model.load_model()

    op_types = [n.op_type for n in out_proto.graph.node]
    assert "Reciprocal" not in op_types
    assert "Mul" not in op_types
    assert "Div" in op_types

    # Numerical check: Div(a, x) == a * (1/x)
    x = np.random.randn(2, 4).astype(np.float32) + 2.0  # avoid near-zero
    a = np.random.randn(2, 4).astype(np.float32)
    expected = a / x

    sess = InferenceSession(output_model.model_path, providers=["CPUExecutionProvider"])
    actual = sess.run(None, {"X": x, "A": a})[0]
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_reciprocal_mul_to_div_reversed_order(tmp_path):
    """Mul(recip_out, a) — Reciprocal output on the left side."""
    input_x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [4])
    input_a = helper.make_tensor_value_info("A", TensorProto.FLOAT, [4])
    output_tensor = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [4])

    nodes = [
        helper.make_node("Reciprocal", ["X"], ["recip_out"], name="Recip"),
        helper.make_node("Mul", ["recip_out", "A"], ["Y"], name="MulRecip"),
    ]

    graph = helper.make_graph(nodes, "test", [input_x, input_a], [output_tensor])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10

    model_path = tmp_path / "recip_mul_rev.onnx"
    onnx.save(model, str(model_path))
    input_model = ONNXModelHandler(model_path=str(model_path))

    p = create_pass_from_dict(GraphSurgeries, {"surgeries": [{"surgeon": "ReciprocalMulToDiv"}]}, disable_search=True)
    output_model = p.run(input_model, str(tmp_path / "out"))
    out_proto = output_model.load_model()

    op_types = [n.op_type for n in out_proto.graph.node]
    assert "Div" in op_types

    # Check Div inputs: Div(A, X) regardless of Mul operand order
    div_node = next(n for n in out_proto.graph.node if n.op_type == "Div")
    assert div_node.input[0] == "A"
    assert div_node.input[1] == "X"


# ── DeduplicateSubgraphInitializers ──────────────────────────────────────


def test_deduplicate_subgraph_initializers(tmp_path):
    """Duplicate initializers inside a Loop subgraph should be removed."""
    # Build a minimal Loop body with duplicate initializers
    body_input = helper.make_tensor_value_info("i", TensorProto.INT64, [])
    body_cond_in = helper.make_tensor_value_info("cond_in", TensorProto.BOOL, [])
    body_cond_out = helper.make_tensor_value_info("cond_out", TensorProto.BOOL, [])
    body_out = helper.make_tensor_value_info("body_out", TensorProto.FLOAT, [2])

    const_data = np.array([1.0, 2.0], dtype=np.float32)
    init1 = numpy_helper.from_array(const_data, name="dup_init")
    init2 = numpy_helper.from_array(const_data, name="dup_init")  # duplicate

    body_node = helper.make_node("Identity", ["dup_init"], ["body_out"])
    cond_true = numpy_helper.from_array(np.array(True), name="cond_true")
    cond_node = helper.make_node("Identity", ["cond_true"], ["cond_out"])

    body_graph = helper.make_graph(
        [cond_node, body_node],
        "body",
        [body_input, body_cond_in],
        [body_cond_out, body_out],
        initializer=[init1, init2, cond_true],
    )

    # Outer graph with Loop node
    trip_count = helper.make_tensor_value_info("trip_count", TensorProto.INT64, [])
    cond = helper.make_tensor_value_info("cond", TensorProto.BOOL, [])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, 2])

    loop_node = helper.make_node("Loop", ["trip_count", "cond"], ["output"], body=body_graph)

    main_graph = helper.make_graph([loop_node], "main", [trip_count, cond], [output])
    model = helper.make_model(main_graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10

    model_path = tmp_path / "loop_dup.onnx"
    onnx.save(model, str(model_path))
    input_model = ONNXModelHandler(model_path=str(model_path))

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "DeduplicateSubgraphInitializers"}]},
        disable_search=True,
    )
    output_model = p.run(input_model, str(tmp_path / "out"))
    out_proto = output_model.load_model()

    # Check the Loop body: should have only 1 copy of "dup_init"
    loop = next(n for n in out_proto.graph.node if n.op_type == "Loop")
    body = loop.attribute[0].g
    dup_inits = [i for i in body.initializer if i.name == "dup_init"]
    assert len(dup_inits) == 1, f"Expected 1, got {len(dup_inits)} copies of dup_init"


# ── DeduplicateNodes ─────────────────────────────────────────────────────


def test_deduplicate_nodes(tmp_path):
    """Nodes that produce the same output tensor name should be deduplicated."""
    input_tensor = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 4])
    output_tensor = helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [2, 4])

    # Two Cast nodes with the same output tensor name (simulating float16.py bug)
    cast1 = helper.make_node("Cast", ["X"], ["cast_out"], name="Cast1", to=TensorProto.FLOAT16)
    cast2 = helper.make_node("Cast", ["X"], ["cast_out"], name="Cast2", to=TensorProto.FLOAT16)
    identity = helper.make_node("Identity", ["cast_out"], ["Y"], name="Id")

    graph = helper.make_graph([cast1, cast2, identity], "test", [input_tensor], [output_tensor])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10

    model_path = tmp_path / "dup_nodes.onnx"
    onnx.save(model, str(model_path))
    input_model = ONNXModelHandler(model_path=str(model_path))

    p = create_pass_from_dict(GraphSurgeries, {"surgeries": [{"surgeon": "DeduplicateNodes"}]}, disable_search=True)
    output_model = p.run(input_model, str(tmp_path / "out"))
    out_proto = output_model.load_model()

    cast_nodes = [n for n in out_proto.graph.node if n.op_type == "Cast"]
    assert len(cast_nodes) == 1, f"Expected 1 Cast, got {len(cast_nodes)}"

    # The remaining model should still be runnable
    sess = InferenceSession(output_model.model_path, providers=["CPUExecutionProvider"])
    x = np.random.randn(2, 4).astype(np.float32)
    result = sess.run(None, {"X": x})[0]
    np.testing.assert_allclose(result, x.astype(np.float16), atol=1e-3)


def test_rename_input_dims(tmp_path):
    """Test that RenameInputDims renames a dimension in an input tensor's shape."""
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 4])

    node = helper.make_node("Identity", inputs=["input"], outputs=["output"], name="Identity")

    graph = helper.make_graph(
        nodes=[node],
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)

    input_model = ONNXModelHandler(model_path=str(model_path))
    output_folder = str(tmp_path / "onnx")

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RenameInputDims", "input_name": "input", "dim_idx": 0, "dim_name": "batch"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)
    output_model_def = output_model.load_model()

    input_shape = output_model_def.graph.input[0].type.tensor_type.shape
    dim_names = [dim.dim_param if dim.dim_param else str(dim.dim_value) for dim in input_shape.dim]
    assert dim_names[0] == "batch"
    # Other dims should be unchanged
    assert input_shape.dim[1].dim_value == 3
    assert input_shape.dim[2].dim_value == 4


def test_rename_input_dims_by_index(tmp_path):
    """Test that RenameInputDims works with input_idx instead of input_name."""
    input_tensor = helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [10, 1176])
    input2_tensor = helper.make_tensor_value_info("image_grid_thw", TensorProto.INT64, [1, 3])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [10, 1176])

    node = helper.make_node("Identity", inputs=["pixel_values"], outputs=["output"], name="Identity")

    graph = helper.make_graph(
        nodes=[node],
        name="TestGraph",
        inputs=[input_tensor, input2_tensor],
        outputs=[output_tensor],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)

    input_model = ONNXModelHandler(model_path=str(model_path))
    output_folder = str(tmp_path / "onnx")

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RenameInputDims", "input_idx": 1, "dim_idx": 0, "dim_name": "num_images"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)
    output_model_def = output_model.load_model()

    input_shape = output_model_def.graph.input[1].type.tensor_type.shape
    assert input_shape.dim[0].dim_param == "num_images"
    assert input_shape.dim[1].dim_value == 3


def test_rename_input_dims_invalid_input_name(tmp_path):
    """Test that RenameInputDims raises ValueError for non-existent input name."""
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3])

    node = helper.make_node("Identity", inputs=["input"], outputs=["output"])

    graph = helper.make_graph(
        nodes=[node],
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)

    input_model = ONNXModelHandler(model_path=str(model_path))
    output_folder = str(tmp_path / "onnx")

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RenameInputDims", "input_name": "nonexistent", "dim_idx": 0, "dim_name": "x"}]},
        disable_search=True,
    )

    with pytest.raises(ValueError, match="not found in graph"):
        p.run(input_model, output_folder)


def test_remove_memcpy_main_graph(tmp_path):
    """Test that RemoveMemcpy removes MemcpyToHost/MemcpyFromHost nodes from the main graph."""
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [4, 8])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [4, 8])

    # Build: input -> MemcpyToHost -> Relu -> MemcpyFromHost -> output
    memcpy_to = helper.make_node("MemcpyToHost", inputs=["input"], outputs=["cpu_input"], name="MemcpyTo")
    relu = helper.make_node("Relu", inputs=["cpu_input"], outputs=["relu_out"], name="Relu")
    memcpy_from = helper.make_node("MemcpyFromHost", inputs=["relu_out"], outputs=["output"], name="MemcpyFrom")

    graph = helper.make_graph(
        nodes=[memcpy_to, relu, memcpy_from],
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)

    input_model = ONNXModelHandler(model_path=str(model_path))
    output_folder = str(tmp_path / "onnx")

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RemoveMemcpy"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)
    output_model_def = output_model.load_model()

    op_types = [n.op_type for n in output_model_def.graph.node]
    assert "MemcpyToHost" not in op_types
    assert "MemcpyFromHost" not in op_types
    assert "Relu" in op_types
    assert len(output_model_def.graph.node) == 1

    # Public output name should be preserved
    assert output_model_def.graph.output[0].name == "output"

    # Verify inference still works and the session exposes the same output name
    sess = InferenceSession(output_model.model_path, providers=["CPUExecutionProvider"])
    sess_outputs = sess.get_outputs()
    assert sess_outputs[0].name == "output"

    x = np.random.randn(4, 8).astype(np.float32)
    result = sess.run(["output"], {"input": x})[0]
    np.testing.assert_allclose(result, np.maximum(x, 0), atol=1e-6)


def test_remove_memcpy_loop_subgraph(tmp_path):
    """Test that RemoveMemcpy removes MemcpyToHost from Loop subgraphs."""
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [4, 8])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [4, 8])

    # Build a Loop subgraph that contains a MemcpyToHost
    # Loop body: (iter, cond, carry_in) -> (cond_out, carry_out)
    body_iter = helper.make_tensor_value_info("iter", TensorProto.INT64, [])
    body_cond_in = helper.make_tensor_value_info("cond_in", TensorProto.BOOL, [])
    body_carry_in = helper.make_tensor_value_info("carry_in", TensorProto.FLOAT, [4, 8])
    body_cond_out = helper.make_tensor_value_info("cond_out", TensorProto.BOOL, [])
    body_carry_out = helper.make_tensor_value_info("carry_out", TensorProto.FLOAT, [4, 8])

    body_memcpy = helper.make_node("MemcpyToHost", inputs=["carry_in"], outputs=["carry_cpu"], name="BodyMemcpy")
    body_relu = helper.make_node("Relu", inputs=["carry_cpu"], outputs=["carry_out"], name="BodyRelu")
    body_cond = helper.make_node("Identity", inputs=["cond_in"], outputs=["cond_out"], name="BodyCond")

    body_graph = helper.make_graph(
        nodes=[body_memcpy, body_relu, body_cond],
        name="LoopBody",
        inputs=[body_iter, body_cond_in, body_carry_in],
        outputs=[body_cond_out, body_carry_out],
    )

    # Main graph: input -> Loop(1 iteration) -> output
    trip_count = helper.make_tensor("trip", TensorProto.INT64, [], [1])
    cond_init = helper.make_tensor("cond_init", TensorProto.BOOL, [], [True])
    loop_node = helper.make_node(
        "Loop",
        inputs=["trip", "cond_init", "input"],
        outputs=["output"],
        name="Loop",
        body=body_graph,
    )

    graph = helper.make_graph(
        nodes=[loop_node],
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[trip_count, cond_init],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)

    input_model = ONNXModelHandler(model_path=str(model_path))
    output_folder = str(tmp_path / "onnx")

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RemoveMemcpy"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)
    output_model_def = output_model.load_model()

    # Check Loop subgraph has no MemcpyToHost
    loop_node = output_model_def.graph.node[0]
    assert loop_node.op_type == "Loop"
    body = None
    for attr in loop_node.attribute:
        if attr.name == "body":
            body = attr.g
    assert body is not None
    sub_ops = [n.op_type for n in body.node]
    assert "MemcpyToHost" not in sub_ops
    assert "Relu" in sub_ops


def test_remove_memcpy_topo_sort(tmp_path):
    """Test that RemoveMemcpy properly re-sorts nodes topologically after removal."""
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [4, 8])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [4, 8])

    # Build: input -> Relu -> MemcpyToHost -> Sigmoid -> output
    # The MemcpyToHost renames relu_out -> cpu_relu, so after removal
    # Sigmoid must reference relu_out directly and appear after Relu.
    relu = helper.make_node("Relu", inputs=["input"], outputs=["relu_out"], name="Relu")
    memcpy = helper.make_node("MemcpyToHost", inputs=["relu_out"], outputs=["cpu_relu"], name="Memcpy")
    sigmoid = helper.make_node("Sigmoid", inputs=["cpu_relu"], outputs=["output"], name="Sigmoid")

    graph = helper.make_graph(
        nodes=[relu, memcpy, sigmoid],
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)

    input_model = ONNXModelHandler(model_path=str(model_path))
    output_folder = str(tmp_path / "onnx")

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RemoveMemcpy"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)
    output_model_def = output_model.load_model()

    op_types = [n.op_type for n in output_model_def.graph.node]
    assert op_types == ["Relu", "Sigmoid"]

    # Verify Sigmoid now reads from relu_out (bypassing removed memcpy)
    sigmoid_node = output_model_def.graph.node[1]
    assert sigmoid_node.input[0] == "relu_out"

    # Verify inference
    sess = InferenceSession(output_model.model_path, providers=["CPUExecutionProvider"])
    x = np.random.randn(4, 8).astype(np.float32)
    result = sess.run(None, {"input": x})[0]
    expected = 1.0 / (1.0 + np.exp(-np.maximum(x, 0)))
    np.testing.assert_allclose(result, expected, atol=1e-6)


def test_remove_memcpy_chained(tmp_path):
    """Test that RemoveMemcpy handles chained Memcpy nodes and preserves output names."""
    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, [4, 8])
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, [4, 8])

    # Build: input -> MemcpyToHost -> MemcpyToHost -> Relu -> MemcpyFromHost -> MemcpyFromHost -> output
    memcpy_to_1 = helper.make_node("MemcpyToHost", inputs=["input"], outputs=["cpu1"], name="MemcpyTo1")
    memcpy_to_2 = helper.make_node("MemcpyToHost", inputs=["cpu1"], outputs=["cpu2"], name="MemcpyTo2")
    relu = helper.make_node("Relu", inputs=["cpu2"], outputs=["relu_out"], name="Relu")
    memcpy_from_1 = helper.make_node("MemcpyFromHost", inputs=["relu_out"], outputs=["gpu1"], name="MemcpyFrom1")
    memcpy_from_2 = helper.make_node("MemcpyFromHost", inputs=["gpu1"], outputs=["output"], name="MemcpyFrom2")

    graph = helper.make_graph(
        nodes=[memcpy_to_1, memcpy_to_2, relu, memcpy_from_1, memcpy_from_2],
        name="TestGraph",
        inputs=[input_tensor],
        outputs=[output_tensor],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)

    input_model = ONNXModelHandler(model_path=str(model_path))
    output_folder = str(tmp_path / "onnx")

    p = create_pass_from_dict(
        GraphSurgeries,
        {"surgeries": [{"surgeon": "RemoveMemcpy"}]},
        disable_search=True,
    )

    output_model = p.run(input_model, output_folder)
    output_model_def = output_model.load_model()

    op_types = [n.op_type for n in output_model_def.graph.node]
    assert "MemcpyToHost" not in op_types
    assert "MemcpyFromHost" not in op_types
    assert "Relu" in op_types
    assert len(output_model_def.graph.node) == 1

    # Public output name must be preserved
    assert output_model_def.graph.output[0].name == "output"

    # Verify inference with preserved output name
    sess = InferenceSession(output_model.model_path, providers=["CPUExecutionProvider"])
    sess_outputs = sess.get_outputs()
    assert sess_outputs[0].name == "output"

    x = np.random.randn(4, 8).astype(np.float32)
    result = sess.run(["output"], {"input": x})[0]
    np.testing.assert_allclose(result, np.maximum(x, 0), atol=1e-6)
