# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Unit tests for the MobiusBuilder Olive pass."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from olive.hardware.accelerator import AcceleratorSpec, Device
from olive.hardware.constants import ExecutionProvider
from olive.model import HfModelHandler, ONNXModelHandler
from olive.model.handler.composite import CompositeModelHandler
from olive.passes.olive_pass import create_pass_from_dict
from olive.passes.onnx.mobius_model_builder import MobiusBuilder

_HAS_REAL_MOBIUS = importlib.util.find_spec("mobius") is not None


@pytest.fixture(autouse=True, scope="module")
def _stub_mobius_module():
    """Stub the optional mobius package into sys.modules for the duration of this module.

    patch("mobius.build") resolves the module via sys.modules, so it works correctly
    even in environments where mobius-onnx is not installed (e.g. Olive CI).
    The stub is only injected when mobius is absent; if the real package is installed,
    this fixture is a no-op.
    """
    if _HAS_REAL_MOBIUS or "mobius" in sys.modules:
        yield
        return
    fake = types.ModuleType("mobius")
    fake.__path__ = []
    fake.build = None  # overridden per-test by patch("mobius.build")
    fake_integrations = types.ModuleType("mobius.integrations")
    fake_integrations.__path__ = []
    fake_ort_genai = types.ModuleType("mobius.integrations.ort_genai")
    fake_ort_genai.write_ort_genai_config = None
    fake.integrations = fake_integrations
    fake_integrations.ort_genai = fake_ort_genai
    sys.modules["mobius"] = fake
    sys.modules["mobius.integrations"] = fake_integrations
    sys.modules["mobius.integrations.ort_genai"] = fake_ort_genai
    yield
    sys.modules.pop("mobius.integrations.ort_genai", None)
    sys.modules.pop("mobius.integrations", None)
    sys.modules.pop("mobius", None)


@pytest.fixture(autouse=True)
def mock_hf_config():
    """Prevent HfModelHandler.__init__ from making network calls to resolve model configs."""
    mock_cfg = MagicMock()
    mock_cfg.to_dict.return_value = {}
    with (
        patch.object(HfModelHandler, "get_hf_model_config", return_value=mock_cfg),
        patch.object(HfModelHandler, "get_load_kwargs", return_value={}),
    ):
        yield


def _make_hf_model(model_path: str, load_kwargs: dict | None = None, task: str | None = None) -> HfModelHandler:
    model_kwargs = {"model_path": model_path}
    if task is not None:
        model_kwargs["task"] = task
    model = HfModelHandler(**model_kwargs)
    if load_kwargs:
        # Patch get_load_kwargs on the instance to return the given kwargs.
        model.get_load_kwargs = lambda: load_kwargs
    return model


def _make_pass(
    ep: str = ExecutionProvider.CPUExecutionProvider, text_only: bool | None = None, **options
) -> MobiusBuilder:
    accelerator_spec = AcceleratorSpec(accelerator_type=Device.CPU, execution_provider=ep)
    pass_config = {"precision": "fp32", **options}
    if text_only is not None:
        pass_config["text_only"] = text_only
    return create_pass_from_dict(
        MobiusBuilder,
        pass_config,
        disable_search=True,
        accelerator_spec=accelerator_spec,
    )


@pytest.mark.parametrize(
    "quant_config",
    [
        {"quant_method": "olive", "bits": 3},
        {"quant_method": "olive", "bits": 4, "overrides": {"re:.*proj": {"bits": 3}}},
    ],
)
def test_mobius_delegates_int3_checkpoint_validation(tmp_path, quant_config):
    model = _make_hf_model("local-model")
    config = MagicMock()
    config.to_dict.return_value = {"quantization_config": quant_config}
    pkg = _fake_pkg(["model"], tmp_path)
    with (
        patch.object(model, "get_hf_model_config", return_value=config),
        patch("mobius.build", return_value=pkg) as build,
        patch.object(MobiusBuilder, "_write_genai_config", return_value={}),
    ):
        result = _make_pass().run(model, tmp_path / "output")
    build.assert_called_once_with(
        "local-model", dtype="f32", execution_provider="cpu", load_weights=True, trust_remote_code=False
    )
    assert isinstance(result, ONNXModelHandler)
    assert (tmp_path / "output" / "model.onnx").is_file()


def test_mobius_native_validation_error_propagates_without_saving(tmp_path):
    error = ValueError("Unsupported dense quantization bits: 3")
    with (
        patch("mobius.build", side_effect=error) as build,
        patch.object(MobiusBuilder, "_write_genai_config") as write_config,
        pytest.raises(ValueError, match="Unsupported dense quantization bits: 3") as exc,
    ):
        _make_pass().run(_make_hf_model("local-model"), tmp_path / "output")
    assert exc.value is error
    build.assert_called_once()
    write_config.assert_not_called()
    assert not list((tmp_path / "output").glob("*.onnx"))


def _fake_pkg(keys: list[str], _output_dir: Path) -> MagicMock:
    """Create a fake ModelPackage that writes dummy .onnx files when .save() is called.

    Respects the optional ``components`` filter kwarg passed to ``save()``: only writes
    files for components for which ``components(name)`` returns True (or all if None).
    """

    def _save(directory: str, components=None, **_kwargs):
        out = Path(directory)
        if len(keys) == 1:
            # Single-component: saved as <dir>/model.onnx.
            # Apply the components filter consistently with multi-component behaviour.
            key = keys[0]
            if components is None or components(key):
                (out / "model.onnx").write_text("dummy")
        else:
            # Multi-component: saved as <dir>/<key>/model.onnx
            for k in keys:
                if components is None or components(k):
                    (out / k).mkdir(parents=True, exist_ok=True)
                    (out / k / "model.onnx").write_text("dummy")

    pkg = MagicMock()
    pkg.keys.return_value = keys
    pkg.__iter__ = MagicMock(return_value=iter(keys))
    pkg.items.return_value = [(k, MagicMock()) for k in keys]
    pkg.save.side_effect = _save
    return pkg


@pytest.mark.parametrize("config", [{}, {"matmul_nbits_accuracy_level": None}])
def test_accuracy_override_omitted_preserves_legacy_build_signature(tmp_path, config):
    builder = create_pass_from_dict(MobiusBuilder, config, disable_search=True)
    pkg = _fake_pkg(["model"], tmp_path)
    with (
        patch("mobius.build", return_value=pkg) as build,
        patch.object(MobiusBuilder, "_write_genai_config", return_value={}),
    ):
        builder.run(_make_hf_model("local-model"), tmp_path / "out")
    assert "matmul_nbits_accuracy_level" not in build.call_args.kwargs


@pytest.mark.parametrize("level", [0, 1, 2, 3, 4])
def test_accuracy_override_forwarded_to_mobius(tmp_path, level):
    builder = create_pass_from_dict(MobiusBuilder, {"matmul_nbits_accuracy_level": level}, disable_search=True)
    pkg = _fake_pkg(["decoder", "embedding"], tmp_path)
    with (
        patch("mobius.build", return_value=pkg) as build,
        patch.object(MobiusBuilder, "_write_genai_config", return_value={}),
    ):
        builder.run(_make_hf_model("local-model"), tmp_path / "out")
    assert build.call_args.kwargs["matmul_nbits_accuracy_level"] == level


@pytest.mark.parametrize("level", [-1, 5, True, False, 4.0, "4"])
def test_accuracy_override_rejects_invalid_config_before_build(level):
    with patch("mobius.build") as build, pytest.raises(ValueError, match="matmul_nbits_accuracy_level"):
        create_pass_from_dict(MobiusBuilder, {"matmul_nbits_accuracy_level": level}, disable_search=True)
    build.assert_not_called()


def test_components_to_export_skips_genai_config_generation(tmp_path):
    """_write_genai_config is not called when components_to_export filters a subset.

    Regression test: mobius has no API to scope ORT GenAI config generation to a
    subset of a package, so generating it against the full (unfiltered) pkg would
    reference components that were never actually saved to disk (e.g. a "decoder"
    filename when only vision_encoder/embedding were exported). See
    https://github.com/microsoft/Olive/pull/2456#discussion_r3807156856.
    """
    out = tmp_path / "out"
    keys = ["decoder", "vision_encoder", "embedding"]
    pkg = _fake_pkg(keys, out)

    p = _make_filtered_pass(["vision_encoder", "embedding"])

    with (
        patch("mobius.build", return_value=pkg),
        patch.object(MobiusBuilder, "_write_genai_config") as mock_write_genai_config,
    ):
        result = p.run(_make_hf_model("org/vlm"), out)

    mock_write_genai_config.assert_not_called()
    assert isinstance(result, CompositeModelHandler)
    assert result.model_attributes["additional_files"] == []


def test_components_to_export_none_still_generates_genai_config(tmp_path):
    """_write_genai_config is still called for a full (unfiltered) export."""
    out = tmp_path / "out"
    keys = ["decoder", "vision_encoder", "embedding"]
    pkg = _fake_pkg(keys, out)

    p = _make_pass()

    mock_genai_artifacts = {"genai_config": str(out / "genai_config.json")}
    with (
        patch("mobius.build", return_value=pkg),
        patch.object(MobiusBuilder, "_write_genai_config", return_value=mock_genai_artifacts) as mock_write,
    ):
        result = p.run(_make_hf_model("org/vlm"), out)

    mock_write.assert_called_once()
    assert isinstance(result, CompositeModelHandler)
    assert result.model_attributes["additional_files"] == [str(out / "genai_config.json")]


def test_genai_config_overrides_preserve_generated_metadata(tmp_path):
    """Merge runtime overrides without losing package metadata or mutating the overrides."""
    out = tmp_path / "out"
    pkg = _fake_pkg(["decoder", "embedding"], out)
    generated = {
        "model": {
            "type": "gemma4",
            "decoder": {
                "filename": "decoder/model.onnx",
                "session_options": {"log_id": "original", "provider_options": [{"cuda": {"enable_cuda_graph": "0"}}]},
            },
            "embedding": {"filename": "embedding/model.onnx"},
        },
        "search": {"max_length": 4096},
    }
    overrides = {
        "model": {
            "decoder": {
                "session_options": {
                    "ep.cuda.fpa_intb_gemm": "1",
                    "provider_options": [{"cuda": {"enable_cuda_graph": "1"}}],
                }
            }
        },
        "search": {"past_present_share_buffer": True},
    }
    overrides_before = json.dumps(overrides)

    def write_config(*_args, **_kwargs):
        config_path = out / "genai_config.json"
        config_path.write_text(json.dumps(generated), encoding="utf-8")
        return {"genai_config": str(config_path)}

    builder = create_pass_from_dict(MobiusBuilder, {"precision": "fp16", "genai_config": overrides})
    with (
        patch("mobius.build", return_value=pkg),
        patch.object(MobiusBuilder, "_write_genai_config", side_effect=write_config),
    ):
        result = builder.run(_make_hf_model("org/vlm"), out)

    config = json.loads((out / "genai_config.json").read_text(encoding="utf-8"))
    assert config["model"]["type"] == "gemma4"
    assert config["model"]["decoder"]["filename"] == "decoder/model.onnx"
    assert config["model"]["embedding"] == generated["model"]["embedding"]
    assert config["model"]["decoder"]["session_options"] == {
        "log_id": "original",
        "ep.cuda.fpa_intb_gemm": "1",
        "provider_options": [{"cuda": {"enable_cuda_graph": "1"}}],
    }
    assert config["search"] == {"max_length": 4096, "past_present_share_buffer": True}
    assert json.dumps(overrides) == overrides_before
    assert str(out / "genai_config.json") in result.model_attributes["additional_files"]


@pytest.mark.parametrize("override_name", ["genai_config", "processor_config"])
def test_runtime_config_overrides_reject_partial_export_before_build(tmp_path, override_name):
    """Reject runtime overrides on partial exports before the expensive Mobius build."""
    builder = create_pass_from_dict(
        MobiusBuilder,
        {"components_to_export": ["decoder"], override_name: {"search": {"max_length": 1024}}},
    )
    with patch("mobius.build") as build, pytest.raises(ValueError, match="require a full package export"):
        builder.run(_make_hf_model("org/vlm"), tmp_path / "out")
    build.assert_not_called()


def test_processor_config_overrides_preserve_generated_metadata_and_sidecar(tmp_path):
    out = tmp_path / "out"
    pkg = _fake_pkg(["decoder", "vision_encoder", "embedding"], out)
    generated = {
        "processor": {"name": "original", "transforms": [{"operation": {"type": "DecodeImage"}}]},
        "metadata": {"preserved": True},
    }
    overrides = {
        "processor": {
            "name": "qwen3_vl_image_processor",
            "transforms": [{"operation": {"type": "Normalize", "attrs": {"qwen3_vl": 1}}}],
        }
    }
    overrides_before = json.dumps(overrides)
    genai = {"model": {"vision": {"config_filename": "processor_config.json"}}}

    def write_config(*_args, **_kwargs):
        genai_path = out / "genai_config.json"
        processor_path = out / "processor_config.json"
        genai_path.write_text(json.dumps(genai), encoding="utf-8")
        processor_path.write_text(json.dumps(generated), encoding="utf-8")
        return {"genai_config": str(genai_path), "processor_config": str(processor_path)}

    with (
        patch("mobius.build", return_value=pkg),
        patch.object(MobiusBuilder, "_write_genai_config", side_effect=write_config),
    ):
        result = _make_pass(processor_config=overrides).run(_make_hf_model("org/vlm"), out)

    processor = json.loads((out / "processor_config.json").read_text(encoding="utf-8"))
    assert processor == {"processor": overrides["processor"], "metadata": {"preserved": True}}
    assert json.dumps(overrides) == overrides_before
    assert json.loads((out / "genai_config.json").read_text(encoding="utf-8")) == genai
    assert str(out / "processor_config.json") in result.model_attributes["additional_files"]
    assert result.model_attributes["no_flatten"] is True
    pkg.save.assert_called_once()


def test_processor_config_overrides_require_generated_vision_processor(tmp_path):
    out = tmp_path / "out"
    pkg = _fake_pkg(["decoder"], out)
    with (
        patch("mobius.build", return_value=pkg),
        patch.object(MobiusBuilder, "_write_genai_config", return_value={}),
        pytest.raises(ValueError, match="require a generated vision processor configuration"),
    ):
        _make_pass(processor_config={"processor": {"name": "image_processor"}}).run(_make_hf_model("org/text"), out)


def test_composite_rtn_pipeline_preserves_sidecars_and_component_precision(tmp_path):
    import numpy as np
    import onnx_ir as ir

    from olive.passes.onnx.rtn_quantization import OnnxBlockWiseRtnQuantization

    source = tmp_path / "export"
    source.mkdir()
    rng = np.random.default_rng(42)
    components = []
    names = ["decoder", "vision_encoder", "embedding"]
    for name in names:
        indices = ir.Value(name="indices", type=ir.TensorType(ir.DataType.INT64), shape=ir.Shape([1]))
        inputs, initializers, nodes = [indices], [], []
        if name != "embedding":
            activations = ir.Value(name="input", type=ir.TensorType(ir.DataType.FLOAT), shape=ir.Shape([1, 128]))
            weight = ir.Value(
                name=f"{name}.projection.weight",
                const_value=ir.tensor(rng.standard_normal((128, 128)).astype(np.float32)),
            )
            inputs.append(activations)
            initializers.append(weight)
            nodes.append(ir.node("MatMul", [activations, weight], name=f"{name}/projection/MatMul_node_0"))
        gather_names = (
            ["embedding/embed_tokens/Gather_node_0"]
            if name == "embedding"
            else [f"{name}/rotary_pos_emb/Gather_node_0", f"{name}/rotary_pos_emb/Gather_node_1"]
        )
        if name == "vision_encoder":
            gather_names.append("posemb_body_Gather_node_0")
        for index, node_name in enumerate(gather_names):
            table = ir.Value(
                name=f"{name}.table.{index}",
                const_value=ir.tensor(rng.standard_normal((8, 128)).astype(np.float32)),
            )
            initializers.append(table)
            nodes.append(ir.node("Gather", [table, indices], name=node_name, attributes={"axis": 0}))
        outputs = [node.outputs[0] for node in nodes]
        for index, output in enumerate(outputs):
            output.name = f"output_{index}"
            output.type = ir.TensorType(ir.DataType.FLOAT)
            output.shape = ir.Shape([1, 128])
        graph = ir.Graph(
            inputs,
            outputs,
            nodes=nodes,
            initializers=initializers,
            opset_imports={"": 21},
            name=name,
        )
        model_path = source / name / "model.onnx"
        model_path.parent.mkdir()
        ir.save(ir.Model(graph, ir_version=10), model_path)
        components.append(ONNXModelHandler(model_path=str(model_path), model_attributes={"mobius_component": name}))
    sidecars = []
    for filename in ("genai_config.json", "processor_config.json"):
        path = source / filename
        path.write_text('{"preserved": true}\n', encoding="utf-8")
        sidecars.append(str(path))
    model = CompositeModelHandler(
        components,
        names,
        model_path=source,
        model_attributes={"additional_files": sidecars, "no_flatten": True, "mobius_package_keys": names},
    )
    stages = [
        {"block_size": 32, "nodes_to_include": ["decoder/projection/MatMul_node_0"]},
        {
            "block_size": 128,
            "nodes_to_include": [
                "vision_encoder/projection/MatMul_node_0",
                "posemb_body_Gather_node_0",
                "embedding/embed_tokens/Gather_node_0",
            ],
        },
    ]
    for index, stage in enumerate(stages):
        quantizer = create_pass_from_dict(
            OnnxBlockWiseRtnQuantization,
            {"bits": 4, "is_symmetric": True, "accuracy_level": 4, **stage},
            disable_search=True,
            accelerator_spec=AcceleratorSpec("CPU", "CPUExecutionProvider"),
        )
        model = quantizer.run(model, tmp_path / f"stage_{index}")

    assert model.model_attributes["no_flatten"] is True
    assert model.model_attributes["mobius_package_keys"] == names
    for path in model.model_attributes["additional_files"]:
        assert Path(path).parent == tmp_path / "stage_1"
        assert json.loads(Path(path).read_text(encoding="utf-8")) == {"preserved": True}
    for name, component in model.get_model_components():
        assert Path(component.model_path).parent.name == name
        graph = ir.load(component.model_path).graph
        expected_block_size = 32 if name == "decoder" else 128
        quantized = [node for node in graph.all_nodes() if node.op_type in {"MatMulNBits", "GatherBlockQuantized"}]
        assert len(quantized) == {"decoder": 1, "vision_encoder": 2, "embedding": 1}[name]
        assert all(node.attributes["block_size"].as_int() == expected_block_size for node in quantized)
        rotary = [node for node in graph.all_nodes() if "/rotary_pos_emb/" in (node.name or "")]
        assert len(rotary) == (0 if name == "embedding" else 2)
        assert all(node.op_type == "Gather" and node.inputs[0].dtype == ir.DataType.FLOAT for node in rotary)


def _patch_build(pkg: MagicMock):
    # Patch mobius.build directly — lazy import inside _run_for_config means
    # patching the module attribute, not the local binding.
    # Also patch _write_genai_config since mobius always emits ORT GenAI artifacts.
    return _CombinePatches(
        patch("mobius.build", return_value=pkg),
        patch.object(MobiusBuilder, "_write_genai_config"),
    )


class _CombinePatches:
    """Combine multiple patch context managers into one."""

    def __init__(self, *patches):
        self._patches = patches
        self._mocks = []

    def __enter__(self):
        self._mocks = [p.__enter__() for p in self._patches]
        return self._mocks[0]  # return the build mock

    def __exit__(self, *args):
        for p in reversed(self._patches):
            p.__exit__(*args)


# ---------------------------------------------------------------------------
# Configuration tests
# ---------------------------------------------------------------------------


def test_default_config_params():
    """MobiusBuilder must declare precision, and must not declare execution_provider or trust_remote_code."""
    accelerator_spec = AcceleratorSpec(
        accelerator_type=Device.CPU, execution_provider=ExecutionProvider.CPUExecutionProvider
    )
    config = MobiusBuilder._default_config(accelerator_spec)  # pylint: disable=protected-access
    assert "precision" in config
    assert config["text_only"].default_value is False
    assert config["text_only"].required is False
    assert "execution_provider" not in config
    assert "trust_remote_code" not in config


def test_is_not_accelerator_agnostic():
    """Pass must be EP-specific because it chooses fused ops based on the EP."""
    accelerator_spec = AcceleratorSpec(
        accelerator_type=Device.CPU, execution_provider=ExecutionProvider.CPUExecutionProvider
    )
    assert MobiusBuilder.is_accelerator_agnostic(accelerator_spec) is False


def test_ep_map_covers_common_providers():
    assert ExecutionProvider.CPUExecutionProvider in MobiusBuilder.EP_MAP
    assert ExecutionProvider.CUDAExecutionProvider in MobiusBuilder.EP_MAP
    assert ExecutionProvider.DmlExecutionProvider in MobiusBuilder.EP_MAP
    assert ExecutionProvider.WebGpuExecutionProvider in MobiusBuilder.EP_MAP
    assert MobiusBuilder.EP_MAP[ExecutionProvider.CPUExecutionProvider] == "cpu"
    assert MobiusBuilder.EP_MAP[ExecutionProvider.CUDAExecutionProvider] == "cuda"
    assert MobiusBuilder.EP_MAP[ExecutionProvider.DmlExecutionProvider] == "dml"
    assert MobiusBuilder.EP_MAP[ExecutionProvider.WebGpuExecutionProvider] == "webgpu"


def test_openvino_ep_maps_to_openvino_mobius_ep():
    # OpenVINO routes to the mobius "openvino" EP (which emits the OpenVINO
    # provider options in genai_config); the graph itself is device-agnostic.
    from olive.hardware.constants import EXECUTION_PROVIDER_TO_MOBIUS_EP

    assert EXECUTION_PROVIDER_TO_MOBIUS_EP[ExecutionProvider.OpenVINOExecutionProvider] == "openvino"


# ---------------------------------------------------------------------------
# Single-component model tests
# ---------------------------------------------------------------------------


def test_single_component_returns_onnx_handler(tmp_path):
    """Single-component package (e.g. LLM) → ONNXModelHandler."""
    out = tmp_path / "out"
    pkg = _fake_pkg(["model"], out)

    with _patch_build(pkg) as mock_build:
        p = _make_pass()
        result = p.run(_make_hf_model("meta-llama/Llama-3-8B"), out)

    assert isinstance(result, ONNXModelHandler)
    assert not isinstance(result, CompositeModelHandler)
    assert Path(result.model_path).exists()
    mock_build.assert_called_once()
    call_kwargs = mock_build.call_args.kwargs
    assert call_kwargs["execution_provider"] == "cpu"
    assert call_kwargs["dtype"] == "f32"


def test_text_only_default_omits_mobius_build_kwarg(tmp_path):
    """The default remains compatible with Mobius versions that predate text_only."""
    out = tmp_path / "out"
    pkg = _fake_pkg(["model"], out)

    with _patch_build(pkg) as mock_build:
        _make_pass().run(_make_hf_model("org/model"), out)

    assert "text_only" not in mock_build.call_args.kwargs


def test_text_only_true_forwarded_to_mobius_build(tmp_path):
    """An explicit text-only request selects the text sibling during the Mobius build."""
    out = tmp_path / "out"
    pkg = _fake_pkg(["model"], out)

    with _patch_build(pkg) as mock_build:
        _make_pass(text_only=True).run(_make_hf_model("org/model"), out)

    assert mock_build.call_args.kwargs["text_only"] is True


@pytest.mark.parametrize(
    "extra_options",
    [
        {"vision_patch_capacity": 2520, "vision_batch_size": 1},
        {"vision_patch_capacity": 2520, "vision_batch_size": None},
    ],
)
def test_extra_options_forwarded_to_mobius_build(tmp_path, extra_options):
    out = tmp_path / "out"
    pkg = _fake_pkg(["decoder", "vision_encoder", "embedding"], out)
    p = create_pass_from_dict(
        MobiusBuilder,
        {"precision": "fp32", "extra_options": extra_options},
        disable_search=True,
        accelerator_spec=AcceleratorSpec(
            accelerator_type=Device.CPU, execution_provider=ExecutionProvider.CPUExecutionProvider
        ),
    )
    with _patch_build(pkg) as mock_build:
        result = p.run(_make_hf_model("org/model"), out)
    assert mock_build.call_args.kwargs["extra_options"] == extra_options
    assert isinstance(result, CompositeModelHandler)


def test_hf_task_not_forwarded_to_mobius_build(tmp_path):
    """Mobius auto-detects its task instead of receiving the HfModelHandler task."""
    out = tmp_path / "out"
    pkg = _fake_pkg(["model"], out)

    with _patch_build(pkg) as mock_build:
        _make_pass().run(_make_hf_model("org/model", task="text-generation"), out)

    assert "task" not in mock_build.call_args.kwargs


@pytest.mark.parametrize("enabled", [False, True])
def test_qwen_compatibility_options_only_forward_when_enabled(tmp_path, enabled):
    out = tmp_path / "out"
    pkg = _fake_pkg(["decoder", "vision_encoder", "embedding"], out)
    options = dict.fromkeys(("prune_prefill_prefix", "disable_deepstack"), enabled)
    with _patch_build(pkg) as mock_build:
        _make_pass(**options).run(_make_hf_model("org/qwen3-vl"), out)
    for name in options:
        if enabled:
            assert mock_build.call_args.kwargs[name] is True
        else:
            assert name not in mock_build.call_args.kwargs


def test_runtime_prefill_pruning_policy_is_forwarded_unchanged(tmp_path):
    out = tmp_path / "out"
    pkg = _fake_pkg(["decoder", "vision_encoder", "embedding"], out)
    with _patch_build(pkg) as mock_build:
        _make_pass(prune_prefill_prefix="runtime").run(_make_hf_model("org/model"), out)

    assert mock_build.call_args.kwargs["prune_prefill_prefix"] == "runtime"
    assert "runtime_last_token_indices" not in mock_build.call_args.kwargs


def test_invalid_prefill_pruning_policy_is_rejected():
    with pytest.raises(ValueError, match="prune_prefill_prefix"):
        _make_pass(prune_prefill_prefix="always")


def test_model_onnx_exists_after_run(tmp_path):
    """The saved model.onnx file must exist on disk."""
    out = tmp_path / "out"
    pkg = _fake_pkg(["model"], out)

    with _patch_build(pkg):
        p = _make_pass()
        result = p.run(_make_hf_model("org/model"), out)

    # ONNXModelHandler.model_path already points to the .onnx file
    assert Path(result.model_path).exists()


def test_genai_artifacts_in_single_component(tmp_path):
    """ORT GenAI artifacts must be included in single-component model's additional_files."""
    out = tmp_path / "out"
    out.mkdir(parents=True, exist_ok=True)
    pkg = _fake_pkg(["model"], out)

    # Mock genai artifact files that would be created
    genai_config = str(out / "genai_config.json")
    tokenizer_file = str(out / "tokenizer.json")
    (out / "genai_config.json").write_text("{}")
    (out / "tokenizer.json").write_text("{}")

    # Mock _write_genai_config to return the artifact paths
    mock_genai_artifacts = {"genai_config": genai_config, "tokenizer.json": tokenizer_file}

    with _patch_build(pkg), patch.object(MobiusBuilder, "_write_genai_config", return_value=mock_genai_artifacts):
        p = _make_pass()
        result = p.run(_make_hf_model("meta-llama/Llama-3-8B"), out)

    assert isinstance(result, ONNXModelHandler)
    # Verify genai artifacts are in additional_files
    additional_files = result.model_attributes.get("additional_files", [])
    assert genai_config in additional_files
    assert tokenizer_file in additional_files


def test_genai_artifacts_in_multi_component(tmp_path):
    """ORT GenAI artifacts must be attached at composite-level, not duplicated per component."""
    out = tmp_path / "out"
    out.mkdir(parents=True, exist_ok=True)
    keys = ["model", "vision", "embedding"]
    pkg = _fake_pkg(keys, out)

    def _save_with_component_sidecar(directory: str, **_kwargs):
        out_dir = Path(directory)
        for key in keys:
            component_dir = out_dir / key
            component_dir.mkdir(parents=True, exist_ok=True)
            (component_dir / "model.onnx").write_text("dummy")
        (out_dir / "vision" / "vision_local.txt").write_text("vision")

    pkg.save.side_effect = _save_with_component_sidecar

    # Mock genai artifact files
    genai_config = str(out / "genai_config.json")
    image_processor = str(out / "image_processor.json")
    (out / "genai_config.json").write_text("{}")
    (out / "image_processor.json").write_text("{}")

    # Mock _write_genai_config to return the artifact paths
    mock_genai_artifacts = {"genai_config": genai_config, "image_processor": image_processor}

    with _patch_build(pkg), patch.object(MobiusBuilder, "_write_genai_config", return_value=mock_genai_artifacts):
        p = _make_pass()
        result = p.run(_make_hf_model("microsoft/phi-4-vision"), out)

    assert isinstance(result, CompositeModelHandler)
    composite_additional_files = result.model_attributes.get("additional_files", [])
    assert genai_config in composite_additional_files
    assert image_processor in composite_additional_files

    # Shared GenAI sidecars should not be duplicated into each component.
    components = list(result.model_components)
    for component in components:
        additional_files = component.model_attributes.get("additional_files", [])
        assert genai_config not in additional_files
        assert image_processor not in additional_files

    vision = components[result.model_component_names.index("vision")]
    assert str(out / "vision" / "vision_local.txt") in vision.model_attributes.get("additional_files", [])


# ---------------------------------------------------------------------------
# Multi-component model tests
# ---------------------------------------------------------------------------


def test_multi_component_returns_composite_handler(tmp_path):
    """Multi-component package (VLM) → CompositeModelHandler with one component per key."""
    out = tmp_path / "out"
    keys = ["model", "vision", "embedding"]
    pkg = _fake_pkg(keys, out)

    with _patch_build(pkg):
        p = _make_pass()
        result = p.run(_make_hf_model("microsoft/phi-4-vision"), out)

    assert isinstance(result, CompositeModelHandler)
    assert result.model_component_names == keys
    components = list(result.model_components)
    assert len(components) == 3
    for comp in components:
        assert isinstance(comp, ONNXModelHandler)


# ---------------------------------------------------------------------------
# EP auto-detection tests
# ---------------------------------------------------------------------------


def test_ep_auto_detected_from_accelerator(tmp_path):
    """Execution provider is determined by the Olive accelerator spec."""
    out = tmp_path / "out"
    pkg = _fake_pkg(["model"], out)

    accelerator_spec = AcceleratorSpec(
        accelerator_type=Device.GPU, execution_provider=ExecutionProvider.CUDAExecutionProvider
    )
    p = create_pass_from_dict(
        MobiusBuilder,
        {"precision": "fp16"},
        disable_search=True,
        accelerator_spec=accelerator_spec,
    )

    with _patch_build(pkg) as mock_build:
        p.run(_make_hf_model("org/model"), out)

    call_kwargs = mock_build.call_args.kwargs
    assert call_kwargs["execution_provider"] == "cuda"
    assert call_kwargs["dtype"] == "f16"


def test_hf_load_options_forwarded_to_build_and_genai_config(tmp_path):
    """Build and GenAI config generation resolve assets with the same Hugging Face options."""
    out = tmp_path / "out"
    pkg = _fake_pkg(["model"], out)
    p = _make_pass()

    with (
        patch("mobius.build", return_value=pkg) as mock_build,
        patch.object(MobiusBuilder, "_write_genai_config", return_value={}) as mock_write,
    ):
        p.run(_make_hf_model("org/model", {"revision": "abc123", "trust_remote_code": True}), out)

    assert mock_build.call_args.kwargs["revision"] == "abc123"
    assert mock_build.call_args.kwargs["trust_remote_code"] is True
    mock_write.assert_called_once_with(
        pkg,
        str(out),
        "org/model",
        "cpu",
        revision="abc123",
        trust_remote_code=True,
    )


def test_write_genai_config_forwards_revision_and_trust_remote_code(tmp_path):
    """The Mobius config writer receives the immutable revision and remote-code policy."""
    pkg = MagicMock()
    expected_artifacts = {"genai_config": str(tmp_path / "genai_config.json")}

    with patch(
        "mobius.integrations.ort_genai.write_ort_genai_config",
        return_value=expected_artifacts,
    ) as mock_write:
        result = MobiusBuilder._write_genai_config(  # pylint: disable=protected-access
            pkg,
            str(tmp_path),
            "org/model",
            "cuda",
            revision="abc123",
            trust_remote_code=True,
        )

    assert result == expected_artifacts
    mock_write.assert_called_once_with(
        pkg,
        str(tmp_path),
        hf_model_id="org/model",
        ep="cuda",
        revision="abc123",
        trust_remote_code=True,
    )


def test_write_genai_config_defaults_hf_load_options(tmp_path):
    """Direct callers can omit the Hugging Face load options."""
    pkg = MagicMock()
    expected_artifacts = {"genai_config": str(tmp_path / "genai_config.json")}

    with patch(
        "mobius.integrations.ort_genai.write_ort_genai_config",
        return_value=expected_artifacts,
    ) as mock_write:
        result = MobiusBuilder._write_genai_config(  # pylint: disable=protected-access
            pkg,
            str(tmp_path),
            "org/model",
            "cuda",
        )

    assert result == expected_artifacts
    mock_write.assert_called_once_with(
        pkg,
        str(tmp_path),
        hf_model_id="org/model",
        ep="cuda",
    )


def test_default_load_options_work_with_legacy_mobius(tmp_path):
    """Default exports remain compatible with Mobius APIs lacking optional load keywords."""
    pkg = _fake_pkg(["model"], tmp_path)

    def legacy_build(model_id, *, dtype, execution_provider, load_weights, trust_remote_code):
        assert model_id == "org/model"
        assert dtype == "f32"
        assert execution_provider == "cpu"
        assert load_weights is True
        assert trust_remote_code is False
        return pkg

    def legacy_writer(package, directory, *, hf_model_id, ep):
        assert package is pkg
        assert Path(directory) == tmp_path / "out"
        assert hf_model_id == "org/model"
        assert ep == "cpu"
        return {}

    with (
        patch("mobius.build", side_effect=legacy_build),
        patch("mobius.integrations.ort_genai.write_ort_genai_config", side_effect=legacy_writer),
    ):
        result = _make_pass().run(_make_hf_model("org/model"), tmp_path / "out")
    assert Path(result.model_path).exists()


def test_unsupported_ep_falls_back_to_default(tmp_path):
    """If accelerator EP is unsupported, pass should fall back to mobius default EP."""
    out = tmp_path / "out"
    pkg = _fake_pkg(["model"], out)

    # Create a pass with an unsupported EP (one not in EP_MAP).
    # QNN exists in all Olive environments and is intentionally unsupported by MobiusBuilder.
    accelerator_spec = AcceleratorSpec(
        accelerator_type=Device.NPU, execution_provider=ExecutionProvider.JsExecutionProvider
    )
    p = create_pass_from_dict(
        MobiusBuilder,
        {"precision": "fp32"},
        disable_search=True,
        accelerator_spec=accelerator_spec,
    )

    with _patch_build(pkg) as mock_build:
        p.run(_make_hf_model("org/model"), out)

    call_kwargs = mock_build.call_args.kwargs
    assert call_kwargs["execution_provider"] == MobiusBuilder.MobiusEP.DEFAULT


def test_none_execution_provider_falls_back_to_default(tmp_path):
    """If execution_provider is None, pass should fall back to mobius default EP."""
    out = tmp_path / "out"
    pkg = _fake_pkg(["model"], out)

    # Create a pass with execution_provider=None (unspecified).
    accelerator_spec = AcceleratorSpec(accelerator_type=Device.CPU, execution_provider=None)
    p = create_pass_from_dict(
        MobiusBuilder,
        {"precision": "fp32"},
        disable_search=True,
        accelerator_spec=accelerator_spec,
    )

    with _patch_build(pkg) as mock_build:
        p.run(_make_hf_model("org/model"), out)

    call_kwargs = mock_build.call_args.kwargs
    assert call_kwargs["execution_provider"] == MobiusBuilder.MobiusEP.DEFAULT


@pytest.mark.skipif(not _HAS_REAL_MOBIUS, reason="mobius-onnx is not publicly available in CI yet")
def test_write_genai_config_requires_real_mobius(tmp_path):
    """Integration smoke test for _write_genai_config when real mobius is installed."""
    # This test is intentionally lightweight and only verifies the import path.
    # Unit behavior is covered by tests that patch _write_genai_config.
    from mobius.integrations.ort_genai import write_ort_genai_config

    assert callable(write_ort_genai_config)


# ---------------------------------------------------------------------------
# Input validation tests
# ---------------------------------------------------------------------------


def test_non_hf_model_raises(tmp_path):
    """Passing a non-HfModelHandler must raise ValueError."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "model.onnx").write_bytes(b"")

    onnx_model = ONNXModelHandler(model_path=str(out), onnx_file_name="model.onnx")
    p = _make_pass()
    with pytest.raises(ValueError, match="HfModelHandler"):
        p.run(onnx_model, tmp_path / "result")


def test_import_error_raised_when_mobius_missing(tmp_path):
    """ImportError must surface clearly when mobius is not installed."""
    p = _make_pass()
    with patch.dict(sys.modules, {"mobius": None}), pytest.raises(ImportError, match="mobius"):
        p.run(_make_hf_model("org/model"), tmp_path / "out")


# ---------------------------------------------------------------------------
# Output validation tests
# ---------------------------------------------------------------------------


def test_missing_output_file_raises_runtime_error(tmp_path):
    """RuntimeError must be raised if pkg.save() does not produce model.onnx."""
    out = tmp_path / "out"
    # _fake_pkg normally writes the file; use a pkg whose save() does nothing.
    pkg = MagicMock()
    pkg.keys.return_value = ["model"]
    pkg.__iter__ = MagicMock(return_value=iter(["model"]))
    pkg.save.return_value = None  # save() succeeds but writes nothing

    with _patch_build(pkg), pytest.raises(RuntimeError, match="expected output file not found"):
        _make_pass().run(_make_hf_model("org/model"), out)


def test_missing_component_file_raises_runtime_error(tmp_path):
    """RuntimeError for multi-component if any component's model.onnx is missing."""
    out = tmp_path / "out"
    keys = ["model", "vision", "embedding"]
    pkg = MagicMock()
    pkg.keys.return_value = keys
    pkg.__iter__ = MagicMock(return_value=iter(keys))

    # save() only creates 'model' component, skips 'vision' and 'embedding'
    def _partial_save(directory: str, **_kwargs):
        d = Path(directory) / "model"
        d.mkdir(parents=True)
        (d / "model.onnx").write_text("dummy")

    pkg.save.side_effect = _partial_save

    with _patch_build(pkg), pytest.raises(RuntimeError, match="expected output file not found"):
        _make_pass().run(_make_hf_model("org/vlm"), out)


# ---------------------------------------------------------------------------
# Security / trust_remote_code tests
# ---------------------------------------------------------------------------


def test_trust_remote_code_warning_logged(tmp_path):
    """trust_remote_code=True on the model must emit a warning about trusted model sources."""
    out = tmp_path / "out"
    pkg = _fake_pkg(["model"], out)
    p = create_pass_from_dict(
        MobiusBuilder,
        {"precision": "fp32"},
        disable_search=True,
        accelerator_spec=AcceleratorSpec(
            accelerator_type=Device.CPU, execution_provider=ExecutionProvider.CPUExecutionProvider
        ),
    )
    with (
        _patch_build(pkg),
        patch("olive.passes.onnx.mobius_model_builder.logger") as mock_logger,
    ):
        p.run(_make_hf_model("org/model", load_kwargs={"trust_remote_code": True}), out)

    warning_messages = [call.args[0] for call in mock_logger.warning.call_args_list]
    assert any("trust_remote_code" in msg for msg in warning_messages)


def test_no_warning_when_trust_remote_code_false(tmp_path):
    """No trust_remote_code warning must be emitted when the model does not set trust_remote_code."""
    out = tmp_path / "out"
    pkg = _fake_pkg(["model"], out)
    with (
        _patch_build(pkg),
        patch("olive.passes.onnx.mobius_model_builder.logger") as mock_logger,
    ):
        _make_pass().run(_make_hf_model("org/model"), out)

    warning_messages = [call.args[0] for call in mock_logger.warning.call_args_list]
    assert not any("trust_remote_code" in msg for msg in warning_messages)


# ---------------------------------------------------------------------------
# components_to_export filter tests
# ---------------------------------------------------------------------------


def _make_filtered_pass(components_to_export, precision: str = "fp16") -> MobiusBuilder:
    accelerator_spec = AcceleratorSpec(
        accelerator_type=Device.CPU, execution_provider=ExecutionProvider.CPUExecutionProvider
    )
    return create_pass_from_dict(
        MobiusBuilder,
        {"precision": precision, "components_to_export": components_to_export},
        disable_search=True,
        accelerator_spec=accelerator_spec,
    )


def test_components_to_export_filters_subset(tmp_path):
    """Only requested components are saved and returned when components_to_export is set."""
    out = tmp_path / "out"
    keys = ["decoder", "vision_encoder", "embedding"]
    pkg = _fake_pkg(keys, out)

    p = _make_filtered_pass(["vision_encoder", "embedding"])

    with _patch_build(pkg):
        result = p.run(_make_hf_model("org/vlm"), out)

    assert isinstance(result, CompositeModelHandler)
    assert result.model_component_names == ["vision_encoder", "embedding"]

    # pkg.save must have been called with a components filter that excludes decoder
    save_kwargs = pkg.save.call_args.kwargs
    components_filter = save_kwargs.get("components")
    assert components_filter is not None
    assert components_filter("vision_encoder") is True
    assert components_filter("embedding") is True
    assert components_filter("decoder") is False

    # Verify skipped component directory is absent from disk
    assert (out / "vision_encoder" / "model.onnx").exists(), "vision_encoder should be on disk"
    assert (out / "embedding" / "model.onnx").exists(), "embedding should be on disk"
    assert not (out / "decoder").exists(), "decoder directory should not exist on disk (was skipped)"


def test_components_to_export_preserves_package_order(tmp_path):
    """Returned component order follows the package's own key order, not the request order."""
    out = tmp_path / "out"
    keys = ["decoder", "vision_encoder", "embedding"]
    pkg = _fake_pkg(keys, out)

    # Request components in the reverse of their package order.
    p = _make_filtered_pass(["embedding", "vision_encoder"])

    with _patch_build(pkg):
        result = p.run(_make_hf_model("org/vlm"), out)

    assert isinstance(result, CompositeModelHandler)
    assert result.model_component_names == ["vision_encoder", "embedding"], (
        "component order must follow the package's own key order (all_keys), not the "
        "order components_to_export happened to list them in"
    )


def test_components_to_export_none_exports_all(tmp_path):
    """All components are exported when components_to_export is None (default)."""
    out = tmp_path / "out"
    keys = ["decoder", "vision_encoder", "embedding"]
    pkg = _fake_pkg(keys, out)

    with _patch_build(pkg):
        result = _make_pass().run(_make_hf_model("org/vlm"), out)

    assert isinstance(result, CompositeModelHandler)
    assert result.model_component_names == keys
    # pkg.save must have been called without a filter (components=None)
    save_kwargs = pkg.save.call_args.kwargs
    assert save_kwargs.get("components") is None


def test_components_to_export_single_component_via_filter(tmp_path):
    """Filtering a multi-component model to one component still returns a CompositeModelHandler.

    Unlike an architecturally single-component model (which uses the root layout), a
    filtered multi-component model still uses the component sub-directory layout,
    so we always return CompositeModelHandler for multi-component packages.
    """
    out = tmp_path / "out"
    keys = ["decoder", "vision_encoder", "embedding"]
    pkg = _fake_pkg(keys, out)

    p = _make_filtered_pass(["decoder"])

    with _patch_build(pkg):
        result = p.run(_make_hf_model("org/vlm"), out)

    # Multi-component model filtered to 1 → still CompositeModelHandler (component sub-dir layout)
    assert isinstance(result, CompositeModelHandler)
    assert result.model_component_names == ["decoder"]
    # The composite sub-directory layout must be preserved for ORT GenAI.
    assert result.model_attributes["no_flatten"] is True
    assert (out / "decoder" / "model.onnx").exists()


def test_components_to_export_unknown_component_raises(tmp_path):
    """ValueError when components_to_export names a component not in the package."""
    out = tmp_path / "out"
    pkg = _fake_pkg(["decoder", "vision_encoder"], out)

    p = _make_filtered_pass(["nonexistent"])

    with _patch_build(pkg), pytest.raises(ValueError, match="unknown component"):
        p.run(_make_hf_model("org/vlm"), out)


def test_components_to_export_empty_list_raises(tmp_path):
    """components_to_export=[] must raise ValueError — empty list is always a mistake."""
    out = tmp_path / "out"
    pkg = _fake_pkg(["decoder", "vision_encoder"], out)

    p = _make_filtered_pass([])

    with _patch_build(pkg), pytest.raises(ValueError, match="cannot be empty"):
        p.run(_make_hf_model("org/vlm"), out)


def test_components_to_export_in_default_config():
    """components_to_export parameter must appear in _default_config with None default."""
    accelerator_spec = AcceleratorSpec(
        accelerator_type=Device.CPU, execution_provider=ExecutionProvider.CPUExecutionProvider
    )
    config = MobiusBuilder._default_config(accelerator_spec)  # pylint: disable=protected-access
    assert "components_to_export" in config
    assert config["components_to_export"].default_value is None
    assert config["components_to_export"].required is False


def test_pkg_save_components_filter_applied(tmp_path):
    """pkg.save() is always called with the 'components' filter kwarg.

    Only the requested components land on disk.
    """
    out = tmp_path / "out"
    keys = ["decoder", "vision_encoder", "embedding"]
    pkg = _fake_pkg(keys, out)  # _fake_pkg sets a __signature__ that includes 'components'

    p = _make_filtered_pass(["vision_encoder", "embedding"])

    with _patch_build(pkg):
        result = p.run(_make_hf_model("org/vlm"), out)

    # Only the requested components should be returned.
    assert isinstance(result, CompositeModelHandler)
    assert result.model_component_names == ["vision_encoder", "embedding"]

    # pkg.save must have been called WITH the 'components=' kwarg (modern API path).
    assert "components" in pkg.save.call_args.kwargs

    # Requested components must be on disk; decoder must not be.
    assert (out / "vision_encoder" / "model.onnx").exists()
    assert (out / "embedding" / "model.onnx").exists()
    assert not (out / "decoder").exists(), "decoder must not be written when filtered out"
