# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
# pylint: disable=protected-access,redefined-outer-name
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from olive.hardware.accelerator import AcceleratorSpec
from olive.model import CompositeModelHandler, ONNXModelHandler
from olive.passes.olive_pass import create_pass_from_dict
from olive.passes.onnx import model_package_utils
from olive.passes.onnx.model_package import ORTModelPackage
from test.passes.onnx.ort_model_package_test_utils import (
    CPU_EP,
    WEIGHTS_OPTION,
    build_package,
    make_runnable_model,
    run_package,
)

_EP = "OpenVINOExecutionProvider"


def _make_model(path: Path, external_location: str = "weights.data", dim: int = 8):
    """Write a tiny MatMul ONNX whose single weight is external at `external_location`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = path.parent / external_location
    weights.parent.mkdir(parents=True, exist_ok=True)
    data = np.random.rand(dim, dim).astype(np.float32)
    weights.write_bytes(data.tobytes())

    w = TensorProto()
    w.name = "W"
    w.data_type = TensorProto.FLOAT
    w.dims.extend([dim, dim])
    w.data_location = TensorProto.EXTERNAL
    for k, v in (("location", external_location), ("offset", "0"), ("length", str(data.nbytes))):
        entry = w.external_data.add()
        entry.key, entry.value = k, v

    graph = helper.make_graph(
        [helper.make_node("MatMul", ["input", "W"], ["output"])],
        "g",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, dim])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, dim])],
        initializer=[w],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


def _make_ctx_model(directory: Path, name: str = "model_ctx.onnx", bin_name: str = "model_ctx_ep.bin") -> Path:
    """Write an EPContext ONNX model that references a sidecar .bin file."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / bin_name).write_bytes(b"bin")
    node = helper.make_node("EPContext", [], [], domain="com.microsoft", ep_cache_context=bin_name, embed_mode=0)
    model = helper.make_model(
        helper.make_graph([node], "ctx", [], []), opset_imports=[helper.make_opsetid("com.microsoft", 1)]
    )
    onnx.save(model, str(directory / name))
    return directory / name


def _composite(root: Path, variant_ids, source_model: Path = None):
    components = [
        ONNXModelHandler(model_path=str(_make_ctx_model(root / variant_id).parent), onnx_file_name="model_ctx.onnx")
        for variant_id in variant_ids
    ]
    attributes = {"source_model_path": str(source_model)} if source_model else None
    return CompositeModelHandler(components, list(variant_ids), model_path=str(root), model_attributes=attributes)


def _pass(config):
    accelerator_spec = AcceleratorSpec(accelerator_type="NPU", execution_provider=_EP)
    return create_pass_from_dict(ORTModelPackage, config, disable_search=True, accelerator_spec=accelerator_spec)


@pytest.fixture
def native_model_package():
    import onnxruntime as ort

    if not hasattr(ort, "ModelPackage"):
        pytest.skip("Requires an ONNX Runtime build with ModelPackage Python bindings")
    return ort.ModelPackage


@pytest.fixture
def mock_model_package():
    # Exercise pass orchestration even with ORT builds that lack the authoring bindings.
    with patch("onnxruntime.__version__", "1.32.0"), patch("onnxruntime.ModelPackage", create=True) as constructor:
        package = constructor.return_value.__enter__.return_value
        package.add_shared_asset.return_value = "sha256:" + "a" * 64

        def commit(dest_root=None):
            if dest_root is not None:
                Path(dest_root).mkdir(parents=True)

        package.commit.side_effect = commit
        yield package


# ─── package assembly ────────────────────────────────────────────────────────


def test_composite_input_creates_variant_per_component(tmp_path, native_model_package):
    source = _make_model(tmp_path / "src" / "model.onnx", external_location="weights/model.data")
    model = _composite(tmp_path / "compiled", ["643E", "B03E"], source_model=source)
    p = _pass({"package_name": "m", "session_options": {"ep.context_file_path": "model_ctx.onnx"}})

    with patch.object(model_package_utils, "read_compat", return_value="compat-1"):
        result = p.run(model, str(tmp_path / "out"))

    pkg = tmp_path / "out" / "m.ortpackage"
    manifest = json.loads((pkg / "manifest.json").read_text())

    assert manifest["schema_version"] == "1.0"
    assert set(manifest["components"]["m"]["variants"]) == {"m.npu_643E", "m.npu_B03E"}
    variant = manifest["components"]["m"]["variants"]["m.npu_643E"]
    assert variant["ep"] == _EP
    assert variant["variant_directory"] == "m/m.npu_643E"
    assert variant["compatibility_string"] == "compat-1"
    assert variant["executor_info"]["ort"]["model_file"] == "model_ctx.onnx"
    session_options = variant["executor_info"]["ort"]["session_options"]
    assert session_options["ep.context_file_path"] == "model_ctx.onnx"
    # shared-asset uri is injected into each variant's session_options
    assert session_options["session.model_external_initializers_file_folder_path"].startswith("sha256:")

    # ctx + referenced bin copied into each variant dir; shared asset holds the original model + weights
    assert (pkg / "m" / "m.npu_643E" / "model_ctx.onnx").is_file()
    assert (pkg / "m" / "m.npu_643E" / "model_ctx_ep.bin").is_file()
    (shared_asset,) = list((pkg / "shared_assets").iterdir())
    assert (shared_asset / "model.onnx").is_file()
    assert (shared_asset / "weights" / "model.data").is_file()

    assert isinstance(result, CompositeModelHandler)
    assert result.model_component_names == ["m.npu_643E", "m.npu_B03E"]
    assert result.model_attributes["no_flatten"] is True


def test_single_model_input_uses_default_variant(tmp_path, mock_model_package):
    ctx = _make_ctx_model(tmp_path / "compiled")
    source = _make_model(tmp_path / "src" / "model.onnx")
    model = ONNXModelHandler(model_path=str(ctx.parent), onnx_file_name=ctx.name)
    p = _pass({"package_name": "m", "shared_asset_model_path": str(source)})

    with patch.object(model_package_utils, "read_compat", return_value=""):
        p.run(model, str(tmp_path / "out"))

    assert mock_model_package.set_variant.call_args.args[:2] == ("m", "m.npu_default")


def test_package_uses_native_authoring_api(tmp_path, mock_model_package):
    source = _make_model(tmp_path / "src" / "model.onnx")
    model = _composite(tmp_path / "compiled", ["643E"], source_model=source)
    p = _pass({"package_name": "m"})
    with patch.object(model_package_utils, "read_compat", return_value="compat"):
        result = p.run(model, str(tmp_path / "out"))

    mock_model_package.set_metadata.assert_called_once_with(name="m", version="1.0.0")
    mock_model_package.set_component_inline.assert_called_once_with("m", json.dumps({"variants": {}}))
    mock_model_package.add_shared_asset.assert_called_once()
    args = mock_model_package.set_variant.call_args.args
    assert args[:2] == ("m", "m.npu_643E")
    assert json.loads(args[2]) == {
        "variant_directory": "m/m.npu_643E",
        "ep": _EP,
        "device": "npu",
        "compatibility_string": "compat",
    }
    executor_args = mock_model_package.set_variant_executor_info_inline.call_args.args
    assert executor_args[:3] == ("m", "m.npu_643E", "ort")
    assert json.loads(executor_args[3]) == {
        "model_file": "model_ctx.onnx",
        "session_options": {"session.model_external_initializers_file_folder_path": "sha256:" + "a" * 64},
    }
    assert mock_model_package.commit.call_count == 2
    assert mock_model_package.commit.call_args.args == ()
    assert Path(result.model_path) == tmp_path / "out"
    assert (tmp_path / "out" / "m.ortpackage" / "m" / "m.npu_643E" / "model_ctx.onnx").is_file()
    assert not list((tmp_path / "out").glob(".ortpackage-*"))


def test_session_options_are_written_as_strings(tmp_path, mock_model_package):
    # ORT rejects non-string session_options entries when it loads the package, although commit accepts them
    model = _composite(tmp_path / "compiled", ["643E"])
    p = _pass(
        {
            "package_name": "m",
            "create_shared_asset": False,
            "session_options": {"ep.enable_weightless": 1, "ep.context_embed_mode": False, "threshold": 0.5},
        }
    )
    with patch.object(model_package_utils, "read_compat", return_value=""):
        p.run(model, str(tmp_path / "out"))

    executor_info = json.loads(mock_model_package.set_variant_executor_info_inline.call_args.args[3])
    assert executor_info["session_options"] == {
        "ep.enable_weightless": "1",
        "ep.context_embed_mode": "0",
        "threshold": "0.5",
    }


@pytest.mark.parametrize("value", [None, ["a"], {"k": "v"}])
def test_session_options_reject_non_scalar_values(tmp_path, mock_model_package, value):
    model = _composite(tmp_path / "compiled", ["643E"])
    p = _pass({"package_name": "m", "create_shared_asset": False, "session_options": {"ep.option": value}})

    with pytest.raises(ValueError, match=r"session_options\['ep.option'\] must be a string, number or boolean"):
        p.run(model, str(tmp_path / "out"))
    assert not (tmp_path / "out" / "m.ortpackage").exists()


def test_provider_options_are_written_to_executor_info_as_strings(tmp_path, mock_model_package):
    model = _composite(tmp_path / "compiled", ["643E"])
    p = _pass({"package_name": "m", "create_shared_asset": False, "provider_options": {"num_of_threads": 4, "x": True}})
    with patch.object(model_package_utils, "read_compat", return_value=""):
        p.run(model, str(tmp_path / "out"))

    executor_info = json.loads(mock_model_package.set_variant_executor_info_inline.call_args.args[3])
    assert executor_info["provider_options"] == {"num_of_threads": "4", "x": "1"}


def test_provider_options_are_omitted_by_default(tmp_path, mock_model_package):
    model = _composite(tmp_path / "compiled", ["643E"])
    p = _pass({"package_name": "m", "create_shared_asset": False})
    with patch.object(model_package_utils, "read_compat", return_value=""):
        p.run(model, str(tmp_path / "out"))

    executor_info = json.loads(mock_model_package.set_variant_executor_info_inline.call_args.args[3])
    assert "provider_options" not in executor_info


def test_provider_options_reject_non_scalar_values(tmp_path, mock_model_package):
    model = _composite(tmp_path / "compiled", ["643E"])
    p = _pass({"package_name": "m", "create_shared_asset": False, "provider_options": {"opt": ["a"]}})

    with pytest.raises(ValueError, match=r"provider_options\['opt'\] must be a string, number or boolean"):
        p.run(model, str(tmp_path / "out"))


@pytest.mark.parametrize("template", ["{package_name}.{unknown}", "{}.{device}", "{package_name"])
def test_invalid_variant_name_template_raises_value_error(tmp_path, mock_model_package, template):
    model = _composite(tmp_path / "compiled", ["643E"])
    p = _pass({"package_name": "m", "create_shared_asset": False, "variant_name_template": template})

    with pytest.raises(ValueError, match="Available fields: package_name, device, variant"):
        p.run(model, str(tmp_path / "out"))
    assert not (tmp_path / "out" / "m.ortpackage").exists()


def test_ep_context_binary_files_treats_missing_embed_mode_as_embedded(tmp_path):
    # the EPContext schema defaults embed_mode to 1, so ep_cache_context holds binary data, not a file path
    node = helper.make_node("EPContext", [], [], domain="com.microsoft", ep_cache_context=b"\xff\xfe not utf-8")
    model = helper.make_model(
        helper.make_graph([node], "ctx", [], []), opset_imports=[helper.make_opsetid("com.microsoft", 1)]
    )
    ctx_path = tmp_path / "model_ctx.onnx"
    onnx.save(model, str(ctx_path))

    assert not model_package_utils.ep_context_binary_files(ctx_path)


def test_package_name_defaults_to_shared_asset_model_stem(tmp_path, mock_model_package):
    source = _make_model(tmp_path / "src" / "my_model.onnx")
    model = _composite(tmp_path / "compiled", ["643E"], source_model=source)
    with patch.object(model_package_utils, "read_compat", return_value=""):
        _pass({}).run(model, str(tmp_path / "out"))

    assert mock_model_package.set_metadata.call_args.kwargs["name"] == "my_model"
    assert (tmp_path / "out" / "my_model.ortpackage").is_dir()


# ─── input validation ────────────────────────────────────────────────────────


def test_missing_native_authoring_api_fails_before_output(tmp_path, monkeypatch):
    import onnxruntime as ort

    model = _composite(tmp_path / "compiled", ["643E"])
    p = _pass({"package_name": "m", "create_shared_asset": False})

    # satisfy the version check so the missing-binding check is what fails, independent of the installed ORT
    monkeypatch.setattr(ort, "__version__", "1.32.0")
    monkeypatch.delattr(ort, "ModelPackage", raising=False)
    with pytest.raises(RuntimeError, match=r"onnxruntime\.ModelPackage"):
        p.run(model, str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_create_shared_asset_requires_source_model(tmp_path, mock_model_package):
    model = _composite(tmp_path / "compiled", ["643E"])
    with pytest.raises(ValueError, match="source_model_path"):
        _pass({"package_name": "m"}).run(model, str(tmp_path / "out"))


def test_weightless_variants_require_weights_source_when_asset_disabled(tmp_path, mock_model_package):
    source = _make_model(tmp_path / "src" / "model.onnx")
    model = _composite(tmp_path / "compiled", ["643E"])
    p = _pass({"package_name": "m", "create_shared_asset": False, "shared_asset_model_path": str(source)})
    with pytest.raises(ValueError, match="requires session_options"):
        p.run(model, str(tmp_path / "out"))


def test_weightless_variants_check_source_model_attribute_when_asset_disabled(tmp_path, mock_model_package):
    source = _make_model(tmp_path / "src" / "model.onnx")
    model = _composite(tmp_path / "compiled", ["643E"], source_model=source)
    p = _pass({"package_name": "m", "create_shared_asset": False})

    with pytest.raises(ValueError, match="requires session_options"):
        p.run(model, str(tmp_path / "out"))


def test_duplicate_variant_names_fail_before_output(tmp_path, mock_model_package):
    model = _composite(tmp_path / "compiled", ["643E", "B03E"])
    p = _pass({"package_name": "m", "create_shared_asset": False, "variant_name_template": "{package_name}.{device}"})
    with pytest.raises(ValueError, match="duplicate variant names"):
        p.run(model, str(tmp_path / "out"))
    assert not (tmp_path / "out" / "m.ortpackage").exists()


def test_unsafe_variant_name_is_rejected(tmp_path, mock_model_package):
    model = _composite(tmp_path / "compiled", ["643E"])
    p = _pass({"package_name": "m", "create_shared_asset": False, "variant_name_template": "../{variant}"})
    with pytest.raises(ValueError, match="single safe path component"):
        p.run(model, str(tmp_path / "out"))


@pytest.mark.parametrize("package_name", ["../escape", "a/b", "a\\b", "..", "C:evil"])
def test_unsafe_package_name_is_rejected(tmp_path, mock_model_package, package_name):
    model = _composite(tmp_path / "compiled", ["643E"])
    p = _pass({"package_name": package_name, "create_shared_asset": False, "variant_name_template": "{variant}"})
    with pytest.raises(ValueError, match="package_name must be a single safe path component"):
        p.run(model, str(tmp_path / "out"))
    assert not (tmp_path / "escape.ortpackage").exists()


def test_unsafe_package_suffix_is_rejected(tmp_path, mock_model_package):
    model = _composite(tmp_path / "compiled", ["643E"])
    p = _pass({"package_name": "m", "create_shared_asset": False, "package_suffix": "/../x"})
    with pytest.raises(ValueError, match="package_suffix must be a single safe path component"):
        p.run(model, str(tmp_path / "out"))


def test_refuses_non_empty_package_dir(tmp_path, mock_model_package):
    model = _composite(tmp_path / "compiled", ["643E"])
    stale = tmp_path / "out" / "m.ortpackage"
    stale.mkdir(parents=True)
    (stale / "stale.txt").write_text("old")

    with pytest.raises(FileExistsError, match="not empty"):
        _pass({"package_name": "m", "create_shared_asset": False}).run(model, str(tmp_path / "out"))


def test_commit_failure_does_not_publish_package(tmp_path, mock_model_package):
    model = _composite(tmp_path / "compiled", ["643E"])
    initial_commit = mock_model_package.commit.side_effect

    def commit(dest_root=None):
        if dest_root is None:
            raise RuntimeError("native commit failed")
        initial_commit(dest_root)

    mock_model_package.commit.side_effect = commit
    with (
        patch.object(model_package_utils, "read_compat", return_value=""),
        pytest.raises(RuntimeError, match="native commit failed"),
    ):
        _pass({"package_name": "m", "create_shared_asset": False}).run(model, str(tmp_path / "out"))
    assert not (tmp_path / "out" / "m.ortpackage").exists()
    assert not list((tmp_path / "out").glob(".ortpackage-*"))


def test_check_ort_version_rejects_older_ort():
    ORTModelPackage._check_ort_version("1.32.0")
    ORTModelPackage._check_ort_version("1.32.1")
    with pytest.raises(RuntimeError, match=r"requires ONNX Runtime >= 1\.32\.0"):
        ORTModelPackage._check_ort_version("1.31.1")


def test_read_compat_reads_from_ort_pybind_module(tmp_path):
    # ORT does not re-export get_compatibility_info_from_model from the `onnxruntime` package
    pybind_state = pytest.importorskip("onnxruntime.capi._pybind_state")
    if not hasattr(pybind_state, "get_compatibility_info_from_model"):
        pytest.skip("this ONNX Runtime build has no get_compatibility_info_from_model binding")
    ctx_model = tmp_path / "model_ctx.onnx"
    # no create=True: the test must fail if ORT moves or renames the binding
    with patch("onnxruntime.capi._pybind_state.get_compatibility_info_from_model", return_value="compat") as get_compat:
        assert model_package_utils.read_compat(ctx_model, _EP) == "compat"
    get_compat.assert_called_once_with(str(ctx_model), _EP)


def test_read_compat_prefers_public_onnxruntime_api(tmp_path):
    ctx_model = tmp_path / "model_ctx.onnx"
    with (
        patch("onnxruntime.get_compatibility_info_from_model", return_value="public", create=True) as public,
        patch("onnxruntime.capi._pybind_state.get_compatibility_info_from_model", create=True) as private,
    ):
        assert model_package_utils.read_compat(ctx_model, _EP) == "public"
    public.assert_called_once_with(str(ctx_model), _EP)
    private.assert_not_called()


def test_read_compat_raises_when_binding_is_missing(tmp_path, monkeypatch):
    import onnxruntime
    from onnxruntime.capi import _pybind_state

    monkeypatch.delattr(onnxruntime, "get_compatibility_info_from_model", raising=False)
    monkeypatch.delattr(_pybind_state, "get_compatibility_info_from_model", raising=False)

    with pytest.raises(RuntimeError, match="does not provide get_compatibility_info_from_model"):
        model_package_utils.read_compat(tmp_path / "model_ctx.onnx", _EP)


# ─── _external_data_files ────────────────────────────────────────────────────


def test_external_data_files_preserves_relative_location(tmp_path):
    model = _make_model(tmp_path / "model.onnx", external_location="weights/model.data")
    files = model_package_utils.external_data_files(model)
    assert [loc for loc, _ in files] == ["weights/model.data"]
    assert files[0][1] == tmp_path / "weights" / "model.data"


def test_external_data_files_rejects_missing_file(tmp_path):
    model = _make_model(tmp_path / "model.onnx")
    (tmp_path / "weights.data").unlink()
    with pytest.raises(FileNotFoundError):
        model_package_utils.external_data_files(model)


@pytest.mark.parametrize("location", ["../victim.data", "..\\victim.data", "/tmp/victim.data", "C:\\victim.data"])
def test_external_locations_reject_unsafe_paths(location):
    with pytest.raises(ValueError, match="safe relative path"):
        model_package_utils.safe_relative_location(location)


def test_external_data_files_includes_nested_subgraph_initializers(tmp_path):
    path = tmp_path / "model.onnx"
    weights_path = tmp_path / "subgraph.data"
    weights_path.write_bytes(b"\0" * 4)
    weights = TensorProto()
    weights.name = "W"
    weights.data_type = TensorProto.FLOAT
    weights.dims.extend([1])
    weights.data_location = TensorProto.EXTERNAL
    for key, value in (("location", "subgraph.data"), ("offset", "0"), ("length", "4")):
        entry = weights.external_data.add()
        entry.key, entry.value = key, value

    then_branch = helper.make_graph(
        [], "then", [], [helper.make_tensor_value_info("W", TensorProto.FLOAT, [1])], initializer=[weights]
    )
    else_branch = helper.make_graph(
        [],
        "else",
        [],
        [helper.make_tensor_value_info("W", TensorProto.FLOAT, [1])],
        initializer=[helper.make_tensor("W", TensorProto.FLOAT, [1], [0.0])],
    )
    graph = helper.make_graph(
        [helper.make_node("If", ["cond"], ["out"], then_branch=then_branch, else_branch=else_branch)],
        "g",
        [helper.make_tensor_value_info("cond", TensorProto.BOOL, [])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))

    assert model_package_utils.external_data_files(path) == [("subgraph.data", weights_path)]


# ─── EPContext sidecar files ─────────────────────────────────────────────────


def test_compiled_context_auxiliary_files_follow_ep_cache_context_reference(tmp_path):
    ctx_dir = tmp_path / "compiled"
    (ctx_dir / "blobs").mkdir(parents=True)
    (ctx_dir / "blobs" / "compiled.bin").write_bytes(b"context")
    node = helper.make_node(
        "EPContext", [], [], domain="com.microsoft", ep_cache_context="blobs/compiled.bin", embed_mode=0
    )
    graph = helper.make_graph([node], "ctx", [], [])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("com.microsoft", 1)])
    ctx_path = ctx_dir / "renamed_ctx.onnx"
    onnx.save(model, str(ctx_path))

    assert model_package_utils.compiled_context_auxiliary_files(ctx_path) == [
        ("blobs/compiled.bin", ctx_dir / "blobs" / "compiled.bin")
    ]
    output_ctx = tmp_path / "package" / "variant" / "model_ctx.onnx"
    model_package_utils.copy_variant(ctx_path, output_ctx)
    assert (output_ctx.parent / "blobs" / "compiled.bin").read_bytes() == b"context"
    assert output_ctx.is_file()


def test_compiled_context_auxiliary_files_reject_unsafe_ep_cache_context(tmp_path):
    node = helper.make_node(
        "EPContext", [], [], domain="com.microsoft", ep_cache_context="../outside.bin", embed_mode=0
    )
    graph = helper.make_graph([node], "ctx", [], [])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("com.microsoft", 1)])
    ctx_path = tmp_path / "model_ctx.onnx"
    onnx.save(model, str(ctx_path))

    with pytest.raises(ValueError, match="safe relative path"):
        model_package_utils.compiled_context_auxiliary_files(ctx_path)


# ─── _add_shared_asset ───────────────────────────────────────────────────────


def test_add_shared_asset_preserves_nested_layout(tmp_path, native_model_package):
    model = _make_model(tmp_path / "model.onnx", external_location="weights/model.data")
    package_dir = tmp_path / "pkg"
    with native_model_package() as package:
        uri = model_package_utils.add_shared_asset(model, package, tmp_path / "asset")
        package.commit(str(package_dir))

    assert uri.startswith("sha256:")
    asset_dir = package_dir / "shared_assets" / f"sha256-{uri.split(':')[1]}"
    # nested external-data location is preserved, not flattened to the basename
    assert (asset_dir / "model.onnx").is_file()
    assert (asset_dir / "weights" / "model.data").is_file()
    assert not (asset_dir / "model.data").exists()


def test_add_asset_entry_detects_collision():
    entries = {}
    model_package_utils.add_asset_entry(entries, "w.data", Path("a/w.data"))
    # same file + location is idempotent
    model_package_utils.add_asset_entry(entries, "w.data", Path("a/w.data"))
    # distinct file mapping to the same location is rejected
    with pytest.raises(ValueError, match="same package location"):
        model_package_utils.add_asset_entry(entries, "w.data", Path("b/w.data"))


# ─── existing_package_path (edit an existing package) ────────────────────────


def _cpu_pass(config):
    accelerator_spec = AcceleratorSpec(accelerator_type="CPU", execution_provider=CPU_EP)
    return create_pass_from_dict(ORTModelPackage, config, disable_search=True, accelerator_spec=accelerator_spec)


def _compiled_stand_ins():
    """Treat the CPU-runnable stand-in models as compiled EPContext models, so they are added with remove_variants."""
    return patch.object(ORTModelPackage, "_has_ep_context_node", return_value=True)


def _runnable_composite(root: Path, variants: dict, source_model: Path = None) -> CompositeModelHandler:
    components = [
        ONNXModelHandler(
            model_path=str(make_runnable_model(root / variant_id / "model_ctx.onnx", scale).parent),
            onnx_file_name="model_ctx.onnx",
        )
        for variant_id, scale in variants.items()
    ]
    attributes = {"source_model_path": str(source_model)} if source_model else None
    return CompositeModelHandler(components, list(variants), model_path=str(root), model_attributes=attributes)


def test_run_for_config_replaces_variant_in_copy_when_existing_package_path_set(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0, "m.cpu_B": 3.0})
    manifest_before = (package_root / "manifest.json").read_text()
    model = _runnable_composite(tmp_path / "compiled", {"B": 5.0})
    p = _cpu_pass({"existing_package_path": str(package_root), "create_shared_asset": False})

    with patch.object(model_package_utils, "read_compat", return_value="compat-new"):
        result = p.run(model, str(tmp_path / "out"))

    edited = tmp_path / "out" / "m.ortpackage"
    variants = json.loads((edited / "manifest.json").read_text())["components"]["m"]["variants"]
    assert variants["m.cpu_B"]["variant_directory"] == "m/m.cpu_B.r2"
    assert variants["m.cpu_B"]["compatibility_string"] == "compat-new"
    assert variants["m.cpu_A"]["compatibility_string"] == "compat-m.cpu_A"
    assert (package_root / "manifest.json").read_text() == manifest_before
    # the output describes the whole edited package, not only the upserted variant
    assert result.model_component_names == ["m.cpu_A", "m.cpu_B"]
    assert [Path(c.model_path).parent.name for c in result.model_components] == ["m.cpu_A", "m.cpu_B.r2"]
    assert result.model_attributes["package_version"] == "1.0.0"


def test_run_for_config_adds_new_variant_when_name_not_in_existing_package(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    manifest_before = (package_root / "manifest.json").read_text()
    model = _runnable_composite(tmp_path / "compiled", {"C": 5.0})
    p = _cpu_pass(
        {
            "existing_package_path": str(package_root),
            "create_shared_asset": False,
            "session_options": {"ep.context_file_path": "model_ctx.onnx"},
        }
    )

    with patch.object(model_package_utils, "read_compat", return_value=""):
        result = p.run(model, str(tmp_path / "out"))

    edited = tmp_path / "out" / "m.ortpackage"
    variants = json.loads((edited / "manifest.json").read_text())["components"]["m"]["variants"]
    assert set(variants) == {"m.cpu_A", "m.cpu_C"}
    assert "compatibility_string" not in variants["m.cpu_C"]
    assert variants["m.cpu_C"]["executor_info"]["ort"]["session_options"] == {"ep.context_file_path": "model_ctx.onnx"}
    # the existing package is never modified by the pass, and the output is self-contained in the output dir
    assert (package_root / "manifest.json").read_text() == manifest_before
    assert Path(result.model_path) == tmp_path / "out"
    assert all(Path(c.model_path).is_relative_to(tmp_path / "out") for c in result.model_components)
    assert run_package(edited)[0] in {"m.cpu_A", "m.cpu_C"}


def test_run_for_config_rejects_new_weightless_variant_without_weights_folder(tmp_path, native_model_package):
    source = _make_model(tmp_path / "src" / "model.onnx")
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0}, session_options={WEIGHTS_OPTION: "w"})
    model = _runnable_composite(tmp_path / "compiled", {"C": 5.0}, source_model=source)
    p = _cpu_pass({"existing_package_path": str(package_root), "create_shared_asset": False})

    # m.cpu_A has a weights folder, but the new m.cpu_C would get none
    with pytest.raises(ValueError, match="requires session_options"):
        p.run(model, str(tmp_path / "out"))
    assert not (tmp_path / "out" / "m.ortpackage").exists()


def test_run_for_config_warns_when_replaced_variant_keeps_weights_folder(tmp_path, native_model_package, caplog):
    source = _make_model(tmp_path / "src" / "model.onnx")
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0}, session_options={WEIGHTS_OPTION: "w"})
    model = _runnable_composite(tmp_path / "compiled", {"A": 5.0}, source_model=source)
    p = _cpu_pass({"existing_package_path": str(package_root), "create_shared_asset": False})

    with patch.object(model_package_utils, "read_compat", return_value=""), caplog.at_level("WARNING"):
        p.run(model, str(tmp_path / "out"))

    assert "keep their weights folders {'m.cpu_A': 'w'}" in caplog.text


def test_run_for_config_keeps_weights_folder_when_replacing_weightless_variant(tmp_path, native_model_package):
    source = _make_model(tmp_path / "src" / "model.onnx")
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0}, session_options={WEIGHTS_OPTION: "w"})
    model = _runnable_composite(tmp_path / "compiled", {"A": 5.0}, source_model=source)
    p = _cpu_pass({"existing_package_path": str(package_root), "create_shared_asset": False})

    with patch.object(model_package_utils, "read_compat", return_value=""):
        p.run(model, str(tmp_path / "out"))

    variants = json.loads((tmp_path / "out" / "m.ortpackage" / "manifest.json").read_text())["components"]["m"]
    assert variants["variants"]["m.cpu_A"]["executor_info"]["ort"]["session_options"] == {WEIGHTS_OPTION: "w"}


def test_run_for_config_does_not_stage_shared_asset_when_all_variants_skipped(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    source = make_runnable_model(tmp_path / "src" / "orig.onnx", 1.0)
    model = _runnable_composite(tmp_path / "compiled", {"A": 5.0}, source_model=source)
    p = _cpu_pass({"existing_package_path": str(package_root), "on_existing_variant": "skip"})

    p.run(model, str(tmp_path / "out"))

    assert not (tmp_path / "out" / "m.ortpackage" / "shared_assets").exists()


def test_run_for_config_does_not_require_shared_asset_source_when_all_variants_skipped(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    # create_shared_asset is left at its default, and the input has no source_model_path
    model = _runnable_composite(tmp_path / "compiled", {"A": 5.0})
    p = _cpu_pass({"existing_package_path": str(package_root), "on_existing_variant": "skip"})

    result = p.run(model, str(tmp_path / "out"))

    assert result.model_component_names == ["m.cpu_A"]


def test_run_for_config_omits_variant_without_model_file_from_output(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    manifest = json.loads((package_root / "manifest.json").read_text())
    manifest["components"]["m"]["variants"]["m.cpu_A"].pop("executor_info")
    (package_root / "manifest.json").write_text(json.dumps(manifest))
    model = _runnable_composite(tmp_path / "compiled", {"A": 5.0})
    p = _cpu_pass(
        {
            "existing_package_path": str(package_root),
            "create_shared_asset": False,
            "variant_name_template": "{package_name}.x_{variant}",
        }
    )

    with patch.object(model_package_utils, "read_compat", return_value=""):
        result = p.run(model, str(tmp_path / "out"))

    # the variant without an ONNX model file stays in the package but is not part of the output model
    assert result.model_component_names == ["m.x_A"]


def test_run_for_config_stages_shared_asset_when_existing_package_has_none(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    source = make_runnable_model(tmp_path / "src" / "orig.onnx", 1.0)
    model = _runnable_composite(tmp_path / "compiled", {"A": 5.0}, source_model=source)

    with patch.object(model_package_utils, "read_compat", return_value=""):
        _cpu_pass({"existing_package_path": str(package_root)}).run(model, str(tmp_path / "out"))

    edited = tmp_path / "out" / "m.ortpackage"
    variant = json.loads((edited / "manifest.json").read_text())["components"]["m"]["variants"]["m.cpu_A"]
    uri = variant["executor_info"]["ort"]["session_options"][WEIGHTS_OPTION]
    assert (edited / "shared_assets" / uri.replace(":", "-") / "orig.onnx").is_file()


def test_run_for_config_raises_when_existing_variant_and_on_existing_variant_error(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    model = _runnable_composite(tmp_path / "compiled", {"A": 5.0})
    p = _cpu_pass(
        {"existing_package_path": str(package_root), "create_shared_asset": False, "on_existing_variant": "error"}
    )

    with (
        patch.object(model_package_utils, "read_compat", return_value=""),
        pytest.raises(ValueError, match="already exist"),
    ):
        p.run(model, str(tmp_path / "out"))
    assert not (tmp_path / "out" / "m.ortpackage").exists()


def test_run_for_config_raises_when_package_name_is_not_a_component(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    model = _runnable_composite(tmp_path / "compiled", {"A": 5.0})
    p = _cpu_pass({"existing_package_path": str(package_root), "create_shared_asset": False, "package_name": "x"})

    with pytest.raises(ValueError, match="is not a component"):
        p.run(model, str(tmp_path / "out"))


def test_run_for_config_passes_weights_check_when_every_weightless_variant_is_skipped(tmp_path, native_model_package):
    source = _make_model(tmp_path / "src" / "model.onnx")
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    model = _runnable_composite(tmp_path / "compiled", {"A": 5.0}, source_model=source)
    p = _cpu_pass(
        {"existing_package_path": str(package_root), "create_shared_asset": False, "on_existing_variant": "skip"}
    )

    result = p.run(model, str(tmp_path / "out"))

    assert result.model_component_names == ["m.cpu_A"]


def test_run_for_config_adds_and_removes_variants_in_one_run(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0, "m.cpu_B": 3.0})
    manifest_before = (package_root / "manifest.json").read_text()
    model = _runnable_composite(tmp_path / "compiled", {"C": 5.0})
    p = _cpu_pass(
        {
            "existing_package_path": str(package_root),
            "create_shared_asset": False,
            "session_options": {"ep.context_file_path": "model_ctx.onnx"},
            "remove_variants": ["m.cpu_A"],
        }
    )

    with patch.object(model_package_utils, "read_compat", return_value=""), _compiled_stand_ins():
        result = p.run(model, str(tmp_path / "out"))

    edited = tmp_path / "out" / "m.ortpackage"
    variants = json.loads((edited / "manifest.json").read_text())["components"]["m"]["variants"]
    assert set(variants) == {"m.cpu_B", "m.cpu_C"}
    assert not (edited / "m" / "m.cpu_A").exists()
    assert result.model_component_names == ["m.cpu_B", "m.cpu_C"]
    assert (package_root / "manifest.json").read_text() == manifest_before
    assert run_package(edited)[0] in {"m.cpu_B", "m.cpu_C"}


def test_run_for_config_replaces_only_variant_with_new_one_when_removed_in_same_run(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    model = _runnable_composite(tmp_path / "compiled", {"C": 5.0})
    p = _cpu_pass(
        {
            "existing_package_path": str(package_root),
            "create_shared_asset": False,
            "session_options": {"ep.context_file_path": "model_ctx.onnx"},
            "remove_variants": ["m.cpu_A"],
        }
    )

    with patch.object(model_package_utils, "read_compat", return_value=""), _compiled_stand_ins():
        result = p.run(model, str(tmp_path / "out"))

    assert result.model_component_names == ["m.cpu_C"]


@pytest.mark.parametrize(
    ("remove_variants", "message"),
    [(["m.cpu_X"], "are not variants of component"), (["m.cpu_A"], "both added by this pass")],
)
def test_run_for_config_raises_before_output_when_remove_variants_invalid(
    tmp_path, native_model_package, remove_variants, message
):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0, "m.cpu_B": 3.0})
    model = _runnable_composite(tmp_path / "compiled", {"A": 5.0})
    p = _cpu_pass(
        {"existing_package_path": str(package_root), "create_shared_asset": False, "remove_variants": remove_variants}
    )

    with _compiled_stand_ins(), pytest.raises(ValueError, match=message):
        p.run(model, str(tmp_path / "out"))
    assert not (tmp_path / "out" / "m.ortpackage").exists()


def test_run_for_config_raises_when_remove_variants_set_without_existing_package_path(tmp_path, mock_model_package):
    model = _composite(tmp_path / "compiled", ["A"])
    p = _pass({"create_shared_asset": False, "remove_variants": ["m.npu_A"]})

    with pytest.raises(ValueError, match="requires existing_package_path"):
        p.run(model, str(tmp_path / "out"))


# ─── in_place (edit an existing package where it is) ─────────────────────────


def _package_entries(package_root: Path, component: str = "m") -> set[str]:
    """Return the names of the package's top-level entries and of its component folder's entries."""
    component_entries = {f"{component}/{p.name}" for p in (package_root / component).iterdir()}
    return {p.name for p in package_root.iterdir()} | component_entries


def _variants(package_root: Path, component: str = "m") -> dict:
    return json.loads((package_root / "manifest.json").read_text())["components"][component]["variants"]


def test_run_for_config_adds_variant_to_existing_package_when_in_place(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    model = _runnable_composite(tmp_path / "compiled", {"C": 5.0})
    p = _cpu_pass(
        {
            "existing_package_path": str(package_root),
            "in_place": True,
            "create_shared_asset": False,
            "session_options": {"ep.context_file_path": "model_ctx.onnx"},
        }
    )

    with patch.object(model_package_utils, "read_compat", return_value=""):
        result = p.run(model, str(tmp_path / "out"))

    assert set(_variants(package_root)) == {"m.cpu_A", "m.cpu_C"}
    assert _package_entries(package_root) == {"manifest.json", "m", "m/m.cpu_A", "m/m.cpu_C"}
    # no copy is written to the pass output; the output model references the edited package
    assert not (tmp_path / "out" / "m.ortpackage").exists()
    assert Path(result.model_path) == tmp_path / "out"
    assert all(Path(c.model_path).is_relative_to(package_root.resolve()) for c in result.model_components)
    assert result.model_attributes["keep_component_paths"] is True
    assert run_package(package_root)[0] in {"m.cpu_A", "m.cpu_C"}


def test_run_for_config_replaces_variant_without_leaving_old_folder_when_in_place(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    p = _cpu_pass({"existing_package_path": str(package_root), "in_place": True, "create_shared_asset": False})

    for run, scale in enumerate([5.0, 7.0]):
        model = _runnable_composite(tmp_path / f"compiled{run}", {"A": scale})
        with patch.object(model_package_utils, "read_compat", return_value=""):
            p.run(model, str(tmp_path / f"out{run}"))

        variant_directory = _variants(package_root)["m.cpu_A"]["variant_directory"]
        assert _package_entries(package_root) == {"manifest.json", "m", variant_directory}
        assert run_package(package_root) == ("m.cpu_A", 2 * scale)


def test_run_for_config_deletes_removed_variant_folder_when_in_place(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0, "m.cpu_B": 3.0})
    model = _runnable_composite(tmp_path / "compiled", {"C": 5.0})
    p = _cpu_pass(
        {
            "existing_package_path": str(package_root),
            "in_place": True,
            "create_shared_asset": False,
            "session_options": {"ep.context_file_path": "model_ctx.onnx"},
            "remove_variants": ["m.cpu_A"],
        }
    )

    with patch.object(model_package_utils, "read_compat", return_value=""), _compiled_stand_ins():
        result = p.run(model, str(tmp_path / "out"))

    assert set(_variants(package_root)) == {"m.cpu_B", "m.cpu_C"}
    assert _package_entries(package_root) == {"manifest.json", "m", "m/m.cpu_B", "m/m.cpu_C"}
    assert result.model_component_names == ["m.cpu_B", "m.cpu_C"]


def test_run_for_config_deletes_shared_asset_no_variant_uses_when_in_place(tmp_path, native_model_package):
    old_weights = make_runnable_model(tmp_path / "old" / "orig.onnx", 1.0)
    package_root, old_uri = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0, "m.cpu_B": 3.0}, asset_model=old_weights)
    new_weights = make_runnable_model(tmp_path / "new" / "orig.onnx", 4.0)
    model = _runnable_composite(tmp_path / "compiled", {"A": 5.0}, source_model=new_weights)
    p = _cpu_pass({"existing_package_path": str(package_root), "in_place": True, "remove_variants": ["m.cpu_B"]})

    with patch.object(model_package_utils, "read_compat", return_value=""), _compiled_stand_ins():
        p.run(model, str(tmp_path / "out"))

    new_uri = _variants(package_root)["m.cpu_A"]["executor_info"]["ort"]["session_options"][WEIGHTS_OPTION]
    assert new_uri != old_uri
    assert [p.name for p in (package_root / "shared_assets").iterdir()] == [new_uri.replace(":", "-")]
    # no asset staging folder is left behind
    assert not any(p.name.startswith(".") for p in package_root.iterdir())


def test_run_for_config_leaves_package_unchanged_when_in_place_edit_fails(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0, "m.cpu_B": 3.0})
    manifest_before = (package_root / "manifest.json").read_text()
    entries_before = _package_entries(package_root)
    model = _runnable_composite(tmp_path / "compiled", {"A": 5.0})
    p = _cpu_pass({"existing_package_path": str(package_root), "in_place": True, "create_shared_asset": False})

    # fails after m.cpu_A's replacement is staged, before the commit
    with (
        patch.object(model_package_utils, "read_compat", return_value=""),
        patch.object(ORTModelPackage, "_package_model_handler", side_effect=RuntimeError("edit failed")),
        pytest.raises(RuntimeError, match="edit failed"),
    ):
        p.run(model, str(tmp_path / "out"))

    assert (package_root / "manifest.json").read_text() == manifest_before
    assert _package_entries(package_root) == entries_before


def test_run_for_config_raises_when_in_place_set_without_existing_package_path(tmp_path, mock_model_package):
    model = _composite(tmp_path / "compiled", ["A"])
    p = _pass({"create_shared_asset": False, "in_place": True})

    with pytest.raises(ValueError, match="in_place requires existing_package_path"):
        p.run(model, str(tmp_path / "out"))


@pytest.mark.parametrize(("in_place", "expected"), [(True, False), (False, True)])
def test_is_cacheable_returns_false_only_when_in_place(tmp_path, in_place, expected):
    p = _cpu_pass({"existing_package_path": str(tmp_path / "m.ortpackage"), "in_place": in_place})

    assert p.is_cacheable() is expected


def test_get_cache_fingerprint_returns_none_without_existing_package_path(tmp_path):
    assert _cpu_pass({}).get_cache_fingerprint() is None


def test_get_cache_fingerprint_changes_when_existing_package_changes(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    p = _cpu_pass({"existing_package_path": str(package_root)})
    before = p.get_cache_fingerprint()

    assert p.get_cache_fingerprint() == before
    (package_root / "m" / "extra.txt").write_text("new file")
    assert p.get_cache_fingerprint() != before


def _in_place_workflow(package_root: Path, compiled: Path, cache_dir: Path, output_dir: Path = None) -> dict:
    engine = {"search_strategy": False, "evaluate_input_model": False, "cache_dir": str(cache_dir)}
    if output_dir is not None:
        engine["output_dir"] = str(output_dir)
    return {
        "input_model": {
            "type": "CompositeModel",
            "model_component_names": ["A"],
            "model_components": [
                {"type": "ONNXModel", "model_path": str(compiled / "A"), "onnx_file_name": "model_ctx.onnx"}
            ],
        },
        "systems": {
            "local_system": {
                "type": "LocalSystem",
                "accelerators": [{"device": "cpu", "execution_providers": [CPU_EP]}],
            }
        },
        "host": "local_system",
        "target": "local_system",
        "passes": {
            "package": {
                "type": "ORTModelPackage",
                "existing_package_path": str(package_root),
                "in_place": True,
                "create_shared_asset": False,
            }
        },
        "engine": engine,
    }


def test_olive_run_edits_package_again_when_rerun_in_place_with_same_config(tmp_path, native_model_package):
    from olive.workflows import run as olive_run

    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    make_runnable_model(tmp_path / "compiled" / "A" / "model_ctx.onnx", 5.0)
    # output_dir is the folder that holds the package
    config = _in_place_workflow(package_root, tmp_path / "compiled", tmp_path / "cache", output_dir=package_root.parent)

    variant_directories = []
    for _ in range(2):
        with patch.object(model_package_utils, "read_compat", return_value=""):
            olive_run(config)
        variant_directory = _variants(package_root)["m.cpu_A"]["variant_directory"]
        assert _package_entries(package_root) == {"manifest.json", "m", variant_directory}
        variant_directories.append(variant_directory)

    # each run replaced the variant, so the second run was not skipped by the cache
    assert variant_directories == ["m/m.cpu_A.r2", "m/m.cpu_A"]
    assert run_package(package_root) == ("m.cpu_A", 10.0)
    # the output directory gets the model config, which points at the edited package, and no copy of the package
    model_config = json.loads((package_root.parent / "model_config.json").read_text())
    component_path = Path(model_config["config"]["model_components"][0]["config"]["model_path"])
    assert component_path == (package_root / "m" / "m.cpu_A").resolve()
    assert not (package_root.parent / "m").exists()


def test_olive_run_does_not_copy_package_to_default_output_dir_when_in_place(
    tmp_path, native_model_package, monkeypatch
):
    from olive.workflows import run as olive_run

    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    make_runnable_model(tmp_path / "compiled" / "A" / "model_ctx.onnx", 5.0)
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    with patch.object(model_package_utils, "read_compat", return_value=""):
        olive_run(_in_place_workflow(package_root, tmp_path / "compiled", tmp_path / "cache"))

    assert run_package(package_root) == ("m.cpu_A", 10.0)
    assert not (workdir / "m.ortpackage").exists()
    assert not (workdir / "m").exists()
    assert (workdir / "model_config.json").is_file()


def test_olive_run_edits_changed_package_again_when_rerun_in_copy_mode_with_same_config(tmp_path, native_model_package):
    from olive.workflows import run as olive_run

    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0})
    make_runnable_model(tmp_path / "compiled" / "A" / "model_ctx.onnx", 5.0)

    outputs = []
    for run in range(2):
        if run == 1:
            # the package at the same path changes between the runs
            shutil.rmtree(package_root)
            build_package(tmp_path / "pkg", {"m.cpu_A": 2.0, "m.cpu_B": 3.0})
        config = _in_place_workflow(package_root, tmp_path / "compiled", tmp_path / "cache", tmp_path / f"out{run}")
        config["passes"]["package"]["in_place"] = False
        with patch.object(model_package_utils, "read_compat", return_value=""):
            olive_run(config)
        outputs.append(set(_variants(tmp_path / f"out{run}" / "m.ortpackage")))

    # the second run is not a cache hit for the old package, so its output has the new variant
    assert outputs == [{"m.cpu_A"}, {"m.cpu_A", "m.cpu_B"}]


# ─── remove only (input is not an EPContext model) ───────────────────────────


def _original_model(root: Path) -> ONNXModelHandler:
    """Return the uncompiled model a remove-only workflow gives as its input; it has no EPContext node."""
    return ONNXModelHandler(model_path=str(make_runnable_model(root / "orig.onnx", 1.0)))


def test_run_for_config_only_removes_variant_when_input_is_not_ep_context_model_in_place(
    tmp_path, native_model_package
):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0, "m.cpu_B": 3.0})
    # create_shared_asset keeps its default: no source_model_path is needed when nothing is added
    p = _cpu_pass({"existing_package_path": str(package_root), "in_place": True, "remove_variants": ["m.cpu_A"]})

    result = p.run(_original_model(tmp_path / "src"), str(tmp_path / "out"))

    assert set(_variants(package_root)) == {"m.cpu_B"}
    assert _package_entries(package_root) == {"manifest.json", "m", "m/m.cpu_B"}
    assert result.model_component_names == ["m.cpu_B"]
    assert run_package(package_root) == ("m.cpu_B", 6.0)


def test_run_for_config_warns_when_input_is_not_ep_context_model_and_only_removes(
    tmp_path, native_model_package, caplog
):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0, "m.cpu_B": 3.0})
    p = _cpu_pass({"existing_package_path": str(package_root), "remove_variants": ["m.cpu_A"]})

    with caplog.at_level("WARNING"):
        p.run(_original_model(tmp_path / "src"), str(tmp_path / "out"))

    assert "not an EPContext model, so no variants are added" in caplog.text


def test_run_for_config_raises_when_remove_variants_would_remove_last_variant(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0, "m.cpu_B": 3.0})
    manifest_before = (package_root / "manifest.json").read_text()
    p = _cpu_pass(
        {"existing_package_path": str(package_root), "in_place": True, "remove_variants": ["m.cpu_A", "m.cpu_B"]}
    )

    with pytest.raises(ValueError, match="last variant"):
        p.run(_original_model(tmp_path / "src"), str(tmp_path / "out"))
    assert (package_root / "manifest.json").read_text() == manifest_before
    assert run_package(package_root) == ("m.cpu_A", 4.0)


def test_run_for_config_only_removes_variant_in_copy_when_input_is_not_ep_context_model(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0, "m.cpu_B": 3.0})
    manifest_before = (package_root / "manifest.json").read_text()
    p = _cpu_pass({"existing_package_path": str(package_root), "remove_variants": ["m.cpu_A"]})

    result = p.run(_original_model(tmp_path / "src"), str(tmp_path / "out"))

    edited = tmp_path / "out" / "m.ortpackage"
    assert set(_variants(edited)) == {"m.cpu_B"}
    assert _package_entries(edited) == {"manifest.json", "m", "m/m.cpu_B"}
    assert (package_root / "manifest.json").read_text() == manifest_before
    assert result.model_component_names == ["m.cpu_B"]
    assert run_package(edited) == ("m.cpu_B", 6.0)


def test_run_for_config_adds_ep_context_model_when_remove_variants_set(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0, "m.cpu_B": 3.0})
    model = _composite(tmp_path / "compiled", ["C"])
    p = _cpu_pass(
        {"existing_package_path": str(package_root), "create_shared_asset": False, "remove_variants": ["m.cpu_A"]}
    )

    with patch.object(model_package_utils, "read_compat", return_value=""):
        result = p.run(model, str(tmp_path / "out"))

    assert result.model_component_names == ["m.cpu_B", "m.cpu_C"]


def test_run_for_config_raises_when_input_mixes_ep_context_and_other_models_and_remove_variants_set(
    tmp_path, native_model_package
):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0, "m.cpu_B": 3.0})
    manifest_before = (package_root / "manifest.json").read_text()
    compiled = ONNXModelHandler(model_path=str(_make_ctx_model(tmp_path / "compiled" / "C")))
    original = _original_model(tmp_path / "src")
    model = CompositeModelHandler([compiled, original], ["C", "D"], model_path=str(tmp_path))
    p = _cpu_pass(
        {
            "existing_package_path": str(package_root),
            "in_place": True,
            "create_shared_asset": False,
            "remove_variants": ["m.cpu_A"],
        }
    )

    with pytest.raises(ValueError, match=r"Input models \['D'\] are not EPContext models"):
        p.run(model, str(tmp_path / "out"))
    assert (package_root / "manifest.json").read_text() == manifest_before


def test_olive_run_only_removes_variant_when_workflow_has_no_compile_pass(tmp_path, native_model_package):
    from olive.workflows import run as olive_run

    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_A": 2.0, "m.cpu_B": 3.0})
    source = make_runnable_model(tmp_path / "src" / "orig.onnx", 1.0)
    config = {
        "input_model": {"type": "ONNXModel", "model_path": str(source)},
        "passes": {
            "package": {
                "type": "ORTModelPackage",
                "existing_package_path": str(package_root),
                "in_place": True,
                "remove_variants": ["m.cpu_A"],
            }
        },
        "engine": {"cache_dir": str(tmp_path / "cache"), "output_dir": str(tmp_path / "out")},
    }

    olive_run(config)

    assert set(_variants(package_root)) == {"m.cpu_B"}
    assert _package_entries(package_root) == {"manifest.json", "m", "m/m.cpu_B"}
    assert run_package(package_root) == ("m.cpu_B", 6.0)
