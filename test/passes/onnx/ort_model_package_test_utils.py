# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Builders for ONNX models and ONNX Runtime model packages used by the model-package tests."""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

CPU_EP = "CPUExecutionProvider"
WEIGHTS_OPTION = "session.model_external_initializers_file_folder_path"


def make_runnable_model(path: Path, scale: float, sidecar: Optional[str] = None) -> Path:
    """Write a CPU-runnable model computing ``Y = X @ (scale * ones(2, 2))``, optionally with a sidecar .bin."""
    path.parent.mkdir(parents=True, exist_ok=True)
    weight = numpy_helper.from_array(np.full((2, 2), scale, np.float32), "W")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["X", "W"], ["Y"])],
        "g",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 2])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 2])],
        [weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))
    if sidecar:
        (path.parent / sidecar).write_bytes(f"bin-{scale}".encode())
    return path


def build_package(
    root: Path,
    variants: dict[str, float],
    package_name: str = "m",
    asset_model: Optional[Path] = None,
    session_options: Optional[dict[str, str]] = None,
    provider_options: Optional[dict[str, str]] = None,
) -> tuple[Path, Optional[str]]:
    """Build a package with the ORTModelPackage layout: ``<root>/<package_name>/<variant>/model_ctx.onnx``.

    Each variant is a CPU-runnable model scaled by its value in ``variants``. Returns (package_root, asset_uri).
    """
    import onnxruntime as ort

    package_root = root / f"{package_name}.ortpackage"
    asset_staging = root / "asset_staging"
    uri = None
    with ort.ModelPackage() as package:
        package.set_metadata(name=package_name, version="1.0.0")
        package.commit(str(package_root))
        package.set_component_inline(package_name, json.dumps({"variants": {}}))
        if asset_model is not None:
            asset_staging.mkdir(parents=True)
            (asset_staging / asset_model.name).write_bytes(asset_model.read_bytes())
            uri = package.add_shared_asset(str(asset_staging))
        for variant_name, scale in variants.items():
            make_runnable_model(
                package_root / package_name / variant_name / "model_ctx.onnx", scale, sidecar="model_ctx_ep.bin"
            )
            package.set_variant(
                package_name,
                variant_name,
                json.dumps(
                    {
                        "variant_directory": f"{package_name}/{variant_name}",
                        "ep": CPU_EP,
                        "device": "cpu",
                        "compatibility_string": f"compat-{variant_name}",
                    }
                ),
            )
            options = dict(session_options or {})
            if uri:
                options[WEIGHTS_OPTION] = uri
            ort_info = {"model_file": "model_ctx.onnx"}
            if options:
                ort_info["session_options"] = options
            if provider_options:
                ort_info["provider_options"] = provider_options
            package.set_variant_executor_info_inline(package_name, variant_name, "ort", json.dumps(ort_info))
        package.commit()
    return package_root, uri


def run_package(package_root: Path, component: str = "m") -> tuple[str, float]:
    """Load the package with ONNX Runtime's selector and return (selected variant, Y[0, 0] for X = ones)."""
    import onnxruntime as ort

    selected = ort.ModelPackageContext(str(package_root)).select_component(
        component, ort.ModelPackageOptions(ort.SessionOptions())
    )
    session = selected.create_session()
    (output,) = session.run(["Y"], {"X": np.ones((2, 2), np.float32)}, ort.RunOptions())
    return selected.get_selected_variant_name(), float(output[0, 0])
