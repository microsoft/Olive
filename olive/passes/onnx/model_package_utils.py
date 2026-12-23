# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""File-staging helpers shared by the ``ORTModelPackage`` pass and ``ORTModelPackageEditor``.

They validate the files an EPContext model references (EPContext binaries, external data, sidecars), stage them
into a package, read compatibility strings and normalize ``executor_info.ort`` options.
"""

import os
import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Optional


def normalize_string_options(options: Optional[dict], option_name: str) -> dict[str, str]:
    """Convert options to the string -> string map required by ORT's executor_info.ort schema.

    ORT accepts any JSON at package commit but rejects non-string session_options/provider_options values when it
    loads the package, so convert scalars here (booleans as '1'/'0', the ORT config convention) and reject
    everything else.
    """
    normalized = {}
    for key, value in (options or {}).items():
        if isinstance(value, bool):
            normalized[str(key)] = str(int(value))
        elif isinstance(value, (str, int, float)):
            normalized[str(key)] = str(value)
        else:
            raise ValueError(f"{option_name}[{key!r}] must be a string, number or boolean, got {type(value).__name__}.")
    return normalized


def require_single_path_component(value: str, description: str) -> None:
    """Reject names that are empty, '.'/'..', or contain a path separator (POSIX or Windows)."""
    normalized = value.replace("\\", "/")
    if (
        not value
        or "\x00" in value
        or normalized in {".", ".."}
        or PurePosixPath(normalized).name != normalized
        or PureWindowsPath(value).name != value
    ):
        raise ValueError(f"{description} must be a single safe path component: {value!r}.")


def copy_variant(source_ctx: Path, output_ctx: Path) -> None:
    copy_preserving_location(source_ctx, output_ctx)
    for rel, src in compiled_context_auxiliary_files(source_ctx):
        copy_preserving_location(src, output_ctx.parent / rel)


def compiled_context_auxiliary_files(ctx_model_path: Path) -> list[tuple[str, Path]]:
    # Preserve conventional sidecars while also honoring explicit EPContext references.
    files: dict[str, Path] = {}
    for path in ctx_model_path.parent.glob(f"{ctx_model_path.stem}*.bin"):
        location = safe_relative_location(path.name)
        source = resolve_source_within_directory(ctx_model_path.parent, location, ctx_model_path)
        add_asset_entry(files, location, source)
    for location, src in ep_context_binary_files(ctx_model_path):
        add_asset_entry(files, location, src)
    for location, src in external_data_files(ctx_model_path):
        add_asset_entry(files, location, src)
    return list(files.items())


def ep_context_binary_files(ctx_model_path: Path) -> list[tuple[str, Path]]:
    """Return validated non-embedded EPContext binary references from an ONNX model."""
    import onnx

    model = onnx.load(str(ctx_model_path), load_external_data=False)
    files: dict[str, Path] = {}
    for node in all_nodes(model.graph, onnx):
        if node.op_type != "EPContext":
            continue
        attributes = {attribute.name: onnx.helper.get_attribute_value(attribute) for attribute in node.attribute}
        location = attributes.get("ep_cache_context")
        # the EPContext schema defaults embed_mode to 1 (ep_cache_context holds the binary, not a path)
        if not location or attributes.get("embed_mode", 1):
            continue
        if isinstance(location, bytes):
            location = location.decode("utf-8")
        safe_location = safe_relative_location(location)
        source = resolve_source_within_directory(ctx_model_path.parent, safe_location, ctx_model_path)
        add_asset_entry(files, safe_location, source)
    return list(files.items())


def all_nodes(graph, onnx):
    for node in graph.node:
        yield node
        for attribute in node.attribute:
            if attribute.type == onnx.AttributeProto.GRAPH:
                yield from all_nodes(attribute.g, onnx)
            elif attribute.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attribute.graphs:
                    yield from all_nodes(subgraph, onnx)


def read_compat(ctx_model_path: Path, ep_name: str) -> str:
    import onnxruntime as ort

    # Prefer the public API; as of ORT 1.32 it is only bound in the pybind module (ORT's own tests import it from
    # there too), so fall back to it until `onnxruntime` re-exports the function.
    from onnxruntime.capi import _pybind_state as ort_pybind

    get_compat = getattr(ort, "get_compatibility_info_from_model", None) or getattr(
        ort_pybind, "get_compatibility_info_from_model", None
    )
    if not callable(get_compat):
        raise RuntimeError(
            "This ONNX Runtime build does not provide get_compatibility_info_from_model, which ORTModelPackage"
            " needs to record each variant's compatibility string."
        )
    # pylint cannot narrow getattr(..., None) through the callable() check above
    return get_compat(str(ctx_model_path), ep_name) or ""  # pylint: disable=not-callable


def add_shared_asset(model_path: Path, package, asset_dir: Path) -> str:
    # Keep the model filename and each external-data file's recorded relative location.
    entries: dict[str, Path] = {model_path.name: model_path}
    for location, src in external_data_files(model_path):
        add_asset_entry(entries, location, src)
    for rel, src in entries.items():
        link_or_copy(src, asset_dir / rel)
    # ORT owns hashing, URI generation, validation, and materialization at commit.
    # The staged source directory must remain alive until package.commit().
    return package.add_shared_asset(str(asset_dir))


def external_data_files(model_path: Path) -> list[tuple[str, Path]]:
    """Return (recorded_relative_location, resolved_source_path) for each external-data file."""
    import onnx

    model = onnx.load(str(model_path), load_external_data=False)
    from onnx import external_data_helper

    seen: set[str] = set()
    files: list[tuple[str, Path]] = []
    for tensor in external_data_helper._get_all_tensors(model):  # pylint: disable=W0212
        if not external_data_helper.uses_external_data(tensor):
            continue
        location = external_data_helper.ExternalDataInfo(tensor).location
        if location in seen:
            continue
        seen.add(location)
        safe_location = safe_relative_location(location)
        src = resolve_source_within_directory(model_path.parent, safe_location, model_path)
        files.append((safe_location, src))
    return files


def safe_relative_location(location: str) -> str:
    """Validate an ONNX-recorded path using both POSIX and Windows path rules."""
    if not isinstance(location, str):
        raise ValueError(f"External-data or EPContext location must be a string, got {type(location).__name__}.")
    normalized = location.replace("\\", "/")
    posix_path = PurePosixPath(normalized)
    windows_path = PureWindowsPath(location)
    is_empty_or_invalid = not normalized or "\x00" in normalized
    is_rooted = posix_path.is_absolute() or windows_path.is_absolute() or bool(windows_path.drive)
    escapes_root = ".." in posix_path.parts or ".." in windows_path.parts
    if is_empty_or_invalid or is_rooted or escapes_root:
        raise ValueError(f"External-data or EPContext location must be a safe relative path: {location!r}.")
    return posix_path.as_posix()


def resolve_source_within_directory(directory: Path, location: str, model_path: Path) -> Path:
    root = directory.resolve()
    source = (root / location).resolve()
    if not source.is_relative_to(root):
        raise ValueError(f"Referenced file {location!r} resolves outside the model directory {root}.")
    if not source.is_file():
        raise FileNotFoundError(f"Referenced file {location!r} for {model_path} not found: {source}")
    return source


def add_asset_entry(entries: dict[str, Path], location: str, src: Path) -> None:
    """Add {location: src} to entries, rejecting distinct files that collide on the same location."""
    existing = entries.get(location)
    if existing is not None and existing.resolve() != src.resolve():
        raise ValueError(f"Two distinct files map to the same package location '{location}': {existing}, {src}")
    entries[location] = src


def link_or_copy(src: Path, dest: Path) -> None:
    """Hard-link src to dest to avoid duplicating large weights, falling back to a copy across volumes."""
    if src.resolve() == dest.resolve():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dest)
    except OSError:
        shutil.copy2(str(src), str(dest))


def copy_preserving_location(src: Path, dest: Path) -> None:
    if src.resolve() == dest.resolve():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(src), str(dest))
