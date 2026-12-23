# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Editor for existing ONNX Runtime model packages (``.ortpackage``), used by the ``ORTModelPackage`` pass.

It adds, replaces and removes variants.

File staging (EPContext sidecars, shared weight assets, compatibility strings) uses the helpers in
``model_package_utils`` that the pass uses too. The editor wraps ``onnxruntime.ModelPackage`` (ORT 1.32) and adds what its mutation API leaves to the caller:

* ``set_variant`` replaces the whole variant body; the editor carries over its other fields and every
  ``executor_info`` namespace.
* Replacement files go into a new ``<variant>.r<N>`` directory, so the live variant is never overwritten before the
  commit switches to it.
* ``commit(dest)`` does not copy variant directories, so copy mode copies the package first and edits the copy.
* ``remove_shared_asset`` deletes files immediately, so assets are only removed after a successful commit and only
  when nothing in the package references them.
"""

import json
import logging
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Optional, Union

from olive.common.utils import hardlink_copy_file
from olive.passes.onnx import model_package_utils

logger = logging.getLogger(__name__)

DEFAULT_EXECUTOR_NAMESPACE = "ort"
DEFAULT_EXTERNAL_INITIALIZERS_OPTION = "session.model_external_initializers_file_folder_path"
CONTEXT_FILE_PATH_OPTION = "ep.context_file_path"
ASSET_STAGING_PREFIX = ".olive-asset-staging-"

_SHARED_ASSET_URI_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")
# ModelPackage methods the editor calls; checked on open so a build without them fails before any edit
_REQUIRED_MODEL_PACKAGE_METHODS = (
    "add_shared_asset",
    "close",
    "commit",
    "get_component_json",
    "get_info",
    "get_variant_json",
    "open",
    "prune",
    "remove_shared_asset",
    "remove_variant",
    "set_variant",
)


def _link_or_copy_package_file(src: str, dst: str) -> str:
    """Copy a package file for an edit, hard-linking it when the edit cannot change it.

    The edit only reads or deletes model, weight and EPContext files: replacements go into new directories, so a
    hard link (which shares contents with the source package) is safe and avoids copying gigabytes of weights. JSON
    metadata (manifest, component and executor_info files) is rewritten at commit, so it gets its own copy.
    """
    if Path(src).suffix.lower() == ".json":
        return shutil.copy2(src, dst)
    hardlink_copy_file(src, dst)
    return dst


@dataclass(frozen=True)
class VariantInfo:
    """A variant (platform cache) of a package component, as recorded in the manifest."""

    name: str
    component: str
    # None when ORT cannot resolve the variant directory (it is declared implicitly and missing on disk)
    directory: Optional[Path]
    ep: Optional[str]
    device: Optional[str]
    compatibility_string: Optional[str]
    executor_info: Mapping[str, Any]

    @property
    def ort_info(self) -> Mapping[str, Any]:
        payload = self.executor_info.get(DEFAULT_EXECUTOR_NAMESPACE)
        return payload if isinstance(payload, Mapping) else {}

    @property
    def model_file(self) -> Optional[str]:
        return self.ort_info.get("model_file")


@dataclass(frozen=True)
class PackageInfo:
    root: Path
    name: Optional[str]
    version: Optional[str]
    components: Mapping[str, tuple[VariantInfo, ...]]

    def variant(self, component: str, variant_name: str) -> Optional[VariantInfo]:
        return next((v for v in self.components.get(component, ()) if v.name == variant_name), None)


@dataclass(frozen=True)
class VariantSource:
    """A compiled EPContext model to add to, or replace in, a package."""

    model_path: Path
    variant_name: str
    ep: str
    device: Optional[str] = None
    session_options: Mapping[str, str] = field(default_factory=dict)
    provider_options: Mapping[str, str] = field(default_factory=dict)
    shared_asset_uri: Optional[str] = None
    external_initializers_option: str = DEFAULT_EXTERNAL_INITIALIZERS_OPTION


class ORTModelPackageEditor:
    """Edit an existing ONNX Runtime model package in a single transaction.

    Edits are staged until :meth:`commit`, which writes them once. Closing without committing discards them::

        with ORTModelPackageEditor.open("my-model.ortpackage") as editor:
            editor.remove_variant("my-model", "my-model.npu_643E")
            editor.commit()
    """

    def __init__(self, package: Any, root: Path, created_copy: bool):
        # use ORTModelPackageEditor.open()
        self._package = package
        self._root = root
        self._created_copy = created_copy
        self._staged_dirs: list[Path] = []
        self._asset_staging: Optional[Path] = None
        self._committed = False
        # assets that may be removed at commit: those referenced now, and those this edit adds
        self._initial_assets = self._asset_uris()
        self._initial_references = self._referenced_asset_uris()

    @classmethod
    def open(
        cls,
        package_root: Union[str, Path],
        *,
        output_path: Optional[Union[str, Path]] = None,
    ) -> "ORTModelPackageEditor":
        """Open a package for editing.

        :param package_root: The ``.ortpackage`` directory.
        :param output_path: If set, the package is copied here and the copy is edited; ``package_root`` is never
            modified. Must not exist or be empty.
        """
        import onnxruntime as ort

        missing = [name for name in _REQUIRED_MODEL_PACKAGE_METHODS if not hasattr(ort.ModelPackage, name)]
        if missing:
            raise RuntimeError(
                f"This ONNX Runtime build ({ort.__version__}) lacks the ModelPackage methods {missing} needed to edit"
                " a package."
            )
        source_root = Path(package_root).resolve()
        if not (source_root / "manifest.json").is_file():
            raise FileNotFoundError(f"Not an ONNX Runtime model package (no manifest.json): {source_root}")

        root = source_root
        if output_path is not None:
            root = Path(output_path).resolve()
            if root.is_relative_to(source_root) or source_root.is_relative_to(root):
                raise ValueError(f"output_path {root} must not overlap the package directory {source_root}.")
            if root.exists() and any(root.iterdir()):
                raise FileExistsError(f"output_path {root} already exists and is not empty.")

        package = None
        try:
            if root != source_root:
                # commit(dest) does not copy variant directories, so copy the whole package and edit the copy
                shutil.copytree(
                    source_root,
                    root,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(f"{ASSET_STAGING_PREFIX}*"),
                    copy_function=_link_or_copy_package_file,
                )
            package = ort.ModelPackage.open(str(root))
            return cls(package, root, created_copy=root != source_root)
        except BaseException:
            if package is not None:
                package.close()
            if root != source_root:
                shutil.rmtree(root, ignore_errors=True)
            raise

    @property
    def root(self) -> Path:
        return self._root

    def __enter__(self) -> "ORTModelPackageEditor":
        return self

    def __exit__(
        self, exc_type: Optional[type[BaseException]], exc: Optional[BaseException], tb: Optional[TracebackType]
    ) -> None:
        self.close(discard_copy=exc_type is not None)

    def close(self, discard_copy: bool = False) -> None:
        """Release the package and discard uncommitted edits.

        :param discard_copy: In copy mode, also delete the copy if nothing was committed to it.
        """
        if self._package is None:
            return
        for directory in self._staged_dirs:
            shutil.rmtree(directory, ignore_errors=True)
        self._remove_asset_staging()
        self._package.close()
        self._package = None
        if discard_copy and self._created_copy and not self._committed:
            shutil.rmtree(self._root, ignore_errors=True)

    # ── inspection ──

    def info(self) -> PackageInfo:
        """Return the package as currently staged (including uncommitted edits)."""
        raw = self._package.get_info()
        components = {
            component["name"]: tuple(self._variant_info(component["name"], v) for v in component["variants"])
            for component in raw["components"]
        }
        return PackageInfo(
            root=self._root,
            name=raw.get("package_name"),
            version=raw.get("package_version"),
            components=components,
        )

    @staticmethod
    def _variant_info(component: str, raw_variant: Mapping[str, Any]) -> VariantInfo:
        directory = raw_variant.get("variant_directory")
        return VariantInfo(
            name=raw_variant["name"],
            component=component,
            directory=Path(directory) if directory else None,
            ep=raw_variant.get("ep"),
            device=raw_variant.get("device"),
            compatibility_string=raw_variant.get("compatibility_string"),
            # ORT returns each namespace as JSON text, already read from its file if it is stored externally
            executor_info={ns: json.loads(text) for ns, text in raw_variant["executor_info"].items()},
        )

    # ── edits ──

    def add_shared_asset(self, model_path: Union[str, Path]) -> str:
        """Stage an ONNX model and its external-data files as a shared asset; return its ``sha256:`` URI.

        Identical content yields the URI of the asset already in the package. The asset is only kept if a variant
        references it when the edit is committed.
        """
        model_path = Path(model_path)
        if self._asset_staging is None:
            # stage on the package's volume so weights are hard-linked rather than copied
            self._asset_staging = Path(tempfile.mkdtemp(prefix=ASSET_STAGING_PREFIX, dir=self._root))
        return model_package_utils.add_shared_asset(
            model_path, self._package, Path(tempfile.mkdtemp(dir=self._asset_staging))
        )

    def upsert_variant(self, component: str, source: VariantSource) -> None:
        """Add a variant, or replace the variant with the same name.

        A replaced variant keeps its other manifest fields, its other executor_info namespaces, its session options
        and, if the EP is unchanged, its provider options; the options in ``source`` are merged on top. The
        compatibility string is always read from the new model. The files of its old directory, except the old model
        and its sidecars, are carried over to the new directory, so paths the kept namespaces hold stay valid.
        """
        # the name becomes a directory inside the package, so it must not escape it
        model_package_utils.require_single_path_component(source.variant_name, "Variant name")
        model_path = Path(source.model_path)
        info = self.info()
        existing = info.variant(component, source.variant_name)

        # Copy into a new directory, so the live variant's files stay untouched until the commit switches over.
        variant_dir = self._new_variant_dir(info, component, source.variant_name)
        try:
            model_package_utils.copy_variant(model_path, variant_dir / model_path.name)
            if existing is not None:
                self._carry_over_variant_files(info, existing, variant_dir)
            compatibility_string = model_package_utils.read_compat(variant_dir / model_path.name, source.ep)
        except BaseException:
            shutil.rmtree(variant_dir, ignore_errors=True)
            raise
        self._staged_dirs.append(variant_dir)

        old_ort_info = dict(existing.ort_info) if existing else {}
        old_provider_options = old_ort_info.pop("provider_options", {})
        if existing is not None and existing.ep != source.ep:
            old_provider_options = {}  # provider options are EP-specific
        session_options = {
            **old_ort_info.get("session_options", {}),
            **model_package_utils.normalize_string_options(source.session_options, "session_options"),
        }
        # an inherited context file option that named the replaced model would point at a file prune deletes
        if (
            existing is not None
            and session_options.get(CONTEXT_FILE_PATH_OPTION) == old_ort_info.get("model_file")
            and CONTEXT_FILE_PATH_OPTION not in source.session_options
        ):
            session_options[CONTEXT_FILE_PATH_OPTION] = model_path.name
        if source.shared_asset_uri:
            session_options[source.external_initializers_option] = source.shared_asset_uri
        provider_options = {
            **old_provider_options,
            **model_package_utils.normalize_string_options(source.provider_options, "provider_options"),
        }
        ort_info = {**old_ort_info, "model_file": model_path.name}
        if session_options:
            ort_info["session_options"] = session_options
        if provider_options:
            ort_info["provider_options"] = provider_options

        body = json.loads(self._package.get_variant_json(component, existing.name)) if existing else {}
        # set_variant replaces the whole variant, so the body carries every executor_info namespace (inline)
        body["executor_info"] = {**(existing.executor_info if existing else {}), DEFAULT_EXECUTOR_NAMESPACE: ort_info}
        body["variant_directory"] = variant_dir.relative_to(self._component_dir(component)).as_posix()
        body["ep"] = source.ep
        body["device"] = source.device or body.get("device")
        body["compatibility_string"] = compatibility_string
        for key in ("device", "compatibility_string"):
            if not body[key]:
                del body[key]
        self._package.set_variant(component, source.variant_name, json.dumps(body))

    def remove_variant(self, component: str, variant_name: str) -> None:
        """Remove a variant. Its directory is deleted on commit."""
        self._package.remove_variant(component, variant_name)

    def commit(self) -> None:
        """Write the staged edits, then delete the variant directories and shared assets they left unused."""
        try:
            self._package.commit()
        except BaseException:
            # close() deletes the staged directories, except those ORT already wrote into a component file on disk
            in_use = self._committed_variant_dirs()
            self._staged_dirs = [d for d in self._staged_dirs if d not in in_use]
            raise
        self._staged_dirs.clear()
        self._committed = True
        self._remove_asset_staging()
        # prune deletes the directories of replaced and removed variants unless a live variant still uses them
        self._package.prune()

        # Only remove assets this edit made unused or added without using; older unused assets are left alone.
        referenced = self._referenced_asset_uris()
        current = self._asset_uris()
        unused = sorted(((self._initial_references | (current - self._initial_assets)) - referenced) & current)
        try:
            self._remove_shared_assets(unused)
        except Exception:
            # the edit is committed and nothing references these assets; failing now would report a failed edit
            logger.warning(
                "Committed %s, but could not remove unused shared assets %s.", self._root, unused, exc_info=True
            )
            return
        logger.info("Committed %s; removed shared assets: %s", self._root, unused)

    # ── internals ──

    def _asset_uris(self) -> frozenset[str]:
        return frozenset(asset["uri"] for asset in self._package.get_info()["shared_assets"])

    def _referenced_asset_uris(self) -> frozenset[str]:
        """Return every ``sha256:`` URI that appears in the manifest, a component or a variant's executor_info."""
        texts = [(self._root / "manifest.json").read_text(encoding="utf-8")]
        for component in self._package.get_info()["components"]:
            texts.append(self._package.get_component_json(component["name"]))
            texts.extend(text for v in component["variants"] for text in v["executor_info"].values())
        return frozenset(uri for text in texts for uri in _SHARED_ASSET_URI_PATTERN.findall(text))

    def _remove_shared_assets(self, uris: list[str]) -> None:
        # remove_shared_asset deletes the files immediately, so it only runs after the manifest commit succeeded
        for uri in uris:
            self._package.remove_shared_asset(uri)
        if uris:
            self._package.commit()

    def _committed_variant_dirs(self) -> set[Path]:
        """Variant directories referenced by the package on disk (all staged ones if it cannot be read)."""
        import onnxruntime as ort

        try:
            with ort.ModelPackage.open(str(self._root)) as package:
                components = package.get_info()["components"]
        except Exception:
            logger.warning("Cannot read %s after a failed commit; keeping staged variant directories.", self._root)
            return set(self._staged_dirs)
        return {
            Path(variant["variant_directory"]).resolve()
            for component in components
            for variant in component["variants"]
            if variant.get("variant_directory")
        }

    def _component_dir(self, component: str) -> Path:
        """Directory that the component's variant_directory values are relative to."""
        manifest = json.loads((self._root / "manifest.json").read_text(encoding="utf-8"))
        location = manifest.get("components", {}).get(component)
        if not isinstance(location, str):
            return self._root  # inline component
        path = (self._root / model_package_utils.safe_relative_location(location)).resolve()
        return path if path.is_dir() else path.parent

    def _carry_over_variant_files(self, info: PackageInfo, existing: VariantInfo, variant_dir: Path) -> None:
        """Hard-link the replaced variant's other files into its new directory.

        Other executor_info namespaces and extra ``ort`` keys reference files relative to the variant directory, which
        now moves to ``variant_dir``; the old directory is deleted by ``prune()`` at commit. The old model and its
        sidecars are not carried over, and files the new model already provides are kept.
        """
        old_dir = existing.directory.resolve() if existing.directory else None
        if old_dir is None or not old_dir.is_dir():
            return
        # directories nested in the old one that are not part of it: other variants, the new directory, asset staging
        nested = [
            v.directory.resolve()
            for variants in info.components.values()
            for v in variants
            if v is not existing and v.directory
        ]
        nested += [variant_dir.resolve()] + ([self._asset_staging.resolve()] if self._asset_staging else [])
        nested = [d for d in nested if d != old_dir and d.is_relative_to(old_dir)]
        old_model_files = self._variant_model_files(old_dir, existing.model_file)
        for src in sorted(old_dir.rglob("*")):
            if not src.is_file() or src.resolve() in old_model_files:
                continue
            if any(src.is_relative_to(d) for d in nested):
                continue
            dest = variant_dir / src.relative_to(old_dir)
            if not dest.exists():
                model_package_utils.link_or_copy(src, dest)

    @staticmethod
    def _variant_model_files(variant_dir: Path, model_file: Optional[str]) -> set[Path]:
        """Return the resolved paths of a variant's ONNX model and its EPContext and external-data sidecars."""
        if not model_file:
            return set()
        model_path = (variant_dir / model_file).resolve()
        files = {model_path, *(p.resolve() for p in variant_dir.glob(f"{model_path.stem}*.bin"))}
        if model_path.is_file():
            try:
                files.update(
                    src.resolve() for _, src in model_package_utils.compiled_context_auxiliary_files(model_path)
                )
            except Exception:
                logger.warning("Cannot read the sidecars of %s; carrying over every other file.", model_path)
        return files

    def _new_variant_dir(self, info: PackageInfo, component: str, variant_name: str) -> Path:
        """Create an unused directory for the variant, next to the component's other variants."""
        existing = info.variant(component, variant_name)
        known = [v.directory for v in [existing, *info.components[component]] if v is not None and v.directory]
        if known:
            parent = known[0].parent
        else:
            component_dir = self._component_dir(component)
            parent = component_dir / component if component_dir == self._root else component_dir
        # a variant without an explicit directory resolves to <parent>/<its name>, even if that does not exist yet
        other_names = {v.name for v in info.components[component] if v.name != variant_name}
        candidate, generation = parent / variant_name, 2
        while candidate.exists() or candidate.name in other_names:
            candidate, generation = parent / f"{variant_name}.r{generation}", generation + 1
        candidate.mkdir(parents=True)
        return candidate.resolve()

    def _remove_asset_staging(self) -> None:
        if self._asset_staging is not None:
            shutil.rmtree(self._asset_staging, ignore_errors=True)
            self._asset_staging = None
