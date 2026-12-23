# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
# pylint: disable=protected-access,redefined-outer-name
import json
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from olive.passes.onnx import model_package_utils
from olive.passes.onnx.model_package import ORTModelPackage
from olive.passes.onnx.model_package_editor import ORTModelPackageEditor, VariantSource
from test.passes.onnx.ort_model_package_test_utils import (
    CPU_EP,
    WEIGHTS_OPTION,
    build_package,
    make_runnable_model,
    run_package,
)


@pytest.fixture
def native_model_package():
    import onnxruntime as ort

    if not hasattr(ort, "ModelPackage"):
        pytest.skip("Requires an ONNX Runtime build with ModelPackage Python bindings")
    try:
        ORTModelPackage._check_ort_version(ort.__version__)
    except RuntimeError:
        pytest.skip("Requires ONNX Runtime >= 1.32")
    return ort.ModelPackage


@pytest.fixture
def compat():
    with patch.object(model_package_utils, "read_compat", return_value="compat-new") as read_compat:
        yield read_compat


def _manifest_variants(package_root: Path, component: str = "m") -> dict:
    return json.loads((package_root / "manifest.json").read_text())["components"][component]["variants"]


def _source(tmp_path: Path, name: str, scale: float, **kwargs) -> VariantSource:
    model = make_runnable_model(tmp_path / "compiled" / name / "model_ctx.onnx", scale, sidecar="model_ctx_ep.bin")
    return VariantSource(model_path=model, variant_name=name, ep=CPU_EP, device="cpu", **kwargs)


# ─── ORTModelPackageEditor: inspection ───────────────────────────────────────


def test_info_lists_variants(tmp_path, native_model_package):
    asset = make_runnable_model(tmp_path / "src" / "orig.onnx", 1.0)
    package_root, uri = build_package(tmp_path, {"m.cpu_a": 2.0, "m.cpu_b": 3.0}, asset_model=asset)

    with ORTModelPackageEditor.open(package_root) as editor:
        info = editor.info()

    assert (info.name, info.version) == ("m", "1.0.0")
    assert [v.name for v in info.components["m"]] == ["m.cpu_a", "m.cpu_b"]
    variant = info.variant("m", "m.cpu_a")
    assert (variant.ep, variant.device, variant.model_file) == (CPU_EP, "cpu", "model_ctx.onnx")
    assert variant.compatibility_string == "compat-m.cpu_a"
    assert variant.ort_info["session_options"] == {WEIGHTS_OPTION: uri}


def test_open_raises_before_editing_when_model_package_lacks_required_methods(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path, {"m.cpu_a": 2.0})
    copy_root = tmp_path / "copy"

    with (
        patch("olive.passes.onnx.model_package_editor._REQUIRED_MODEL_PACKAGE_METHODS", ("commit", "missing_method")),
        pytest.raises(RuntimeError, match="missing_method"),
    ):
        ORTModelPackageEditor.open(package_root, output_path=copy_root)

    assert not copy_root.exists()


def test_open_raises_when_path_is_not_a_package(tmp_path, native_model_package):
    with pytest.raises(FileNotFoundError, match=r"no manifest\.json"):
        ORTModelPackageEditor.open(tmp_path)


# ─── ORTModelPackageEditor: upsert ───────────────────────────────────────────


def test_upsert_variant_adds_new_variant_when_name_is_new(tmp_path, native_model_package, compat):
    package_root, _ = build_package(tmp_path, {"m.cpu_a": 2.0})

    with ORTModelPackageEditor.open(package_root) as editor:
        editor.upsert_variant("m", _source(tmp_path, "m.cpu_b", 5.0, session_options={"k": "v"}))
        editor.commit()

    variant = _manifest_variants(package_root)["m.cpu_b"]
    assert variant["variant_directory"] == "m/m.cpu_b"
    assert variant["compatibility_string"] == "compat-new"
    assert variant["executor_info"]["ort"] == {"model_file": "model_ctx.onnx", "session_options": {"k": "v"}}
    assert (package_root / "m" / "m.cpu_b" / "model_ctx_ep.bin").is_file()
    compat.assert_called_once_with(package_root.resolve() / "m" / "m.cpu_b" / "model_ctx.onnx", CPU_EP)


@pytest.mark.parametrize("name", ["../../escaped", "a/b", "a\\b", "..", ""])
def test_upsert_variant_raises_without_creating_directory_when_variant_name_is_unsafe(
    tmp_path, native_model_package, compat, name
):
    package_root, _ = build_package(tmp_path / "pkg", {"m.cpu_a": 2.0})
    source = _source(tmp_path, "m.cpu_b", 5.0)
    entries_before = sorted(tmp_path.rglob("*"))

    with (
        ORTModelPackageEditor.open(package_root) as editor,
        pytest.raises(ValueError, match="single safe path component"),
    ):
        editor.upsert_variant("m", VariantSource(model_path=source.model_path, variant_name=name, ep=CPU_EP))

    assert sorted(tmp_path.rglob("*")) == entries_before


def test_upsert_variant_replaces_model_in_new_directory_when_variant_exists(tmp_path, native_model_package, compat):
    package_root, _ = build_package(tmp_path, {"m.cpu": 2.0}, session_options={"keep": "1"})
    assert run_package(package_root) == ("m.cpu", 4.0)

    with ORTModelPackageEditor.open(package_root) as editor:
        editor.upsert_variant("m", _source(tmp_path, "m.cpu", 5.0, session_options={"new": "2"}))
        editor.commit()

    variant = _manifest_variants(package_root)["m.cpu"]
    assert variant["variant_directory"] == "m/m.cpu.r2"
    assert variant["compatibility_string"] == "compat-new"
    # existing runtime options are kept and the new ones merged on top (set_variant alone would drop them)
    assert variant["executor_info"]["ort"]["session_options"] == {"keep": "1", "new": "2"}
    assert not (package_root / "m" / "m.cpu").exists()
    assert run_package(package_root) == ("m.cpu", 10.0)


def test_upsert_variant_keeps_other_body_fields_and_namespaces_when_replacing(tmp_path, native_model_package, compat):
    package_root, _ = build_package(tmp_path, {"m.cpu": 2.0})
    import onnxruntime as ort

    with ort.ModelPackage.open(str(package_root)) as package:
        body = json.loads(package.get_variant_json("m", "m.cpu"))
        body["additional_metadata"] = {"owner": "team"}
        executor_info = body.pop("executor_info")
        package.set_variant("m", "m.cpu", json.dumps(body))
        package.set_variant_executor_info_inline("m", "m.cpu", "ort", json.dumps(executor_info["ort"]))
        package.set_variant_executor_info_inline("m", "m.cpu", "other", json.dumps({"x": 1}))
        package.commit()

    with ORTModelPackageEditor.open(package_root) as editor:
        editor.upsert_variant("m", _source(tmp_path, "m.cpu", 5.0))
        editor.commit()

    variant = _manifest_variants(package_root)["m.cpu"]
    assert variant["additional_metadata"] == {"owner": "team"}
    assert variant["executor_info"]["other"] == {"x": 1}


def test_upsert_variant_keeps_files_referenced_by_other_namespaces_when_replacing(
    tmp_path, native_model_package, compat
):
    import onnxruntime as ort

    package_root, _ = build_package(tmp_path, {"m.cpu": 2.0})
    old_dir = package_root / "m" / "m.cpu"
    (old_dir / "genai_config.json").write_text("{}")
    (old_dir / "tokenizer").mkdir()
    (old_dir / "tokenizer" / "vocab.txt").write_text("a")
    (old_dir / "model_ctx_ep.bin").write_bytes(b"old-sidecar")
    with ort.ModelPackage.open(str(package_root)) as package:
        package.set_variant_executor_info_inline("m", "m.cpu", "genai", json.dumps({"config": "genai_config.json"}))
        package.commit()
    new_model = make_runnable_model(tmp_path / "compiled" / "new_ctx.onnx", 5.0)

    with ORTModelPackageEditor.open(package_root) as editor:
        editor.upsert_variant("m", VariantSource(model_path=new_model, variant_name="m.cpu", ep=CPU_EP))
        editor.commit()

    new_dir = package_root / "m" / "m.cpu.r2"
    assert _manifest_variants(package_root)["m.cpu"]["executor_info"]["genai"] == {"config": "genai_config.json"}
    assert (new_dir / "genai_config.json").is_file()
    assert (new_dir / "tokenizer" / "vocab.txt").read_text() == "a"
    # the replaced model and its sidecars are not carried over
    assert sorted(p.name for p in new_dir.iterdir()) == ["genai_config.json", "new_ctx.onnx", "tokenizer"]
    assert not old_dir.exists()
    assert run_package(package_root) == ("m.cpu", 10.0)


def test_upsert_variant_does_not_carry_over_other_variant_nested_in_replaced_directory(
    tmp_path, native_model_package, compat
):
    import onnxruntime as ort

    package_root, _ = build_package(tmp_path, {"m.a": 2.0, "m.b": 3.0})
    # move m.b inside m.a's directory
    shutil.copytree(package_root / "m" / "m.b", package_root / "m" / "m.a" / "nested_b")
    with ort.ModelPackage.open(str(package_root)) as package:
        body = json.loads(package.get_variant_json("m", "m.b"))
        body["variant_directory"] = "m/m.a/nested_b"
        package.set_variant("m", "m.b", json.dumps(body))
        package.commit()
        package.prune()
    assert not (package_root / "m" / "m.b").exists()
    (package_root / "m" / "m.a" / "extra.txt").write_text("x")

    with ORTModelPackageEditor.open(package_root) as editor:
        editor.upsert_variant("m", _source(tmp_path, "m.a", 5.0))
        editor.commit()

    new_dir = package_root / "m" / "m.a.r2"
    assert (new_dir / "extra.txt").is_file()
    assert not (new_dir / "nested_b").exists()
    assert (package_root / "m" / "m.a" / "nested_b" / "model_ctx.onnx").is_file()


def test_upsert_variant_removes_staged_directory_when_compat_read_fails(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path, {"m.cpu": 2.0})

    with ORTModelPackageEditor.open(package_root) as editor:
        with (
            patch.object(model_package_utils, "read_compat", side_effect=RuntimeError("no compat")),
            pytest.raises(RuntimeError, match="no compat"),
        ):
            editor.upsert_variant("m", _source(tmp_path, "m.cpu_b", 5.0))
        editor.commit()

    assert sorted(p.name for p in (package_root / "m").iterdir()) == ["m.cpu"]


def test_upsert_variant_points_to_new_shared_asset_and_removes_old_one(tmp_path, native_model_package, compat):
    old_asset = make_runnable_model(tmp_path / "old" / "orig.onnx", 1.0)
    new_asset = make_runnable_model(tmp_path / "new" / "orig.onnx", 7.0)
    package_root, old_uri = build_package(tmp_path, {"m.cpu": 2.0}, asset_model=old_asset)

    with ORTModelPackageEditor.open(package_root) as editor:
        new_uri = editor.add_shared_asset(new_asset)
        editor.upsert_variant("m", _source(tmp_path, "m.cpu", 5.0, shared_asset_uri=new_uri))
        editor.commit()

    assert new_uri != old_uri
    assert _manifest_variants(package_root)["m.cpu"]["executor_info"]["ort"]["session_options"] == {
        WEIGHTS_OPTION: new_uri
    }
    asset_dirs = [p.name for p in (package_root / "shared_assets").iterdir()]
    assert asset_dirs == [new_uri.replace(":", "-")]


def test_commit_succeeds_with_warning_when_removing_unused_shared_asset_fails(
    tmp_path, native_model_package, compat, caplog
):
    old_asset = make_runnable_model(tmp_path / "old" / "orig.onnx", 1.0)
    new_asset = make_runnable_model(tmp_path / "new" / "orig.onnx", 7.0)
    package_root, old_uri = build_package(tmp_path, {"m.cpu": 2.0}, asset_model=old_asset)

    with ORTModelPackageEditor.open(package_root) as editor:
        new_uri = editor.add_shared_asset(new_asset)
        editor.upsert_variant("m", _source(tmp_path, "m.cpu", 5.0, shared_asset_uri=new_uri))
        with (
            patch.object(ORTModelPackageEditor, "_remove_shared_assets", side_effect=OSError("locked")),
            caplog.at_level("WARNING"),
        ):
            editor.commit()

    # the edit is committed; only the cleanup of the asset nothing references any more failed
    assert _manifest_variants(package_root)["m.cpu"]["executor_info"]["ort"]["session_options"] == {
        WEIGHTS_OPTION: new_uri
    }
    assert f"could not remove unused shared assets ['{old_uri}']" in caplog.text


def test_add_shared_asset_returns_existing_uri_when_content_is_identical(tmp_path, native_model_package):
    asset = make_runnable_model(tmp_path / "src" / "orig.onnx", 1.0)
    package_root, uri = build_package(tmp_path, {"m.cpu": 2.0}, asset_model=asset)

    with ORTModelPackageEditor.open(package_root) as editor:
        assert editor.add_shared_asset(asset) == uri
        editor.commit()

    assert len(list((package_root / "shared_assets").iterdir())) == 1


# ─── ORTModelPackageEditor: remove ───────────────────────────────────────────


def test_remove_variant_deletes_directory_and_keeps_asset_still_referenced(tmp_path, native_model_package):
    asset = make_runnable_model(tmp_path / "src" / "orig.onnx", 1.0)
    package_root, uri = build_package(tmp_path, {"m.cpu_a": 2.0, "m.cpu_b": 3.0}, asset_model=asset)

    with ORTModelPackageEditor.open(package_root) as editor:
        editor.remove_variant("m", "m.cpu_a")
        editor.commit()

    assert set(_manifest_variants(package_root)) == {"m.cpu_b"}
    assert not (package_root / "m" / "m.cpu_a").exists()
    # m.cpu_b still reads its weights from the shared asset
    assert (package_root / "shared_assets" / uri.replace(":", "-")).is_dir()
    assert run_package(package_root) == ("m.cpu_b", 6.0)


# ─── ORTModelPackageEditor: transactions, copy mode ──────────────────────


def test_close_discards_staged_changes_when_not_committed(tmp_path, native_model_package, compat):
    package_root, _ = build_package(tmp_path, {"m.cpu": 2.0})
    manifest_before = (package_root / "manifest.json").read_text()

    with ORTModelPackageEditor.open(package_root) as editor:
        editor.upsert_variant("m", _source(tmp_path, "m.cpu", 5.0))

    assert (package_root / "manifest.json").read_text() == manifest_before
    assert sorted(p.name for p in (package_root / "m").iterdir()) == ["m.cpu"]
    assert run_package(package_root) == ("m.cpu", 4.0)


def test_commit_removes_staged_directory_and_keeps_package_loadable_when_commit_fails(
    tmp_path, native_model_package, compat
):
    package_root, _ = build_package(tmp_path, {"m.cpu": 2.0})

    with ORTModelPackageEditor.open(package_root) as editor:
        editor.upsert_variant("m", _source(tmp_path, "m.cpu", 5.0))
        # every call reaches the native package except commit, which fails like an I/O error would
        editor._package = MagicMock(wraps=editor._package)
        editor._package.commit.side_effect = RuntimeError("disk full")
        with pytest.raises(RuntimeError, match="disk full"):
            editor.commit()

    assert run_package(package_root) == ("m.cpu", 4.0)
    assert sorted(p.name for p in (package_root / "m").iterdir()) == ["m.cpu"]


def _external_component_package(root: Path) -> Path:
    package_root = root / "m.ortpackage"
    for variant, scale in (("v1", 2.0), ("v2", 3.0)):
        make_runnable_model(package_root / "m" / variant / "model_ctx.onnx", scale)
    variants = {
        v: {
            "variant_directory": v,
            "ep": CPU_EP,
            "device": "cpu",
            "executor_info": {"ort": {"model_file": "model_ctx.onnx"}},
        }
        for v in ("v1", "v2")
    }
    (package_root / "m" / "component.json").write_text(json.dumps({"variants": variants}))
    (package_root / "manifest.json").write_text(
        json.dumps({"schema_version": "1.0", "package_name": "m", "components": {"m": "m/component.json"}})
    )
    return package_root


class _CommitWritesThenFails:
    """Wrap an ORT ModelPackage so commit writes its files and then fails, like a failed manifest.json write."""

    def __init__(self, package):
        self._package = package

    def __getattr__(self, name):
        return getattr(self._package, name)

    def commit(self):
        self._package.commit()
        raise OSError("simulated manifest.json write failure")


def test_commit_failure_keeps_staged_dirs_referenced_by_external_component(tmp_path, native_model_package, compat):
    package_root = _external_component_package(tmp_path)

    with ORTModelPackageEditor.open(package_root) as editor:
        editor.upsert_variant("m", _source(tmp_path, "v1", 9.0))
        # ORT writes component.json before manifest.json, so a failing manifest write leaves component.json updated.
        # Simulated, since a read-only manifest.json does not stop the write on every platform.
        editor._package = _CommitWritesThenFails(editor._package)
        with pytest.raises(OSError, match="simulated"):
            editor.commit()

    component = json.loads((package_root / "m" / "component.json").read_text())
    assert (package_root / "m" / component["variants"]["v1"]["variant_directory"]).is_dir()


def test_open_with_output_path_edits_copy_and_leaves_source_untouched(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path, {"m.cpu_a": 2.0, "m.cpu_b": 3.0})
    manifest_before = (package_root / "manifest.json").read_text()
    copy_root = tmp_path / "edited" / "m.ortpackage"

    with ORTModelPackageEditor.open(package_root, output_path=copy_root) as editor:
        editor.remove_variant("m", "m.cpu_a")
        editor.commit()

    assert (package_root / "manifest.json").read_text() == manifest_before
    assert (package_root / "m" / "m.cpu_a").is_dir()
    assert set(_manifest_variants(copy_root)) == {"m.cpu_b"}
    assert not (copy_root / "m" / "m.cpu_a").exists()


def test_open_with_output_path_hard_links_model_files_and_copies_metadata(tmp_path, native_model_package, compat):
    package_root, _ = build_package(tmp_path, {"m.cpu_a": 2.0, "m.cpu_b": 3.0})
    source_files = {p.relative_to(package_root): p.read_bytes() for p in package_root.rglob("*") if p.is_file()}
    copy_root = tmp_path / "edited" / "m.ortpackage"

    with ORTModelPackageEditor.open(package_root, output_path=copy_root) as editor:
        model_file = Path("m") / "m.cpu_a" / "model_ctx.onnx"
        assert (copy_root / model_file).samefile(package_root / model_file)
        assert not (copy_root / "manifest.json").samefile(package_root / "manifest.json")
        editor.upsert_variant("m", _source(tmp_path, "m.cpu_a", 9.0))
        editor.remove_variant("m", "m.cpu_b")
        editor.commit()

    # replacing and removing variants in the copy leaves every file of the source package as it was
    assert {p.relative_to(package_root): p.read_bytes() for p in package_root.rglob("*") if p.is_file()} == (
        source_files
    )


def test_open_with_output_path_removes_copy_when_edit_fails(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path, {"m.cpu": 2.0})
    copy_root = tmp_path / "edited"

    def edit():
        with ORTModelPackageEditor.open(package_root, output_path=copy_root) as editor:
            editor.remove_variant("m", "m.cpu")
            raise RuntimeError("edit failed")

    with pytest.raises(RuntimeError, match="edit failed"):
        edit()
    assert not copy_root.exists()


@pytest.mark.parametrize("relative", [".", "m"])
def test_open_raises_when_output_path_overlaps_package(tmp_path, native_model_package, relative):
    package_root, _ = build_package(tmp_path, {"m.cpu": 2.0})

    with pytest.raises(ValueError, match="must not overlap"):
        ORTModelPackageEditor.open(package_root, output_path=package_root / relative)


def test_remove_variant_succeeds_when_its_directory_is_missing(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path, {"m.cpu_a": 2.0, "m.cpu_b": 3.0})
    manifest = json.loads((package_root / "manifest.json").read_text())
    # an implicit variant_directory that does not exist on disk is resolved by ORT as None
    manifest["components"]["m"]["variants"]["m.cpu_c"] = {"ep": CPU_EP, "device": "cpu"}
    (package_root / "manifest.json").write_text(json.dumps(manifest))

    with ORTModelPackageEditor.open(package_root) as editor:
        assert editor.info().variant("m", "m.cpu_c").directory is None
        editor.remove_variant("m", "m.cpu_c")
        editor.commit()
    assert set(_manifest_variants(package_root)) == {"m.cpu_a", "m.cpu_b"}


def test_upsert_variant_points_context_file_option_to_new_model_when_file_name_changes(
    tmp_path, native_model_package, compat
):
    package_root, _ = build_package(
        tmp_path, {"m.cpu": 2.0}, session_options={"ep.context_file_path": "model_ctx.onnx"}
    )
    new_model = make_runnable_model(tmp_path / "compiled" / "new_ctx.onnx", 5.0)

    with ORTModelPackageEditor.open(package_root) as editor:
        editor.upsert_variant("m", VariantSource(model_path=new_model, variant_name="m.cpu", ep=CPU_EP))
        editor.commit()

    ort_info = _manifest_variants(package_root)["m.cpu"]["executor_info"]["ort"]
    assert ort_info["model_file"] == "new_ctx.onnx"
    assert ort_info["session_options"] == {"ep.context_file_path": "new_ctx.onnx"}


def test_upsert_variant_skips_directory_of_declared_variant_without_directory(tmp_path, native_model_package, compat):
    package_root = _external_component_package(tmp_path)
    component_file = package_root / "m" / "component.json"
    component = json.loads(component_file.read_text())
    # declared without variant_directory, so it resolves to m/v1.r2, which does not exist yet
    component["variants"]["v1.r2"] = {"ep": CPU_EP, "device": "cpu"}
    component_file.write_text(json.dumps(component))

    with ORTModelPackageEditor.open(package_root) as editor:
        editor.upsert_variant("m", _source(tmp_path, "v1", 9.0))
        editor.commit()

    assert json.loads(component_file.read_text())["variants"]["v1"]["variant_directory"] == "v1.r3"


def test_upsert_variant_drops_provider_options_when_ep_changes(tmp_path, native_model_package, compat):
    package_root, _ = build_package(tmp_path, {"m.cpu": 2.0}, provider_options={"cpu_only": "1"})

    model = make_runnable_model(tmp_path / "compiled" / "model_ctx.onnx", 5.0)
    with ORTModelPackageEditor.open(package_root) as editor:
        editor.upsert_variant(
            "m",
            VariantSource(
                model_path=model,
                variant_name="m.cpu",
                ep="OtherExecutionProvider",
                provider_options={"device_type": "NPU"},
            ),
        )
        editor.commit()

    ort_info = _manifest_variants(package_root)["m.cpu"]["executor_info"]["ort"]
    assert ort_info["provider_options"] == {"device_type": "NPU"}


def test_commit_removes_added_shared_asset_when_no_variant_references_it(tmp_path, native_model_package):
    asset = make_runnable_model(tmp_path / "src" / "orig.onnx", 7.0)
    package_root, _ = build_package(tmp_path, {"m.cpu": 2.0})

    with ORTModelPackageEditor.open(package_root) as editor:
        uri = editor.add_shared_asset(asset)
        editor.commit()

    assert not (package_root / "shared_assets" / uri.replace(":", "-")).exists()
    assert not list((package_root / "shared_assets").glob("*"))
    assert not list(package_root.glob(".olive-asset-staging-*"))


def test_open_removes_partial_copy_when_copy_fails(tmp_path, native_model_package):
    package_root, _ = build_package(tmp_path, {"m.cpu": 2.0})
    copy_root = tmp_path / "copy"

    def partial_copytree(src, dst, **kwargs):
        Path(dst).mkdir()
        (Path(dst) / "manifest.json").write_text("{}")
        raise OSError("disk full")

    with patch("shutil.copytree", side_effect=partial_copytree), pytest.raises(OSError, match="disk full"):
        ORTModelPackageEditor.open(package_root, output_path=copy_root)
    assert not copy_root.exists()


def test_remove_variant_keeps_asset_referenced_from_external_executor_info(tmp_path, native_model_package):
    asset = make_runnable_model(tmp_path / "src" / "orig.onnx", 1.0)
    package_root, uri = build_package(tmp_path, {"m.cpu_a": 2.0, "m.cpu_b": 3.0}, asset_model=asset)
    manifest = json.loads((package_root / "manifest.json").read_text())
    variant = manifest["components"]["m"]["variants"]["m.cpu_a"]
    (package_root / "m" / "m.cpu_a" / "ort.json").write_text(json.dumps(variant["executor_info"]["ort"]))
    variant["executor_info"]["ort"] = "ort.json"
    (package_root / "manifest.json").write_text(json.dumps(manifest))

    with ORTModelPackageEditor.open(package_root) as editor:
        editor.remove_variant("m", "m.cpu_b")
        editor.commit()

    assert (package_root / "shared_assets" / uri.replace(":", "-")).is_dir()
    assert run_package(package_root) == ("m.cpu_a", 4.0)
