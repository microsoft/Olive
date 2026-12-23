# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
from unittest.mock import MagicMock, patch

import pytest

from olive.systems.docker.docker_system import DockerSystem
from olive.systems.system_config import DockerTargetUserConfig
from test.utils import ONNX_MODEL_PATH

# pylint: disable=attribute-defined-outside-init,protected-access


class TestDockerSystem:
    @staticmethod
    def get_default_docker_config():
        """Get default Docker configuration for tests."""
        return DockerTargetUserConfig(
            dockerfile="Dockerfile",
            build_context_path="build_context",
            image_name="test-image:latest",
            work_dir="/olive-ws",
        )

    @patch("olive.systems.docker.docker_system.docker.from_env")
    def test__init_image_exist(self, mock_from_env):
        # setup
        mock_docker_client = MagicMock()
        mock_from_env.return_value = mock_docker_client
        mock_image = MagicMock()
        mock_docker_client.images.get.return_value = mock_image
        docker_config = self.get_default_docker_config()

        # execute
        docker_system = DockerSystem(
            image_name=docker_config.image_name,
            build_context_path=docker_config.build_context_path,
            dockerfile=docker_config.dockerfile,
            work_dir=docker_config.work_dir,
            build_args=docker_config.build_args,
            run_params=docker_config.run_params,
            clean_image=docker_config.clean_image,
        )

        # assert
        assert docker_system.image == mock_image
        mock_docker_client.images.get.assert_called_once_with(docker_config.image_name)

    @patch("olive.systems.docker.docker_system.docker.from_env")
    def test__init_image_dockerfile_build(self, mock_from_env):
        # setup
        import docker

        mock_docker_client = MagicMock()
        mock_from_env.return_value = mock_docker_client
        docker_config = self.get_default_docker_config()
        mock_docker_client.images.get.side_effect = [docker.errors.ImageNotFound("msg"), MagicMock()]
        mock_docker_client.api.build.return_value = [{"stream": "Successfully built\n"}]

        # execute
        DockerSystem(
            image_name=docker_config.image_name,
            build_context_path=docker_config.build_context_path,
            dockerfile=docker_config.dockerfile,
            work_dir=docker_config.work_dir,
            build_args=docker_config.build_args,
            run_params=docker_config.run_params,
            clean_image=docker_config.clean_image,
        )

        # assert
        mock_docker_client.api.build.assert_called_once()

    @patch("olive.systems.docker.docker_system.docker.from_env")
    @patch("olive.systems.docker.docker_system.tempfile.TemporaryDirectory")
    @patch("olive.systems.docker.docker_system.find_all_resources")
    def test_run_workflow(self, mock_find_resources, mock_tempdir, mock_from_env, tmp_path):
        """Test running a workflow in Docker container."""
        # Setup mocks
        mock_docker_client = MagicMock()
        mock_from_env.return_value = mock_docker_client
        mock_tempdir.return_value.__enter__.return_value = str(tmp_path)
        mock_find_resources.return_value = {}

        # Mock Docker image
        mock_image = MagicMock()
        mock_docker_client.images.get.return_value = mock_image

        # Mock container run
        mock_container = MagicMock()
        mock_container.logs.return_value = iter([b"[Docker] Running workflow\n"])
        mock_container.wait.return_value = {"StatusCode": 0}
        mock_docker_client.containers.run.return_value = mock_container

        # Create test config
        from olive.workflows.run.config import RunConfig

        run_config_dict = {
            "input_model": {"type": "ONNXModel", "config": {"model_path": str(ONNX_MODEL_PATH)}},
            "systems": {
                "docker_system": {
                    "type": "Docker",
                    "config": {
                        "dockerfile": "Dockerfile",
                        "build_context_path": "build_context",
                        "image_name": "test-image:latest",
                        "work_dir": "/olive-ws",
                    },
                },
                "local_system": {"type": "LocalSystem", "config": {}},
            },
            "engine": {"host": "docker_system", "target": "local_system", "output_dir": str(tmp_path / "output")},
        }

        run_config = RunConfig(**run_config_dict)

        # Create DockerSystem
        docker_config = self.get_default_docker_config()
        docker_system = DockerSystem(
            image_name=docker_config.image_name,
            build_context_path=docker_config.build_context_path,
            dockerfile=docker_config.dockerfile,
            work_dir=docker_config.work_dir,
            clean_image=False,
        )

        # Run workflow
        docker_system.run_workflow(run_config)

        # Verify container was run
        mock_docker_client.containers.run.assert_called_once()

        # Verify command includes workflow runner
        command = mock_docker_client.containers.run.call_args[1]["command"]
        assert "workflow_runner.py" in command
        assert "--config" in command

        # Verify cleanup
        mock_container.remove.assert_called_once()

    @patch("olive.systems.docker.docker_system.docker.from_env")
    @patch("olive.systems.docker.docker_system.tempfile.TemporaryDirectory")
    @patch("olive.systems.docker.docker_system.find_all_resources")
    def test_run_workflow_container_error(self, mock_find_resources, mock_tempdir, mock_from_env, tmp_path):
        """Test workflow run with container error."""
        # Setup mocks
        mock_docker_client = MagicMock()
        mock_from_env.return_value = mock_docker_client
        mock_tempdir.return_value.__enter__.return_value = str(tmp_path)
        mock_find_resources.return_value = {}

        # Mock Docker image
        mock_image = MagicMock()
        mock_docker_client.images.get.return_value = mock_image

        # Mock container with error
        mock_container = MagicMock()
        mock_container.logs.return_value = iter([b"[Docker] Error occurred\n"])
        mock_container.wait.return_value = {"StatusCode": 1}  # Non-zero exit code
        mock_container.remove = MagicMock()

        mock_docker_client.containers.run.return_value = mock_container

        # Create test config
        from olive.workflows.run.config import RunConfig

        run_config_dict = {
            "input_model": {"type": "ONNXModel", "config": {"model_path": str(ONNX_MODEL_PATH)}},
            "systems": {
                "docker_system": {
                    "type": "Docker",
                    "config": {
                        "dockerfile": "Dockerfile",
                        "build_context_path": "build_context",
                        "image_name": "test-image:latest",
                        "work_dir": "/olive-ws",
                    },
                },
                "local_system": {"type": "LocalSystem", "config": {}},
            },
            "engine": {"host": "docker_system", "target": "local_system", "output_dir": str(tmp_path / "output")},
        }

        run_config = RunConfig(**run_config_dict)

        # Create DockerSystem
        docker_config = self.get_default_docker_config()
        docker_system = DockerSystem(
            image_name=docker_config.image_name,
            build_context_path=docker_config.build_context_path,
            dockerfile=docker_config.dockerfile,
            work_dir=docker_config.work_dir,
            build_args=docker_config.build_args,
            run_params=docker_config.run_params,
            clean_image=False,
        )

        # Run workflow and expect error
        from docker.errors import ContainerError

        with pytest.raises(ContainerError, match="Docker container run failed"):
            docker_system.run_workflow(run_config)

        # Verify container was still removed
        mock_container.remove.assert_called_once()

    @patch("olive.systems.docker.docker_system.docker.from_env")
    def test_mount_workflow_config_mounts_inputs_read_only(self, mock_from_env, tmp_path):
        mock_from_env.return_value = MagicMock()
        docker_config = self.get_default_docker_config()
        docker_system = DockerSystem(
            image_name=docker_config.image_name,
            build_context_path=docker_config.build_context_path,
            dockerfile=docker_config.dockerfile,
            work_dir=docker_config.work_dir,
        )
        output_dir = tmp_path / "output"
        cache_dir = tmp_path / "cache"
        output_dir.mkdir()
        cache_dir.mkdir()
        config = {
            "input_model": {"type": "ONNXModel", "config": {"model_path": str(ONNX_MODEL_PATH)}},
            "engine": {"output_dir": str(output_dir), "cache_dir": str(cache_dir)},
        }

        volumes = []
        container_config = docker_system._mount_workflow_config(config, volumes)

        def container_path(host_path):
            return str(docker_system.work_dir / host_path.name)

        assert f"{ONNX_MODEL_PATH}:{container_path(ONNX_MODEL_PATH)}:ro" in volumes
        assert f"{output_dir}:{container_path(output_dir)}" in volumes
        assert f"{cache_dir}:{container_path(cache_dir)}" in volumes
        assert len(volumes) == 3
        assert container_config["input_model"]["config"]["model_path"] == container_path(ONNX_MODEL_PATH)

    @patch("olive.systems.docker.docker_system.docker.from_env")
    def test_mount_workflow_config_shadows_input_inside_writable_dir(self, mock_from_env, tmp_path):
        mock_from_env.return_value = MagicMock()
        docker_config = self.get_default_docker_config()
        docker_system = DockerSystem(
            image_name=docker_config.image_name,
            build_context_path=docker_config.build_context_path,
            dockerfile=docker_config.dockerfile,
            work_dir=docker_config.work_dir,
        )
        # the default output dir is the working directory, which usually contains the input model
        output_dir = tmp_path / "project"
        model_path = output_dir / "models" / "model.onnx"
        model_path.parent.mkdir(parents=True)
        model_path.write_bytes(b"dummy")
        config = {
            "input_model": {"type": "ONNXModel", "config": {"model_path": str(model_path)}},
            "engine": {"output_dir": str(output_dir)},
        }

        volumes = []
        docker_system._mount_workflow_config(config, volumes)

        output_container_path = docker_system.work_dir / output_dir.name
        assert f"{output_dir}:{output_container_path}" in volumes
        assert f"{model_path}:{docker_system.work_dir / model_path.name}:ro" in volumes
        assert f"{model_path}:{output_container_path / 'models' / 'model.onnx'}:ro" in volumes
        assert len(volumes) == 3

    @pytest.mark.parametrize(
        ("resource_key", "expected"),
        [
            (("engine", "output_dir"), True),
            (("engine", "cache_dir"), True),
            (("engine", "cache_dir", 0), True),
            (("engine", "cache_config", "cache_dir"), True),
            (("engine", "cache_config", "cache_dir", 0), True),
            (("input_model", "config", "model_path"), False),
            (("engine",), False),
            (("passes", "lora", "training_args", "output_dir"), True),
            (("passes", "lora", "training_args", "logging_dir"), True),
            (("engine", "evaluator", "metrics", 0, "sample_log_dir"), True),
            (("passes", "check", 0, "config", "report_output_dir"), True),
            (("passes", "lora", 0, "config", "class_data_dir"), True),
            # a pass can have the name of a writable field
            (("passes", "output_dir", 0, "config", "user_script"), False),
        ],
    )
    def test_is_writable_resource(self, resource_key, expected):
        assert DockerSystem._is_writable_resource(resource_key, {}) == expected

    @pytest.mark.parametrize(
        ("container_type", "expected"), [("ImageDataContainer", True), ("HuggingfaceContainer", False), (None, False)]
    )
    def test_is_writable_resource_data_dir(self, container_type, expected):
        data_config = {"type": container_type, "load_dataset_config": {"data_dir": "images", "user_script": "a.py"}}
        config = {"data_configs": [data_config], "passes": {"lora": [{"config": {"train_data_config": data_config}}]}}

        for prefix in [("data_configs", 0), ("passes", "lora", 0, "config", "train_data_config")]:
            key = (*prefix, "load_dataset_config")
            assert DockerSystem._is_writable_resource((*key, "data_dir"), config) == expected
            assert not DockerSystem._is_writable_resource((*key, "user_script"), config)

    @patch("olive.systems.docker.docker_system.docker.from_env")
    def test_runner_and_config_are_shadowed_inside_writable_dir(self, mock_from_env, tmp_path):
        mock_from_env.return_value = MagicMock()
        docker_config = self.get_default_docker_config()
        docker_system = DockerSystem(
            image_name=docker_config.image_name,
            build_context_path=docker_config.build_context_path,
            dockerfile=docker_config.dockerfile,
            work_dir=docker_config.work_dir,
        )
        # e.g. running from an editable checkout with the default output dir
        output_dir = tmp_path / "repo"
        runner_path = output_dir / "olive" / "workflow_runner.py"
        tmp_dir = output_dir / "tmp"
        runner_path.parent.mkdir(parents=True)
        tmp_dir.mkdir()
        run_config = MagicMock()

        with (
            patch.object(docker_system, "_get_runner_script_path", return_value=runner_path),
            patch.object(
                docker_system, "_prepare_container_config", return_value={"engine": {"output_dir": str(output_dir)}}
            ),
            patch.object(docker_system, "_get_device", return_value=None),
            patch.object(docker_system, "_run_container") as mock_run_container,
        ):
            docker_system._run_workflow(run_config, str(tmp_dir))

        volumes = mock_run_container.call_args[0][1]
        output_container_path = docker_system.work_dir / output_dir.name
        assert f"{runner_path}:{output_container_path / 'olive' / 'workflow_runner.py'}:ro" in volumes
        assert f"{tmp_dir / 'config.json'}:{output_container_path / 'tmp' / 'config.json'}:ro" in volumes

    @patch("olive.systems.docker.docker_system.docker.from_env")
    def test_config_and_runner_mounts_are_read_only(self, mock_from_env, tmp_path):
        mock_from_env.return_value = MagicMock()
        docker_config = self.get_default_docker_config()
        docker_system = DockerSystem(
            image_name=docker_config.image_name,
            build_context_path=docker_config.build_context_path,
            dockerfile=docker_config.dockerfile,
            work_dir=docker_config.work_dir,
        )

        _, config_mount = docker_system._create_config_mount(str(tmp_path), {})
        _, runner_mount = docker_system._create_runner_script_mount()

        assert config_mount.endswith(":ro")
        assert runner_mount.endswith(":ro")

    @patch("olive.systems.docker.docker_system.docker.from_env")
    def test_remove_image(self, mock_from_env):
        mock_docker_client = MagicMock()
        mock_from_env.return_value = mock_docker_client
        mock_image = MagicMock()
        mock_image.tags = ["test-image:latest"]
        mock_docker_client.images.get.return_value = mock_image

        docker_config = self.get_default_docker_config()
        docker_system = DockerSystem(
            image_name=docker_config.image_name,
            build_context_path=docker_config.build_context_path,
            dockerfile=docker_config.dockerfile,
            work_dir=docker_config.work_dir,
        )

        docker_system.remove()

        mock_docker_client.images.remove.assert_called_once_with("test-image:latest", force=True)
