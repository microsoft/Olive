# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------

import pytest

from olive.data.component.dataloader import LLMAugmentedDataLoader
from olive.data.template import huggingface_data_config_template
from olive.passes.olive_pass import create_pass_from_dict
from test.utils import make_local_tiny_llama


@pytest.mark.parametrize(
    "use_gqa",
    [
        True,
        pytest.param(False, marks=pytest.mark.skip(reason="Dynamo export fails for Llama, need fix")),
    ],
)
def test_llm_augmented_dataloader(tmp_path, use_gqa):
    pytorch_model = make_local_tiny_llama(tmp_path)
    if use_gqa:
        from olive.passes.onnx.model_builder import ModelBuilder

        onnx_model = create_pass_from_dict(ModelBuilder, {"precision": "fp32"}, disable_search=True).run(
            pytorch_model, tmp_path / "onnx_model"
        )
    else:
        from olive.passes.onnx.conversion import OnnxConversion

        onnx_model = create_pass_from_dict(OnnxConversion, {"use_dynamo_exporter": True}, disable_search=True).run(
            pytorch_model, tmp_path / "onnx_model"
        )

    data_config = huggingface_data_config_template(
        model_name=pytorch_model.model_name_or_path,
        task="text-generation",
        load_dataset_config={"data_name": "Salesforce/wikitext", "subset": "wikitext-2-raw-v1", "split": "train"},
        pre_process_data_config={"add_special_tokens": False, "max_seq_len": 10, "max_samples": 1},
    )

    augmented_dataloader = LLMAugmentedDataLoader(
        data_config.to_data_container().create_dataloader(),
        model_path=onnx_model.model_path,
        io_config=onnx_model.io_config,
    )

    assert len(augmented_dataloader) == 1

    for idx, (batch, _) in enumerate(augmented_dataloader):
        assert isinstance(batch, dict)
        assert "input_ids" in batch
        assert "attention_mask" in batch
        assert "past_key_values.0.key" in batch
        assert "past_key_values.0.value" in batch
        if not use_gqa:
            assert "position_ids" in batch
            assert batch["past_key_values.0.key"].shape[2] == (1 if idx % 2 == 0 else 10)
        else:
            assert batch["past_key_values.0.key"].shape[2] == 0


def _calibration_reader(num_batches=6):
    import torch

    from olive.data.component.dataloader import default_calibration_dataloader

    return default_calibration_dataloader([{"input": torch.tensor([float(i)])} for i in range(num_batches)])


def _read_values(reader):
    return [batch["input"].item() for batch in reader]


def test_calibration_reader_reads_all_batches_by_default():
    reader = _calibration_reader()
    assert _read_values(reader) == [0, 1, 2, 3, 4, 5]

    reader.rewind()
    assert _read_values(reader) == [0, 1, 2, 3, 4, 5]


def test_calibration_reader_honors_range():
    reader = _calibration_reader()
    reader.set_range(2, 4)
    assert _read_values(reader) == [2, 3]


@pytest.mark.parametrize(
    ("ranges", "expected"),
    [
        # contiguous strided windows, as requested by onnxruntime's strided calibration
        ([(0, 2), (2, 4), (4, 6)], [[0, 1], [2, 3], [4, 5]]),
        # noncontiguous windows, forward and backward
        ([(4, 6), (1, 3), (3, 4)], [[4, 5], [1, 2], [3]]),
        # repeated window
        ([(1, 3), (1, 3)], [[1, 2], [1, 2]]),
        # window past the end of the data
        ([(5, 9)], [[5]]),
    ],
)
def test_calibration_reader_honors_successive_ranges(ranges, expected):
    reader = _calibration_reader()
    for (start, end), values in zip(ranges, expected):
        reader.set_range(start, end)
        assert _read_values(reader) == values


def test_calibration_reader_rewind_keeps_end_bound():
    reader = _calibration_reader()
    reader.set_range(2, 4)
    assert _read_values(reader) == [2, 3]

    reader.rewind()
    assert _read_values(reader) == [0, 1, 2, 3]
