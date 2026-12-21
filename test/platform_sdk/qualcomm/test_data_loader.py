# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
from pathlib import Path

import numpy as np
import pytest

from olive.platform_sdk.qualcomm.utils.data_loader import FileListCommonDataLoader


def _read_input(dataloader, source_name):
    data_dir = Path(dataloader.data_dir)
    files = sorted((data_dir / source_name).iterdir())
    assert len(files) == 1
    return np.fromfile(files[0], dtype=np.float32)


@pytest.mark.parametrize(
    ("input_name", "expected_source"),
    [
        # exact match
        ("input_10", "input_10"),
        # tensorflow style ":0" suffix
        ("input_10:0", "input_10"),
        ("input_1:0", "input_1"),
    ],
)
def test_file_list_common_dataloader_matches_source_input(input_name, expected_source):
    samples = {"input_1": np.zeros((1, 2), dtype=np.float32), "input_10": np.ones((1, 2), dtype=np.float32)}
    io_config = {"input_names": [input_name], "input_shapes": [[1, 2]], "output_names": ["output"]}

    dataloader = FileListCommonDataLoader([samples], io_config)

    np.testing.assert_array_equal(_read_input(dataloader, expected_source), samples[expected_source].flatten())


def test_file_list_common_dataloader_rejects_unknown_input():
    io_config = {"input_names": ["input_20:0"], "input_shapes": [[1, 2]], "output_names": ["output"]}

    with pytest.raises(ValueError, match="input_20:0 not found"):
        FileListCommonDataLoader([{"input_2": np.zeros((1, 2), dtype=np.float32)}], io_config)
