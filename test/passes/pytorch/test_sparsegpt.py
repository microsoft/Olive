# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
import pytest

from olive.model import HfModelHandler
from olive.passes.olive_pass import create_pass_from_dict
from olive.passes.pytorch.sparsegpt import SparseGPT
from test.utils import get_wikitext_data_config


@pytest.mark.parametrize(
    ("model_name", "sparsity"),
    [
        ("hf-internal-testing/tiny-random-LlamaForCausalLM", [2, 4]),
        # the tiny GPT-NeoX intermediate size (37) is not a multiple of 4, so use unstructured sparsity
        ("hf-internal-testing/tiny-random-GPTNeoXForCausalLM", 0.5),
        ("hf-internal-testing/tiny-random-OPTForCausalLM", [2, 4]),
        ("hf-internal-testing/tiny-random-gpt2", [2, 4]),
    ],
)
def test_sparsegpt(tmp_path, model_name, sparsity):
    # setup
    task = "text-generation"
    input_model = HfModelHandler(model_path=model_name, task=task)
    config = {"sparsity": sparsity, "data_config": get_wikitext_data_config(model_name, max_seq_len=64)}

    p = create_pass_from_dict(SparseGPT, config, disable_search=True)
    output_folder = str(tmp_path / "sparse")

    # execute
    p.run(input_model, output_folder)
